"""Private human-review queue for training rows the audit marked ``repair_plan``.

The audit (``dataspec.audit_row``) finds two kinds of plan gap, and neither can be repaired
by a machine without inventing facts:

* **unplanned identifier** (factual layer): the author's text states a name or number the plan
  never supplies. Only the author knows whether it is a true fact that belongs in the plan.
* **pointer atom** (claim layer): a content atom announces content ("the second reason") without
  stating it. Only the author knows what it was meant to say.

``build_queue`` lists every such issue with the evidence needed to decide it (the identifier,
the sentence it appears in, the atom text) and EMPTY decision fields. ``apply_decisions``
accepts only decisions a named reviewer entered; it writes a NEW versioned file and never
touches the originals. A row with any undecided issue is not emitted. Nothing in this module
marks anything as human-approved by itself.

The queue holds private text: it lives beside the private training data and is never
committed. Only ``queue_summary`` (counts) may appear in tracked docs.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from ..provenance import canonical_json_sha256, sha256_file
from .constraints import ConstraintSet, from_plan
from .dataspec import ADMIT, EXCLUDE, POINTER_RE, REPAIR, audit_row, target_identifiers

QUEUE_SCHEMA = "guarded-review-queue-v1"
REVIEWED_SCHEMA = "guarded-train-v1+human-review"
PENDING = "pending_human"
DECIDED = "decided"

# decision -> the human-supplied field it requires (None: no text needed)
IDENTIFIER_DECISIONS = {
    "add_to_plan": "detail_text",   # the reviewer writes the plan detail that supplies it
    "not_a_fact": None,             # false positive (e.g. a section number in a list marker)
    "exclude_row": None,
}
POINTER_DECISIONS = {
    "restate_atom": "replacement_text",  # the reviewer writes what the atom actually claims
    "drop_atom": None,                   # the target does not need it
    "exclude_row": None,
}
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


class ReviewError(ValueError):
    pass


def _sentence_with(text: str, token: str) -> str:
    for sentence in _SENT_RE.split(text):
        if token in sentence:
            return sentence.strip()
    return ""


def _lists(unit: ConstraintSet) -> dict[str, list[str]]:
    return {kind: [c.text for c in unit.claims if c.kind == kind] for kind in ("content", "detail", "qualification")}


def build_queue(records: Iterable[Mapping[str, Any]], *, source_flags: Mapping[str, Mapping[str, Any]] | None = None,
                source_file_sha256: str | None = None) -> dict[str, Any]:
    """One entry per ``repair_plan`` row; one issue per gap. Decision fields start empty."""

    source_flags = source_flags or {}
    entries = []
    for rec in records:
        if rec["audit"]["decision"] != REPAIR:
            continue
        unit = ConstraintSet.from_dict(rec["unit"])
        target = rec["target_text"]
        issues = []
        kinds = dict(target_identifiers(target))
        for tok in rec["audit"]["unplanned_identifiers"]:
            issues.append({
                "issue_id": f"I{len(issues) + 1}", "layer": "factual_constraints", "type": "unplanned_identifier",
                "identifier": tok, "identifier_kind": kinds.get(tok, "unknown"),
                "context_sentence": _sentence_with(target, tok),
                "question": (f"The author's text states {tok!r}, which the plan never supplies. Is it a fact the "
                             "plan should carry? If so, write the plan detail; if it is not a fact, say so; "
                             "or exclude the row."),
                "allowed_decisions": sorted(IDENTIFIER_DECISIONS),
                "decision": None, "detail_text": None, "reviewer_note": None,
            })
        claims = {c.claim_id: c.text for c in unit.claims}
        for cid in rec["audit"]["pointer_atoms"]:
            issues.append({
                "issue_id": f"I{len(issues) + 1}", "layer": "paraphrasable_claims", "type": "pointer_atom",
                "claim_id": cid, "atom_text": claims[cid],
                "pointer_phrase": (POINTER_RE.search(claims[cid]) or [""])[0],
                "question": ("This content atom announces content without stating it. What does it claim, in "
                             "your words? Or drop the atom, or exclude the row."),
                "allowed_decisions": sorted(POINTER_DECISIONS),
                "decision": None, "replacement_text": None, "reviewer_note": None,
            })
        flags = source_flags.get(rec["legacy_id"], {})
        entries.append({
            "legacy_id": rec["legacy_id"], "document": unit.document,
            "record_sha256": canonical_json_sha256(rec),
            "function": unit.task.communicative_function, "target_words": rec["audit"]["target_words"],
            "context": {"source_available": flags.get("source_available"),
                        "target_verbatim_in_source": flags.get("target_verbatim_in_source"),
                        "note": "deterministic audit facts, not suggestions"},
            "plan": _lists(unit), "target_text": target,
            "issues": issues, "status": PENDING,
            "machine_suggestion": None,  # deliberately none: any suggested fact would be invented
            "reviewer": None, "reviewed_on": None,
        })
    return {
        "schema": QUEUE_SCHEMA, "status": PENDING,
        "labels": ["PRIVATE - CONTAINS AUTHOR TEXT - DO NOT COMMIT",
                   "NO DECISION HERE IS HUMAN-APPROVED UNTIL A NAMED REVIEWER ENTERS IT"],
        "source_file_sha256": source_file_sha256,
        "instructions": ("For each issue pick one of allowed_decisions and fill the field it needs "
                         "(add_to_plan -> detail_text, restate_atom -> replacement_text). Set the entry's "
                         "reviewer and reviewed_on (YYYY-MM-DD). Leave anything you cannot decide as null; "
                         "that row is then left out, never guessed."),
        "entries": entries,
    }


def queue_summary(queue: Mapping[str, Any]) -> dict[str, Any]:
    """Counts only - safe for tracked docs."""

    by_type: dict[str, int] = {}
    decided = 0
    for e in queue["entries"]:
        for i in e["issues"]:
            by_type[i["type"]] = by_type.get(i["type"], 0) + 1
            decided += i["decision"] is not None
    return {"schema": QUEUE_SCHEMA, "rows": len(queue["entries"]),
            "documents": len({e["document"] for e in queue["entries"]}),
            "issues": by_type, "issues_decided": decided,
            "rows_with_both_issue_types": sum(1 for e in queue["entries"]
                                              if len({i["type"] for i in e["issues"]}) == 2)}


def _check_entry(e: Mapping[str, Any]) -> str:
    """Return 'complete', 'pending', or raise on an invalid decision."""

    decisions = [i["decision"] for i in e["issues"]]
    if all(d is None for d in decisions):
        return "pending"
    if any(d is None for d in decisions):
        return "pending"  # partially reviewed rows are not emitted
    if not isinstance(e.get("reviewer"), str) or not e["reviewer"].strip():
        raise ReviewError(f"{e['legacy_id']}: decisions without a named reviewer")
    try:
        date.fromisoformat(str(e.get("reviewed_on")))
    except ValueError as exc:
        raise ReviewError(f"{e['legacy_id']}: reviewed_on must be YYYY-MM-DD") from exc
    for i in e["issues"]:
        table = IDENTIFIER_DECISIONS if i["type"] == "unplanned_identifier" else POINTER_DECISIONS
        if i["decision"] not in table:
            raise ReviewError(f"{e['legacy_id']} {i['issue_id']}: decision must be one of {sorted(table)}")
        field = table[i["decision"]]
        if field and not (isinstance(i.get(field), str) and i[field].strip()):
            raise ReviewError(f"{e['legacy_id']} {i['issue_id']}: {i['decision']} needs {field}")
    return "complete"


def apply_decisions(records: Sequence[Mapping[str, Any]], queue: Mapping[str, Any], out_path: str | Path, *,
                    queue_path: str | Path | None = None) -> dict[str, Any]:
    """Write reviewed rows to a NEW file. Admitted rows pass through unchanged; reviewed
    ``repair_plan`` rows are rebuilt from the reviewer's text; undecided rows are left out."""

    out_path = Path(out_path)
    if out_path.exists():
        raise ReviewError(f"{out_path.name} exists; reviewed data is versioned, never overwritten")
    if queue.get("schema") != QUEUE_SCHEMA:
        raise ReviewError("not a review queue")
    by_id = {r["legacy_id"]: r for r in records}
    out, counts = [], {"admitted_unchanged": 0, "repaired_by_reviewer": 0, "excluded_by_reviewer": 0,
                       "pending_left_out": 0, "excluded_by_audit": 0, "still_flagged_after_review": 0}
    reviewed = {}
    for e in queue["entries"]:
        rec = by_id.get(e["legacy_id"])
        if rec is None or canonical_json_sha256(rec) != e["record_sha256"]:
            raise ReviewError(f"{e['legacy_id']}: the training row changed since the queue was built")
        reviewed[e["legacy_id"]] = e
    for rec in records:
        decision = rec["audit"]["decision"]
        if decision != REPAIR:
            if decision == ADMIT:
                out.append(dict(rec))
                counts["admitted_unchanged"] += 1
            else:
                counts["excluded_by_audit"] += 1
            continue
        e = reviewed.get(rec["legacy_id"])
        if e is None or _check_entry(e) == "pending":
            counts["pending_left_out"] += 1
            continue
        if any(i["decision"] == "exclude_row" for i in e["issues"]):
            counts["excluded_by_reviewer"] += 1
            continue
        row = _rebuild(rec, e)
        if row is None:
            counts["still_flagged_after_review"] += 1  # re-audit of the reviewed plan is not clean
            continue
        out.append(row)
        counts["repaired_by_reviewer"] += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out), encoding="utf-8")
    tmp.replace(out_path)
    return {"rows_written": len(out), **counts,
            "queue_sha256": sha256_file(queue_path) if queue_path else canonical_json_sha256(queue),
            "output_sha256": sha256_file(out_path)}


def _rebuild(rec: Mapping[str, Any], e: Mapping[str, Any]) -> dict[str, Any] | None:
    unit = ConstraintSet.from_dict(rec["unit"])
    lists = _lists(unit)
    content = [(c.claim_id, c.text) for c in unit.claims if c.kind == "content"]
    edits = {i["claim_id"]: i for i in e["issues"] if i["type"] == "pointer_atom"}
    new_content = []
    for cid, text in content:
        i = edits.get(cid)
        if i is None or i["decision"] not in ("restate_atom", "drop_atom"):
            new_content.append(text)
        elif i["decision"] == "restate_atom":
            new_content.append(i["replacement_text"].strip())
    details = lists["detail"] + [i["detail_text"].strip() for i in e["issues"]
                                 if i["type"] == "unplanned_identifier" and i["decision"] == "add_to_plan"]
    t = unit.task
    new = from_plan(unit_id=unit.unit_id, document=unit.document, instruction=t.instruction,
                    communicative_function=t.communicative_function, content_atoms=new_content,
                    immutable_details=details, required_qualifications=lists["qualification"],
                    artifact=t.artifact, voice=t.voice, min_words=t.min_words, max_words=t.max_words,
                    max_paragraphs=t.max_paragraphs, style_profile=unit.style_profile)
    audit = audit_row(new, rec["target_text"]).to_dict()
    false_positives = {i["identifier"] for i in e["issues"] if i["type"] == "unplanned_identifier"
                       and i["decision"] == "not_a_fact"}
    audit["unplanned_identifiers_marked_not_a_fact"] = sorted(false_positives & set(audit["unplanned_identifiers"]))
    if (audit["decision"] == EXCLUDE or audit["pointer_atoms"]
            or set(audit["unplanned_identifiers"]) - false_positives):
        return None
    return {**rec, "unit": new.to_dict(), "audit": audit,
            "human_review": {"reviewer": e["reviewer"], "reviewed_on": e["reviewed_on"],
                             "record_sha256_before": e["record_sha256"],
                             "decisions": [{k: v for k, v in i.items() if k in
                                            ("issue_id", "type", "decision", "identifier", "claim_id",
                                             "detail_text", "replacement_text", "reviewer_note")}
                                           for i in e["issues"]],
                             "status": "human_repaired"}}
