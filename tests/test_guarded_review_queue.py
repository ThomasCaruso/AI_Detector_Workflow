"""Human-review queue: lists gaps without inventing facts; applies only named human decisions."""

from __future__ import annotations

import copy
import json

import pytest

from authorship_shift.guarded.dataspec import convert_legacy_row
from authorship_shift.guarded.review_queue import (PENDING, ReviewError, apply_decisions, build_queue,
                                                   queue_summary)


def legacy(row_id, atoms, details, target, doc="docA"):
    return {"id": row_id, "target_text": target, "instruction": "Write the note.",
            "metadata": {"communicative_function": "summarize"}, "provenance": {"source_id": doc},
            "content_atoms": atoms, "immutable_details": details, "required_qualifications": []}


ROWS = [
    convert_legacy_row(legacy("r1", ["The group met."], ["12 people came"], "The group met and 12 people came.")),
    convert_legacy_row(legacy("r2", ["The second reason is stated."], ["12 people came"],
                              "Costs rose for 12 people because Oskar Brandt left. The budget shrank.")),
    convert_legacy_row(legacy("r3", ["The meeting ended."], ["12 people came"], "The meeting ended with 12 people and")),
]


def test_rows_are_audited_as_expected():
    assert [r["audit"]["decision"] for r in ROWS] == ["admit", "repair_plan", "exclude"]


def test_queue_lists_every_gap_with_evidence_and_empty_decisions():
    q = build_queue(ROWS, source_flags={"r2": {"source_available": True, "target_verbatim_in_source": False}})
    assert q["status"] == PENDING and len(q["entries"]) == 1
    e = q["entries"][0]
    types = sorted(i["type"] for i in e["issues"])
    assert types == ["pointer_atom", "unplanned_identifier"]
    ident = next(i for i in e["issues"] if i["type"] == "unplanned_identifier")
    assert ident["identifier"] == "Oskar Brandt" and "Oskar Brandt left" in ident["context_sentence"]
    pointer = next(i for i in e["issues"] if i["type"] == "pointer_atom")
    assert pointer["atom_text"] == "The second reason is stated."
    assert all(i["decision"] is None for i in e["issues"])
    assert e["machine_suggestion"] is None and e["reviewer"] is None
    assert e["context"]["source_available"] is True


def test_summary_has_counts_only():
    s = queue_summary(build_queue(ROWS))
    assert s == {"schema": "guarded-review-queue-v1", "rows": 1, "documents": 1,
                 "issues": {"unplanned_identifier": 1, "pointer_atom": 1}, "issues_decided": 0,
                 "rows_with_both_issue_types": 1}
    assert "Oskar" not in json.dumps(s)


def decide(q, *, reviewer="T. Reviewer", on="2026-11-04", **by_type):
    q = copy.deepcopy(q)
    e = q["entries"][0]
    e["reviewer"], e["reviewed_on"] = reviewer, on
    for i in e["issues"]:
        i.update(by_type.get(i["type"], {}))
    return q


def test_an_untouched_queue_applies_to_admitted_rows_only(tmp_path):
    result = apply_decisions(ROWS, build_queue(ROWS), tmp_path / "v2.jsonl")
    assert result["rows_written"] == 1 and result["pending_left_out"] == 1 and result["excluded_by_audit"] == 1


def test_reviewer_decisions_rebuild_the_plan_and_are_recorded(tmp_path):
    q = decide(build_queue(ROWS),
               unplanned_identifier={"decision": "add_to_plan", "detail_text": "Oskar Brandt left the team"},
               pointer_atom={"decision": "restate_atom", "replacement_text": "Costs rose because a member left."})
    result = apply_decisions(ROWS, q, tmp_path / "v2.jsonl")
    assert result["repaired_by_reviewer"] == 1 and result["rows_written"] == 2
    rows = [json.loads(line) for line in (tmp_path / "v2.jsonl").read_text(encoding="utf-8").splitlines()]
    r2 = next(r for r in rows if r["legacy_id"] == "r2")
    assert r2["audit"]["decision"] == "admit"
    assert r2["human_review"]["reviewer"] == "T. Reviewer" and r2["human_review"]["status"] == "human_repaired"
    assert r2["target_text"] == ROWS[1]["target_text"]  # the author's text is never rewritten
    assert any(c["text"] == "Oskar Brandt left the team" for c in r2["unit"]["claims"])
    r1 = next(r for r in rows if r["legacy_id"] == "r1")
    assert "human_review" not in r1  # nothing is labelled human-reviewed that was not


def test_not_a_fact_waives_only_that_identifier(tmp_path):
    q = decide(build_queue(ROWS), unplanned_identifier={"decision": "not_a_fact"},
               pointer_atom={"decision": "drop_atom"})
    result = apply_decisions(ROWS, q, tmp_path / "v2.jsonl")
    # dropping the only atom leaves no content claim; the detail still makes the unit valid
    assert result["repaired_by_reviewer"] == 1
    r2 = [json.loads(line) for line in (tmp_path / "v2.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    assert r2["audit"]["unplanned_identifiers_marked_not_a_fact"] == ["Oskar Brandt"]


def test_a_reviewed_plan_that_still_fails_the_audit_is_not_emitted(tmp_path):
    q = decide(build_queue(ROWS), unplanned_identifier={"decision": "add_to_plan", "detail_text": "the cost was 99"},
               pointer_atom={"decision": "drop_atom"})
    result = apply_decisions(ROWS, q, tmp_path / "v2.jsonl")
    # "99" is now a plan anchor absent from the target, and "Oskar Brandt" is still unplanned
    assert result["still_flagged_after_review"] == 1 and result["repaired_by_reviewer"] == 0


def test_exclude_row_drops_it(tmp_path):
    q = decide(build_queue(ROWS), unplanned_identifier={"decision": "exclude_row"},
               pointer_atom={"decision": "drop_atom"})
    assert apply_decisions(ROWS, q, tmp_path / "v2.jsonl")["excluded_by_reviewer"] == 1


@pytest.mark.parametrize("kwargs, match", [
    ({"reviewer": "", "unplanned_identifier": {"decision": "not_a_fact"}, "pointer_atom": {"decision": "drop_atom"}},
     "named reviewer"),
    ({"on": "yesterday", "unplanned_identifier": {"decision": "not_a_fact"}, "pointer_atom": {"decision": "drop_atom"}},
     "YYYY-MM-DD"),
    ({"unplanned_identifier": {"decision": "add_to_plan"}, "pointer_atom": {"decision": "drop_atom"}}, "detail_text"),
    ({"unplanned_identifier": {"decision": "approve"}, "pointer_atom": {"decision": "drop_atom"}}, "one of"),
    ({"unplanned_identifier": {"decision": "not_a_fact"}, "pointer_atom": {"decision": "restate_atom",
                                                                           "replacement_text": " "}},
     "replacement_text"),
])
def test_incomplete_or_anonymous_decisions_are_refused(tmp_path, kwargs, match):
    with pytest.raises(ReviewError, match=match):
        apply_decisions(ROWS, decide(build_queue(ROWS), **kwargs), tmp_path / "v2.jsonl")


def test_partial_review_leaves_the_row_out(tmp_path):
    q = decide(build_queue(ROWS), unplanned_identifier={"decision": "not_a_fact"})
    assert apply_decisions(ROWS, q, tmp_path / "v2.jsonl")["pending_left_out"] == 1


def test_never_overwrites_and_detects_changed_rows(tmp_path):
    out = tmp_path / "v2.jsonl"
    out.write_text("", encoding="utf-8")
    with pytest.raises(ReviewError, match="never overwritten"):
        apply_decisions(ROWS, build_queue(ROWS), out)
    q = build_queue(ROWS)
    changed = copy.deepcopy(ROWS)
    changed[1]["target_text"] += " Extra."
    with pytest.raises(ReviewError, match="changed since"):
        apply_decisions(changed, q, tmp_path / "v3.jsonl")
