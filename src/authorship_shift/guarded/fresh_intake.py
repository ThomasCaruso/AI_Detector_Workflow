"""Intake of FRESH authentic documents for a confirmatory holdout.

Every document already used anywhere (training, development, the exposed holdout, the
reliability study) is on a denylist and is refused. A fresh document must also clear an
8-gram leakage check against every earlier text and against the other fresh documents.

Workflow (private directory, never committed)::

    register  -> documents/<id>.txt + registry.json (sha256, attestation)   [human attests]
    check     -> leakage report                                          [automatic]
    skeleton  -> plans/<id>.plan.json with empty layers                   [human writes the plan]
    freeze    -> units.test.jsonl (no reference text), references.test.jsonl, manifest.json (frozen)

The plan has four layers, kept separate so each can be checked and varied on its own:

``facts``   factual constraints: details whose exact surface must survive (names, numbers,
            dates, titles, quotations), each with annotated anchors.
``claims``  paraphrasable propositions: content and qualifications, judged by meaning.
``task``    task form: instruction, communicative function, artifact, voice, length bounds.
``style``   authorial style: a profile id and free notes. Never a hard constraint; only the
            profile id reaches the constraint set.

Nothing here writes plan content. A plan whose ``status`` is not ``complete`` or that has no
``authored_by`` cannot be frozen.
"""

from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from ..provenance import canonical_json_sha256, sha256_file, sha256_text
from .constraints import ANCHOR_KINDS, ConstraintSet, SurfaceAnchor, from_plan
from .runlog import is_safe_identifier

PLAN_SCHEMA = "fresh-plan-v1"
REGISTRY_SCHEMA = "fresh-intake-registry-v1"
MANIFEST_SCHEMA = "fresh-intake-manifest-v1"
DENYLIST_SCHEMA = "fresh-intake-denylist-v1"
SPLITS = ("train", "validation", "test")
MAX_OVERLAP = 0.05  # share of a fresh document's 8-grams found in any earlier text
MAX_FRESH_OVERLAP = 0.05  # between two fresh documents
NGRAM = 8
ATTESTATION_KEYS = ("written_by_the_author", "never_shared_with_any_model", "not_used_in_any_prior_experiment",
                    "may_be_used_for_this_experiment")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


class IntakeError(ValueError):
    pass


def normalize(text: str) -> str:
    return " ".join(text.replace("\r\n", "\n").split())


def text_sha256(text: str) -> str:
    return sha256_text(normalize(text))


def ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def overlap(text: str, reference: set[tuple[str, ...]]) -> float:
    grams = ngrams(text)
    return len(grams & reference) / len(grams) if grams else 0.0


# ---------------------------------------------------------------------------
# Denylist of everything already used
# ---------------------------------------------------------------------------

def build_denylist(document_ids: Iterable[str], texts: Iterable[str], file_sha256s: Iterable[str] = ()) -> dict:
    return {"schema": DENYLIST_SCHEMA, "document_ids": sorted(set(document_ids)),
            "text_sha256": sorted({text_sha256(t) for t in texts if t.strip()}),
            "file_sha256": sorted(set(file_sha256s))}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class Intake:
    def __init__(self, root: str | Path, denylist: Mapping[str, Any], reference_texts: Sequence[str]):
        if denylist.get("schema") != DENYLIST_SCHEMA:
            raise IntakeError("not a denylist")
        if not reference_texts:
            raise IntakeError("leakage check needs the earlier texts (training, exposed holdout, ...)")
        self.root = Path(root)
        self.denylist = denylist
        self._reference: set[tuple[str, ...]] = set()
        for t in reference_texts:
            self._reference |= ngrams(t)
        self.registry_path = self.root / "registry.json"
        self.registry = (json.loads(self.registry_path.read_text(encoding="utf-8")) if self.registry_path.exists()
                         else {"schema": REGISTRY_SCHEMA, "documents": {}})

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_path.with_name("registry.json.tmp")
        tmp.write_text(json.dumps(self.registry, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.registry_path)

    def register(self, document_id: str, text_path: str | Path, attestation: Mapping[str, Any]) -> dict[str, Any]:
        if not is_safe_identifier(document_id) or not document_id or "#" in document_id:
            raise IntakeError("document id must be a short identifier without '#'")
        if self.registry.get("status") == "frozen":
            raise IntakeError("the intake is frozen")
        if document_id in self.registry["documents"]:
            raise IntakeError(f"{document_id} is already registered")
        missing = [k for k in ATTESTATION_KEYS if attestation.get(k) is not True]
        if missing:
            raise IntakeError(f"attestation incomplete: {missing}")
        if not str(attestation.get("attested_by", "")).strip():
            raise IntakeError("attestation needs attested_by")
        try:
            date.fromisoformat(str(attestation.get("attested_on")))
        except ValueError as exc:
            raise IntakeError("attested_on must be YYYY-MM-DD") from exc
        text_path = Path(text_path)
        raw = text_path.read_bytes()
        text = raw.decode("utf-8")
        sha, file_sha = text_sha256(text), hashlib.sha256(raw).hexdigest()
        if document_id in self.denylist["document_ids"]:
            raise IntakeError(f"{document_id} was used before; exposed documents are never fresh")
        if sha in self.denylist["text_sha256"] or file_sha in self.denylist["file_sha256"]:
            raise IntakeError("this text was used before; exposed documents are never fresh")
        if len(text.split()) < 60:
            raise IntakeError("document is too short to plan and evaluate (< 60 words)")
        if any(d["text_sha256"] == sha for d in self.registry["documents"].values()):
            raise IntakeError("this text is already registered under another id")
        dest = self.root / "documents" / f"{document_id}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        entry = {"text_sha256": sha, "file_sha256": file_sha, "words": len(text.split()),
                 "attestation": {k: attestation[k] for k in (*ATTESTATION_KEYS, "attested_by", "attested_on")},
                 "split": None}
        self.registry["documents"][document_id] = entry
        self._save()
        return entry

    def text(self, document_id: str) -> str:
        path = self.root / "documents" / f"{document_id}.txt"
        text = path.read_text(encoding="utf-8")
        if text_sha256(text) != self.registry["documents"][document_id]["text_sha256"]:
            raise IntakeError(f"{document_id}: stored text changed after registration")
        return text

    # ------------------------------------------------------------------ leakage

    def check_leakage(self) -> dict[str, Any]:
        """Per document: overlap with earlier texts; per pair: overlap between fresh texts."""

        ids = sorted(self.registry["documents"])
        grams = {d: ngrams(self.text(d)) for d in ids}
        docs = {}
        for d in ids:
            o = len(grams[d] & self._reference) / len(grams[d]) if grams[d] else 0.0
            docs[d] = {"overlap_with_earlier": round(o, 4), "ok": o <= MAX_OVERLAP}
        pairs = []
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                small = min(len(grams[a]), len(grams[b])) or 1
                o = len(grams[a] & grams[b]) / small
                if o > MAX_FRESH_OVERLAP:
                    pairs.append({"a": a, "b": b, "overlap": round(o, 4)})
                    docs[a]["ok"] = docs[b]["ok"] = False
        return {"ngram": NGRAM, "max_overlap": MAX_OVERLAP, "max_fresh_overlap": MAX_FRESH_OVERLAP,
                "documents": docs, "near_duplicate_pairs": pairs, "ok": all(v["ok"] for v in docs.values())}

    # ------------------------------------------------------------------ split

    def assign_splits(self, *, salt: str, fractions: Mapping[str, float] | None = None) -> dict[str, str]:
        """Deterministic, document-level. Default: every fresh document is test (Experiment F)."""

        fractions = dict(fractions or {"test": 1.0})
        if set(fractions) - set(SPLITS) or abs(sum(fractions.values()) - 1.0) > 1e-9 \
                or any(v < 0 for v in fractions.values()):
            raise IntakeError("fractions must be over train/validation/test and sum to 1")
        if self.registry.get("status") == "frozen":
            raise IntakeError("the intake is frozen")
        out = {}
        for d in sorted(self.registry["documents"]):
            u = int(hashlib.sha256(f"{salt}|{d}".encode()).hexdigest()[:12], 16) / 16 ** 12
            acc = 0.0
            split = "test"
            for name in SPLITS:
                acc += fractions.get(name, 0.0)
                if u < acc:
                    split = name
                    break
            self.registry["documents"][d]["split"] = split
            out[d] = split
        self.registry["split_rule"] = {"salt": salt, "fractions": fractions}
        self._save()
        return out

    # ------------------------------------------------------------------ plans

    def write_skeleton(self, document_id: str, *, units: int = 1) -> Path:
        if document_id not in self.registry["documents"]:
            raise IntakeError(f"{document_id} is not registered")
        path = self.root / "plans" / f"{document_id}.plan.json"
        if path.exists():
            raise IntakeError(f"{path.name} exists; plans are written by a person and never regenerated")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([skeleton(document_id, k) for k in range(units)], indent=1), encoding="utf-8")
        return path

    def freeze(self, out_dir: str | Path | None = None) -> dict[str, Any]:
        """Validate everything, then write the frozen test units and the manifest."""

        out = Path(out_dir) if out_dir else self.root / "frozen"
        if (out / "manifest.json").exists():
            raise IntakeError("already frozen; a new intake needs a new directory")
        leakage = self.check_leakage()
        if not leakage["ok"]:
            raise IntakeError("leakage check failed; remove or replace the flagged documents")
        docs = self.registry["documents"]
        if not docs or any(d["split"] is None for d in docs.values()):
            raise IntakeError("assign splits before freezing")
        units, refs, entries = [], [], []
        for d in sorted(docs):
            plan_path = self.root / "plans" / f"{d}.plan.json"
            if not plan_path.exists():
                raise IntakeError(f"{d}: no plan")
            plans = json.loads(plan_path.read_text(encoding="utf-8"))
            text = self.text(d)
            built = [to_constraint_set(p, expected_document=d) for p in plans]
            if docs[d]["split"] == "test":
                units.extend(built)
                refs.extend({"unit_id": u.unit_id, "document": d, "reference_text": text} for u in built)
            entries.append({"document": d, "split": docs[d]["split"], "text_sha256": docs[d]["text_sha256"],
                            "plan_sha256": sha256_file(plan_path), "units": [u.unit_id for u in built]})
        out.mkdir(parents=True, exist_ok=True)
        units_path = out / "units.test.jsonl"
        units_path.write_text("".join(json.dumps(u.to_dict(), sort_keys=True) + "\n" for u in units), encoding="utf-8")
        refs_path = out / "references.test.jsonl"
        refs_path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in refs),
                             encoding="utf-8")
        manifest = {"schema": MANIFEST_SCHEMA, "status": "frozen", "documents": entries,
                    "units_test_sha256": sha256_file(units_path), "references_test_sha256": sha256_file(refs_path),
                    "denylist_sha256": canonical_json_sha256(self.denylist), "leakage": leakage,
                    "split_rule": self.registry.get("split_rule"),
                    "labels": ["PRIVATE - DO NOT COMMIT", "FRESH HOLDOUT - NO MODEL OUTPUT HAS BEEN SCORED ON IT"]}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
        self.registry["status"] = "frozen"
        self._save()
        return {"documents": len(entries), "test_units": len(units),
                "manifest_sha256": sha256_file(out / "manifest.json")}


# ---------------------------------------------------------------------------
# Four-layer plan
# ---------------------------------------------------------------------------

def skeleton(document_id: str, k: int = 0) -> dict[str, Any]:
    return {
        "schema": PLAN_SCHEMA, "unit_id": f"{document_id}#u{k}", "document": document_id,
        "status": "draft", "authored_by": None,
        "task": {"instruction": "", "communicative_function": "", "artifact": None, "voice": "any",
                 "min_words": None, "max_words": None, "max_paragraphs": None,
                 "allow_lists": True, "allow_headings": True},
        "facts": [{"text": "", "anchors": [{"text": "", "kind": "name", "variants": []}]}],
        "claims": {"content": [""], "qualifications": []},
        "style": {"profile": None, "notes": ""},
        "help": {"facts": "exact details that must survive verbatim; anchor kinds: " + ", ".join(ANCHOR_KINDS),
                 "claims": "propositions that may be paraphrased; qualifications are limits/uncertainty",
                 "task": "what to write, for whom; length bounds from the real document",
                 "style": "never a constraint; profile id only reaches the generator prompt"},
    }


def to_constraint_set(plan: Mapping[str, Any], *, expected_document: str | None = None) -> ConstraintSet:
    if plan.get("schema") != PLAN_SCHEMA:
        raise IntakeError("not a fresh-plan-v1 plan")
    uid = plan.get("unit_id", "?")
    if plan.get("status") != "complete":
        raise IntakeError(f"{uid}: plan status is {plan.get('status')!r}, not 'complete'")
    if not str(plan.get("authored_by") or "").strip():
        raise IntakeError(f"{uid}: plan has no authored_by")
    if expected_document and plan.get("document") != expected_document:
        raise IntakeError(f"{uid}: plan belongs to another document")
    if not str(uid).startswith(f"{plan.get('document')}#"):
        raise IntakeError(f"{uid}: unit id must start with '<document>#'")
    facts = plan.get("facts", [])
    anchors = []
    for i, f in enumerate(facts):
        if not f.get("text", "").strip():
            raise IntakeError(f"{uid}: fact {i + 1} is empty")
        for j, a in enumerate(f.get("anchors", [])):
            if not a.get("text", "").strip():
                raise IntakeError(f"{uid}: fact {i + 1} anchor {j + 1} is empty")
            if a["text"] not in f["text"]:
                raise IntakeError(f"{uid}: anchor {a['text']!r} does not occur in its fact")
            anchors.append(SurfaceAnchor(f"A{len(anchors) + 1}", a["text"], a.get("kind", ""),
                                         tuple(a.get("variants", ())), "annotated"))
    content = plan.get("claims", {}).get("content", [])
    if not content or any(not c.strip() for c in content):
        raise IntakeError(f"{uid}: needs at least one non-empty content claim")
    quals = plan.get("claims", {}).get("qualifications", [])
    if any(not q.strip() for q in quals):
        raise IntakeError(f"{uid}: empty qualification")
    t = dict(plan.get("task", {}))
    if not t.get("instruction", "").strip() or not t.get("communicative_function", "").strip():
        raise IntakeError(f"{uid}: task needs instruction and communicative_function")
    try:
        return from_plan(unit_id=uid, document=plan["document"], instruction=t.pop("instruction"),
                         communicative_function=t.pop("communicative_function"), content_atoms=content,
                         immutable_details=[f["text"] for f in facts], required_qualifications=quals,
                         anchors=anchors, anchor_review="reviewed", reference_text="",
                         style_profile=(plan.get("style") or {}).get("profile"), **t)
    except (TypeError, ValueError) as exc:
        raise IntakeError(f"{uid}: {exc}") from exc
