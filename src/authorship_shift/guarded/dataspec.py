"""guarded-train-v1: a proposed training-row construction that keeps exact facts exact.

Why this exists (see docs/research/TRAINING_DATA_QUALITY.md)
-------------------------------------------------------------
The Experiment D rows store every factual constraint as a short proposition ("the source is
X's 'Y'"). Those propositions are faithful - their identifiers do appear in the targets - but
they mix two different things: an EXACT identifier that must survive verbatim (X, Y, a
number) and a PARAPHRASABLE claim around it. The frozen contract's detail signal therefore
fires on the author's own target text, and a model is never shown which tokens are exact.

A guarded-train-v1 row separates them, audits each target against its own plan, and assigns
one admission decision:

* ``admit``        - every anchor is in the target, no target identifier is missing from the
                     plan, and the target ends cleanly.
* ``repair_plan``  - the target contains a name/number/title the plan never supplies, or the
                     plan has "pointer" atoms that announce content without stating it. Training
                     on the row as-is rewards adding facts that were not in the input; the plan
                     must be repaired (human-reviewed) before use.
* ``exclude``      - the plan states an anchor the target does not contain, or the target is
                     cut off. The row contradicts its own constraints.

Nothing here modifies a source row. The converter reads legacy rows and emits new records.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

from .constraints import _NAME_RE, _NON_NAMES, _NUMBER_RE, ConstraintSet, from_plan, _name_parts, number_words
from .verify import _present

SCHEMA = "guarded-train-v1"
ADMIT, REPAIR, EXCLUDE = "admit", "repair_plan", "exclude"

ARTIFACT_BY_FUNCTION = {
    "reflect": "reflection", "summarize": "summary", "explain": "explanation",
    "persuade": "persuasive piece", "analyze": "analysis", "argue": "argument",
}
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
             "eleventh", "twelfth")
# Content atoms that announce that something is said without saying it.
POINTER_RE = re.compile(
    r"\b(is|are|was|were|gets?)\s+(named|listed|itemi[sz]ed|given|stated|enumerated|identified|ranked|"
    r"specified|recounted|cited|quoted|counted|detailed)\b(?!\s+(as|that|by)\b)"
    r"|\bon stated grounds\b|\bin (an )?explicitly stated order\b",
    re.IGNORECASE,
)
_FIRST_PERSON = re.compile(r"\b(I|I'm|I've|I'd|my|me|mine|myself)\b")
_SENTENCE_START = re.compile(r"(^|[.!?:;]\s+|\n\s*|[\"“(]\s*)$")


def number_supported(token: str, plan: str) -> bool:
    """A digit in the target is supported if the plan has it as a digit, a cardinal word
    or (for 1-12) an ordinal word: 'Day 1' is the plan's 'the first day'."""

    if _present(token, plan):
        return True
    plain = token.replace(",", "")
    if not plain.isdigit():
        return False
    n = int(plain)
    forms = list(number_words(n))
    if 1 <= n <= len(_ORDINALS):
        forms.append(_ORDINALS[n - 1])
    return any(_present(f, plan) for f in forms)


def target_identifiers(text: str) -> list[tuple[str, str]]:
    """Numbers and proper-name runs in a target. Precision over recall: a single TitleCase
    word at the start of a sentence is skipped (it is capitalised for grammar), multi-word
    runs are kept wherever they occur."""

    out: list[tuple[str, str]] = []
    for m in _NUMBER_RE.finditer(text):
        out.append((m.group(0), "number"))
    for m in _NAME_RE.finditer(text):
        span = m.group(0)
        if _SENTENCE_START.search(text[: m.start()]):
            # The first word is capitalised for grammar ("Reading Okafor", "Results");
            # only what follows it can be a name.
            span = span.split(None, 1)[1] if " " in span else ""
            if span.split(None, 1)[0:1] in (["and"], ["&"]):
                span = ""
        for name in _name_parts(span):
            if name not in _NON_NAMES:
                out.append((name, "name"))
    seen: set[str] = set()
    unique = []
    for tok, kind in out:
        if tok.lower() not in seen:
            seen.add(tok.lower())
            unique.append((tok, kind))
    return unique


@dataclass(frozen=True)
class RowAudit:
    anchors_missing_in_target: tuple[str, ...]
    unplanned_identifiers: tuple[str, ...]
    pointer_atoms: tuple[str, ...]
    target_terminated: bool
    target_words: int
    decision: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in self.__dict__.items()}


def audit_row(constraints: ConstraintSet, target: str) -> RowAudit:
    plan = constraints.permitted_text
    missing = tuple(a.text for a in constraints.anchors if not any(_present(f, target) for f in a.forms()))
    unplanned = tuple(tok for tok, kind in target_identifiers(target)
                      if not (number_supported(tok, plan) if kind == "number" else _present(tok, plan)))
    pointers = tuple(c.claim_id for c in constraints.claims if c.kind == "content" and POINTER_RE.search(c.text))
    terminated = target.rstrip().endswith((".", "!", "?", '"', "”", ")", "’"))
    reasons: list[str] = []
    if missing:
        reasons.append("plan anchor absent from target")
    if not terminated:
        reasons.append("target is cut off")
    if reasons:
        decision = EXCLUDE
    else:
        if unplanned:
            reasons.append("target states identifiers the plan never supplies")
        if pointers:
            reasons.append("pointer atoms announce content without stating it")
        decision = REPAIR if reasons else ADMIT
    return RowAudit(missing, unplanned, pointers, terminated, len(target.split()), decision, tuple(reasons))


def length_band(words: int, slack: float = 0.25) -> tuple[int, int]:
    """The target's length as an explicit task bound. Length was never serialized before, so
    a model had to guess between 72 and 563 words from the number of atoms."""

    return max(1, math.floor(words * (1 - slack))), math.ceil(words * (1 + slack))


def infer_voice(target: str) -> str:
    return "first_person" if len(_FIRST_PERSON.findall(target)) >= 2 else "any"


def convert_legacy_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Experiment D row (personal-dataset-row/v2) -> guarded-train-v1 record. Pure function."""

    target = row["target_text"]
    function = row["metadata"]["communicative_function"]
    lo, hi = length_band(len(target.split()))
    unit = from_plan(
        unit_id=row["id"], document=row["provenance"]["source_id"], instruction=row["instruction"],
        communicative_function=function, content_atoms=row["content_atoms"],
        immutable_details=row["immutable_details"], required_qualifications=row["required_qualifications"],
        reference_text="", artifact=ARTIFACT_BY_FUNCTION.get(function, "text"), voice=infer_voice(target),
        min_words=lo, max_words=hi,
    )
    audit = audit_row(unit, target)
    return {"schema": SCHEMA, "legacy_id": row["id"], "unit": unit.to_dict(), "target_text": target,
            "audit": audit.to_dict()}


def summarize_audits(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate counts only - safe to publish; no text."""

    decisions: dict[str, int] = {ADMIT: 0, REPAIR: 0, EXCLUDE: 0}
    reasons: dict[str, int] = {}
    for r in records:
        a = r["audit"]
        decisions[a["decision"]] += 1
        for reason in a["reasons"]:
            reasons[reason] = reasons.get(reason, 0) + 1
    return {"schema": SCHEMA, "rows": len(records), "decisions": decisions, "reasons": reasons,
            "documents": len({r["unit"]["document"] for r in records})}
