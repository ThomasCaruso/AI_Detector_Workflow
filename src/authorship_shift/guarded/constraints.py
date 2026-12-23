"""Constraint representation for one writing unit.

Why a new representation
------------------------
The Experiment B-D plans store ``immutable_details`` as *propositions* ("the author is X",
median nine words), not as surface identifiers. Of 203 training immutables, 202 do not occur
verbatim in their own target. Two consequences followed:

* no deterministic check could verify them - the ``immutable_detail_not_found`` signal fired
  on 74 of 75 outputs in the reliability study, which makes it noise;
* the training data taught that an "immutable" detail may be expressed loosely.

This module separates what can be checked exactly from what must be judged:

``SurfaceAnchor``  an exact identifier (number, quoted span, proper name) whose surface form
                   must appear. Checked deterministically. A HARD constraint.
``Claim``          a proposition - content atom, propositional detail, qualification - whose
                   *meaning* must survive. Never checked lexically; only a judge (model or
                   human) can mark it satisfied. Required claims are HARD constraints.
``TaskForm``       the artifact, communicative function, voice and length/format bounds.
``style_profile``  a SOFT preference. It can choose among candidates that already satisfy
                   every hard constraint and can never rescue one that does not.

Anchors extracted automatically are labelled ``origin="extracted"`` so a reviewer can tell
them from annotated ones; ``anchor_review`` records whether a human has confirmed the set.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from typing import Any, Mapping, Sequence

from ..eval_contract_v2 import TaskSpec
from ..provenance import canonical_json_sha256

SCHEMA_VERSION = "guarded-constraints-v1"

ANCHOR_KINDS = ("number", "quote", "name", "identifier")
CLAIM_KINDS = ("content", "detail", "qualification")
VOICES = ("first_person", "second_person", "third_person", "any")
ANCHOR_REVIEW_STATES = ("unreviewed", "reviewed")


class ConstraintError(ValueError):
    """A constraint set is malformed. Raised instead of guessing."""


# ---------------------------------------------------------------------------
# Number words, so "17" and "seventeen" are the same anchor
# ---------------------------------------------------------------------------

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_words(value: int) -> tuple[str, ...]:
    """English spellings of 0-99, hyphenated and spaced. Empty outside that range."""

    if not 0 <= value <= 99:
        return ()
    if value < 20:
        return (_ONES[value],)
    tens, ones = divmod(value, 10)
    if ones == 0:
        return (_TENS[tens],)
    return (f"{_TENS[tens]}-{_ONES[ones]}", f"{_TENS[tens]} {_ONES[ones]}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SurfaceAnchor:
    anchor_id: str
    text: str
    kind: str
    variants: tuple[str, ...] = ()
    origin: str = "annotated"

    def forms(self) -> tuple[str, ...]:
        return (self.text, *self.variants)

    def validate(self) -> None:
        if not self.anchor_id.strip() or not self.text.strip():
            raise ConstraintError("anchor requires anchor_id and text")
        if self.kind not in ANCHOR_KINDS:
            raise ConstraintError(f"anchor kind {self.kind!r} not in {ANCHOR_KINDS}")
        if any(not v.strip() for v in self.variants):
            raise ConstraintError(f"anchor {self.anchor_id} has an empty variant")


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    kind: str
    required: bool = True

    def validate(self) -> None:
        if not self.claim_id.strip() or not self.text.strip():
            raise ConstraintError("claim requires claim_id and text")
        if self.kind not in CLAIM_KINDS:
            raise ConstraintError(f"claim kind {self.kind!r} not in {CLAIM_KINDS}")


@dataclass(frozen=True)
class TaskForm:
    instruction: str
    communicative_function: str
    artifact: str | None = None
    voice: str = "any"
    min_words: int | None = None
    max_words: int | None = None
    max_paragraphs: int | None = None
    allow_lists: bool = True
    allow_headings: bool = True

    def validate(self) -> None:
        if not self.instruction.strip() or not self.communicative_function.strip():
            raise ConstraintError("task form requires instruction and communicative_function")
        if self.voice not in VOICES:
            raise ConstraintError(f"voice {self.voice!r} not in {VOICES}")
        for name in ("min_words", "max_words", "max_paragraphs"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ConstraintError(f"{name} must be a positive integer or None")
        if self.min_words and self.max_words and self.min_words > self.max_words:
            raise ConstraintError("min_words exceeds max_words")


@dataclass(frozen=True)
class ConstraintSet:
    unit_id: str
    document: str
    task: TaskForm
    anchors: tuple[SurfaceAnchor, ...]
    claims: tuple[Claim, ...]
    permitted_text: str
    reference_text: str = ""
    style_profile: str | None = None
    anchor_review: str = "unreviewed"
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ConstraintError(f"schema {self.schema_version!r} != {SCHEMA_VERSION!r}")
        if not self.unit_id.strip() or not self.document.strip():
            raise ConstraintError("unit_id and document are required")
        if self.anchor_review not in ANCHOR_REVIEW_STATES:
            raise ConstraintError(f"anchor_review must be one of {ANCHOR_REVIEW_STATES}")
        self.task.validate()
        for anchor in self.anchors:
            anchor.validate()
        for claim in self.claims:
            claim.validate()
        ids = [a.anchor_id for a in self.anchors] + [c.claim_id for c in self.claims]
        if len(ids) != len(set(ids)):
            raise ConstraintError(f"duplicate constraint ids in unit {self.unit_id}")
        if not any(c.required for c in self.claims):
            raise ConstraintError(f"unit {self.unit_id} has no required claim")

    @property
    def required_claims(self) -> tuple[Claim, ...]:
        return tuple(c for c in self.claims if c.required)

    def to_dict(self) -> dict[str, Any]:
        """JSON-normal form (lists, not tuples), so a round trip preserves the digest."""

        return json.loads(json.dumps(asdict(self)))

    def sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConstraintSet":
        expected = {f for f in cls.__dataclass_fields__}
        unknown = set(payload) - expected
        if unknown:
            raise ConstraintError(f"unknown constraint-set fields {sorted(unknown)}")
        # Shape checks before construction: a string where a list belongs would otherwise be
        # iterated character by character into one-letter anchors (review B12).
        shapes = {"unit_id": str, "document": str, "task": Mapping, "anchors": list, "claims": list,
                  "permitted_text": str, "reference_text": str}
        for key, kind in shapes.items():
            if key in payload and not isinstance(payload[key], kind):
                raise ConstraintError(f"constraint-set field {key} must be a {kind.__name__}")
        for key in ("anchors", "claims"):
            if not all(isinstance(x, Mapping) for x in payload.get(key, [])):
                raise ConstraintError(f"every entry of {key} must be an object")
        try:
            built = cls(
                unit_id=payload["unit_id"],
                document=payload["document"],
                task=TaskForm(**payload["task"]),
                anchors=tuple(SurfaceAnchor(**{**a, "variants": tuple(a.get("variants", ()))})
                              for a in payload["anchors"]),
                claims=tuple(Claim(**c) for c in payload["claims"]),
                permitted_text=payload["permitted_text"],
                reference_text=payload.get("reference_text", ""),
                style_profile=payload.get("style_profile"),
                anchor_review=payload.get("anchor_review", "unreviewed"),
                schema_version=payload.get("schema_version", SCHEMA_VERSION),
            )
        except (KeyError, TypeError) as exc:
            raise ConstraintError(f"malformed constraint set: {exc}") from exc
        built.validate()
        return built

    def to_task_spec(self) -> TaskSpec:
        """The frozen evaluation contract's view of this unit, reused rather than re-implemented.

        ``source_text`` is the permitted text so the contract's added-name/added-number
        signals compare against everything the plan legitimately supplies.
        """

        return TaskSpec(
            unit_id=self.unit_id,
            document=self.document,
            communicative_function=self.task.communicative_function,
            source_text=self.permitted_text,
            immutable_details=tuple(a.text for a in self.anchors),
            min_words=self.task.min_words,
            max_words=self.task.max_words,
            max_paragraphs=self.task.max_paragraphs,
            allow_lists=self.task.allow_lists,
            allow_headings=self.task.allow_headings,
        )


# ---------------------------------------------------------------------------
# Deterministic anchor extraction from a legacy plan
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:%)?(?![\w])")
_QUOTE_RE = re.compile(r"[\"“]([^\"”]{3,80})[\"”]")
# Single-quoted titles ('Lanterns of the Coast'). The opening quote must not follow a word
# character, so possessives (Okafor's) and contractions are not read as quotes.
_SQUOTE_RE = re.compile(r"(?<![\w])['‘]([A-Z][^'‘’\n]{2,80}?)['’](?![\w])")
_POSSESSIVE_RE = re.compile(r"['’]s?$")
# A run of TitleCase words, optionally joined by '&', 'and', 'de', 'van', etc.
_NAME_RE = re.compile(
    r"\b[A-Z][a-z][\w'’-]*(?:\s+(?:&|and|de|van|von|der|la|et al\.?)\s+[A-Z][a-z][\w'’-]*|\s+[A-Z][a-z][\w'’-]*)*"
)
# Words that are capitalised for grammatical, not referential, reasons. Extraction must
# favour precision: a false anchor turns a correct candidate into a hard failure.
_NON_NAMES = frozenset({
    "The", "A", "An", "This", "That", "These", "Those", "It", "I", "We", "He", "She", "They",
    "First", "Second", "Third", "Fourth", "Both", "Each", "Every", "In", "On", "At", "For",
    "If", "When", "While", "But", "And", "Or", "So", "Not", "No", "One", "Two", "Three",
})


def _strip_leading_non_names(span: str) -> str:
    parts = span.split()
    while parts and parts[0] in _NON_NAMES:
        parts.pop(0)
    return " ".join(parts)


def _name_parts(span: str) -> list[str]:
    """Split a TitleCase run into separate referents: 'Rivers, Bridges and Roads' names three
    things, 'Ilse Varga and Tomas Brenner' two; possessive suffixes are not part of a name
    (the text may write "Okafor" where the plan wrote "Okafor's"). '&' joins one referent
    ('Halloran & Voss' is a single citation)."""

    out = []
    for part in re.split(r"\s+and\s+", span):
        words = [_POSSESSIVE_RE.sub("", w) for w in part.split()]
        name = _strip_leading_non_names(" ".join(w for w in words if w))
        if name and name not in _NON_NAMES:
            out.append(name)
    return out


def extract_anchors(details: Sequence[str]) -> tuple[SurfaceAnchor, ...]:
    """Propose exact anchors from propositional details. Precision over recall.

    Extracts digit sequences, quoted spans and TitleCase name runs. Number anchors receive
    English word variants (0-99). Every result is ``origin="extracted"``.
    """

    seen: dict[str, SurfaceAnchor] = {}

    def add(text: str, kind: str, variants: tuple[str, ...] = ()) -> None:
        key = text.lower()
        if key and key not in seen:
            seen[key] = SurfaceAnchor(anchor_id=f"A{len(seen) + 1}", text=text, kind=kind,
                                      variants=variants, origin="extracted")

    for detail in details:
        quoted: list[tuple[int, int]] = []
        for rx in (_QUOTE_RE, _SQUOTE_RE):
            for m in rx.finditer(detail):
                add(m.group(1).strip(), "quote")
                quoted.append(m.span())
        for m in _NUMBER_RE.finditer(detail):
            token = m.group(0)
            plain = token.replace(",", "")
            variants = number_words(int(plain)) if plain.isdigit() else ()
            add(token, "number", variants)
        for m in _NAME_RE.finditer(detail):
            if any(a <= m.start() < b for a, b in quoted):
                continue  # words of a quoted title are anchored by the title itself
            for name in _name_parts(m.group(0)):
                add(name, "name")
    return tuple(seen.values())


def from_plan(
    *,
    unit_id: str,
    document: str,
    instruction: str,
    communicative_function: str,
    content_atoms: Sequence[str],
    immutable_details: Sequence[str] = (),
    required_qualifications: Sequence[str] = (),
    reference_text: str = "",
    artifact: str | None = None,
    voice: str = "any",
    anchors: Sequence[SurfaceAnchor] | None = None,
    anchor_review: str = "unreviewed",
    style_profile: str | None = None,
    **bounds: Any,
) -> ConstraintSet:
    """Build a constraint set from a legacy semantic plan.

    Every atom, propositional detail and qualification becomes a required *claim* (judged).
    Exact anchors come from ``anchors`` if supplied (annotated) or are extracted from the
    immutable details. Nothing in the plan is discarded.
    """

    claims = (
        [Claim(f"C{i + 1}", t, "content") for i, t in enumerate(content_atoms)]
        + [Claim(f"D{i + 1}", t, "detail") for i, t in enumerate(immutable_details)]
        + [Claim(f"Q{i + 1}", t, "qualification") for i, t in enumerate(required_qualifications)]
    )
    permitted = "\n".join([instruction, *content_atoms, *immutable_details, *required_qualifications])
    built = ConstraintSet(
        unit_id=unit_id,
        document=document,
        task=TaskForm(instruction=instruction, communicative_function=communicative_function,
                      artifact=artifact, voice=voice, **bounds),
        anchors=tuple(anchors) if anchors is not None else extract_anchors(immutable_details),
        claims=tuple(claims),
        permitted_text=permitted,
        reference_text=reference_text,
        style_profile=style_profile,
        anchor_review=anchor_review if anchors is not None else "unreviewed",
    )
    built.validate()
    return built
