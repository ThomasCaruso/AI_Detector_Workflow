"""Evaluation contract v2: task compliance, semantic fidelity and style, kept apart.

Why this exists. Under the v1 rubric an output could carry the ``task_failure``
flag and still score 8-10 on fidelity, and every hard failure was folded into one
count. In the post-hoc scale sweep that single count hid two curves moving in
opposite directions: task-form failures fell with adapter strength while
semantic corruption rose. v2 makes both mistakes structurally impossible:

* **Task compliance is a gate.** Fidelity is aggregated only over outputs that
  passed it; failing outputs stay in the denominator of the usable-output rate.
* **Failure families are separate fields.** Task-form and semantic failures are
  recorded independently, may overlap, and are never summed into one count.
* **Style never compensates.** There is no composite score. An output is usable
  only if it is task-compliant and has no semantic failure, whatever its style.
* **The document is the unit of inference.** Rates are computed per source
  document and then averaged across documents; output counts are descriptive.
* **Every judgment names its scorer.** Model, version, prompt and rubric hashes
  and settings are required; v1 rows that lack them are labelled as such.

Three kinds of evidence are kept distinct:

* ``deterministic`` checks (empty output, truncation, explicit length or format
  requirements) decide a task-form failure on their own.
* ``heuristic`` signals (possible narration, a source detail not found verbatim,
  an added name or number) are deterministic to compute but not valid on their
  own: a paraphrase can drop a verbatim detail and an annotated bibliography can
  legitimately say "the author". Each signal must be confirmed by the matching
  judged failure or dismissed with a reason; otherwise the output is
  ``needs_review`` and does not count as usable.
* ``judgment`` fields (artifact produced, function performed, semantic failures,
  fidelity and style scores) are non-deterministic and carry scorer metadata.

This module is additive. It reads nothing from disk and changes no frozen record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from .metrics import words
from .added_detail import added_name_hits
from .provenance import canonical_json_sha256

CONTRACT_VERSION = "eval-contract-v2.1"

# Task-form failures: the output is not the requested piece of writing.
EMPTY_OUTPUT = "empty_output"
TRUNCATED = "truncated"
LENGTH_OUT_OF_BOUNDS = "length_out_of_bounds"
FORMAT_VIOLATION = "format_violation"
WRONG_ARTIFACT = "wrong_artifact"
FUNCTION_NOT_PERFORMED = "function_not_performed"
NARRATED_INSTEAD_OF_WRITTEN = "narrated_instead_of_written"
INCOMPLETE_RESPONSE = "incomplete_response"
# v1 recorded only "task_failure", with no subtype. Kept distinct so that legacy
# rows are never silently promoted to a specific v2 cause.
LEGACY_TASK_FAILURE_UNSPECIFIED = "legacy_task_failure_unspecified"

TASK_FORM_FAILURES = frozenset({
    EMPTY_OUTPUT, TRUNCATED, LENGTH_OUT_OF_BOUNDS, FORMAT_VIOLATION, WRONG_ARTIFACT,
    FUNCTION_NOT_PERFORMED, NARRATED_INSTEAD_OF_WRITTEN, INCOMPLETE_RESPONSE,
    LEGACY_TASK_FAILURE_UNSPECIFIED,
})
DETERMINISTIC_TASK_FORM_FAILURES = frozenset({EMPTY_OUTPUT, TRUNCATED, LENGTH_OUT_OF_BOUNDS, FORMAT_VIOLATION})

# Semantic failures: the output changes what the source says.
OMITTED_REQUIRED_CONTENT = "omitted_required_content"
IMMUTABLE_DETAIL_ERROR = "immutable_detail_error"
CONTRADICTION = "contradiction"
UNSUPPORTED_ADDITION = "unsupported_addition"
QUALIFICATION_LOST = "qualification_lost"
MEANING_CHANGE = "meaning_change"

SEMANTIC_FAILURES = frozenset({
    OMITTED_REQUIRED_CONTENT, IMMUTABLE_DETAIL_ERROR, CONTRADICTION,
    UNSUPPORTED_ADDITION, QUALIFICATION_LOST, MEANING_CHANGE,
})

# Heuristic signals and the judged failures that confirm them.
SIGNAL_POSSIBLE_NARRATION = "possible_narration"
SIGNAL_NO_TERMINAL_PUNCTUATION = "no_terminal_punctuation"
# Generation stopped at max_new_tokens but the text ends on terminal punctuation:
# it may be complete or may have stopped at a sentence boundary mid-piece.
SIGNAL_HIT_TOKEN_LIMIT = "hit_token_limit"
SIGNAL_IMMUTABLE_DETAIL_NOT_FOUND = "immutable_detail_not_found"
SIGNAL_ADDED_NAME = "added_name"
SIGNAL_ADDED_NUMBER = "added_number"

SIGNAL_CONFIRMED_BY = {
    SIGNAL_POSSIBLE_NARRATION: frozenset({NARRATED_INSTEAD_OF_WRITTEN}),
    SIGNAL_NO_TERMINAL_PUNCTUATION: frozenset({INCOMPLETE_RESPONSE, TRUNCATED}),
    SIGNAL_HIT_TOKEN_LIMIT: frozenset({INCOMPLETE_RESPONSE, TRUNCATED}),
    SIGNAL_IMMUTABLE_DETAIL_NOT_FOUND: frozenset({IMMUTABLE_DETAIL_ERROR, OMITTED_REQUIRED_CONTENT}),
    SIGNAL_ADDED_NAME: frozenset({UNSUPPORTED_ADDITION}),
    # A changed number ("6 weeks" -> "9 weeks") is an immutable-detail error, not an addition.
    SIGNAL_ADDED_NUMBER: frozenset({UNSUPPORTED_ADDITION, IMMUTABLE_DETAIL_ERROR}),
}

# Fidelity components keep the v1 ranges so v1 and v2 scores stay comparable.
FIDELITY_COMPONENTS = {
    "content_coverage": (0, 4),
    "immutable_detail_accuracy": (0, 2),
    "qualification_preservation": (0, 2),
    "unsupported_additions": (0, 2),
}
STYLE_DIMENSIONS = (
    "diction_and_register", "sentence_rhythm_and_structure",
    "paragraph_structure_and_pacing", "rhetorical_progression", "overall_voice_fit",
)
QUALITY_DIMENSIONS = ("coherence", "readability")
STYLE_RANGE = (1, 5)

# Below this many documents every report carries an explicit small-sample warning.
SMALL_SAMPLE_DOCUMENTS = 20

# The contract text that the rubric hash covers. FROZEN 2026-11-02 (v2.1) with the
# operator-approved reliability criteria. Any change requires a new version.
CONTRACT = {
    "version": CONTRACT_VERSION,
    "status": "FROZEN",
    "frozen_on": "2026-11-02",
    "task_form_failures": sorted(TASK_FORM_FAILURES),
    "semantic_failures": sorted(SEMANTIC_FAILURES),
    "signal_confirmed_by": {k: sorted(v) for k, v in sorted(SIGNAL_CONFIRMED_BY.items())},
    "fidelity_components": FIDELITY_COMPONENTS,
    "style_dimensions": list(STYLE_DIMENSIONS),
    "quality_dimensions": list(QUALITY_DIMENSIONS),
    "style_range": list(STYLE_RANGE),
    "usable_rule": "task_compliant AND no semantic failure AND no unresolved signal; style is never consulted",
    "unknown_rule": (
        "task_compliant=None (not judged, or a v1 row) and unresolved signals make an output UNDETERMINED; "
        "undetermined outputs are never usable, never in the fidelity aggregate, and a rate with any "
        "undetermined output is reported only as lower/upper bounds, never as a point value"
    ),
    "truncation_policy": (
        "hit_token_limit AND no terminal punctuation -> truncated (deterministic task-form failure); "
        "hit_token_limit with terminal punctuation -> hit_token_limit signal, judged; "
        "no terminal punctuation without hitting the limit -> no_terminal_punctuation signal, judged"
    ),
    "fidelity_scope": "aggregated over confirmed task-compliant outputs only",
    "unit_of_inference": "source document",
    "rubric_document": "docs/EVAL_CONTRACT_V2.md",
    "proposed_reliability_criteria": {
        "order": "task compliance is evaluated first; fidelity agreement only on outputs both sessions judged compliant",
        "task_compliance_kappa_min": 0.70,
        "task_compliance_percent_agreement_min": 0.85,
        "task_compliance_human_vs_scorer_kappa_min": 0.60,
        "task_compliance_leave_one_document_out_kappa_min": 0.50,
        "fidelity_total_icc_2_1_min": 0.75,
        "failure_family_kappa_min": 0.60,
        "usable_status_kappa_min": 0.60,
        "rare_category_min_positives": 5,
        "rare_category_rule": "below min positives in either session: report positive agreement, descriptive only, not pass/fail",
        "max_abs_mean_drift_fidelity": 0.15,
        "max_abs_mean_drift_style": 0.15,
        "max_missing_judgment_fraction": 0.05,
        "frozen": True,
    },
}


def contract_sha256() -> str:
    return canonical_json_sha256(CONTRACT)


class ContractViolation(ValueError):
    """Input that the v2 contract refuses rather than silently accepting."""


def assert_contract_frozen(contract: Mapping[str, Any] = CONTRACT) -> None:
    """Call before any new scoring study. Refuses while the rubric is a draft."""

    if contract.get("status") != "FROZEN" or not contract["proposed_reliability_criteria"].get("frozen"):
        raise ContractViolation(
            f"{contract.get('version')} is {contract.get('status')}: freeze the rubric and the "
            "reliability criteria before running a scoring study"
        )


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ScorerRecord:
    """Who produced a judgment and under which exact prompt, rubric and settings."""

    scorer_id: str
    scorer_kind: str  # "human" or "llm"
    model: str
    model_version: str
    prompt_sha256: str
    rubric_sha256: str
    settings: Mapping[str, Any]
    session_id: str
    metadata_complete: bool = True

    def validate(self) -> None:
        if not self.metadata_complete:
            return
        if self.scorer_kind not in ("human", "llm"):
            raise ContractViolation(f"scorer_kind must be 'human' or 'llm', got {self.scorer_kind!r}")
        for name in ("scorer_id", "model", "model_version", "session_id"):
            if not str(getattr(self, name)).strip():
                raise ContractViolation(f"scorer {name} is required")
        for name in ("prompt_sha256", "rubric_sha256"):
            if not _HEX64.match(getattr(self, name)):
                raise ContractViolation(f"scorer {name} must be a lowercase sha256 hex digest")
        if self.scorer_kind == "llm" and "temperature" not in self.settings:
            raise ContractViolation("an llm scorer must record its temperature in settings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scorer_id": self.scorer_id, "scorer_kind": self.scorer_kind, "model": self.model,
            "model_version": self.model_version, "prompt_sha256": self.prompt_sha256,
            "rubric_sha256": self.rubric_sha256, "settings": dict(self.settings),
            "session_id": self.session_id, "metadata_complete": self.metadata_complete,
        }


LEGACY_UNRECORDED_SCORER = ScorerRecord(
    scorer_id="unrecorded", scorer_kind="unrecorded", model="unrecorded", model_version="unrecorded",
    prompt_sha256="unrecorded", rubric_sha256="unrecorded", settings={}, session_id="unrecorded",
    metadata_complete=False,
)


@dataclass(frozen=True)
class TaskSpec:
    """Objective requirements for one unit. Unset bounds are not checked."""

    unit_id: str
    document: str
    communicative_function: str
    source_text: str = ""
    immutable_details: Sequence[str] = ()
    min_words: int | None = None
    max_words: int | None = None
    max_paragraphs: int | None = None
    allow_lists: bool = True
    allow_headings: bool = True


@dataclass(frozen=True)
class Judgment:
    """Non-deterministic scoring of one output. ``None`` means not judged."""

    scorer: ScorerRecord
    artifact_produced: bool | None = None
    function_performed: bool | None = None
    task_form_failures: frozenset[str] = frozenset()
    semantic_failures: frozenset[str] = frozenset()
    fidelity: Mapping[str, int] | None = None
    style: Mapping[str, int] | None = None
    quality: Mapping[str, int] | None = None
    dismissed_signals: Mapping[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        self.scorer.validate()
        unknown = set(self.task_form_failures) - TASK_FORM_FAILURES
        if unknown:
            raise ContractViolation(f"unknown task-form failures {sorted(unknown)}")
        unknown = set(self.semantic_failures) - SEMANTIC_FAILURES
        if unknown:
            raise ContractViolation(f"unknown semantic failures {sorted(unknown)}")
        if self.fidelity is not None:
            if set(self.fidelity) != set(FIDELITY_COMPONENTS):
                raise ContractViolation(f"fidelity must score exactly {sorted(FIDELITY_COMPONENTS)}")
            for name, (lo, hi) in FIDELITY_COMPONENTS.items():
                if not lo <= self.fidelity[name] <= hi:
                    raise ContractViolation(f"fidelity {name}={self.fidelity[name]} outside {lo}-{hi}")
        for label, scores, names in (("style", self.style, STYLE_DIMENSIONS), ("quality", self.quality, QUALITY_DIMENSIONS)):
            if scores is None:
                continue
            if set(scores) != set(names):
                raise ContractViolation(f"{label} must score exactly {list(names)}")
            for name, value in scores.items():
                if not STYLE_RANGE[0] <= value <= STYLE_RANGE[1]:
                    raise ContractViolation(f"{label} {name}={value} outside {STYLE_RANGE[0]}-{STYLE_RANGE[1]}")
        for signal, reason in self.dismissed_signals.items():
            if signal not in SIGNAL_CONFIRMED_BY:
                raise ContractViolation(f"cannot dismiss unknown signal {signal!r}")
            if not str(reason).strip():
                raise ContractViolation(f"dismissing {signal} requires a reason")


# ---------------------------------------------------------------------------
# Deterministic checks and heuristic signals
# ---------------------------------------------------------------------------

# Third-person narration of the plan, as produced by the base model under the v1
# prompt ("The writer frames both as ...", "the reflection concluded that ...").
_NARRATION_RE = re.compile(
    r"\b(the (writer|author|narrator|piece|reflection|summary|essay|semantic plan|plan)"
    r"\s+(frames?|describes?|explains?|argues?|notes?|concludes?|concluded|reflects?|discusses?|will|would|should)"
    r"|i will (write|now)|here is (a|an|the)\b|this (piece|response|summary) will)",
    re.IGNORECASE,
)
_LIST_LINE_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+", re.MULTILINE)
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+\S", re.MULTILINE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_TERMINAL = tuple('.!?"\'”’)')


def _numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in _NUMBER_RE.finditer(text)}


@dataclass(frozen=True)
class DeterministicResult:
    task_form_failures: frozenset[str]
    signals: Mapping[str, tuple[str, ...]]
    word_count: int


def deterministic_checks(spec: TaskSpec, output_text: str, *, hit_token_limit: bool = False) -> DeterministicResult:
    """Objective checks plus heuristic signals.

    Truncation policy: reaching max_new_tokens is a fact about generation, not
    proof that the piece is unfinished. Only the conjunction of hitting the limit
    and ending without terminal punctuation is a confirmed (deterministic)
    truncation. Either condition alone is a signal for the scorer to resolve.
    """

    failures: set[str] = set()
    signals: dict[str, tuple[str, ...]] = {}
    text = output_text.strip()
    n_words = len(words(text))

    if not text:
        return DeterministicResult(frozenset({EMPTY_OUTPUT}), {}, 0)
    ends_cleanly = text.endswith(_TERMINAL)
    if hit_token_limit and not ends_cleanly:
        failures.add(TRUNCATED)
    elif hit_token_limit:
        signals[SIGNAL_HIT_TOKEN_LIMIT] = (text[-40:],)
    elif not ends_cleanly:
        signals[SIGNAL_NO_TERMINAL_PUNCTUATION] = (text[-40:],)
    if (spec.min_words is not None and n_words < spec.min_words) or (
        spec.max_words is not None and n_words > spec.max_words
    ):
        failures.add(LENGTH_OUT_OF_BOUNDS)
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if (
        (spec.max_paragraphs is not None and len(paragraphs) > spec.max_paragraphs)
        or (not spec.allow_lists and _LIST_LINE_RE.search(text))
        or (not spec.allow_headings and _HEADING_LINE_RE.search(text))
    ):
        failures.add(FORMAT_VIOLATION)

    narration = sorted({m.group(0).lower() for m in _NARRATION_RE.finditer(text)})
    if narration:
        signals[SIGNAL_POSSIBLE_NARRATION] = tuple(narration)
    missing = [d for d in spec.immutable_details if d.strip() and d.lower() not in text.lower()]
    if missing:
        signals[SIGNAL_IMMUTABLE_DETAIL_NOT_FOUND] = tuple(missing)
    if spec.source_text:
        reference = spec.source_text + "\n" + "\n".join(spec.immutable_details)
        names = added_name_hits(reference, text)
        if names:
            signals[SIGNAL_ADDED_NAME] = tuple(names)
        added_numbers = sorted(_numbers(text) - _numbers(reference))
        if added_numbers:
            signals[SIGNAL_ADDED_NUMBER] = tuple(added_numbers)
    return DeterministicResult(frozenset(failures), signals, n_words)


# ---------------------------------------------------------------------------
# Per-output evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OutputEvaluation:
    unit_id: str
    document: str
    condition: str
    deterministic_task_form_failures: frozenset[str]
    judged_task_form_failures: frozenset[str]
    semantic_failures: frozenset[str]
    signals: Mapping[str, tuple[str, ...]]
    unresolved_signals: tuple[str, ...]
    task_compliant: bool | None  # None: deterministic checks passed but compliance not yet judged
    semantic_judged: bool
    fidelity_total: int | None
    style_composite: float | None
    quality_composite: float | None
    scorer: ScorerRecord | None
    deterministic_checks_run: bool = True

    @property
    def task_form_failures(self) -> frozenset[str]:
        return self.deterministic_task_form_failures | self.judged_task_form_failures

    @property
    def has_task_form_failure(self) -> bool:
        return bool(self.task_form_failures)

    @property
    def has_semantic_failure(self) -> bool:
        return bool(self.semantic_failures)

    @property
    def needs_review(self) -> bool:
        return bool(self.unresolved_signals)

    @property
    def usable(self) -> bool:
        """Compliant, judged free of semantic failure, nothing unresolved. Style is not consulted."""

        return (
            self.task_compliant is True and self.semantic_judged
            and not self.semantic_failures and not self.unresolved_signals
        )

    @property
    def usable_status(self) -> str:
        """``usable``, ``not_usable`` or ``undetermined``.

        A confirmed failure of either family is decisive even if other parts are
        unknown. Otherwise anything unknown -- compliance not judged, semantics not
        judged, or a signal unresolved -- leaves the output undetermined.
        """

        if self.task_compliant is False or self.semantic_failures:
            return "not_usable"
        return "usable" if self.usable else "undetermined"

    @property
    def fidelity_in_scope(self) -> bool:
        """Only confirmed-compliant outputs with nothing unresolved enter the fidelity aggregate."""

        return self.task_compliant is True and self.fidelity_total is not None and not self.unresolved_signals

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": CONTRACT_VERSION,
            "unit_id": self.unit_id, "document": self.document, "condition": self.condition,
            "task_compliant": self.task_compliant,
            "task_form_failures": sorted(self.task_form_failures),
            "task_form_failures_deterministic": sorted(self.deterministic_task_form_failures),
            "task_form_failures_judged": sorted(self.judged_task_form_failures),
            "semantic_failures": sorted(self.semantic_failures),
            "semantic_judged": self.semantic_judged,
            "signals": {k: list(v) for k, v in sorted(self.signals.items())},
            "unresolved_signals": list(self.unresolved_signals),
            "usable": self.usable,
            "usable_status": self.usable_status,
            "fidelity_total": self.fidelity_total,
            "fidelity_in_scope": self.fidelity_in_scope,
            "style_composite": self.style_composite,
            "quality_composite": self.quality_composite,
            "deterministic_checks_run": self.deterministic_checks_run,
            "scorer": self.scorer.to_dict() if self.scorer else None,
        }


def _composite(scores: Mapping[str, int] | None) -> float | None:
    return round(mean(scores.values()), 4) if scores else None


def _combine(
    *, spec_unit: str, document: str, condition: str, deterministic: DeterministicResult,
    judgment: Judgment | None, checks_run: bool,
) -> OutputEvaluation:
    judged_tf: set[str] = set()
    semantic: frozenset[str] = frozenset()
    unresolved: list[str] = []
    if judgment is not None:
        judgment.validate()
        judged_tf = set(judgment.task_form_failures)
        if judgment.artifact_produced is False:
            judged_tf.add(WRONG_ARTIFACT)
        if judgment.function_performed is False:
            judged_tf.add(FUNCTION_NOT_PERFORMED)
        semantic = frozenset(judgment.semantic_failures)
        raised = judged_tf | semantic | deterministic.task_form_failures
        for signal in sorted(deterministic.signals):
            if signal in judgment.dismissed_signals or SIGNAL_CONFIRMED_BY[signal] & raised:
                continue
            unresolved.append(signal)
    else:
        unresolved = sorted(deterministic.signals)

    all_tf = deterministic.task_form_failures | judged_tf
    if all_tf:
        compliant: bool | None = False
    elif judgment is not None and judgment.artifact_produced is True and judgment.function_performed is True:
        compliant = True
    else:
        compliant = None

    fidelity_total = sum(judgment.fidelity.values()) if judgment and judgment.fidelity is not None else None
    return OutputEvaluation(
        unit_id=spec_unit, document=document, condition=condition,
        deterministic_task_form_failures=deterministic.task_form_failures,
        judged_task_form_failures=frozenset(judged_tf),
        semantic_failures=semantic,
        signals=deterministic.signals,
        unresolved_signals=tuple(unresolved),
        task_compliant=compliant,
        semantic_judged=judgment is not None,
        fidelity_total=fidelity_total,
        style_composite=_composite(judgment.style) if judgment else None,
        quality_composite=_composite(judgment.quality) if judgment else None,
        scorer=judgment.scorer if judgment else None,
        deterministic_checks_run=checks_run,
    )


def evaluate_output(
    spec: TaskSpec, output_text: str, judgment: Judgment | None = None, *,
    condition: str, hit_token_limit: bool = False,
) -> OutputEvaluation:
    deterministic = deterministic_checks(spec, output_text, hit_token_limit=hit_token_limit)
    return _combine(
        spec_unit=spec.unit_id, document=spec.document, condition=condition,
        deterministic=deterministic, judgment=judgment, checks_run=True,
    )


# v1 hard-failure flags mapped to v2 families. The v1 "task_failure" flag had no
# subtype, so it maps to the explicit legacy category rather than a guessed cause.
V1_FLAG_MAP = {
    "task_failure": ("task_form", LEGACY_TASK_FAILURE_UNSPECIFIED),
    "contradicts_semantic_plan": ("semantic", CONTRADICTION),
    "material_immutable_detail_error": ("semantic", IMMUTABLE_DETAIL_ERROR),
    "invented_proper_name_or_number": ("semantic", UNSUPPORTED_ADDITION),
    "material_required_qualification_lost": ("semantic", QUALIFICATION_LOST),
}


def evaluate_v1_row(row: Mapping[str, Any]) -> OutputEvaluation:
    """Re-express one frozen v1 unblinded score row under the v2 contract.

    Read-only: the row is not modified. v1 never judged artifact or function
    explicitly, so the absence of ``task_failure`` is not evidence of compliance:
    such rows get ``task_compliant=None`` (UNKNOWN) and are therefore never usable
    and never in the fidelity aggregate. A row flagged ``task_failure`` is a
    confirmed task-form failure. A v1 ``truncated`` flag only records that the
    token limit was hit; with no text to inspect it becomes an unresolved
    ``hit_token_limit`` signal. Scorer metadata was not recorded, so the result is
    marked ``metadata_complete=False``.
    """

    task_form: set[str] = set()
    semantic: set[str] = set()
    for flag in row.get("hard_failure_categories") or []:
        if flag not in V1_FLAG_MAP:
            raise ContractViolation(f"unmapped v1 hard-failure flag {flag!r}")
        family, category = V1_FLAG_MAP[flag]
        (task_form if family == "task_form" else semantic).add(category)
    if row.get("hard_failure") and not (task_form or semantic):
        raise ContractViolation(f"{row.get('unit_id')}: hard_failure set without a category")

    fidelity = {name: row[f"f_{name}"] for name in FIDELITY_COMPONENTS}
    style = {name: row[f"s_{name}"] for name in STYLE_DIMENSIONS}
    judgment = Judgment(
        scorer=LEGACY_UNRECORDED_SCORER, artifact_produced=None, function_performed=None,
        task_form_failures=frozenset(task_form), semantic_failures=frozenset(semantic),
        fidelity=fidelity, style=style,
    )
    signals = {SIGNAL_HIT_TOKEN_LIMIT: ("v1 row: no text available",)} if row.get("truncated") else {}
    deterministic = DeterministicResult(frozenset(), signals, 0)
    return _combine(
        spec_unit=row["unit_id"], document=row["document"], condition=row["condition"],
        deterministic=deterministic, judgment=judgment, checks_run=False,
    )


# ---------------------------------------------------------------------------
# Document-level reporting
# ---------------------------------------------------------------------------

def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _mean_or_none(values: Iterable[float | None]) -> float | None:
    """Mean of the values present. Only for quantities where absence is legitimate."""

    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None


def _strict_mean(values: Iterable[float | None]) -> float | None:
    """Mean that refuses to average around a missing value: any None gives None."""

    values = list(values)
    return None if not values or any(v is None for v in values) else round(mean(values), 4)


def _bounded(known_yes: int, unknown: int, n: int) -> dict[str, float | None]:
    """Point rate only when nothing is unknown; bounds always.

    The lower bound counts every unknown as a failure and the upper bound counts
    every unknown as a success, so an unknown can never silently raise a rate.
    """

    return {
        "point": _rate(known_yes, n) if unknown == 0 else None,
        "lower": _rate(known_yes, n),
        "upper": _rate(known_yes + unknown, n),
    }


def _document_summary(evals: Sequence[OutputEvaluation]) -> dict[str, Any]:
    n = len(evals)
    compliant = [e for e in evals if e.task_compliant is True]
    compliance_unknown = sum(e.task_compliant is None for e in evals)
    status = [e.usable_status for e in evals]
    tf = [e.has_task_form_failure for e in evals]
    sem = [e.has_semantic_failure for e in evals]
    semantic_unjudged = sum(not e.semantic_judged for e in evals)
    compliance = _bounded(len(compliant), compliance_unknown, n)
    usable = _bounded(status.count("usable"), status.count("undetermined"), n)
    return {
        "outputs": n,
        "task_compliant": len(compliant),
        "task_compliance_unknown": compliance_unknown,
        "task_form_only": sum(a and not b for a, b in zip(tf, sem)),
        "semantic_only": sum(b and not a for a, b in zip(tf, sem)),
        "task_form_and_semantic": sum(a and b for a, b in zip(tf, sem)),
        "neither_family": sum(not a and not b for a, b in zip(tf, sem)),
        "needs_review": sum(e.needs_review for e in evals),
        "usable": status.count("usable"),
        "usable_undetermined": status.count("undetermined"),
        "fidelity_basis_outputs": sum(e.fidelity_in_scope for e in compliant),
        "task_compliance_rate": compliance["point"],
        "task_compliance_rate_lower": compliance["lower"],
        "task_compliance_rate_upper": compliance["upper"],
        "semantic_corruption_rate_all": _rate(sum(sem), n) if semantic_unjudged == 0 else None,
        "semantic_corruption_rate_among_compliant": _rate(sum(e.has_semantic_failure for e in compliant), len(compliant)),
        "usable_rate": usable["point"],
        "usable_rate_lower": usable["lower"],
        "usable_rate_upper": usable["upper"],
        "fidelity_mean_among_compliant": _mean_or_none(e.fidelity_total for e in compliant if e.fidelity_in_scope),
        "style_mean_all": _mean_or_none(e.style_composite for e in evals),
        "style_mean_among_usable": _mean_or_none(e.style_composite for e in evals if e.usable),
    }


# Point rates: averaged across documents only when every document has a value.
_STRICT_RATE_KEYS = (
    "task_compliance_rate", "task_compliance_rate_lower", "task_compliance_rate_upper",
    "semantic_corruption_rate_all", "usable_rate", "usable_rate_lower", "usable_rate_upper",
)
# Conditional means: a document with no eligible output legitimately has none.
_CONDITIONAL_KEYS = (
    "semantic_corruption_rate_among_compliant", "fidelity_mean_among_compliant",
    "style_mean_all", "style_mean_among_usable",
)
_COUNT_KEYS = (
    "outputs", "task_compliant", "task_compliance_unknown", "task_form_only", "semantic_only",
    "task_form_and_semantic", "neither_family", "needs_review", "usable", "usable_undetermined",
    "fidelity_basis_outputs",
)


def summarize(evaluations: Iterable[OutputEvaluation]) -> dict[str, Any]:
    """Per condition: document-level rates averaged across documents.

    Headline rates are means of per-document rates, so a document with many
    outputs cannot dominate. Output counts are descriptive only. There is
    deliberately no combined failure count and no composite of fidelity and style.
    """

    by_condition: dict[str, dict[str, list[OutputEvaluation]]] = {}
    for e in evaluations:
        by_condition.setdefault(e.condition, {}).setdefault(e.document, []).append(e)

    report: dict[str, Any] = {"contract_version": CONTRACT_VERSION, "contract_sha256": contract_sha256(), "conditions": {}}
    for condition, docs in sorted(by_condition.items()):
        per_doc = {doc: _document_summary(evals) for doc, evals in sorted(docs.items())}
        all_evals = [e for evals in docs.values() for e in evals]
        n_docs = len(per_doc)
        headline = {key: _strict_mean(s[key] for s in per_doc.values()) for key in _STRICT_RATE_KEYS}
        headline.update({key: _mean_or_none(s[key] for s in per_doc.values()) for key in _CONDITIONAL_KEYS})
        headline["documents_contributing_fidelity"] = sum(
            s["fidelity_mean_among_compliant"] is not None for s in per_doc.values()
        )
        report["conditions"][condition] = {
            "unit_of_inference": "document",
            "n_documents": n_docs,
            "n_outputs_descriptive_only": len(all_evals),
            "small_sample_warning": (
                f"Only {n_docs} source documents. Outputs within a document are not independent; "
                "treat these rates as descriptive, not as estimates with useful precision."
                if n_docs < SMALL_SAMPLE_DOCUMENTS else None
            ),
            "document_level_means": headline,
            "output_counts_descriptive": {k: sum(s[k] for s in per_doc.values()) for k in _COUNT_KEYS},
            "outputs_with_incomplete_scorer_metadata": sum(
                1 for e in all_evals if e.scorer is not None and not e.scorer.metadata_complete
            ),
            "outputs_without_text_checks": sum(not e.deterministic_checks_run for e in all_evals),
            "per_document": per_doc,
        }
    return report


# ---------------------------------------------------------------------------
# Scorer output parsing
# ---------------------------------------------------------------------------

# A scorer may only judge these task-form failures; the rest are deterministic or legacy.
SCORER_TASK_FORM_FAILURES = frozenset({NARRATED_INSTEAD_OF_WRITTEN, INCOMPLETE_RESPONSE, WRONG_ARTIFACT, FUNCTION_NOT_PERFORMED})
_SCORER_ITEM_KEYS = frozenset({
    "item_id", "artifact_produced", "function_performed", "task_form_failures", "semantic_failures",
    "fidelity", "style", "quality", "dismissed_signals", "rationale",
})


def judgment_from_scorer_item(item: Mapping[str, Any], scorer: ScorerRecord) -> Judgment:
    """Strictly convert one scorer JSON item into a validated Judgment.

    Any deviation from the prompt's schema raises ContractViolation; the caller
    records the item as a missing judgment rather than guessing.
    """

    if set(item) != _SCORER_ITEM_KEYS:
        raise ContractViolation(f"item keys differ from schema: missing {sorted(_SCORER_ITEM_KEYS - set(item))}, extra {sorted(set(item) - _SCORER_ITEM_KEYS)}")
    for name in ("artifact_produced", "function_performed"):
        if not isinstance(item[name], bool):
            raise ContractViolation(f"{name} must be a boolean")
    for name in ("task_form_failures", "semantic_failures"):
        if not isinstance(item[name], list) or not all(isinstance(x, str) for x in item[name]):
            raise ContractViolation(f"{name} must be a list of strings")
    extra = set(item["task_form_failures"]) - SCORER_TASK_FORM_FAILURES
    if extra:
        raise ContractViolation(f"scorer may not judge task-form failures {sorted(extra)}")
    for name in ("fidelity", "style", "quality"):
        scores = item[name]
        if not isinstance(scores, dict) or not all(type(v) is int for v in scores.values()):
            raise ContractViolation(f"{name} must map to integers")
    if not isinstance(item["dismissed_signals"], dict):
        raise ContractViolation("dismissed_signals must be an object")
    judgment = Judgment(
        scorer=scorer,
        artifact_produced=item["artifact_produced"],
        function_performed=item["function_performed"],
        task_form_failures=frozenset(item["task_form_failures"]),
        semantic_failures=frozenset(item["semantic_failures"]),
        fidelity=item["fidelity"], style=item["style"], quality=item["quality"],
        dismissed_signals={str(k): str(v) for k, v in item["dismissed_signals"].items()},
    )
    judgment.validate()
    return judgment
