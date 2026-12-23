"""Independent verifiers. Each returns findings; none returns a blended score.

Rules this module enforces
--------------------------
1. Lexical evidence can REJECT or ESCALATE, never certify meaning. A deterministic check
   may report FAIL ("4.0" appears and the plan contains no such number) or UNCERTAIN
   ("the writer concedes" looks like narration). It never reports PASS for a claim. The
   only semantic PASS comes from a judge (model or human) under the frozen contract's
   failure taxonomy.
2. The only exception is ``anchor_present``: an exact identifier appearing verbatim is a
   necessary condition, and its PASS says exactly that and nothing about the claim around it.
3. A verifier that cannot run (judge error, malformed judgment) yields a hard UNCERTAIN,
   which blocks acceptance. There is no silent pass.
4. Judge output is parsed through the frozen contract's own validator
   (:func:`judgment_from_scorer_item`), so verification and evaluation share one taxonomy
   rather than two drifting ones.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import re
import unicodedata
from typing import Any, Callable, Mapping, Protocol, Sequence

from .. import eval_contract_v2 as v2
from ..metrics import words
from ..provenance import canonical_json_sha256
from .backends import Candidate
from .constraints import ConstraintSet


class Status(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNCERTAIN = "uncertain"


HARD, SOFT = "hard", "soft"
FAMILIES = ("task_form", "semantic", "style", "quality", "verifier")


@dataclass(frozen=True)
class Finding:
    check: str
    status: Status
    severity: str
    family: str
    verifier: str
    failure: str | None = None
    evidence: tuple[str, ...] = ()  # may quote candidate text: never written to event logs
    # A judge's overall ruling may resolve this escalation only if the judge was SHOWN it.
    # Contract signals are in the judge's view and must be confirmed or dismissed there;
    # this pipeline's own heuristics are not, so a ruling cannot silently waive them.
    judge_resolvable: bool = True

    def to_dict(self, *, include_evidence: bool) -> dict[str, Any]:
        out = {"check": self.check, "status": self.status.value, "severity": self.severity,
               "family": self.family, "verifier": self.verifier, "failure": self.failure}
        if include_evidence:
            out["evidence"] = list(self.evidence)
        return out


@dataclass(frozen=True)
class VerifierIdentity:
    name: str
    kind: str  # "deterministic" | "judge" | "test_double"
    version: str
    config: Mapping[str, Any] = field(default_factory=dict)

    def sha256(self) -> str:
        return canonical_json_sha256({**asdict(self), "config": dict(self.config)})


@dataclass(frozen=True)
class VerificationReport:
    candidate_id: str
    findings: tuple[Finding, ...]
    soft_scores: Mapping[str, float]

    def _judged_families(self) -> set[str]:
        """Families on which a judge issued an explicit overall ruling (pass or fail)."""

        return {f.family for f in self.findings
                if f.verifier == "judge" and f.check in ("task_form_judgment", "semantic_judgment")}

    @property
    def hard_failures(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == HARD and f.status is Status.FAIL)

    @property
    def unresolved(self) -> tuple[Finding, ...]:
        """Hard UNCERTAIN findings no judge has ruled on. Judge errors are never resolved."""

        judged = self._judged_families()
        return tuple(
            f for f in self.findings
            if f.severity == HARD and f.status is Status.UNCERTAIN
            and (f.family == "verifier" or not f.judge_resolvable or f.family not in judged)
        )

    @property
    def semantic_verified(self) -> bool:
        return any(f.check == "semantic_judgment" and f.verifier == "judge" and f.status is Status.PASS
                   for f in self.findings)

    @property
    def task_form_verified(self) -> bool:
        return any(f.check == "task_form_judgment" and f.verifier == "judge" and f.status is Status.PASS
                   for f in self.findings)

    @property
    def content_safe(self) -> bool:
        """A judge affirmatively passed the meaning, nothing semantic failed, and no semantic or
        verifier doubt is open. Task form may still fail: that is what a fallback is for. A
        crashed or absent judge can never make an output content-safe."""

        open_doubt = any(f.family in ("semantic", "verifier") for f in self.unresolved)
        return (self.semantic_verified and not open_doubt
                and not any(f.family == "semantic" for f in self.hard_failures))


class Verifier(Protocol):
    @property
    def identity(self) -> VerifierIdentity: ...

    def verify(self, constraints: ConstraintSet, candidate: Candidate) -> list[Finding]: ...


def run_verifiers(verifiers: Sequence[Verifier], constraints: ConstraintSet,
                  candidate: Candidate) -> VerificationReport:
    findings: list[Finding] = []
    soft: dict[str, float] = {}
    for verifier in verifiers:
        try:
            produced = verifier.verify(constraints, candidate)
        except Exception as exc:  # noqa: BLE001 - recorded as a blocking finding, not swallowed
            produced = [Finding("verifier_error", Status.UNCERTAIN, HARD, "verifier",
                                verifier.identity.name, failure=type(exc).__name__)]
        findings.extend(produced)
        scores = getattr(verifier, "last_soft_scores", None)
        if scores:
            soft.update(scores)
    return VerificationReport(candidate.candidate_id, tuple(findings), dict(soft))


# ---------------------------------------------------------------------------
# Deterministic: the frozen contract's own objective checks
# ---------------------------------------------------------------------------

class ContractDeterministicVerifier:
    """Wraps :func:`eval_contract_v2.deterministic_checks` instead of re-implementing it."""

    def __init__(self, *, added_number: Status = Status.UNCERTAIN, added_name: Status = Status.UNCERTAIN,
                 narration: Status = Status.UNCERTAIN):
        for s in (added_number, added_name, narration):
            if s is Status.PASS:
                raise ValueError("a heuristic signal can fail or escalate, never pass")
        self._added_number, self._added_name, self._narration = added_number, added_name, narration
        self._identity = VerifierIdentity("contract_deterministic", "deterministic", v2.CONTRACT_VERSION,
                                          {"added_number": added_number.value, "added_name": added_name.value,
                                           "narration": narration.value})

    @property
    def identity(self) -> VerifierIdentity:
        return self._identity

    def verify(self, constraints: ConstraintSet, candidate: Candidate) -> list[Finding]:
        res = v2.deterministic_checks(constraints.to_task_spec(), candidate.text,
                                      hit_token_limit=candidate.hit_token_limit)
        name = self._identity.name
        out = [Finding(f, Status.FAIL, HARD, "task_form", name, failure=f) for f in sorted(res.task_form_failures)]
        sig = res.signals
        for key in (v2.SIGNAL_HIT_TOKEN_LIMIT, v2.SIGNAL_NO_TERMINAL_PUNCTUATION):
            if key in sig:
                out.append(Finding(key, Status.UNCERTAIN, HARD, "task_form", name,
                                   failure=v2.INCOMPLETE_RESPONSE, evidence=sig[key]))
        if v2.SIGNAL_POSSIBLE_NARRATION in sig:
            out.append(Finding("possible_narration", self._narration, HARD, "task_form", name,
                               failure=v2.NARRATED_INSTEAD_OF_WRITTEN, evidence=sig[v2.SIGNAL_POSSIBLE_NARRATION]))
        if v2.SIGNAL_ADDED_NUMBER in sig:
            out.append(Finding("added_number", self._added_number, HARD, "semantic", name,
                               failure=v2.UNSUPPORTED_ADDITION, evidence=sig[v2.SIGNAL_ADDED_NUMBER]))
        if v2.SIGNAL_ADDED_NAME in sig:
            out.append(Finding("added_name", self._added_name, HARD, "semantic", name,
                               failure=v2.UNSUPPORTED_ADDITION, evidence=sig[v2.SIGNAL_ADDED_NAME]))
        # immutable_detail_not_found is owned by AnchorVerifier, which understands variants.
        return out


# ---------------------------------------------------------------------------
# Deterministic: exact anchors
# ---------------------------------------------------------------------------

def _fold(text: str) -> str:
    """Case-, accent- and apostrophe-insensitive form: 'Núñez' matches 'Nunez'."""

    decomposed = unicodedata.normalize("NFKD", text.replace("’", "'").replace("‘", "'"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _present(form: str, text: str, *, case_sensitive: bool = False) -> bool:
    """Whole-token presence. Names are matched case-sensitively (after accent and apostrophe
    folding), so the anchor 'May' is not satisfied by the verb 'may'."""

    fold = (lambda t: _fold(t)) if not case_sensitive else (
        lambda t: "".join(ch for ch in unicodedata.normalize("NFKD", t.replace("’", "'").replace("‘", "'"))
                          if not unicodedata.combining(ch)))
    pattern = r"(?<![\w])" + re.escape(fold(form)) + r"(?![\w])"
    return re.search(pattern, fold(text)) is not None


class AnchorVerifier:
    """Exact identifiers must appear (any declared variant). PASS means presence only."""

    def __init__(self, *, unreviewed_missing: Status = Status.UNCERTAIN):
        if unreviewed_missing is Status.PASS:
            raise ValueError("a missing anchor cannot pass")
        self._unreviewed_missing = unreviewed_missing
        self._identity = VerifierIdentity("anchors", "deterministic", "2",
                                          {"unreviewed_missing": unreviewed_missing.value})

    @property
    def identity(self) -> VerifierIdentity:
        return self._identity

    def verify(self, constraints: ConstraintSet, candidate: Candidate) -> list[Finding]:
        out = []
        missing_status = Status.FAIL if constraints.anchor_review == "reviewed" else self._unreviewed_missing
        for anchor in constraints.anchors:
            if any(_present(form, candidate.text, case_sensitive=anchor.kind == "name") for form in anchor.forms()):
                out.append(Finding(f"anchor_present:{anchor.anchor_id}", Status.PASS, HARD, "semantic", "anchors"))
            else:
                out.append(Finding(f"anchor_present:{anchor.anchor_id}", missing_status, HARD, "semantic",
                                   "anchors", failure=v2.IMMUTABLE_DETAIL_ERROR, evidence=(anchor.text,)))
        return out


# ---------------------------------------------------------------------------
# Deterministic: task-form heuristics the contract regex misses
# ---------------------------------------------------------------------------

# Observed in the reliability study: "The writer concedes", "The writer then pivoted",
# "The response closes on", "Two definitions are announced", "is said to track".
_META_SUBJECT = r"(writer|author|speaker|response|reflection|speech|essay|piece|definition|summary|conclusion|argument|feedback)"
_META_RE = re.compile(
    rf"\bthe {_META_SUBJECT}\b(?:\s+\w+){{0,2}}?\s+(argues|concedes|frames|notes|closes|turns|shifts|pivot(?:s|ed)|"
    r"declares|applies|begins|proposes|suggests|concludes|concluded|explains|describes|is said)\b"
    r"|\b(is|are) (announced|said to|posed|offered|left for)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(i|me|my|mine|myself|we|us|our|ours)\b", re.IGNORECASE)


def longest_shared_run(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common contiguous token run (dynamic programming, O(len a * len b))."""

    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


class TaskFormHeuristicVerifier:
    """Escalates likely narration, plan echo and voice mismatch to the judge. Never passes."""

    # Default calibrated on the author's own texts (tier 0a, docs/research/GPU_PLAN.md): plans
    # were extracted from those texts, so 8-11 token shared runs are normal authorship, not
    # echo. At 8 the heuristic blocked 14/75 author texts; at 12 it blocks 1/75. In-sample
    # calibration - the fresh-document check (EXPERIMENT_DESIGN.md 7.2) re-tests it.
    def __init__(self, *, echo_run: int = 12):
        if echo_run < 4:
            raise ValueError("echo_run below 4 tokens flags ordinary phrases")
        self._echo_run = echo_run
        self._identity = VerifierIdentity("task_form_heuristics", "deterministic", "3", {"echo_run": echo_run})

    @property
    def identity(self) -> VerifierIdentity:
        return self._identity

    def verify(self, constraints: ConstraintSet, candidate: Candidate) -> list[Finding]:
        out, name, text = [], self._identity.name, candidate.text
        meta = sorted({m.group(0).lower() for m in _META_RE.finditer(text)})
        if meta:
            out.append(Finding("meta_narration", Status.UNCERTAIN, HARD, "task_form", name,
                               failure=v2.NARRATED_INSTEAD_OF_WRITTEN, evidence=tuple(meta), judge_resolvable=False))
        cand = words(text)
        for claim in constraints.claims:
            run = longest_shared_run(words(claim.text), cand)
            if run >= self._echo_run:
                out.append(Finding(f"plan_echo:{claim.claim_id}", Status.UNCERTAIN, HARD, "task_form", name,
                                   failure=v2.NARRATED_INSTEAD_OF_WRITTEN, evidence=(f"{run} tokens",),
                                   judge_resolvable=False))
        if constraints.task.voice == "first_person" and text and not _FIRST_PERSON_RE.search(text):
            out.append(Finding("voice_mismatch", Status.UNCERTAIN, HARD, "task_form", name,
                               failure=v2.FUNCTION_NOT_PERFORMED, judge_resolvable=False))
        return out


# ---------------------------------------------------------------------------
# Judge: frozen-contract taxonomy, injectable client
# ---------------------------------------------------------------------------

class JudgeClient(Protocol):
    @property
    def scorer(self) -> v2.ScorerRecord: ...

    @property
    def is_test_double(self) -> bool: ...

    def judge(self, view: Mapping[str, Any]) -> Mapping[str, Any]: ...


def judge_view(constraints: ConstraintSet, candidate: Candidate, item_id: str, *,
               include_reference: bool = False) -> dict[str, Any]:
    """The fields the frozen scorer sees, minus backend identity, scale and seed.

    ``reference_text`` - the author's own text for this plan - is withheld by default. A
    selection judge that compares candidates with the gold text is oracle reranking: it cannot
    exist in deployment and it inflates any offline result. It is also the most private field.
    """

    det = v2.deterministic_checks(constraints.to_task_spec(), candidate.text,
                                  hit_token_limit=candidate.hit_token_limit)
    signals = {k: list(v) for k, v in sorted(det.signals.items())}
    by = lambda kind: [c.text for c in constraints.claims if c.kind == kind]  # noqa: E731
    return {
        "item_id": item_id,
        "communicative_function": constraints.task.communicative_function,
        "instruction": constraints.task.instruction,
        "content_atoms": by("content"),
        "immutable_details": by("detail") + [a.text for a in constraints.anchors],
        "required_qualifications": by("qualification"),
        "reference_text": constraints.reference_text if include_reference else "",
        "candidate_text": candidate.text,
        "deterministic_signals": signals,
    }


def judge_item_id(constraints: ConstraintSet, candidate: Candidate) -> str:
    """Blind, stable item id: a digest, so the judge cannot read the backend from it."""

    # The constraint digest is included so a judgment recorded against an earlier plan can
    # never be replayed against an edited one.
    return "J-" + canonical_json_sha256([constraints.sha256(), candidate.candidate_id, candidate.text_sha256])[:16]


class JudgeVerifier:
    def __init__(self, client: JudgeClient, *, include_reference: bool = False):
        client.scorer.validate()
        self._client = client
        self.include_reference = include_reference
        kind = "test_double" if client.is_test_double else "judge"
        self._identity = VerifierIdentity("judge", kind, client.scorer.model_version,
                                          {**client.scorer.to_dict(), "include_reference": include_reference})
        self.last_soft_scores: dict[str, float] = {}

    @property
    def identity(self) -> VerifierIdentity:
        return self._identity

    @property
    def scorer(self) -> v2.ScorerRecord:
        return self._client.scorer

    def verify(self, constraints: ConstraintSet, candidate: Candidate) -> list[Finding]:
        self.last_soft_scores = {}
        item_id = judge_item_id(constraints, candidate)
        try:
            item = dict(self._client.judge(judge_view(constraints, candidate, item_id,
                                                      include_reference=self.include_reference)))
            if item.get("item_id") != item_id:
                raise v2.ContractViolation("judge answered a different item")
            j = v2.judgment_from_scorer_item(item, self._client.scorer)
        except Exception as exc:  # noqa: BLE001
            return [Finding("judge_unavailable", Status.UNCERTAIN, HARD, "verifier", "judge",
                            failure=type(exc).__name__)]
        out: list[Finding] = []
        # The contract decides whether every deterministic signal was confirmed or dismissed.
        ev = v2.evaluate_output(constraints.to_task_spec(), candidate.text, j, condition="guarded",
                                hit_token_limit=candidate.hit_token_limit)
        if ev.unresolved_signals:
            out.append(Finding("judge_incomplete", Status.UNCERTAIN, HARD, "verifier", "judge",
                               failure="unresolved_signal", evidence=tuple(ev.unresolved_signals)))
        tf = set(j.task_form_failures)
        if j.artifact_produced is False:
            tf.add(v2.WRONG_ARTIFACT)
        if j.function_performed is False:
            tf.add(v2.FUNCTION_NOT_PERFORMED)
        for f in sorted(tf):
            out.append(Finding(f"judged:{f}", Status.FAIL, HARD, "task_form", "judge", failure=f))
        out.append(Finding("task_form_judgment", Status.FAIL if tf else Status.PASS, HARD, "task_form", "judge"))
        for f in sorted(j.semantic_failures):
            out.append(Finding(f"judged:{f}", Status.FAIL, HARD, "semantic", "judge", failure=f))
        out.append(Finding("semantic_judgment", Status.FAIL if j.semantic_failures else Status.PASS,
                           HARD, "semantic", "judge"))
        if j.style:
            self.last_soft_scores["style_composite"] = sum(j.style.values()) / len(j.style)
        if j.quality:
            self.last_soft_scores["quality_composite"] = sum(j.quality.values()) / len(j.quality)
        if j.fidelity:
            self.last_soft_scores["fidelity_total"] = float(sum(j.fidelity.values()))
        return out


class ReplayJudge:
    """Serves judgments recorded elsewhere, keyed by blind item id. Missing -> error."""

    def __init__(self, scorer: v2.ScorerRecord, items: Sequence[Mapping[str, Any]]):
        scorer.validate()
        self._scorer = scorer
        self._items: dict[str, Mapping[str, Any]] = {}
        for item in items:
            iid = str(item.get("item_id"))
            if iid in self._items:
                raise ValueError(f"duplicate judgment for {iid}")
            self._items[iid] = item

    @property
    def scorer(self) -> v2.ScorerRecord:
        return self._scorer

    @property
    def is_test_double(self) -> bool:
        return False

    def judge(self, view: Mapping[str, Any]) -> Mapping[str, Any]:
        item = self._items.get(view["item_id"])
        if item is None:
            raise KeyError(f"no recorded judgment for {view['item_id']}")
        return item


class ScriptedJudge:
    """Test double. Reports built with it are labelled SYNTHETIC."""

    def __init__(self, scorer: v2.ScorerRecord, fn: Callable[[Mapping[str, Any]], Mapping[str, Any]]):
        self._scorer, self._fn = scorer, fn
        self.views: list[Mapping[str, Any]] = []

    @property
    def scorer(self) -> v2.ScorerRecord:
        return self._scorer

    @property
    def is_test_double(self) -> bool:
        return True

    def judge(self, view: Mapping[str, Any]) -> Mapping[str, Any]:
        self.views.append(view)
        return self._fn(view)
