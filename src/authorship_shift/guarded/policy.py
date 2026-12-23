"""Acceptance, bounded revision, fallback and abstention.

Order of operations for one unit
--------------------------------
1. Verify every original candidate with the same verifier set.
2. A candidate is ELIGIBLE only if it has no hard FAIL, no unresolved hard UNCERTAIN, and -
   when ``require_semantic_judgment`` - an explicit semantic PASS from a judge. Lexical checks
   alone can never make a candidate eligible under the default policy.
3. Among eligible candidates, ``rank_objectives`` choose lexicographically: judged fidelity
   first, style only to break fidelity ties. Ranking survivors by style alone rebuilt the
   fidelity/style tradeoff inside the selector (review A7: a 5/10-fidelity candidate beat a
   10/10 one). Soft scores never rescue an ineligible candidate.
4. Optional revision, bounded and depth-1: a reviser rewrites an ORIGINAL candidate, never a
   revision, so drift cannot compound. A revision of an eligible candidate is accepted only if
   it is itself eligible and improves the soft objective by at least ``min_soft_gain``. A repair
   of an ineligible candidate is accepted only if it becomes eligible; it then competes on the
   soft objective like any other candidate.
5. If nothing is eligible, the fallback chain runs. A fallback candidate must be
   ``content_safe`` (a judge affirmatively passed its meaning and no semantic or verifier
   doubt is open) - the policy will return a faithful text with a task-form problem, flagged
   as such, but never an unfaithful or unjudged one.
6. Otherwise ABSTAIN with every candidate's reasons.

Selection modes (``AcceptancePolicy.selection``)
------------------------------------------------
``guarded``          the procedure above (experiment arm A4).
``passthrough``      exactly one candidate, DELIVERED as generated. Verifiers still run, for
                     diagnostics only; nothing is certified. Single-sample arms A1-A3 measure
                     the generator, so the selector must not filter them.
``random_gate_pass`` the compute-matched control (A4c): a seeded uniform pick among candidates
                     that no deterministic task-form gate blocks. No judge is consulted, so
                     judge-resolvable escalations are ignored; ABSTAIN if every candidate is
                     blocked. A4 - A4c isolates judging from merely having more samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Protocol, Sequence

from .backends import Candidate, derive_seed
from .constraints import ConstraintSet
from .verify import VerificationReport, Verifier, run_verifiers

ACCEPTED, FALLBACK, ABSTAINED, DELIVERED = "accepted", "fallback", "abstained", "delivered"
SELECTIONS = ("guarded", "passthrough", "random_gate_pass")
MAX_REVISIONS_CAP = 2
SOFT_OBJECTIVES = ("fidelity_total", "style_composite", "quality_composite")


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class AcceptancePolicy:
    require_semantic_judgment: bool = True
    require_task_form_judgment: bool = False
    soft_objective: str = "style_composite"  # what a revision of an eligible candidate must improve
    rank_objectives: tuple[str, ...] = ("fidelity_total", "style_composite")
    preference_order: tuple[str, ...] = ()  # backend names, most conservative first, for ties
    fallback_backends: tuple[str, ...] = ()
    max_revisions: int = 0
    min_soft_gain: float = 0.25
    selection: str = "guarded"
    random_seed: int = 0  # random_gate_pass only

    def validate(self) -> None:
        if self.selection not in SELECTIONS:
            raise PolicyError(f"selection must be one of {SELECTIONS}")
        if self.selection != "guarded":
            if self.max_revisions or self.fallback_backends:
                raise PolicyError(f"{self.selection} selection takes no revisions and no fallback")
            if self.require_semantic_judgment or self.require_task_form_judgment:
                raise PolicyError(f"{self.selection} selection consults no judge; set require_*_judgment false")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int):
            raise PolicyError("random_seed must be an integer")
        if not 0 <= self.max_revisions <= MAX_REVISIONS_CAP:
            raise PolicyError(f"max_revisions must be within 0..{MAX_REVISIONS_CAP}; unbounded rewriting compounds drift")
        if not (isinstance(self.min_soft_gain, (int, float)) and math.isfinite(self.min_soft_gain)
                and self.min_soft_gain > 0):
            raise PolicyError("min_soft_gain must be a positive finite number: a revision must earn its risk")
        unknown = [o for o in (self.soft_objective, *self.rank_objectives) if o not in SOFT_OBJECTIVES]
        if unknown or not self.rank_objectives:
            raise PolicyError(f"objectives must be drawn from {SOFT_OBJECTIVES}; got {unknown or 'none'}")
        if len(set(self.preference_order)) != len(self.preference_order):
            raise PolicyError("preference_order has duplicates")

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


class Reviser(Protocol):
    """Rewrites one candidate. Must return a Candidate whose ``parent_id`` is the original."""

    def revise(self, constraints: ConstraintSet, candidate: Candidate,
               report: VerificationReport) -> Candidate: ...


@dataclass
class CandidateOutcome:
    candidate: Candidate
    report: VerificationReport
    eligible: bool
    reasons: list[str]


@dataclass
class Decision:
    unit_id: str
    status: str
    chosen: CandidateOutcome | None
    outcomes: list[CandidateOutcome]
    revisions: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""

    @property
    def usable(self) -> bool:
        """Accepted outputs only. A fallback is returned for transparency, not counted as usable."""

        return self.status == ACCEPTED


def eligibility(report: VerificationReport, policy: AcceptancePolicy) -> tuple[bool, list[str]]:
    reasons = [f"FAIL {f.check}" + (f" ({f.failure})" if f.failure else "") for f in report.hard_failures]
    reasons += [f"UNRESOLVED {f.check}" + (f" ({f.failure})" if f.failure else "") for f in report.unresolved]
    if policy.require_semantic_judgment and not report.semantic_verified and not report.hard_failures:
        reasons.append("NO semantic judgment: lexical checks cannot certify meaning")
    if policy.require_task_form_judgment and not report.task_form_verified and not report.hard_failures:
        reasons.append("NO task-form judgment")
    return (not reasons), reasons


def gate_blocked(report: VerificationReport) -> bool:
    """Blocked by a deterministic gate alone: a hard FAIL, or an escalation no judge may waive."""

    return bool(report.hard_failures) or any(not f.judge_resolvable or f.family == "verifier"
                                             for f in report.unresolved)


def _rank_key(outcome: CandidateOutcome, policy: AcceptancePolicy) -> tuple:
    scores = []
    for objective in policy.rank_objectives:
        score = outcome.report.soft_scores.get(objective)
        scores.append(-(score if score is not None else float("-inf")))
    name = outcome.candidate.identity.name
    pref = policy.preference_order.index(name) if name in policy.preference_order else len(policy.preference_order)
    # Higher scores first (lexicographic); then the more conservative backend; then a stable id.
    return (*scores, pref, outcome.candidate.candidate_id)


def decide(
    constraints: ConstraintSet,
    candidates: Sequence[Candidate],
    verifiers: Sequence[Verifier],
    policy: AcceptancePolicy,
    *,
    reviser: Reviser | None = None,
) -> Decision:
    policy.validate()
    if not candidates:
        raise PolicyError(f"unit {constraints.unit_id}: no candidates")
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise PolicyError("duplicate candidate ids")
    if any(c.parent_id for c in candidates):
        raise PolicyError("decide() takes original candidates; revisions are produced internally")
    if policy.max_revisions and reviser is None:
        raise PolicyError("max_revisions > 0 requires a reviser")
    if policy.selection == "passthrough" and len(candidates) != 1:
        raise PolicyError("passthrough selection delivers exactly one candidate")

    def assess(c: Candidate) -> CandidateOutcome:
        report = run_verifiers(verifiers, constraints, c)
        ok, reasons = eligibility(report, policy)
        return CandidateOutcome(c, report, ok, reasons)

    outcomes = [assess(c) for c in candidates]
    revisions: list[dict[str, Any]] = []

    if policy.selection == "passthrough":
        return Decision(constraints.unit_id, DELIVERED, outcomes[0], outcomes,
                        note="delivered as generated; verifier findings are diagnostics only")
    if policy.selection == "random_gate_pass":
        passing = [o for o in outcomes if not gate_blocked(o.report)]
        if not passing:
            return Decision(constraints.unit_id, ABSTAINED, None, outcomes,
                            note="every candidate is blocked by a deterministic task-form gate")
        pick = derive_seed(policy.random_seed, constraints.unit_id, "pick") % len(passing)
        return Decision(constraints.unit_id, DELIVERED, passing[pick], outcomes,
                        note=f"seeded random pick among {len(passing)} gate-passing candidates; no judge")

    if reviser is not None and policy.max_revisions:
        eligible = sorted((o for o in outcomes if o.eligible), key=lambda o: _rank_key(o, policy))
        # Revise the current best if one exists, otherwise attempt repairs of content-safe
        # candidates (the base model's faithful-but-narrated output is the motivating case).
        targets = eligible[:1] or sorted((o for o in outcomes if o.report.content_safe),
                                         key=lambda o: _rank_key(o, policy))
        for original in targets[: policy.max_revisions]:
            revised_candidate = reviser.revise(constraints, original.candidate, original.report)
            if revised_candidate.parent_id != original.candidate.candidate_id:
                raise PolicyError("a revision must name its original as parent_id")
            if (revised_candidate.unit_id != constraints.unit_id
                    or revised_candidate.candidate_id in {o.candidate.candidate_id for o in outcomes}):
                raise PolicyError("a revision needs a new candidate id within the same unit")
            revised = assess(revised_candidate)
            before = original.report.soft_scores.get(policy.soft_objective)
            after = revised.report.soft_scores.get(policy.soft_objective)
            if not revised.eligible:
                verdict = "rejected: revision is not eligible"
            elif original.eligible and (before is None or after is None or after - before < policy.min_soft_gain):
                verdict = "rejected: soft gain below minimum"
            else:
                verdict = "accepted"
                outcomes.append(revised)
            revisions.append({"parent": original.candidate.candidate_id,
                              "revision": revised_candidate.candidate_id, "verdict": verdict,
                              "soft_before": before, "soft_after": after, "reasons": revised.reasons})

    eligible = sorted((o for o in outcomes if o.eligible), key=lambda o: _rank_key(o, policy))
    if eligible:
        return Decision(constraints.unit_id, ACCEPTED, eligible[0], outcomes, revisions)

    for name in policy.fallback_backends:
        pool = sorted((o for o in outcomes if o.candidate.identity.name == name
                       and o.candidate.parent_id is None and o.report.content_safe),
                      key=lambda o: _rank_key(o, policy))
        if pool:
            return Decision(constraints.unit_id, FALLBACK, pool[0], outcomes, revisions,
                            note=f"no eligible candidate; returned content-safe output from {name}, NOT usable as-is")
    return Decision(constraints.unit_id, ABSTAINED, None, outcomes, revisions,
                    note="no eligible candidate and no content-safe fallback")
