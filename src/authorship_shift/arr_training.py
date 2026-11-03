"""ARR-capable training loop: schedule, accounting, normalization, classification.

ARR here means one bundled treatment -- ordinary completion-only SFT, plus a KL
penalty toward the frozen base behaviour, plus interleaved next-token replay from
an external corpus. The bundle is deliberately not decomposed; see the posthoc_arr
draft protocol.

This module is generic. It carries no experiment id, no branching on which study
is running, and no corpus text. Historical Experiment B/C/D behaviour is untouched.

This module is the PLANNING CORE only: the replay plan, the optimizer timeline, the
learning-rate schedule, token accounting, metric accumulation and outcome
classification. It is torch-free so it can be unit-tested without a GPU.

Execution lives in ``arr_executor`` and the torch wiring in ``arr_torch_runtime``.
The split matters: an earlier revision of this module carried a loop that computed
losses and discarded them, which read like a trainer but trained nothing. Planning
and execution are kept apart so that cannot recur.

Two normalization rules differ on purpose, and the asymmetry is load-bearing:

* Personal steps keep the frozen vanilla normalization exactly -- token-mean over
  that group's own loss-bearing completion tokens. Gate F has to reproduce the
  vanilla execution contract, so this may not be altered.
* Replay steps divide by a FIXED nominal capacity rather than by their own token
  count. Under token-mean, a mask-shortened final group would divide by a smaller
  denominator and hand each surviving token more weight, so trimming the mask to
  hit the rho target would silently reweight the objective instead of merely
  reducing exposure. With a fixed denominator every replay token carries constant
  weight and shortening reduces that group's contribution proportionally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

# --- frozen constants from the reviewed draft protocol ---------------------
N_PERSONAL_UPDATES = 60
N_REPLAY_GAPS = 59  # gap k lies after personal update k and before k+1, k = 1..59
REPLAY_MICROBATCHES_PER_STEP = 2
BLOCK_LEN = 512
PERSONAL_EXAMPLES = 60
EPOCHS = 2
GRAD_ACCUM = 2

BASE_LR = 1e-4
RHO_TARGET = 1.00
RHO_BAND = (0.98, 1.02)

RKL_WINDOWS = {"EARLY": (1, 20), "MIDDLE": (21, 40), "LATE": (41, 60), "FULL": (1, 60)}

KL_WEAK_BELOW = 0.01
KL_DOMINANT_ABOVE = 0.50

PLASTICITY_RETENTION_THRESHOLD = 0.50  # normative, precommitted, NOT variance-derived

CHECKPOINT_PERSONAL_UPDATES = (30, 60)


# --- learning-rate schedule ------------------------------------------------

def personal_lr(k: int) -> float:
    """Frozen vanilla schedule: linear decay over 60 updates, no warmup.

    Authenticated against all twelve logged learning rates in the recovered
    Experiment D control training log.
    """

    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= N_PERSONAL_UPDATES:
        raise ValueError("personal update index must be an int in 1..%d; got %r"
                         % (N_PERSONAL_UPDATES, k))
    return BASE_LR * (1.0 - (k - 1) / float(N_PERSONAL_UPDATES))


# --- deterministic replay placement ---------------------------------------

def bresenham_replay_placement(n_replay_groups: int,
                               n_gaps: int = N_REPLAY_GAPS) -> list[int]:
    """Spread replay groups across the internal gaps as evenly as possible.

    There is deliberately no gap before personal update 1 and none after update
    60, so the run always ends on a personal update and the canonical final
    adapter is defined by personal learning rather than a trailing replay step.
    """

    if n_replay_groups < 0:
        raise ValueError("replay group count must be non-negative")
    out = [0] * n_gaps
    acc = 0
    for i in range(n_gaps):
        acc += n_replay_groups
        take, acc = divmod(acc, n_gaps)
        out[i] = take
    return out


# --- replay planning -------------------------------------------------------

def allocate_final_group(residual: int, block_capacity: int) -> tuple[int, int]:
    """Split a final group's residual targets evenly across its two microbatches.

    Both microbatches must be non-empty, so a residual of 1 is inadmissible --
    callers pick a different residual rather than emitting a half-empty group.
    """

    if residual < 2:
        raise ValueError("final group residual must be >= 2 so both microbatches "
                         "are non-empty; got %r" % (residual,))
    if residual > 2 * block_capacity:
        raise ValueError("final group residual %r exceeds two blocks of capacity %r"
                         % (residual, block_capacity))
    a = (residual + 1) // 2
    return a, residual - a


@dataclass(frozen=True)
class ReplayPlan:
    """A fully determined replay exposure plan.

    ``groups`` holds per-group ``(microbatch_a, microbatch_b)`` loss-bearing
    target counts. Every emitted group has exactly two non-empty microbatches.
    """

    groups: list[tuple[int, int]]
    personal_tokens: int
    block_capacity: int
    target_rho: float

    @property
    def replay_tokens(self) -> int:
        return sum(a + b for a, b in self.groups)

    @property
    def realized_rho(self) -> float:
        if self.personal_tokens <= 0:
            raise ValueError("personal token total must be positive")
        return self.replay_tokens / float(self.personal_tokens)

    @property
    def group_tokens(self) -> list[int]:
        return [a + b for a, b in self.groups]

    @property
    def nominal_capacity(self) -> int:
        return REPLAY_MICROBATCHES_PER_STEP * self.block_capacity

    def replace_groups(self, groups: Sequence[tuple[int, int]]) -> "ReplayPlan":
        return ReplayPlan(list(groups), self.personal_tokens,
                          self.block_capacity, self.target_rho)


def plan_replay(personal_tokens: int,
                block_capacity: int = BLOCK_LEN - 1,
                target_rho: float = RHO_TARGET,
                band: tuple[float, float] = RHO_BAND) -> ReplayPlan:
    """Compile a deterministic replay plan that lands inside the rho band.

    One full two-block group carries ``2 * block_capacity`` targets, which is
    coarser than the band, so hitting the band depends on trimming the final
    group's loss mask. That trimming is required, not cosmetic.

    When the exact residual would leave a microbatch empty, the nearest
    admissible residual is chosen instead: either drop the final group entirely
    or round up to two targets, whichever lands closer to the target rho, with
    ties broken toward the smaller residual so the choice stays deterministic.
    """

    if personal_tokens <= 0:
        raise ValueError("personal token total must be positive")
    if target_rho < 0:
        raise ValueError("target rho must be non-negative")
    if target_rho == 0:
        return ReplayPlan([], personal_tokens, block_capacity, target_rho)

    full = REPLAY_MICROBATCHES_PER_STEP * block_capacity
    wanted = target_rho * personal_tokens
    n_full = int(wanted // full)
    exact_residual = int(round(wanted - n_full * full))

    lo, hi = band

    def realized(n_full_groups: int, residual: int) -> float:
        return (n_full_groups * full + residual) / float(personal_tokens)

    # Admissible residuals: drop the final group, or emit one with both
    # microbatches non-empty.
    candidates = [0] + list(range(2, full + 1))
    scored = []
    for residual in candidates:
        rho = realized(n_full, residual)
        if lo <= rho <= hi:
            scored.append((abs(rho - target_rho), residual))
    if not scored:
        raise ValueError(
            "no admissible final-group allocation lands inside the rho band %r; "
            "personal_tokens=%r block_capacity=%r" % (band, personal_tokens, block_capacity))
    scored.sort()  # nearest to target, then smaller residual
    residual = scored[0][1]

    groups: list[tuple[int, int]] = [(block_capacity, block_capacity)] * n_full
    if residual:
        groups.append(allocate_final_group(residual, block_capacity))
    return ReplayPlan(groups, personal_tokens, block_capacity, target_rho)


def verify_replay_plan(plan: ReplayPlan, band: tuple[float, float] = RHO_BAND,
                       raise_on_fail: bool = True) -> dict[str, Any]:
    """Arithmetic check that a compiled plan is valid, before any GPU work.

    A rho failure discovered after training would invalidate the whole run, so
    this runs on the plan alone -- no tokenizer, no model, no rental.
    """

    lo, hi = band
    rho = plan.realized_rho if plan.personal_tokens > 0 else 0.0
    checks = {
        "replay_loss_bearing_tokens": plan.replay_tokens,
        "personal_completion_loss_bearing_tokens": plan.personal_tokens,
        "realized_rho": rho,
        "band": list(band),
        "in_band": bool(lo <= rho <= hi) if plan.groups else rho == 0.0,
        "group_count": len(plan.groups),
        "all_groups_have_two_microbatches": all(len(g) == 2 for g in plan.groups),
        "all_microbatches_nonempty": all(a > 0 and b > 0 for a, b in plan.groups),
        "no_group_exceeds_capacity": all(a <= plan.block_capacity and b <= plan.block_capacity
                                         for a, b in plan.groups),
        "group_tokens_sum_matches_total":
            sum(plan.group_tokens) == plan.replay_tokens,
    }
    checks["all_pass"] = all(v for k, v in checks.items()
                             if isinstance(v, bool))
    if raise_on_fail and not checks["all_pass"]:
        raise ValueError("replay plan failed pre-training verification: %r" % (checks,))
    return checks


def rho_tokens(replay_loss_tokens: int, personal_completion_loss_tokens: int) -> float:
    """Loss-bearing targets only -- never nominal length, never padding."""

    if personal_completion_loss_tokens <= 0:
        raise ValueError("personal completion loss-bearing tokens must be positive")
    return replay_loss_tokens / float(personal_completion_loss_tokens)


def rho_within_band(value: float, band: tuple[float, float] = RHO_BAND) -> bool:
    lo, hi = band
    return lo <= value <= hi


# --- normalization ---------------------------------------------------------

def personal_group_loss(nll_sum: float, n_loss_bearing_tokens: int) -> float:
    """Vanilla normalization: token-mean over the group's own tokens. Unchanged."""

    if n_loss_bearing_tokens <= 0:
        raise ValueError("a personal group must carry loss-bearing tokens")
    return nll_sum / float(n_loss_bearing_tokens)


def replay_group_loss(nll_sum: float, nominal_capacity: int) -> float:
    """Fixed-denominator normalization so mask shortening cannot reweight.

    Dividing by the group's own token count would give a trimmed final group's
    surviving tokens extra weight; dividing by the nominal full-group capacity
    keeps per-token weight constant everywhere.
    """

    if nominal_capacity <= 0:
        raise ValueError("nominal capacity must be positive")
    return nll_sum / float(nominal_capacity)


# --- optimizer timeline ----------------------------------------------------

@dataclass(frozen=True)
class TimelineRow:
    total_optimizer_step: int
    step_type: str
    personal_update: int | None
    replay_group: int | None
    gap: int | None
    learning_rate: float
    cum_personal_scored_tokens: int
    cum_replay_scored_tokens: int
    cum_rho: float
    replay_group_tokens: int | None = None

    def as_row(self) -> tuple:
        return (self.total_optimizer_step, self.step_type, self.personal_update,
                self.replay_group, self.gap, self.learning_rate,
                self.cum_personal_scored_tokens, self.cum_replay_scored_tokens,
                self.cum_rho, self.replay_group_tokens)


def build_optimizer_timeline(placement: Sequence[int],
                             personal_tokens_per_update: Sequence[int],
                             replay_tokens_per_group: Sequence[int]) -> list[TimelineRow]:
    """Materialize the complete, uniquely determined optimizer timeline.

    Personal and replay never share an accumulation group, so every row is
    exactly one of the two. A replay step in gap k inherits that gap's personal
    learning rate.
    """

    if len(placement) != N_REPLAY_GAPS:
        raise ValueError("placement must cover exactly %d internal gaps; got %d"
                         % (N_REPLAY_GAPS, len(placement)))
    if len(personal_tokens_per_update) != N_PERSONAL_UPDATES:
        raise ValueError("need one personal token count per update")
    total_groups = sum(placement)
    per_group = list(replay_tokens_per_group)
    if len(per_group) != total_groups:
        raise ValueError("replay token counts (%d) must match replay group count (%d)"
                         % (len(per_group), total_groups))

    rows: list[TimelineRow] = []
    step = 0
    cum_p = 0
    cum_r = 0
    gidx = 0
    for k in range(1, N_PERSONAL_UPDATES + 1):
        step += 1
        cum_p += personal_tokens_per_update[k - 1]
        rows.append(TimelineRow(step, "PERSONAL", k, None, None, personal_lr(k),
                                cum_p, cum_r, (cum_r / cum_p) if cum_p else 0.0))
        if k <= N_REPLAY_GAPS:
            for _ in range(placement[k - 1]):
                step += 1
                cum_r += per_group[gidx]
                gidx += 1
                rows.append(TimelineRow(step, "REPLAY", None, gidx, k, personal_lr(k),
                                        cum_p, cum_r, (cum_r / cum_p) if cum_p else 0.0,
                                        per_group[gidx - 1]))
    return rows


def checkpoint_plan(timeline: Sequence[TimelineRow]) -> dict[int, dict[str, int]]:
    """Resolve canonical checkpoints to both counters.

    Checkpoint 30 is taken after personal update 30 *and* after every replay step
    assigned to gap 30, immediately before update 31. Checkpoint 60 is taken
    immediately after update 60; there is no gap-60 replay, so it is the last
    step in the run.
    """

    out: dict[int, dict[str, int]] = {}
    for i, row in enumerate(timeline):
        if row.step_type != "PERSONAL" or row.personal_update not in CHECKPOINT_PERSONAL_UPDATES:
            continue
        last = row.total_optimizer_step
        if row.personal_update != N_PERSONAL_UPDATES:
            j = i + 1
            while j < len(timeline) and timeline[j].step_type == "REPLAY":
                last = timeline[j].total_optimizer_step
                j += 1
        out[row.personal_update] = {"personal_update": row.personal_update,
                                    "total_optimizer_step": last}
    return out


# --- R_KL accumulation -----------------------------------------------------

class RKLAccumulator:
    """Accumulates token-level sums for R_KL over the frozen personal windows.

    R_KL is a ratio of sums, never a mean of per-step ratios, and it is defined
    on personal batches only -- replay steps carry no KL term.
    """

    def __init__(self, beta: float):
        self.beta = float(beta)
        self._kl: dict[str, float] = {w: 0.0 for w in RKL_WINDOWS}
        self._sft: dict[str, float] = {w: 0.0 for w in RKL_WINDOWS}
        self._n: dict[str, int] = {w: 0 for w in RKL_WINDOWS}

    def add(self, personal_update: int | None, kl_sum: float, sft_nll_sum: float) -> None:
        if personal_update is None:
            raise ValueError("R_KL is defined on personal batches only; replay steps "
                             "must not contribute")
        if not 1 <= personal_update <= N_PERSONAL_UPDATES:
            raise ValueError("personal update out of range: %r" % (personal_update,))
        for window, (lo, hi) in RKL_WINDOWS.items():
            if lo <= personal_update <= hi:
                self._kl[window] += kl_sum
                self._sft[window] += sft_nll_sum
                self._n[window] += 1

    def r_kl(self, window: str = "FULL") -> float:
        denom = self._sft[window]
        if denom <= 0:
            raise ValueError("SUM(SFT_NLL_t) must be positive in window %r" % (window,))
        return self.beta * self._kl[window] / denom

    def token_counts(self, window: str = "FULL") -> int:
        return self._n[window]

    def report(self) -> dict[str, Any]:
        out = {w: {"kl_sum": self._kl[w], "sft_nll_sum": self._sft[w],
                   "contributions": self._n[w]} for w in RKL_WINDOWS}
        if self._sft["FULL"] > 0:
            out["FULL"]["r_kl"] = self.r_kl("FULL")
            out["FULL"]["band"] = kl_component_band(self.r_kl("FULL"))
        return out


def kl_component_band(value: float) -> str:
    """Label for the KL term only -- never for the ARR bundle as a whole.

    A weak KL ratio cannot establish that the bundle was under-regularized,
    because a valid replay intervention may be fully active alongside it. This
    label cannot change beta, trigger retraining, abort a valid run, or move the
    outcome classification.
    """

    if value < KL_WEAK_BELOW:
        return "KL_MECHANICALLY_WEAK"
    if value > KL_DOMINANT_ABOVE:
        return "KL_MECHANICALLY_DOMINANT"
    return "KL_PLAUSIBLE_RANGE"


# --- plasticity ------------------------------------------------------------

def pooled_token_weighted_nll(nll_sums: Iterable[float],
                              token_counts: Iterable[int]) -> float:
    """Pooled token-weighted NLL, not a mean of per-example means.

    The same evaluator must produce L0, LV and LA, since the retention ratio
    inherits whatever aggregation is used.
    """

    total_nll = float(sum(nll_sums))
    total_tokens = int(sum(token_counts))
    if total_tokens <= 0:
        raise ValueError("no loss-bearing completion tokens to aggregate")
    return total_nll / total_tokens


def task_gain(l0: float, l_adapter: float) -> float:
    """G = L0 - L_adapter; positive means the adapter reduced completion NLL."""

    return l0 - l_adapter


def plasticity_retention(l0: float, lv: float, la: float) -> float:
    gv = task_gain(l0, lv)
    if gv <= 0:
        raise ValueError(
            "GV = L0 - LV = %r <= 0; the plasticity metric is invalid. Stop and "
            "report rather than substituting another metric." % (gv,))
    return task_gain(l0, la) / gv


def plasticity_retained(l0: float, lv: float, la: float) -> bool:
    ga = task_gain(l0, la)
    return bool(ga > 0
                and plasticity_retention(l0, lv, la) >= PLASTICITY_RETENTION_THRESHOLD)


# --- binding outcome classification ---------------------------------------

def classify_outcome(protocol_valid: bool,
                     l0: float | None = None,
                     lv: float | None = None,
                     la: float | None = None,
                     delta_050: float | None = None,
                     delta_100: float | None = None) -> str:
    """The only binding classifier: validity, then plasticity, then the endpoint.

    Deterministic and total. Prose commentary may explain a result but never
    selects it, and the retired UNDER-REGULARIZED / REPLAY MISMATCH classes are
    unreachable by construction.
    """

    if not protocol_valid:
        return "PROTOCOL_INVALID"
    if not plasticity_retained(l0, lv, la):
        return "UNINFORMATIVE NULL - OVER-REGULARIZED"
    if delta_050 is None or delta_100 is None:
        raise ValueError("delta_050 and delta_100 are required once plasticity is retained")
    if delta_050 > 0 and delta_100 > 0:
        return "POSITIVE SIGNAL"
    if delta_050 <= 0 and delta_100 <= 0:
        return "INFORMATIVE NEGATIVE"
    return "AMBIGUOUS"


def delta_balanced(delta_050: float, delta_100: float) -> float:
    """Descriptive summary only. Never classifies."""

    return (delta_050 + delta_100) / 2.0
