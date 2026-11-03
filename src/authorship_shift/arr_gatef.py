"""Gate F numeric comparisons under the user-authorized precommitment.

Gate F compares the VANILLA path against the ARR-capable path at beta = 0, rho = 0
from identical initialization, seeds, order, masks, optimizer state and LR schedule.
It does not attempt to reproduce historical Experiment D losses.

Everything structural is exact equality with zero tolerance. Only two families carry
numeric bars, and both were authorized rather than chosen here:

* losses -- BOTH ``abs_diff <= 1e-4`` AND ``rel_diff <= 1e-4`` where the denominator
  is nonzero. Requiring both means a pair cannot slip through on either alone.
* parameters/updates -- ``max_abs <= 1e-6`` OR ``relative_L2 <= 1e-5``, which admits
  either a tight elementwise match or a tight aggregate one.

Absent evidence is never "not applicable": it fails closed and, for parameters,
emits an explicit limitation instead of silently substituting another criterion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

GATE_F_LOSS_ABS_TOL = 1e-4
GATE_F_LOSS_REL_TOL = 1e-4
GATE_F_PARAM_MAX_ABS_TOL = 1e-6
GATE_F_PARAM_REL_L2_TOL = 1e-5


def compare_losses(vanilla: Sequence[float] | None,
                   arr: Sequence[float] | None) -> dict[str, Any]:
    """Every corresponding personal loss value, under both bars simultaneously."""

    if vanilla is None or arr is None:
        return {"passed": False, "length_match": False,
                "limitation": "loss evidence absent from one or both sides",
                "max_absolute_difference": None, "max_relative_difference": None,
                "mean_absolute_difference": None, "relative_comparisons": 0,
                "worst_absolute_index": None, "worst_relative_index": None}

    length_match = len(vanilla) == len(arr)
    n = min(len(vanilla), len(arr))
    max_abs = 0.0
    max_rel = 0.0
    total_abs = 0.0
    worst_abs_i = None
    worst_rel_i = None
    rel_comparisons = 0

    for i in range(n):
        a = float(vanilla[i])
        b = float(arr[i])
        diff = abs(a - b)
        total_abs += diff
        if diff > max_abs:
            max_abs = diff
            worst_abs_i = i
        denom = abs(a)
        if denom > 0.0:
            rel_comparisons += 1
            rel = diff / denom
            if rel > max_rel:
                max_rel = rel
                worst_rel_i = i

    passed = (length_match and n > 0
              and max_abs <= GATE_F_LOSS_ABS_TOL
              and max_rel <= GATE_F_LOSS_REL_TOL)
    return {
        "passed": bool(passed),
        "length_match": length_match,
        "values_compared": n,
        "max_absolute_difference": max_abs,
        "max_relative_difference": max_rel,
        "mean_absolute_difference": (total_abs / n) if n else None,
        "relative_comparisons": rel_comparisons,
        "worst_absolute_index": worst_abs_i,
        "worst_relative_index": worst_rel_i,
        "abs_tolerance": GATE_F_LOSS_ABS_TOL,
        "rel_tolerance": GATE_F_LOSS_REL_TOL,
        "criterion": "abs <= 1e-4 AND rel <= 1e-4 (both required)",
    }


def compare_parameters(vanilla: Mapping[str, Sequence[float]] | None,
                       arr: Mapping[str, Sequence[float]] | None) -> dict[str, Any]:
    """Paired parameter/update state at ONE deterministic checkpoint."""

    if vanilla is None or arr is None:
        return {"passed": False, "keys_match": False,
                "max_abs_parameter_difference": None,
                "relative_l2_difference": None,
                "limitation": "parameter/update evidence could not be captured from "
                              "the pinned stack; Gate F must not substitute another "
                              "criterion"}

    keys_match = set(vanilla) == set(arr)
    max_abs = 0.0
    sq_diff = 0.0
    sq_ref = 0.0
    worst_key = None
    for key in sorted(set(vanilla) & set(arr)):
        a = list(vanilla[key])
        b = list(arr[key])
        if len(a) != len(b):
            keys_match = False
            continue
        for x, y in zip(a, b):
            d = abs(float(x) - float(y))
            if d > max_abs:
                max_abs = d
                worst_key = key
            sq_diff += d * d
            sq_ref += float(x) * float(x)

    rel_l2 = math.sqrt(sq_diff) / math.sqrt(sq_ref) if sq_ref > 0 else (
        0.0 if sq_diff == 0 else float("inf"))
    passed = keys_match and (max_abs <= GATE_F_PARAM_MAX_ABS_TOL
                             or rel_l2 <= GATE_F_PARAM_REL_L2_TOL)
    return {
        "passed": bool(passed),
        "keys_match": keys_match,
        "max_abs_parameter_difference": max_abs,
        "relative_l2_difference": rel_l2,
        "worst_parameter_key": worst_key,
        "max_abs_tolerance": GATE_F_PARAM_MAX_ABS_TOL,
        "relative_l2_tolerance": GATE_F_PARAM_REL_L2_TOL,
        "criterion": "max_abs <= 1e-6 OR relative_L2 <= 1e-5",
    }


#: Parameter evidence must exist at BOTH protocol checkpoints. A single end-of-run
#: snapshot cannot distinguish "identical throughout" from "diverged and reconverged".
REQUIRED_PARAMETER_CHECKPOINTS = ("checkpoint_30", "checkpoint_60")


def compare_parameter_checkpoints(vanilla, arr) -> dict[str, Any]:
    """Both protocol checkpoints, each reported with max-abs AND relative-L2.

    Fails closed when either side is missing a checkpoint: absent evidence is never
    "not applicable", and the two bars are recorded per checkpoint so a pass can be
    attributed to a specific one rather than to an aggregate.
    """

    if not isinstance(vanilla, Mapping) or not isinstance(arr, Mapping):
        return {"passed": False, "checkpoints_present": False,
                "checkpoints_complete": False,
                "required_checkpoints": list(REQUIRED_PARAMETER_CHECKPOINTS),
                "per_checkpoint": {},
                "limitation": "parameter evidence must be a mapping keyed by %r on "
                              "both sides" % (list(REQUIRED_PARAMETER_CHECKPOINTS),)}

    missing = [k for k in REQUIRED_PARAMETER_CHECKPOINTS
               if vanilla.get(k) is None or arr.get(k) is None]
    per: dict[str, Any] = {}
    for key in REQUIRED_PARAMETER_CHECKPOINTS:
        per[key] = compare_parameters(vanilla.get(key), arr.get(key))
    passed = not missing and all(bool(per[k]["passed"])
                                 for k in REQUIRED_PARAMETER_CHECKPOINTS)
    out = {
        "passed": bool(passed),
        "checkpoints_present": not missing,
        "checkpoints_complete": not missing,
        "required_checkpoints": list(REQUIRED_PARAMETER_CHECKPOINTS),
        "per_checkpoint": per,
        "max_abs_parameter_difference_by_checkpoint": {
            k: per[k]["max_abs_parameter_difference"]
            for k in REQUIRED_PARAMETER_CHECKPOINTS},
        "relative_l2_difference_by_checkpoint": {
            k: per[k]["relative_l2_difference"]
            for k in REQUIRED_PARAMETER_CHECKPOINTS},
        "criterion": "max_abs <= 1e-6 OR relative_L2 <= 1e-5, at EVERY checkpoint",
    }
    if missing:
        out["limitation"] = ("parameter evidence absent at %r; Gate F must not "
                             "substitute another criterion" % (missing,))
    return out


# --- versioned evidence schema --------------------------------------------

#: Bumped from 1: evidence now carries ``execution_path`` and checkpoint-keyed
#: parameter snapshots, so a v1 capture is not comparable against a v2 one.
GATE_F_SCHEMA_VERSION = 2

#: The two execution paths Gate F exists to compare. Two captures produced by the
#: same path would make the comparison vacuous no matter how well it passed.
VANILLA_EXECUTION_PATH = "vanilla_trainer"
ARR_ZERO_EXECUTION_PATH = "arr_capable_zero"

#: Legacy captures predate ``execution_path``. Their synthetic role names are the
#: only signal left, so they are mapped for BACKWARD COMPATIBILITY ONLY. Production
#: evidence always sets ``execution_path`` explicitly; an unrecognised legacy role
#: infers nothing and the comparison fails closed.
LEGACY_ROLE_EXECUTION_PATHS = {
    "vanilla": VANILLA_EXECUTION_PATH,
    "arr_zero": ARR_ZERO_EXECUTION_PATH,
}

#: The MINIMUM seed evidence Gate F accepts. Gate F is a claim about two paths under
#: identical randomness, so a partially-specified seed set cannot support it. Extra
#: fields are welcome; these three must be present.
REQUIRED_SEED_FIELDS = ("seed", "torch_rng", "sampler")

GATE_F_STRUCTURAL_FIELDS = (
    "trace", "losses", "learning_rates", "scheduler_step_indices",
    "optimizer_hyperparameters", "seed_configuration",
    "reference_forward_call_count", "replay_call_count",
    "checkpoint_semantics", "preparation_evidence", "parameter_snapshots",
    "execution_path",
)

TRACE_ROW_FIELDS = (
    "epoch", "within_epoch_position", "global_microbatch_index",
    "accumulation_group_index", "personal_optimizer_update_index",
    "unit_or_source_id", "loss_bearing_tokens", "target_token_ids",
    "completion_mask", "input_tensor_digest",
)

GATE_F_REPORT_CHECKS = (
    "schema_versions_match", "roles_distinct",
    "execution_paths_distinct", "execution_paths_expected",
    "trace_has_120_rows", "trace_rows_complete",
    "trace_elementwise_identical", "no_null_unit_ids",
    "losses_have_60_values", "learning_rates_identical",
    "scheduler_step_indices_identical", "optimizer_hyperparameters_identical",
    "seed_configuration_identical", "seed_configuration_complete",
    "reference_forward_call_count_is_zero",
    "replay_call_count_is_zero", "checkpoint_semantics_identical",
    "preparation_evidence_present", "loss_path_within_tolerance",
    "parameter_checkpoints_complete", "parameters_within_tolerance",
)


@dataclass
class GateFEvidence:
    """One side of Gate F. A single capture is never a Gate F result.

    ``execution_path`` names the code path that produced the capture. It is separate
    from ``role`` on purpose: two captures could carry distinct roles and still have
    been produced by the same path, which is exactly the failure that makes a Gate F
    pass meaningless.
    """

    role: str
    schema_version: int = GATE_F_SCHEMA_VERSION
    trace: list = field(default_factory=list)
    losses: Any = None
    learning_rates: Any = None
    scheduler_step_indices: Any = None
    optimizer_hyperparameters: Any = None
    seed_configuration: Any = None
    reference_forward_call_count: int = -1
    replay_call_count: int = -1
    checkpoint_semantics: Any = None
    preparation_evidence: Any = None
    parameter_snapshots: Any = None
    execution_path: Any = None

    def to_dict(self) -> dict:
        payload = {"artifact": "posthoc_arr_gate_f_evidence",
                   "role": self.role, "schema_version": self.schema_version}
        for f in GATE_F_STRUCTURAL_FIELDS:
            payload[f] = getattr(self, f)
        return payload

    @classmethod
    def from_dict(cls, payload):
        kwargs = {f: payload.get(f) for f in GATE_F_STRUCTURAL_FIELDS}
        return cls(role=payload["role"],
                   schema_version=int(payload.get("schema_version", 0)), **kwargs)


def _freeze(v):
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _freeze(x)) for k, x in v.items()))
    return v


def _canonical_row(row):
    return tuple(_freeze(row.get(f)) for f in TRACE_ROW_FIELDS)


def _incomplete_row_indices(trace) -> list[int]:
    """Rows missing any of the ten compared fields, or carrying None in one.

    A row that omits ``target_token_ids`` compares equal to another row that omits
    it too, so an incomplete trace makes ``trace_elementwise_identical`` vacuous.
    Completeness is therefore its own gate rather than a property of the diff.
    """

    bad = []
    for i, row in enumerate(trace or []):
        if not isinstance(row, Mapping) or any(row.get(f) is None
                                               for f in TRACE_ROW_FIELDS):
            bad.append(i)
    return bad


def _seed_configuration_complete(config) -> bool:
    """At least the required minimum. Additional seed fields are allowed."""

    return (isinstance(config, Mapping)
            and all(config.get(f) is not None for f in REQUIRED_SEED_FIELDS))


def resolve_execution_path(evidence):
    """The capture's declared path, or a legacy role inference.

    Production evidence always declares ``execution_path``. The role mapping exists
    only so pre-schema-2 synthetic captures remain comparable; a role outside that
    mapping resolves to ``None`` and every path check then fails.
    """

    declared = getattr(evidence, "execution_path", None)
    if declared is not None:
        return declared
    return LEGACY_ROLE_EXECUTION_PATHS.get(getattr(evidence, "role", None))


def build_gate_f_report(vanilla, arr_zero):
    """Compare two authenticated captures. Exact equality except the two numeric bars."""

    if vanilla is None or arr_zero is None:
        raise ValueError(
            "Gate F requires two captures: a vanilla-side and an ARR-zero-side "
            "evidence file. A single capture is never a Gate F result.")
    if vanilla.role == arr_zero.role:
        raise ValueError("the two captures must carry distinct roles; got %r twice"
                         % (vanilla.role,))
    # A same-path comparison is a REPORTED FAILURE rather than an exception: the
    # artifact has to record that Gate F was attempted and did not pass, instead of
    # leaving a traceback and no evidence of the attempt.
    vanilla_path = resolve_execution_path(vanilla)
    arr_path = resolve_execution_path(arr_zero)
    paths_distinct = (vanilla_path is not None and arr_path is not None
                      and vanilla_path != arr_path)

    first_mismatch = None
    n = min(len(vanilla.trace), len(arr_zero.trace))
    for i in range(n):
        if _canonical_row(vanilla.trace[i]) != _canonical_row(arr_zero.trace[i]):
            first_mismatch = {
                "index": i,
                "vanilla": {f: vanilla.trace[i].get(f) for f in TRACE_ROW_FIELDS},
                "arr": {f: arr_zero.trace[i].get(f) for f in TRACE_ROW_FIELDS}}
            break
    # Checked on BOTH sides: a null id on the vanilla side makes the trace just as
    # vacuous as one on the ARR side.
    null_ids = [i for i, r in enumerate(arr_zero.trace or [])
                if not isinstance(r, Mapping) or r.get("unit_or_source_id") is None]
    null_ids_vanilla = [i for i, r in enumerate(vanilla.trace or [])
                        if not isinstance(r, Mapping)
                        or r.get("unit_or_source_id") is None]
    incomplete_vanilla = _incomplete_row_indices(vanilla.trace)
    incomplete_arr = _incomplete_row_indices(arr_zero.trace)

    loss_cmp = compare_losses(vanilla.losses, arr_zero.losses)
    param_cmp = compare_parameter_checkpoints(vanilla.parameter_snapshots,
                                              arr_zero.parameter_snapshots)

    report = {
        "artifact": "posthoc_arr_gate_f_report",
        "schema_version": GATE_F_SCHEMA_VERSION,
        "roles": [vanilla.role, arr_zero.role],
        "schema_versions_match": (vanilla.schema_version == arr_zero.schema_version
                                  == GATE_F_SCHEMA_VERSION),
        "roles_distinct": vanilla.role != arr_zero.role,
        "execution_paths": [vanilla_path, arr_path],
        "execution_paths_declared": [vanilla.execution_path, arr_zero.execution_path],
        "execution_paths_distinct": bool(paths_distinct),
        "execution_paths_expected": (vanilla_path == VANILLA_EXECUTION_PATH
                                     and arr_path == ARR_ZERO_EXECUTION_PATH),
        "trace_rows_compared": n,
        "trace_has_120_rows": len(vanilla.trace) == len(arr_zero.trace) == 120,
        "trace_rows_complete": not incomplete_vanilla and not incomplete_arr,
        "incomplete_trace_row_indices": {
            "vanilla": incomplete_vanilla[:5], "arr": incomplete_arr[:5]},
        "compared_trace_fields": list(TRACE_ROW_FIELDS),
        "trace_elementwise_identical": (first_mismatch is None
                                        and len(vanilla.trace) == len(arr_zero.trace)),
        "first_trace_mismatch": first_mismatch,
        "no_null_unit_ids": not null_ids and not null_ids_vanilla,
        "null_unit_id_indices": {"vanilla": null_ids_vanilla[:5],
                                 "arr": null_ids[:5]},
        "losses_have_60_values": (vanilla.losses is not None
                                  and arr_zero.losses is not None
                                  and len(vanilla.losses) == len(arr_zero.losses) == 60),
        "learning_rates_identical": (vanilla.learning_rates is not None
                                     and _freeze(vanilla.learning_rates)
                                     == _freeze(arr_zero.learning_rates)),
        "scheduler_step_indices_identical": (
            vanilla.scheduler_step_indices is not None
            and _freeze(vanilla.scheduler_step_indices)
            == _freeze(arr_zero.scheduler_step_indices)),
        "optimizer_hyperparameters_identical": (
            vanilla.optimizer_hyperparameters is not None
            and _freeze(vanilla.optimizer_hyperparameters)
            == _freeze(arr_zero.optimizer_hyperparameters)),
        "seed_configuration_identical": (
            vanilla.seed_configuration is not None
            and _freeze(vanilla.seed_configuration)
            == _freeze(arr_zero.seed_configuration)),
        "seed_configuration_complete": (
            _seed_configuration_complete(vanilla.seed_configuration)
            and _seed_configuration_complete(arr_zero.seed_configuration)),
        "required_seed_fields": list(REQUIRED_SEED_FIELDS),
        "reference_forward_call_count_is_zero": (
            vanilla.reference_forward_call_count
            == arr_zero.reference_forward_call_count == 0),
        "replay_call_count_is_zero": (vanilla.replay_call_count
                                      == arr_zero.replay_call_count == 0),
        "checkpoint_semantics_identical": (
            vanilla.checkpoint_semantics is not None
            and _freeze(vanilla.checkpoint_semantics)
            == _freeze(arr_zero.checkpoint_semantics)),
        "preparation_evidence_present": (bool(vanilla.preparation_evidence)
                                         and bool(arr_zero.preparation_evidence)),
        "loss_comparison": loss_cmp,
        "loss_path_within_tolerance": bool(loss_cmp["passed"]),
        # The per-checkpoint mapping IS the parameter comparison: a single aggregate
        # would hide which checkpoint carried the pass.
        "parameter_comparison": param_cmp["per_checkpoint"],
        "parameter_comparison_summary": param_cmp,
        "parameter_checkpoints_complete": bool(param_cmp["checkpoints_complete"]),
        "parameters_within_tolerance": bool(param_cmp["passed"]),
    }
    report["all_pass"] = all(bool(report[k]) for k in GATE_F_REPORT_CHECKS)
    return report


def validate_gate_f_report(report):
    """all_pass must be derived from the mandatory checks, never supplied."""

    missing = [k for k in GATE_F_REPORT_CHECKS if k not in report]
    if missing:
        raise ValueError("Gate F report is missing mandatory checks: %r" % (missing,))
    derived = all(bool(report[k]) for k in GATE_F_REPORT_CHECKS)
    if bool(report.get("all_pass")) != derived:
        raise ValueError(
            "Gate F all_pass must be derived from the mandatory checks, not supplied: "
            "report claims %r but the checks derive %r"
            % (report.get("all_pass"), derived))
    return report
