"""Deterministic L0 / LV / LA evaluator over the frozen personal-training partition.

All three quantities come from the same evaluator with the same completion-only
masks, so the retention ratio does not inherit an aggregation mismatch:

* ``L0`` -- adapter disabled, base model;
* ``LV`` -- frozen D-control checkpoint-60 at native strength;
* ``LA`` -- final ARR checkpoint-60 at native strength.

Aggregation is pooled token-weighted only: total NLL over total loss-bearing
completion tokens, never a mean of per-example means. No holdout data enters, and
no outcome may override the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PLASTICITY_RETENTION_THRESHOLD = 0.50  # normative, precommitted, NOT variance-derived


@dataclass
class PlasticityEvaluator:
    """Accumulates token NLL sums and active counts over the training partition."""

    total_nll: float = 0.0
    total_tokens: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, nll_sum: float, active_tokens: int, example_id: Any = None) -> None:
        if active_tokens <= 0:
            raise ValueError("every evaluated example must carry loss-bearing tokens")
        self.total_nll += float(nll_sum)
        self.total_tokens += int(active_tokens)
        self.rows.append({"example_id": example_id, "nll_sum": float(nll_sum),
                          "active_tokens": int(active_tokens)})

    def pooled_mean(self) -> float:
        if self.total_tokens <= 0:
            raise ValueError("no loss-bearing completion tokens were accumulated")
        return self.total_nll / self.total_tokens

    def artifact(self, role: str, dataset_sha256: str | None,
                 evaluator_sha256: str | None) -> dict[str, Any]:
        if not dataset_sha256 or not evaluator_sha256:
            raise ValueError(
                "L0/LV/LA artifacts require both dataset_sha256 and evaluator_sha256; "
                "an unauthenticated evaluation cannot anchor the plasticity gate")
        return {
            "artifact": "posthoc_arr_plasticity_evaluation",
            "role": role,
            "total_nll": self.total_nll,
            "total_tokens": self.total_tokens,
            "pooled_token_weighted_mean": self.pooled_mean(),
            "aggregation": "pooled_token_weighted",
            "examples_evaluated": len(self.rows),
            "dataset_sha256": dataset_sha256,
            "evaluator_sha256": evaluator_sha256,
            "holdout_used": False,
        }


def plasticity_from_pooled(l0: float, lv: float, la: float) -> dict[str, Any]:
    """GV = L0 - LV, GA = L0 - LA, retention = GA / GV.

    A non-positive GV makes the metric undefined -- vanilla produced no task gain to
    retain a fraction of -- so it raises rather than returning a misleading ratio.
    """

    gv = float(l0) - float(lv)
    if gv <= 0:
        raise ValueError(
            "GV = L0 - LV = %r <= 0; the plasticity metric is invalid. Stop and "
            "report rather than substituting another metric." % (gv,))
    ga = float(l0) - float(la)
    retention = ga / gv
    return {
        "L0": float(l0), "LV": float(lv), "LA": float(la),
        "GV": gv, "GA": ga, "retention": retention,
        "threshold": PLASTICITY_RETENTION_THRESHOLD,
        "plasticity_retained": bool(ga > 0 and retention >= PLASTICITY_RETENTION_THRESHOLD),
    }


def evaluate_partition(model, partition, *, adapter_disabled: bool, nll_fn,
                       expected_cardinality: int,
                       no_grad_ctx=None) -> "PlasticityEvaluator":
    """Run the full personal-training partition and pool token NLL sums.

    Restores the model's training mode and adapter state on every exit path,
    including exceptions, so a failed evaluation cannot leave the model in eval mode
    or with the adapter disabled for a later run.

    ``adapter_disabled=True`` produces L0; ``False`` produces LV or LA on their
    respective loaded checkpoints at native strength.
    """

    rows = list(partition)
    if len(rows) != int(expected_cardinality):
        raise ValueError(
            "expected the full personal-training partition cardinality %d, got %d; "
            "a partial partition would silently change the pooled mean"
            % (expected_cardinality, len(rows)))
    ids = [r.get("example_id") for r in rows]
    if any(i is None for i in ids):
        raise ValueError("every evaluated example must carry an example_id")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate example ids in the evaluation partition")
    bad_split = [r.get("split") for r in rows
                 if r.get("split") not in (None, "train")]
    if bad_split:
        raise ValueError(
            "holdout or unknown partition rejected: split(s) %r. The plasticity "
            "evaluator reads the training partition only." % (sorted(set(bad_split)),))

    was_training = bool(getattr(model, "training", False))
    ev = PlasticityEvaluator()

    if no_grad_ctx is None:
        try:
            import torch
            no_grad_ctx = torch.no_grad
        except Exception:
            import contextlib
            no_grad_ctx = contextlib.nullcontext

    try:
        if hasattr(model, "eval"):
            model.eval()
        with no_grad_ctx():
            if adapter_disabled:
                with model.disable_adapter():
                    for row in rows:
                        nll_sum, active = nll_fn(row)
                        ev.add(nll_sum, active, example_id=row.get("example_id"))
            else:
                for row in rows:
                    nll_sum, active = nll_fn(row)
                    ev.add(nll_sum, active, example_id=row.get("example_id"))
    finally:
        if hasattr(model, "train"):
            model.train(was_training)
    return ev
