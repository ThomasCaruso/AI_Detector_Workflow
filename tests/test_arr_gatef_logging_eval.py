"""Gate F thresholds, training-side logging, and the L0/LV/LA plasticity evaluator.

The Gate F thresholds here are the user-authorized precommitment:

* loss: BOTH abs_diff <= 1e-4 AND rel_diff <= 1e-4 where the denominator is nonzero;
* parameters: max_abs <= 1e-6 OR relative_L2 <= 1e-5.

Everything else in Gate F is exact equality with zero tolerance. Boundary cases are
tested at the threshold and just above it, so the bar cannot drift.
"""

from __future__ import annotations

import pytest

from authorship_shift.arr_gatef import (
    GATE_F_LOSS_ABS_TOL,
    GATE_F_LOSS_REL_TOL,
    GATE_F_PARAM_MAX_ABS_TOL,
    GATE_F_PARAM_REL_L2_TOL,
    compare_losses,
    compare_parameters,
)
from authorship_shift.arr_logging import ArrTrainingLogger
from authorship_shift.arr_plasticity import (
    PlasticityEvaluator,
    plasticity_from_pooled,
)


# --- authorized thresholds -------------------------------------------------

def test_authorized_threshold_constants():
    assert GATE_F_LOSS_ABS_TOL == 1e-4
    assert GATE_F_LOSS_REL_TOL == 1e-4
    assert GATE_F_PARAM_MAX_ABS_TOL == 1e-6
    assert GATE_F_PARAM_REL_L2_TOL == 1e-5


# --- loss comparison -------------------------------------------------------

def test_identical_losses_pass_with_zero_differences():
    rep = compare_losses([1.0] * 60, [1.0] * 60)
    assert rep["passed"] is True
    assert rep["max_absolute_difference"] == 0.0
    assert rep["max_relative_difference"] == 0.0
    assert rep["mean_absolute_difference"] == 0.0


def test_exactly_at_both_thresholds_passes():
    a = [1.0]
    b = [1.0 + 1e-4]          # abs 1e-4 exactly; rel 1e-4 / 1.0001 < 1e-4
    rep = compare_losses(a, b)
    assert rep["max_absolute_difference"] == pytest.approx(1e-4)
    assert rep["passed"] is True


def test_just_above_the_absolute_threshold_fails():
    rep = compare_losses([1.0], [1.0 + 1.01e-4])
    assert rep["passed"] is False


def test_relative_failure_alone_fails_even_when_absolute_passes():
    # large magnitudes: tiny abs difference, but relative blows the bar
    rep = compare_losses([1e-9], [1e-9 + 9e-5])
    assert rep["max_absolute_difference"] < GATE_F_LOSS_ABS_TOL
    assert rep["max_relative_difference"] > GATE_F_LOSS_REL_TOL
    assert rep["passed"] is False


def test_both_conditions_are_required_not_either():
    """A pair failing relative but passing absolute must not pass."""

    rep = compare_losses([1e-6], [1e-6 * 2])
    assert rep["max_absolute_difference"] < GATE_F_LOSS_ABS_TOL
    assert rep["passed"] is False


def test_zero_denominator_is_defined_and_does_not_divide():
    rep = compare_losses([0.0], [0.0])
    assert rep["passed"] is True
    assert rep["relative_comparisons"] == 0
    rep2 = compare_losses([0.0], [1e-3])
    assert rep2["passed"] is False


def test_worst_location_is_deterministic_and_reported():
    a = [1.0] * 60
    b = list(a)
    b[17] = 1.0 + 5e-3
    b[42] = 1.0 + 5e-3
    rep = compare_losses(a, b)
    assert rep["worst_absolute_index"] == 17, "first occurrence wins, deterministically"
    assert rep["passed"] is False


def test_length_mismatch_fails_closed():
    rep = compare_losses([1.0] * 59, [1.0] * 60)
    assert rep["passed"] is False
    assert rep["length_match"] is False


def test_absent_evidence_fails_closed():
    assert compare_losses(None, [1.0])["passed"] is False
    assert compare_losses([1.0], None)["passed"] is False


# --- parameter comparison --------------------------------------------------

def test_parameters_pass_on_max_abs_alone():
    rep = compare_parameters({"w": [0.0, 0.0]}, {"w": [1e-7, 0.0]})
    assert rep["max_abs_parameter_difference"] == pytest.approx(1e-7)
    assert rep["passed"] is True


def test_parameters_pass_on_relative_l2_alone():
    a = {"w": [1000.0, 1000.0]}
    b = {"w": [1000.001, 1000.0]}
    rep = compare_parameters(a, b)
    assert rep["max_abs_parameter_difference"] > GATE_F_PARAM_MAX_ABS_TOL
    assert rep["relative_l2_difference"] < GATE_F_PARAM_REL_L2_TOL
    assert rep["passed"] is True


def test_parameters_fail_when_both_criteria_fail():
    rep = compare_parameters({"w": [1.0]}, {"w": [2.0]})
    assert rep["passed"] is False


def test_parameter_threshold_boundaries():
    assert compare_parameters({"w": [0.0]}, {"w": [1e-6]})["passed"] is True
    rep = compare_parameters({"w": [0.0]}, {"w": [1.01e-6]})
    assert rep["max_abs_parameter_difference"] > GATE_F_PARAM_MAX_ABS_TOL
    assert rep["passed"] is False


def test_parameter_key_mismatch_fails_closed():
    rep = compare_parameters({"w": [1.0]}, {"v": [1.0]})
    assert rep["passed"] is False
    assert rep["keys_match"] is False


def test_absent_parameter_evidence_emits_a_limitation_and_fails():
    rep = compare_parameters(None, None)
    assert rep["passed"] is False
    assert rep["limitation"]


# --- training-side logging -------------------------------------------------

def test_logger_emits_every_five_personal_updates():
    log = ArrTrainingLogger(beta=0.01, interval=5)
    for k in range(1, 61):
        log.record_personal(personal_update=k, total_optimizer_step=k,
                            sft_nll_sum=10.0, sft_loss_mean=1.0, kl_sum=2.0,
                            kl_mean=0.2, grad_norm=0.5, learning_rate=1e-4,
                            active_tokens=10, adapter_update_norm=0.1)
    assert [e["personal_update"] for e in log.entries] == list(range(5, 61, 5))


def test_log_entry_carries_every_required_field():
    log = ArrTrainingLogger(beta=0.01, interval=5)
    for k in range(1, 6):
        log.record_personal(personal_update=k, total_optimizer_step=k + 2,
                            sft_nll_sum=10.0, sft_loss_mean=1.0, kl_sum=2.0,
                            kl_mean=0.2, grad_norm=0.5, learning_rate=9e-5,
                            active_tokens=10, adapter_update_norm=0.1)
    e = log.entries[0]
    for field in ("personal_update", "total_optimizer_step", "sft_nll_sum",
                  "sft_loss_mean", "kl_sum", "kl_mean", "beta_kl",
                  "beta_kl_over_sft_ratio", "replay_loss_summary", "grad_norm",
                  "adapter_update_norm", "learning_rate", "cumulative_rho",
                  "nan_or_inf"):
        assert field in e


def test_ratio_is_computed_from_sums_not_means():
    log = ArrTrainingLogger(beta=0.5, interval=1)
    log.record_personal(personal_update=1, total_optimizer_step=1,
                        sft_nll_sum=100.0, sft_loss_mean=1.0, kl_sum=20.0,
                        kl_mean=0.2, grad_norm=0.1, learning_rate=1e-4,
                        active_tokens=100, adapter_update_norm=0.0)
    assert log.entries[0]["beta_kl_over_sft_ratio"] == pytest.approx(0.5 * 20.0 / 100.0)


def test_replay_summary_covers_only_the_window_since_the_prior_log():
    log = ArrTrainingLogger(beta=0.0, interval=2)
    log.record_replay(replay_group=1, loss=1.0, loss_bearing_tokens=100)
    log.record_personal(personal_update=1, total_optimizer_step=2, sft_nll_sum=1.0,
                        sft_loss_mean=1.0, kl_sum=0.0, kl_mean=0.0, grad_norm=0.1,
                        learning_rate=1e-4, active_tokens=1, adapter_update_norm=0.0)
    log.record_replay(replay_group=2, loss=3.0, loss_bearing_tokens=300)
    log.record_personal(personal_update=2, total_optimizer_step=4, sft_nll_sum=1.0,
                        sft_loss_mean=1.0, kl_sum=0.0, kl_mean=0.0, grad_norm=0.1,
                        learning_rate=1e-4, active_tokens=1, adapter_update_norm=0.0)
    summary = log.entries[0]["replay_loss_summary"]
    assert summary["groups"] == 2
    assert summary["loss_bearing_tokens"] == 400


def test_nan_is_flagged():
    log = ArrTrainingLogger(beta=0.0, interval=1)
    log.record_personal(personal_update=1, total_optimizer_step=1,
                        sft_nll_sum=float("nan"), sft_loss_mean=0.0, kl_sum=0.0,
                        kl_mean=0.0, grad_norm=0.1, learning_rate=1e-4,
                        active_tokens=1, adapter_update_norm=0.0)
    assert log.entries[0]["nan_or_inf"] is True


def test_logger_carries_no_holdout_or_outcome_fields():
    log = ArrTrainingLogger(beta=0.0, interval=1)
    log.record_personal(personal_update=1, total_optimizer_step=1, sft_nll_sum=1.0,
                        sft_loss_mean=1.0, kl_sum=0.0, kl_mean=0.0, grad_norm=0.1,
                        learning_rate=1e-4, active_tokens=1, adapter_update_norm=0.0)
    banned = {"fidelity", "style", "holdout", "score", "hard_failure", "immutable"}
    assert not (banned & set(log.entries[0]))


# --- plasticity evaluator --------------------------------------------------

def test_pooled_mean_is_token_weighted_not_example_mean():
    ev = PlasticityEvaluator()
    ev.add(nll_sum=10.0, active_tokens=100)
    ev.add(nll_sum=1.0, active_tokens=1)
    assert ev.pooled_mean() == pytest.approx(11.0 / 101.0)
    assert ev.pooled_mean() != pytest.approx(((10.0 / 100) + 1.0) / 2)


def test_evaluator_totals_are_exact():
    ev = PlasticityEvaluator()
    for _ in range(3):
        ev.add(nll_sum=2.5, active_tokens=5)
    assert ev.total_nll == pytest.approx(7.5)
    assert ev.total_tokens == 15


def test_evaluator_rejects_an_empty_partition():
    with pytest.raises(ValueError):
        PlasticityEvaluator().pooled_mean()


def test_retention_and_threshold_boundary():
    assert plasticity_from_pooled(3.0, 2.0, 2.5)["retention"] == pytest.approx(0.5)
    assert plasticity_from_pooled(3.0, 2.0, 2.5)["plasticity_retained"] is True
    assert plasticity_from_pooled(3.0, 2.0, 2.51)["plasticity_retained"] is False


def test_negative_task_gain_fails_regardless_of_retention():
    out = plasticity_from_pooled(3.0, 2.0, 3.1)
    assert out["GA"] < 0
    assert out["plasticity_retained"] is False


def test_non_positive_gv_is_invalid():
    with pytest.raises(ValueError, match="GV"):
        plasticity_from_pooled(3.0, 3.0, 2.0)
    with pytest.raises(ValueError, match="GV"):
        plasticity_from_pooled(3.0, 3.5, 2.0)


def test_artifact_schema_is_complete_and_authenticated(tmp_path):
    ev = PlasticityEvaluator()
    ev.add(nll_sum=10.0, active_tokens=10)
    art = ev.artifact(role="L0", dataset_sha256="ab" * 32,
                      evaluator_sha256="cd" * 32)
    for field in ("role", "total_nll", "total_tokens", "pooled_token_weighted_mean",
                  "dataset_sha256", "evaluator_sha256", "aggregation"):
        assert field in art
    assert art["aggregation"] == "pooled_token_weighted"


def test_artifact_requires_authentication_digests():
    ev = PlasticityEvaluator()
    ev.add(nll_sum=1.0, active_tokens=1)
    with pytest.raises(ValueError, match="sha256"):
        ev.artifact(role="L0", dataset_sha256=None, evaluator_sha256="cd" * 32)
