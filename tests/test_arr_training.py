"""Tests for the ARR planning core. Synthetic fakes only.

No torch, no Qwen weights, no GPU, no corpus text. Everything here exercises the
schedule, token accounting, normalization, metric accumulation and outcome
classification that the posthoc_arr draft protocol specifies.
"""

from __future__ import annotations

import pytest

from authorship_shift.arr_training import (
    BLOCK_LEN,
    N_PERSONAL_UPDATES,
    N_REPLAY_GAPS,
    REPLAY_MICROBATCHES_PER_STEP,
    RHO_BAND,
    RKL_WINDOWS,
    RKLAccumulator,
    allocate_final_group,
    bresenham_replay_placement,
    build_optimizer_timeline,
    checkpoint_plan,
    classify_outcome,
    kl_component_band,
    personal_lr,
    plan_replay,
    plasticity_retained,
    plasticity_retention,
    pooled_token_weighted_nll,
    replay_group_loss,
    rho_tokens,
    verify_replay_plan,
)

CAP = BLOCK_LEN - 1  # loss-bearing targets in one full block after the causal shift


# --- personal LR schedule --------------------------------------------------

def test_all_60_personal_lr_values_match_frozen_vanilla():
    expected = [1e-4 * (1.0 - (k - 1) / 60.0) for k in range(1, 61)]
    assert [personal_lr(k) for k in range(1, 61)] == expected


@pytest.mark.parametrize("step,logged", [
    (5, 9.333e-05), (10, 8.5e-05), (15, 7.667e-05), (20, 6.833e-05),
    (25, 6e-05), (30, 5.167e-05), (35, 4.333e-05), (40, 3.5e-05),
    (45, 2.667e-05), (50, 1.833e-05), (55, 1e-05), (60, 1.667e-06),
])
def test_personal_lr_reproduces_authenticated_d_control_log(step, logged):
    assert personal_lr(step) == pytest.approx(logged, rel=5e-4)


@pytest.mark.parametrize("k", [0, 61, -1])
def test_personal_lr_rejects_out_of_range(k):
    with pytest.raises(ValueError):
        personal_lr(k)


# --- Bresenham placement ---------------------------------------------------

def test_placement_uses_59_internal_gaps_and_is_deterministic():
    a = bresenham_replay_placement(47)
    b = bresenham_replay_placement(47)
    assert a == b
    assert len(a) == N_REPLAY_GAPS == 59
    assert sum(a) == 47


@pytest.mark.parametrize("n", [0, 1, 47, 59, 60, 118, 200])
def test_placement_is_even_to_within_one_and_conserves_count(n):
    p = bresenham_replay_placement(n)
    assert sum(p) == n
    assert max(p) - min(p) <= 1


# --- m09: final-group residual allocation ----------------------------------

def test_final_group_splits_residual_evenly_across_two_microbatches():
    assert allocate_final_group(10, CAP) == (5, 5)
    assert allocate_final_group(11, CAP) == (6, 5)


def test_final_group_microbatches_are_both_nonempty():
    a, b = allocate_final_group(2, CAP)
    assert a == 1 and b == 1


def test_final_group_rejects_residual_of_one_as_inadmissible():
    with pytest.raises(ValueError):
        allocate_final_group(1, CAP)


def test_final_group_rejects_residual_exceeding_two_blocks():
    with pytest.raises(ValueError):
        allocate_final_group(2 * CAP + 1, CAP)


# --- replay planning + m10 arithmetic check --------------------------------

def test_plan_lands_inside_the_frozen_rho_band():
    plan = plan_replay(personal_tokens=34_000)
    lo, hi = RHO_BAND
    assert lo <= plan.realized_rho <= hi
    assert plan.realized_rho == pytest.approx(1.0, abs=0.02)


def test_plan_every_group_has_exactly_two_nonempty_microbatches():
    plan = plan_replay(personal_tokens=34_000)
    assert plan.groups, "plan must emit at least one replay group"
    for a, b in plan.groups:
        assert a > 0 and b > 0
        assert a + b <= 2 * CAP


def test_plan_group_tokens_sum_to_realized_total():
    plan = plan_replay(personal_tokens=34_000)
    assert sum(a + b for a, b in plan.groups) == plan.replay_tokens


@pytest.mark.parametrize("personal", [12_345, 20_000, 33_333, 34_000, 41_111, 50_000])
def test_plan_is_in_band_across_realistic_personal_totals(personal):
    plan = plan_replay(personal_tokens=personal)
    lo, hi = RHO_BAND
    assert lo <= plan.realized_rho <= hi
    report = verify_replay_plan(plan)
    assert report["in_band"] is True
    assert report["all_microbatches_nonempty"] is True


def test_verify_replay_plan_rejects_an_out_of_band_plan():
    good = plan_replay(personal_tokens=34_000)
    broken = good.replace_groups(good.groups[:-3])  # drop exposure, rho falls out of band
    report = verify_replay_plan(broken, raise_on_fail=False)
    assert report["in_band"] is False
    with pytest.raises(ValueError):
        verify_replay_plan(broken)


def test_rho_tokens_is_exact():
    assert rho_tokens(1000, 1000) == 1.0
    assert rho_tokens(510, 1020) == 0.5
    with pytest.raises(ValueError):
        rho_tokens(10, 0)


def test_rho_zero_yields_no_replay_groups():
    plan = plan_replay(personal_tokens=34_000, target_rho=0.0)
    assert plan.groups == []
    assert plan.replay_tokens == 0
    assert plan.realized_rho == 0.0


# --- normalization (m09) ---------------------------------------------------

def test_replay_uses_fixed_denominator_so_shortening_does_not_reweight():
    nominal = REPLAY_MICROBATCHES_PER_STEP * CAP
    full = replay_group_loss(nll_sum=1022.0, nominal_capacity=nominal)
    half = replay_group_loss(nll_sum=511.0, nominal_capacity=nominal)
    # halving exposure must halve the contribution, not preserve it
    assert half == pytest.approx(full / 2.0)


def test_replay_per_token_weight_is_constant_across_groups():
    nominal = REPLAY_MICROBATCHES_PER_STEP * CAP
    per_token_full = replay_group_loss(1022.0, nominal) / 1022.0
    per_token_short = replay_group_loss(511.0, nominal) / 511.0
    assert per_token_full == pytest.approx(per_token_short)


# --- optimizer timeline ----------------------------------------------------

def test_timeline_never_places_replay_after_final_personal_update():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    assert tl[-1].step_type == "PERSONAL"
    assert tl[-1].personal_update == N_PERSONAL_UPDATES


def test_timeline_never_places_replay_before_first_personal_update():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    assert tl[0].step_type == "PERSONAL" and tl[0].personal_update == 1


def test_timeline_has_no_mixed_personal_replay_group():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    for row in tl:
        assert (row.personal_update is None) != (row.replay_group is None)


def test_timeline_replay_lr_is_inherited_from_enclosing_gap():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    for row in tl:
        if row.step_type == "REPLAY":
            assert row.learning_rate == personal_lr(row.gap)


def test_timeline_personal_lr_values_are_exactly_vanilla():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    seen = [(r.personal_update, r.learning_rate) for r in tl if r.step_type == "PERSONAL"]
    assert seen == [(k, personal_lr(k)) for k in range(1, 61)]


def test_timeline_is_uniquely_determined_by_its_inputs():
    p = bresenham_replay_placement(47)
    a = build_optimizer_timeline(p, [100] * 60, [1022] * 47)
    b = build_optimizer_timeline(p, [100] * 60, [1022] * 47)
    assert [r.as_row() for r in a] == [r.as_row() for r in b]


def test_timeline_rejects_wrong_gap_count():
    with pytest.raises(ValueError):
        build_optimizer_timeline([1] * 60, [100] * 60, [1022] * 60)


def test_rho_zero_timeline_equals_vanilla_timeline():
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [100] * 60, [])
    assert len(tl) == 60
    assert all(r.step_type == "PERSONAL" for r in tl)
    assert [r.learning_rate for r in tl] == [personal_lr(k) for k in range(1, 61)]


# --- checkpoints -----------------------------------------------------------

def test_checkpoints_carry_both_counters():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    plan = checkpoint_plan(tl)
    assert set(plan) == {30, 60}
    for pu, ck in plan.items():
        assert ck["personal_update"] == pu
        assert isinstance(ck["total_optimizer_step"], int)


def test_checkpoint_30_lands_after_its_gap_replay_and_60_is_final_step():
    tl = build_optimizer_timeline(bresenham_replay_placement(47), [100] * 60, [1022] * 47)
    plan = checkpoint_plan(tl)
    assert plan[60]["total_optimizer_step"] == len(tl)
    idx = plan[30]["total_optimizer_step"]
    following = [r for r in tl if r.total_optimizer_step > idx]
    assert following[0].step_type == "PERSONAL" and following[0].personal_update == 31


# --- R_KL accumulation -----------------------------------------------------

def test_rkl_is_ratio_of_sums_not_mean_of_ratios():
    acc = RKLAccumulator(beta=0.01)
    acc.add(personal_update=1, kl_sum=2.0, sft_nll_sum=10.0)
    acc.add(personal_update=2, kl_sum=8.0, sft_nll_sum=10.0)
    # ratio of sums = .01*10/20 = .005 ; mean of per-step ratios = .01*(0.2+0.8)/2 = .005
    # use asymmetric token counts so the two differ
    acc2 = RKLAccumulator(beta=0.01)
    acc2.add(personal_update=1, kl_sum=1.0, sft_nll_sum=1.0)
    acc2.add(personal_update=2, kl_sum=1.0, sft_nll_sum=99.0)
    assert acc2.r_kl("FULL") == pytest.approx(0.01 * 2.0 / 100.0)
    mean_of_ratios = 0.01 * ((1.0 / 1.0) + (1.0 / 99.0)) / 2
    assert acc2.r_kl("FULL") != pytest.approx(mean_of_ratios)


def test_rkl_windows_are_frozen_and_partition_the_run():
    assert RKL_WINDOWS["EARLY"] == (1, 20)
    assert RKL_WINDOWS["MIDDLE"] == (21, 40)
    assert RKL_WINDOWS["LATE"] == (41, 60)
    assert RKL_WINDOWS["FULL"] == (1, 60)


def test_rkl_assigns_updates_to_the_correct_window():
    acc = RKLAccumulator(beta=1.0)
    for k in range(1, 61):
        acc.add(personal_update=k, kl_sum=1.0, sft_nll_sum=1.0)
    assert acc.token_counts("EARLY") == 20
    assert acc.token_counts("MIDDLE") == 20
    assert acc.token_counts("LATE") == 20
    assert acc.token_counts("FULL") == 60


def test_rkl_rejects_replay_contributions():
    acc = RKLAccumulator(beta=0.01)
    with pytest.raises(ValueError):
        acc.add(personal_update=None, kl_sum=1.0, sft_nll_sum=1.0)


@pytest.mark.parametrize("value,band", [
    (0.0, "KL_MECHANICALLY_WEAK"),
    (0.00999, "KL_MECHANICALLY_WEAK"),
    (0.01, "KL_PLAUSIBLE_RANGE"),
    (0.50, "KL_PLAUSIBLE_RANGE"),
    (0.5001, "KL_MECHANICALLY_DOMINANT"),
])
def test_kl_component_band_boundaries(value, band):
    assert kl_component_band(value) == band


# --- plasticity ------------------------------------------------------------

def test_pooled_nll_is_token_weighted_not_example_mean():
    sums = [10.0, 1.0]
    counts = [100, 1]
    assert pooled_token_weighted_nll(sums, counts) == pytest.approx(11.0 / 101.0)
    example_mean = ((10.0 / 100) + (1.0 / 1)) / 2
    assert pooled_token_weighted_nll(sums, counts) != pytest.approx(example_mean)


def test_plasticity_retention_and_threshold():
    assert plasticity_retention(3.0, 2.0, 2.4) == pytest.approx(0.6)
    assert plasticity_retained(3.0, 2.0, 2.4) is True
    assert plasticity_retained(3.0, 2.0, 2.6) is False   # retention 0.4
    assert plasticity_retained(3.0, 2.0, 3.1) is False   # GA < 0


def test_plasticity_raises_when_vanilla_gain_is_not_positive():
    with pytest.raises(ValueError):
        plasticity_retention(3.0, 3.0, 2.5)
    with pytest.raises(ValueError):
        plasticity_retention(3.0, 3.5, 2.5)


# --- binding outcome classification ---------------------------------------

def test_protocol_invalid_short_circuits_everything():
    assert classify_outcome(protocol_valid=False) == "PROTOCOL_INVALID"


def test_over_regularized_requires_valid_protocol_and_lost_plasticity():
    got = classify_outcome(True, l0=3.0, lv=2.0, la=2.6, delta_050=5.0, delta_100=5.0)
    assert got == "UNINFORMATIVE NULL - OVER-REGULARIZED"


@pytest.mark.parametrize("d50,d100,expected", [
    (0.2, 0.1, "POSITIVE SIGNAL"),
    (-0.2, -0.1, "INFORMATIVE NEGATIVE"),
    (0.0, 0.0, "INFORMATIVE NEGATIVE"),
    (0.2, -0.1, "AMBIGUOUS"),
    (-0.2, 0.1, "AMBIGUOUS"),
    (0.2, 0.0, "AMBIGUOUS"),
])
def test_primary_endpoint_classification_boundaries(d50, d100, expected):
    assert classify_outcome(True, 3.0, 2.0, 2.4, d50, d100) == expected


def test_retired_classes_are_unreachable():
    for a in (-1.0, -0.0, 0.0, 1.0):
        for b in (-1.0, -0.0, 0.0, 1.0):
            got = classify_outcome(True, 3.0, 2.0, 2.4, a, b)
            assert "UNDER-REGULARIZED" not in got
            assert "REPLAY MISMATCH" not in got
