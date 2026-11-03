"""Tests for the executable ARR training loop.

These prove the executor actually *trains*: it consumes both microbatches of every
accumulation group, backpropagates a differentiable loss under the frozen
normalization, clips once immediately before stepping, applies each timeline row's
learning rate, steps and zeroes the optimizer exactly once per pure accumulation
group, keeps personal and replay groups separate, writes checkpoints at the two
specified boundaries, and emits real consumption traces sourced from the dataloader.

No torch: the model, optimizer, clip function and checkpoint writer are injected
seams. A tiny numeric autograd double lets the tests verify that gradients genuinely
flow through the normalization and that the learning rate is genuinely applied -- a
loop that computes losses and discards them fails these.

B03 is resolved: personal accumulation is TOKEN_WEIGHTED_OVER_GROUP, matching
transformers v5.15.1 ForCausalLMLoss with a shared num_items_in_batch. The model
therefore returns per-microbatch NLL **sums**, not means.
"""

from __future__ import annotations

import pytest

from authorship_shift.arr_executor import (
    FROZEN_MAX_GRAD_NORM,
    PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION,
    AccumulationNormalization,
    ArrExecutor,
    PersonalMicrobatch,
    ReplayMicrobatch,
)
from authorship_shift.arr_training import (
    GRAD_ACCUM,
    N_PERSONAL_UPDATES,
    N_REPLAY_GAPS,
    REPLAY_MICROBATCHES_PER_STEP,
    bresenham_replay_placement,
    build_optimizer_timeline,
    personal_lr,
)

NOMINAL = REPLAY_MICROBATCHES_PER_STEP * 511
BOUND = PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION


class FakeParam:
    def __init__(self, value: float = 0.0):
        self.value = value
        self.grad = 0.0


class FakeLoss:
    """Carries a value and d(value)/d(param) so backward() is verifiable."""

    def __init__(self, value: float, param: FakeParam, dvalue: float):
        self.value = value
        self.param = param
        self.dvalue = dvalue

    def __truediv__(self, k: float) -> "FakeLoss":
        return FakeLoss(self.value / k, self.param, self.dvalue / k)

    def __mul__(self, k: float) -> "FakeLoss":
        return FakeLoss(self.value * k, self.param, self.dvalue * k)

    __rmul__ = __mul__

    def __add__(self, other: "FakeLoss") -> "FakeLoss":
        return FakeLoss(self.value + other.value, self.param, self.dvalue + other.dvalue)

    def backward(self) -> None:
        self.param.grad += self.dvalue


class FakeOptimizer:
    def __init__(self, param: FakeParam):
        self.param = param
        self.param_groups = [{"lr": None}]
        self.calls: list[str] = []

    def step(self) -> None:
        self.calls.append("step")
        lr = self.param_groups[0]["lr"]
        assert lr is not None, "learning rate must be set before optimizer.step()"
        self.param.value -= lr * self.param.grad

    def zero_grad(self) -> None:
        self.calls.append("zero_grad")
        self.param.grad = 0.0


class FakeClip:
    """Mirrors torch.nn.utils.clip_grad_norm_: clips in place, returns pre-clip norm."""

    def __init__(self, param: FakeParam, optimizer: FakeOptimizer,
                 max_norm: float = FROZEN_MAX_GRAD_NORM):
        self.param = param
        self.optimizer = optimizer
        self.max_norm = max_norm
        self.calls: list[float] = []

    def __call__(self) -> float:
        self.optimizer.calls.append("clip")
        pre = abs(self.param.grad)
        self.calls.append(pre)
        if pre > self.max_norm:
            self.param.grad *= self.max_norm / pre
        return pre


class FakeModel:
    """Returns per-microbatch NLL SUMS, as ForCausalLMLoss consumes them."""

    def __init__(self, param: FakeParam, personal_specs=None,
                 replay_nll: float = 1022.0, replay_d: float = 5.0):
        self.param = param
        # (nll_sum_value, d_nll_sum/d_param, loss_bearing_tokens) per microbatch
        self.personal_specs = personal_specs or [(200.0, 3.0, 100), (600.0, 9.0, 300)]
        self.replay_nll = replay_nll
        self.replay_d = replay_d
        self.reference_calls = 0
        self.personal_calls = 0
        self.replay_calls = 0
        self._peeked = 0

    def active_token_count(self, mb):
        idx = (self.personal_calls + self._peeked) % len(self.personal_specs)
        self._peeked += 1
        return self.personal_specs[idx][2]

    def personal_components(self, mb, beta):
        from authorship_shift.arr_personal_loss import PersonalLossComponents
        value, d, tokens = self.personal_specs[self.personal_calls % len(self.personal_specs)]
        self.personal_calls += 1
        self._peeked = max(0, self._peeked - 1)
        if beta:
            self.reference_calls += 1
        kl = FakeLoss(1.0, self.param, 1.0) if beta else FakeLoss(0.0, self.param, 0.0)
        return PersonalLossComponents(
            sft_nll_token_sum=FakeLoss(value, self.param, d),
            sft_loss_mean=value / tokens,
            kl_token_sum=kl,
            kl_token_mean=float(kl.value) / tokens,
            active_completion_tokens=tokens)

    def replay_components(self, mb: ReplayMicrobatch, hooks=None):
        self.replay_calls += 1
        return FakeLoss(self.replay_nll, self.param, self.replay_d), mb.loss_bearing_tokens


class FakeCheckpointWriter:
    def __init__(self):
        self.written: list[dict] = []

    def write(self, **kwargs) -> None:
        self.written.append(kwargs)


class RecordingPersonalSource:
    def __init__(self, n_examples: int = 60, epochs: int = 2):
        self.emitted: list[PersonalMicrobatch] = []
        self._queue = []
        for epoch in range(1, epochs + 1):
            for pos in range(n_examples):
                self._queue.append(PersonalMicrobatch(
                    unit_or_source_id="unit-%02d" % pos, epoch=epoch,
                    within_epoch_position=pos))
        self.rng_draws = 0

    def next_microbatch(self) -> PersonalMicrobatch:
        mb = self._queue.pop(0)
        self.emitted.append(mb)
        self.rng_draws += 1
        return mb


class ReplaySource:
    def __init__(self, plan_tokens):
        self._per_group = list(plan_tokens)
        self.rng_draws = 0
        self.group_index = -1
        self._micro = 0

    def next_microbatch(self) -> ReplayMicrobatch:
        if self._micro == 0:
            self.group_index += 1
        total = self._per_group[self.group_index]
        a = (total + 1) // 2
        tokens = a if self._micro == 0 else total - a
        self._micro = (self._micro + 1) % REPLAY_MICROBATCHES_PER_STEP
        self.rng_draws += 1
        return ReplayMicrobatch(block_ids=("b1", "b2"), loss_bearing_tokens=tokens,
                                nominal_capacity=NOMINAL)


def make(beta=0.0, n_replay=0, group_tokens=None, norm=BOUND,
         personal_specs=None, clip=True, max_norm=FROZEN_MAX_GRAD_NORM):
    param = FakeParam()
    placement = bresenham_replay_placement(n_replay)
    tokens = group_tokens if group_tokens is not None else [1022] * n_replay
    tl = build_optimizer_timeline(placement, [100] * 60, tokens)
    model = FakeModel(param, personal_specs=personal_specs)
    opt = FakeOptimizer(param)
    clip_fn = FakeClip(param, opt, max_norm) if clip else None
    ck = FakeCheckpointWriter()
    ex = ArrExecutor(
        model=model, optimizer=opt, timeline=tl, beta=beta,
        personal_source=RecordingPersonalSource(),
        replay_source=ReplaySource(tokens),
        checkpoint_writer=ck,
        accumulation_normalization=norm,
        clip_grad_fn=clip_fn,
        max_grad_norm=max_norm,
    )
    return ex, param, model, opt, ck, clip_fn


# --- B03: token-weighted accumulation --------------------------------------

def test_protocol_binds_token_weighted_accumulation():
    assert PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION is (
        AccumulationNormalization.TOKEN_WEIGHTED_OVER_GROUP)


def test_personal_gradient_is_nll_sums_over_shared_token_total():
    """d = (3 + 9) / (100 + 300), not the mean of per-microbatch means."""

    param = FakeParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [100] * 60, [])
    model = FakeModel(param, personal_specs=[(200.0, 3.0, 100), (600.0, 9.0, 300)])
    opt = FakeOptimizer(param)
    ex = ArrExecutor(model=model, optimizer=opt, timeline=tl[:1], beta=0.0,
                     personal_source=RecordingPersonalSource(),
                     replay_source=ReplaySource([]),
                     checkpoint_writer=FakeCheckpointWriter(),
                     accumulation_normalization=BOUND,
                     clip_grad_fn=None)
    ex.run()
    expected_grad = (3.0 + 9.0) / (100 + 300)
    assert param.value == pytest.approx(-personal_lr(1) * expected_grad)


def test_accelerator_backward_replaces_raw_loss_backward():
    """When an accelerator is supplied, raw loss.backward must not be used."""

    class RecordingAccelerator:
        def __init__(self):
            self.backward_calls = 0

        def backward(self, loss):
            self.backward_calls += 1
            loss.backward()

    param = FakeParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [100] * 60, [])
    acc = RecordingAccelerator()
    ex = ArrExecutor(model=FakeModel(param), optimizer=FakeOptimizer(param),
                     timeline=tl[:3], beta=0.0,
                     personal_source=RecordingPersonalSource(),
                     replay_source=ReplaySource([]),
                     accumulation_normalization=BOUND, clip_grad_fn=None,
                     accelerator=acc)
    ex.run()
    assert acc.backward_calls == 3 * GRAD_ACCUM
    assert ex.backward_calls == acc.backward_calls


def test_a_skipped_optimizer_step_aborts_the_run():
    class SkippingOptimizer(FakeOptimizer):
        step_was_skipped = True

    param = FakeParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [100] * 60, [])
    ex = ArrExecutor(model=FakeModel(param), optimizer=SkippingOptimizer(param),
                     timeline=tl[:1], beta=0.0,
                     personal_source=RecordingPersonalSource(),
                     replay_source=ReplaySource([]),
                     accumulation_normalization=BOUND, clip_grad_fn=None)
    with pytest.raises(ValueError, match="skipped"):
        ex.run()


def test_the_superseded_mean_of_means_rule_cannot_be_executed():
    """B03 bound token-weighting; the old reading is nameable but not runnable."""

    with pytest.raises(ValueError, match="superseded"):
        make(norm=AccumulationNormalization.MEAN_OF_MICROBATCH_MEANS)


def test_equal_token_counts_reduce_to_the_shared_denominator():
    param = FakeParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [100] * 60, [])
    model = FakeModel(param, personal_specs=[(200.0, 4.0, 100), (200.0, 6.0, 100)])
    opt = FakeOptimizer(param)
    ex = ArrExecutor(model=model, optimizer=opt, timeline=tl[:1], beta=0.0,
                     personal_source=RecordingPersonalSource(),
                     replay_source=ReplaySource([]),
                     checkpoint_writer=FakeCheckpointWriter(),
                     accumulation_normalization=BOUND, clip_grad_fn=None)
    ex.run()
    assert param.value == pytest.approx(-personal_lr(1) * (4.0 + 6.0) / 200)


def test_accumulation_normalization_must_be_stated_explicitly():
    param = FakeParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [100] * 60, [])
    with pytest.raises(TypeError):
        ArrExecutor(model=FakeModel(param), optimizer=FakeOptimizer(param),
                    timeline=tl, beta=0.0,
                    personal_source=RecordingPersonalSource(),
                    replay_source=ReplaySource([]),
                    checkpoint_writer=FakeCheckpointWriter())


# --- B04: clipping ---------------------------------------------------------

def test_frozen_max_grad_norm_is_one():
    assert FROZEN_MAX_GRAD_NORM == 1.0


def test_clip_runs_once_per_optimizer_step():
    ex, _p, _m, opt, _c, clip = make(n_replay=5)
    ex.run()
    assert len(clip.calls) == len(ex.timeline)
    assert opt.calls.count("clip") == opt.calls.count("step")


def test_clip_happens_immediately_before_step_after_both_microbatches():
    ex, _p, _m, opt, _c, _cl = make(n_replay=3)
    ex.run()
    for i, call in enumerate(opt.calls):
        if call == "step":
            assert opt.calls[i - 1] == "clip"
            assert opt.calls[i - 2] == "zero_grad"


def test_clipping_applies_identically_to_personal_and_replay():
    ex, _p, _m, _o, _c, _cl = make(n_replay=4)
    ex.run()
    norms = {g["type"]: g["clip_max_grad_norm"] for g in ex.group_log}
    assert norms["PERSONAL"] == norms["REPLAY"] == FROZEN_MAX_GRAD_NORM


def test_pre_clip_norm_is_recorded_for_every_step():
    ex, _p, _m, _o, _c, _cl = make(n_replay=4)
    ex.run()
    assert all(g["pre_clip_grad_norm"] is not None for g in ex.group_log)
    assert len(ex.group_log) == len(ex.timeline)


def test_clipping_actually_bounds_a_large_gradient():
    # NLL sums with huge derivative over few tokens -> grad well above 1.0
    ex, param, _m, _o, _c, clip = make(
        personal_specs=[(10.0, 5000.0, 1), (10.0, 5000.0, 1)])
    ex.run()
    assert max(clip.calls) > FROZEN_MAX_GRAD_NORM
    # after clipping the applied update per step is bounded by lr * max_norm
    assert abs(ex.group_log[0]["post_clip_grad_norm"]) == pytest.approx(FROZEN_MAX_GRAD_NORM)


# --- microbatch consumption ------------------------------------------------

def test_personal_update_consumes_exactly_two_microbatches():
    ex, _p, model, _o, _c, _cl = make()
    ex.run()
    assert model.personal_calls == N_PERSONAL_UPDATES * GRAD_ACCUM == 120


def test_replay_group_consumes_exactly_two_microbatches():
    ex, _p, model, _o, _c, _cl = make(n_replay=5)
    ex.run()
    assert model.replay_calls == 5 * REPLAY_MICROBATCHES_PER_STEP == 10


def test_every_microbatch_loss_is_backpropagated():
    ex, _p, _m, _o, _c, _cl = make(n_replay=5)
    ex.run()
    assert ex.backward_calls == 120 + 10


def test_scheduler_advances_exactly_once_per_personal_update():
    ex, _p, _m, _o, _c, _cl = make(n_replay=47)
    ex.run()
    assert ex.personal_scheduler_steps == N_PERSONAL_UPDATES == 60


def test_replay_never_advances_the_scheduler():
    with_replay, _p, _m, _o, _c, _cl = make(n_replay=47)
    with_replay.run()
    without, _p2, _m2, _o2, _c2, _cl2 = make(n_replay=0)
    without.run()
    assert with_replay.personal_scheduler_steps == without.personal_scheduler_steps == 60


def test_loss_is_not_computed_and_discarded():
    ex, param, _m, _o, _c, _cl = make()
    ex.run()
    assert param.value != 0.0


# --- optimizer stepping ----------------------------------------------------

def test_optimizer_steps_once_per_timeline_row():
    ex, _p, _m, opt, _c, _cl = make(n_replay=7)
    ex.run()
    assert opt.calls.count("step") == len(ex.timeline)


def test_optimizer_is_zeroed_around_every_step():
    ex, _p, _m, opt, _c, _cl = make(n_replay=3)
    ex.run()
    steps = opt.calls.count("step")
    assert opt.calls.count("zero_grad") == 2 * steps


def test_no_step_occurs_before_both_microbatches_are_consumed():
    ex, _p, _m, _o, _c, _cl = make(n_replay=2)
    ex.run()
    for group in ex.group_log:
        assert group["microbatches"] == 2


# --- learning rate ---------------------------------------------------------

def test_personal_update_applies_the_exact_vanilla_learning_rate():
    ex, _p, _m, _o, _c, _cl = make()
    ex.run()
    applied = [g["learning_rate"] for g in ex.group_log if g["type"] == "PERSONAL"]
    assert applied == [personal_lr(k) for k in range(1, 61)]


def test_replay_step_inherits_its_gap_learning_rate():
    ex, _p, _m, _o, _c, _cl = make(n_replay=9)
    ex.run()
    for g in ex.group_log:
        if g["type"] == "REPLAY":
            assert g["learning_rate"] == personal_lr(g["gap"])


def test_replay_steps_do_not_advance_the_personal_lr_schedule():
    with_replay, _p, _m, _o, _c, _cl = make(n_replay=47)
    with_replay.run()
    without, _p2, _m2, _o2, _c2, _cl2 = make(n_replay=0)
    without.run()
    a = [g["learning_rate"] for g in with_replay.group_log if g["type"] == "PERSONAL"]
    b = [g["learning_rate"] for g in without.group_log if g["type"] == "PERSONAL"]
    assert a == b


# --- group separation ------------------------------------------------------

def test_personal_and_replay_never_share_an_accumulation_group():
    ex, _p, _m, _o, _c, _cl = make(n_replay=11)
    ex.run()
    for g in ex.group_log:
        assert g["type"] in ("PERSONAL", "REPLAY")
        assert not (g["personal_microbatches"] and g["replay_microbatches"])


# --- beta = 0 --------------------------------------------------------------

def test_beta_zero_never_calls_the_reference_forward():
    ex, _p, model, _o, _c, _cl = make(beta=0.0)
    ex.run()
    assert model.reference_calls == 0
    assert ex.reference_forward_call_count == 0


def test_positive_beta_calls_reference_once_per_personal_microbatch():
    ex, _p, model, _o, _c, _cl = make(beta=0.01)
    ex.run()
    assert model.reference_calls == 120
    assert ex.reference_forward_call_count == 120


def test_beta_zero_rho_zero_is_pure_vanilla_shape():
    ex, _p, _m, _o, _c, _cl = make(beta=0.0, n_replay=0)
    ex.run()
    rep = ex.equivalence_report()
    assert rep["reference_forward_call_count"] == 0
    assert rep["replay_microbatch_call_count"] == 0
    assert rep["personal_optimizer_updates"] == 60
    assert rep["total_optimizer_steps"] == 60
    assert rep["personal_consumption_rows"] == 120
    assert rep["accumulation_normalization"] == BOUND.value
    assert rep["max_grad_norm"] == FROZEN_MAX_GRAD_NORM
    assert rep["is_vanilla_equivalent_shape"] is True


# --- RNG isolation ---------------------------------------------------------

def test_replay_consumption_does_not_draw_from_the_personal_source():
    ex, _p, _m, _o, _c, _cl = make(n_replay=13)
    ex.run()
    assert ex.personal_source.rng_draws == 120
    assert ex.replay_source.rng_draws == 13 * REPLAY_MICROBATCHES_PER_STEP


# --- plan validation -------------------------------------------------------

def test_executed_replay_tokens_are_validated_against_the_frozen_plan():
    ex, _p, _m, _o, _c, _cl = make(n_replay=3, group_tokens=[1022, 1022, 1022])
    ex.replay_source = ReplaySource([1022, 1022, 900])
    with pytest.raises(ValueError, match="frozen plan"):
        ex.run()


# --- checkpoints -----------------------------------------------------------

def test_checkpoints_written_at_both_boundaries_with_dual_counters():
    ex, _p, _m, _o, ck, _cl = make(n_replay=47)
    ex.run()
    assert [w["personal_update"] for w in ck.written] == [30, 60]
    for w in ck.written:
        assert isinstance(w["total_optimizer_step"], int)


def test_checkpoint_60_is_final_step_and_30_precedes_update_31():
    ex, _p, _m, _o, ck, _cl = make(n_replay=47)
    ex.run()
    by_pu = {w["personal_update"]: w for w in ck.written}
    assert by_pu[60]["total_optimizer_step"] == len(ex.timeline)
    idx = by_pu[30]["total_optimizer_step"]
    after = [r for r in ex.timeline if r.total_optimizer_step > idx]
    assert after[0].step_type == "PERSONAL" and after[0].personal_update == 31


# --- trace -----------------------------------------------------------------

def test_trace_is_sourced_from_the_dataloader_not_synthesised():
    ex, _p, _m, _o, _c, _cl = make()
    ex.run()
    emitted = [mb.unit_or_source_id for mb in ex.personal_source.emitted]
    assert [r["unit_or_source_id"] for r in ex.personal_consumption_trace] == emitted


def test_trace_carries_all_six_columns_and_both_epochs():
    ex, _p, _m, _o, _c, _cl = make()
    ex.run()
    cols = {"epoch", "within_epoch_position", "unit_or_source_id",
            "microbatch_index", "accumulation_group_index",
            "personal_optimizer_update_index"}
    for row in ex.personal_consumption_trace:
        assert cols <= set(row)
    assert {r["epoch"] for r in ex.personal_consumption_trace} == {1, 2}
    assert len(ex.personal_consumption_trace) == 120
