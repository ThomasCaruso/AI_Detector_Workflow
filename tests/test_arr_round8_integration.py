"""Round-8 regressions: the modules must be WIRED, not merely present.

Round 7 built standalone modules that looked correct and never connected them to
the real entry point, and its Trainer fakes encoded signatures contradicting the
pinned source. These tests drive the integration surface, so a module that exists
but is bypassed fails here.

Pinned signatures taken as authoritative from:
  transformers v5.15.1 src/transformers/trainer.py
    Trainer._prepare_for_training(...) -> (prepared_model, prepared_train_dataloader)
    Trainer._clip_grad_norm(self, model)   # one model arg; reads args.max_grad_norm
"""

from __future__ import annotations

import json

import pytest

from authorship_shift.arr_executor import ArrExecutor, PersonalMicrobatch
from authorship_shift.arr_gatef import (
    ARR_ZERO_EXECUTION_PATH,
    GATE_F_LOSS_ABS_TOL,
    GATE_F_SCHEMA_VERSION,
    GATE_F_STRUCTURAL_FIELDS,
    REQUIRED_SEED_FIELDS,
    VANILLA_EXECUTION_PATH,
    GateFEvidence,
    build_gate_f_report,
    compare_losses,
    validate_gate_f_report,
)
from authorship_shift.arr_plasticity import (
    PlasticityEvaluator,
    evaluate_partition,
)
from authorship_shift.arr_trainer_integration import (
    TRACE_KEY,
    PinnedRuntimeHooks,
    RuntimeModeError,
    TracingCollator,
    assert_trace_safe_dataloader_config,
    prepare_pinned_runtime,
)
from authorship_shift.arr_torch_runtime import VanillaPersonalSource
from authorship_shift.arr_training import (
    N_REPLAY_GAPS,
    bresenham_replay_placement,
    build_optimizer_timeline,
    personal_lr,
)


# ===========================================================================
# 1. EXACT PINNED SIGNATURES
# ===========================================================================

class SentinelModel:
    def __init__(self, tag):
        self.tag = tag
        self.zero_grad_calls = 0

    def zero_grad(self, set_to_none=True):
        self.zero_grad_calls += 1


class PinnedArgs:
    parallel_mode = "not_parallel"
    world_size = 1
    n_gpu = 1
    deepspeed = None
    fsdp = []
    gradient_accumulation_steps = 2
    per_device_train_batch_size = 1
    max_grad_norm = 1.0
    remove_unused_columns = False
    dataloader_num_workers = 0
    dataloader_persistent_workers = False


class PinnedTrainer:
    """Mirrors the exact pinned signatures, including the return value."""

    def __init__(self):
        self.args = PinnedArgs()
        self.model = SentinelModel("UNPREPARED")
        self._prepared_model = SentinelModel("PREPARED")
        self._prepared_loader = ["PREPARED_LOADER"]
        self.optimizer = object()
        self.lr_scheduler = _Sched()
        self.accelerator = _Acc()
        self.data_collator = _Delegate()
        self.calls = []

    def _prepare_for_training(self, max_steps, train_dataloader, resume_from_checkpoint):
        self.calls.append(("prepare", max_steps, resume_from_checkpoint))
        return self._prepared_model, self._prepared_loader

    def get_train_dataloader(self):
        return ["RAW_LOADER"]

    def _clip_grad_norm(self, model):
        """ONE model argument. Passing a second is a TypeError, as in the pinned source."""
        self.calls.append(("clip", model.tag))
        return 0.25

    def _prepare_inputs(self, batch):
        self.calls.append("prepare_inputs")
        out = dict(batch)
        out["_prepared"] = True
        return out

    def compute_loss_context_manager(self):
        trainer = self

        class _Ctx:
            def __enter__(self):
                trainer.calls.append("loss_context_enter")
                return None

            def __exit__(self, *e):
                trainer.calls.append("loss_context_exit")
                return False
        return _Ctx()


class _Sched:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


class _GradState:
    def __init__(self):
        self.sync_flags = []

    def _set_sync_gradients(self, flag):
        self.sync_flags.append(bool(flag))


class _Acc:
    def __init__(self):
        self.backward_calls = 0
        self.no_sync_entries = 0
        self.optimizer_step_was_skipped = False
        self.gradient_state = _GradState()

    def backward(self, loss):
        self.backward_calls += 1
        loss.backward()

    def no_sync(self, model):
        outer = self

        class _Ctx:
            def __enter__(self):
                outer.no_sync_entries += 1
                return None

            def __exit__(self, *e):
                return False
        return _Ctx()


class _Delegate:
    def __call__(self, features):
        return {"input_ids": [[1, 2, 3]], "labels": [[-100, 2, 3]],
                "attention_mask": [[1, 1, 1]]}


def test_prepared_model_and_loader_come_from_the_return_value():
    t = PinnedTrainer()
    rt = prepare_pinned_runtime(t)
    assert rt.prepared_model is t._prepared_model
    assert rt.prepared_model.tag == "PREPARED"
    assert rt.prepared_model is not t.model, "must not fall back to trainer.model"
    assert rt.prepared_dataloader is t._prepared_loader


def test_clip_is_called_with_exactly_one_model_argument():
    t = PinnedTrainer()
    rt = prepare_pinned_runtime(t)
    assert rt.hooks.clip() == 0.25
    assert ("clip", "PREPARED") in t.calls


def test_clip_uses_the_prepared_model_not_the_unprepared_one():
    t = PinnedTrainer()
    prepare_pinned_runtime(t).hooks.clip()
    assert ("clip", "UNPREPARED") not in t.calls


def test_max_grad_norm_is_asserted_on_the_trainer_args():
    t = PinnedTrainer()
    t.args.max_grad_norm = 0.5
    with pytest.raises(RuntimeModeError, match="max_grad_norm"):
        prepare_pinned_runtime(t)


def test_prepare_receives_max_steps_sixty_and_no_resume():
    t = PinnedTrainer()
    prepare_pinned_runtime(t)
    assert ("prepare", 60, None) in t.calls


# ===========================================================================
# 2. PINNED SEMANTICS ARE ACTUALLY INVOKED
# ===========================================================================

class NumParam:
    def __init__(self):
        self.value = 0.0
        self.grad = 0.0


class NumLoss:
    def __init__(self, v, p, d):
        self.value, self.param, self.dvalue = v, p, d

    def __truediv__(self, k):
        return NumLoss(self.value / k, self.param, self.dvalue / k)

    def __mul__(self, k):
        return NumLoss(self.value * k, self.param, self.dvalue * k)
    __rmul__ = __mul__

    def __add__(self, o):
        return NumLoss(self.value + o.value, self.param, self.dvalue + o.dvalue)

    def backward(self):
        self.param.grad += self.dvalue


class _ReplayCapableModel:
    pass


class HookAwareModel:
    """Records whether it received Trainer-prepared inputs inside the loss context."""

    def __init__(self, param):
        self.param = param
        self.saw_prepared = []

    def active_token_count(self, mb):
        return 3

    def personal_components(self, mb, beta, hooks=None):
        from authorship_shift.arr_personal_loss import PersonalLossComponents
        batch = mb.payload
        if hooks is not None:
            batch = hooks.prepare_inputs(batch)
            with hooks.loss_context():
                pass
        self.saw_prepared.append(bool(batch.get("_prepared")))
        return PersonalLossComponents(
            sft_nll_token_sum=NumLoss(3.0, self.param, 3.0), sft_loss_mean=1.0,
            kl_token_sum=NumLoss(0.0, self.param, 0.0), kl_token_mean=0.0,
            active_completion_tokens=3)

    def replay_components(self, mb, hooks=None):
        batch = mb.payload
        if hooks is not None and batch is not None:
            batch = hooks.prepare_inputs(batch)
            with hooks.loss_context():
                pass
            self.saw_prepared.append(bool(batch.get("_prepared")))
        return NumLoss(3.0, self.param, 3.0), mb.loss_bearing_tokens


class NumOpt:
    def __init__(self, param):
        self.param = param
        self.param_groups = [{"lr": None}]

    def step(self):
        self.param.value -= self.param_groups[0]["lr"] * self.param.grad

    def zero_grad(self):
        self.param.grad = 0.0


def _src(n=4):
    class S:
        rng_draws = 0

        def __init__(self):
            self.i = 0

        def next_microbatch(self):
            self.i += 1
            return PersonalMicrobatch(unit_or_source_id="u%d" % self.i, epoch=1,
                                      within_epoch_position=self.i,
                                      payload={"labels": [-100, 1, 1, 1]})
    return S()


def _exec_with_hooks(n_updates=1, n_replay=0):
    t = PinnedTrainer()
    rt = prepare_pinned_runtime(t)
    p = NumParam()
    tl = build_optimizer_timeline(bresenham_replay_placement(n_replay), [3] * 60,
                                  [6] * n_replay)
    ex = ArrExecutor(model=HookAwareModel(p), optimizer=NumOpt(p),
                     timeline=tl[:n_updates] if n_replay == 0 else tl,
                     beta=0.0, personal_source=_src(),
                     replay_source=_ReplaySrc(p) if n_replay else None,
                     accumulation_normalization=None, hooks=rt.hooks)
    return ex, t, rt, p


class _ReplaySrc:
    """Emits replay microbatches whose executed tokens match the planned 6."""

    def __init__(self, param):
        self.param = param
        self.rng_draws = 0

    def next_microbatch(self):
        from authorship_shift.arr_executor import ReplayMicrobatch
        self.rng_draws += 1
        return ReplayMicrobatch(block_ids=("b",), loss_bearing_tokens=3,
                                nominal_capacity=6,
                                payload={"labels": [-100, 1, 1, 1]})


def test_inputs_pass_through_trainer_prepare_inputs():
    ex, t, _rt, _p = _exec_with_hooks()
    ex.run()
    assert ex.model.saw_prepared == [True, True]
    assert t.calls.count("prepare_inputs") == 2


def test_loss_context_manager_is_entered_per_microbatch():
    ex, t, _rt, _p = _exec_with_hooks()
    ex.run()
    assert t.calls.count("loss_context_enter") == 2
    assert t.calls.count("loss_context_exit") == 2


def test_sync_gradients_toggles_false_then_true_per_group():
    ex, t, rt, _p = _exec_with_hooks()
    ex.run()
    assert rt.accelerator.gradient_state.sync_flags == [False, True]


def test_first_microbatch_runs_under_no_sync():
    ex, _t, rt, _p = _exec_with_hooks()
    ex.run()
    assert rt.accelerator.no_sync_entries == 1


def test_backward_always_goes_through_the_accelerator():
    ex, _t, rt, _p = _exec_with_hooks()
    ex.run()
    assert rt.accelerator.backward_calls == 2
    assert ex.backward_calls == 2


def test_gradients_are_zeroed_through_the_prepared_model():
    ex, _t, rt, _p = _exec_with_hooks()
    ex.run()
    assert rt.prepared_model.zero_grad_calls >= 2, "model.zero_grad lifecycle, not optimizer only"


def test_a_skipped_accelerator_step_aborts():
    ex, _t, rt, _p = _exec_with_hooks()
    rt.accelerator.optimizer_step_was_skipped = True
    with pytest.raises(ValueError, match="skipped"):
        ex.run()


def test_real_path_refuses_missing_pinned_primitives():
    t = PinnedTrainer()
    del t.__class__._prepare_inputs
    try:
        with pytest.raises(RuntimeModeError, match="_prepare_inputs"):
            prepare_pinned_runtime(t)
    finally:
        PinnedTrainer._prepare_inputs = _restore_prepare_inputs


def _restore_prepare_inputs(self, batch):
    self.calls.append("prepare_inputs")
    out = dict(batch)
    out["_prepared"] = True
    return out


def test_personal_lr_matches_personal_lr_k_for_every_row():
    ex, _t, _rt, _p = _exec_with_hooks(n_replay=47)
    ex.run()
    for g in ex.group_log:
        if g["type"] == "PERSONAL":
            assert g["learning_rate"] == personal_lr(g["personal_update"])
        else:
            assert g["learning_rate"] == personal_lr(g["gap"])


def test_scheduler_advances_exactly_sixty_times_never_on_replay():
    ex, _t, rt, _p = _exec_with_hooks(n_replay=47)
    ex.run()
    assert rt.lr_scheduler.steps == 60


# ===========================================================================
# 3. TRACE COLLATOR ON THE PINNED PATH
# ===========================================================================

def test_trace_config_requires_remove_unused_columns_false():
    args = PinnedArgs()
    args.remove_unused_columns = True
    with pytest.raises(RuntimeModeError, match="remove_unused_columns"):
        assert_trace_safe_dataloader_config(args)


def test_trace_config_rejects_workers_and_persistence():
    a = PinnedArgs()
    a.dataloader_num_workers = 2
    with pytest.raises(RuntimeModeError, match="workers"):
        assert_trace_safe_dataloader_config(a)
    b = PinnedArgs()
    b.dataloader_persistent_workers = True
    with pytest.raises(RuntimeModeError, match="persistent"):
        assert_trace_safe_dataloader_config(b)


def test_trace_config_rejects_packing_and_liger():
    a = PinnedArgs()
    a.packing = True
    with pytest.raises(RuntimeModeError, match="packing"):
        assert_trace_safe_dataloader_config(a)
    b = PinnedArgs()
    b.use_liger_kernel = True
    with pytest.raises(RuntimeModeError, match="[Ll]iger"):
        assert_trace_safe_dataloader_config(b)


def test_collator_attaches_the_trace_key_to_the_returned_batch():
    tc = TracingCollator(_Delegate())
    batch = tc([{"id": "u42", "input_ids": [1]}])
    assert batch[TRACE_KEY] == "u42"


def test_collator_does_not_mutate_the_input_feature():
    tc = TracingCollator(_Delegate())
    feature = {"id": "u42", "input_ids": [1]}
    tc([feature])
    assert feature == {"id": "u42", "input_ids": [1]}


def test_model_visible_tensors_are_byte_identical_with_and_without_tracing():
    plain = _Delegate()([{"id": "u1", "input_ids": [1]}])
    traced = TracingCollator(_Delegate())([{"id": "u1", "input_ids": [1]}])
    traced.pop(TRACE_KEY)
    assert traced == plain


def test_source_pops_the_trace_key_from_the_same_batch():
    batches = [{"input_ids": [[1]], TRACE_KEY: "uA"},
               {"input_ids": [[2]], TRACE_KEY: "uB"}]
    src = VanillaPersonalSource(batches, epochs=1)
    a = src.next_microbatch()
    b = src.next_microbatch()
    assert a.unit_or_source_id == "uA"
    assert b.unit_or_source_id == "uB"
    assert TRACE_KEY not in a.payload and TRACE_KEY not in b.payload


def test_ids_cannot_drift_under_reversed_consumption():
    """Both batches exist before either is consumed; IDs must stay with their batch."""

    prefetched = [{"input_ids": [[1]], TRACE_KEY: "uFIRST"},
                  {"input_ids": [[2]], TRACE_KEY: "uSECOND"}]
    src = VanillaPersonalSource(list(reversed(prefetched)), epochs=1)
    first = src.next_microbatch()
    assert first.unit_or_source_id == "uSECOND"
    assert first.payload["input_ids"] == [[2]]


def test_source_fails_closed_without_a_trace_key():
    src = VanillaPersonalSource([{"input_ids": [[1]]}], epochs=1)
    with pytest.raises(ValueError, match="TRACE"):
        src.next_microbatch()


def test_last_id_and_id_resolver_coupling_is_gone():
    assert not hasattr(TracingCollator(_Delegate()), "last_id")
    with pytest.raises(TypeError):
        VanillaPersonalSource([], epochs=1, id_resolver=lambda *a: "x")


# ===========================================================================
# 4. GATE F IS THE ONLY COMPARATOR, AND IT IS WIRED
# ===========================================================================

def test_legacy_comparator_is_deleted_from_arr_torch_runtime():
    from authorship_shift import arr_torch_runtime as legacy
    assert not hasattr(legacy, "compare_gate_f")
    assert not hasattr(legacy, "GateFContract")


def test_structural_field_set_is_versioned_and_complete():
    for field in ("trace", "losses", "learning_rates", "scheduler_step_indices",
                  "optimizer_hyperparameters", "seed_configuration",
                  "reference_forward_call_count", "replay_call_count",
                  "checkpoint_semantics", "preparation_evidence",
                  "parameter_snapshots"):
        assert field in GATE_F_STRUCTURAL_FIELDS


def _row(i, unit):
    return {"epoch": 1 + i // 60, "within_epoch_position": i % 60,
            "global_microbatch_index": i, "accumulation_group_index": i // 2,
            "personal_optimizer_update_index": i // 2 + 1,
            "unit_or_source_id": unit, "loss_bearing_tokens": 3,
            "target_token_ids": [1, 2, 3], "completion_mask": [0, 1, 1],
            "input_tensor_digest": "d%d" % i}


def _evidence(role, units=None, losses=None, params=None):
    """Synthetic evidence at the CURRENT schema.

    Updated from the superseded v1 shape (flat parameter snapshots, a two-key seed
    config, no execution_path). The behavioural assertions below are unchanged; only
    the fixture moved forward, because production Gate F must not be relaxed to
    accept v1 evidence.
    """

    units = units or ["u%03d" % i for i in range(120)]
    execution_path = (VANILLA_EXECUTION_PATH if role == "vanilla"
                      else ARR_ZERO_EXECUTION_PATH)
    if params is None:
        params = {"checkpoint_30": {"w": [0.0, 1.0]},
                  "checkpoint_60": {"w": [0.0, 1.0]}}
    return GateFEvidence(
        role=role, schema_version=GATE_F_SCHEMA_VERSION,
        execution_path=execution_path,
        trace=[_row(i, u) for i, u in enumerate(units)],
        losses=losses if losses is not None else [1.0] * 60,
        learning_rates=[personal_lr(k) for k in range(1, 61)],
        scheduler_step_indices=list(range(1, 61)),
        optimizer_hyperparameters={"lr": 1e-4, "max_grad_norm": 1.0},
        seed_configuration={f: "abc" for f in REQUIRED_SEED_FIELDS},
        reference_forward_call_count=0, replay_call_count=0,
        checkpoint_semantics={"30": 47, "60": 94},
        preparation_evidence={"mode": "single-gpu"},
        parameter_snapshots=params)


def test_two_identical_evidence_files_pass():
    rep = build_gate_f_report(_evidence("vanilla"), _evidence("arr_zero"))
    assert rep["all_pass"] is True
    validate_gate_f_report(rep)


def test_a_single_capture_is_never_a_gate_f_report():
    with pytest.raises(ValueError, match="two"):
        build_gate_f_report(_evidence("vanilla"), None)


def test_roles_must_differ():
    with pytest.raises(ValueError, match="role"):
        build_gate_f_report(_evidence("vanilla"), _evidence("vanilla"))


def test_one_reordered_unit_id_fails_structurally():
    units = ["u%03d" % i for i in range(120)]
    swapped = list(units)
    swapped[10], swapped[11] = swapped[11], swapped[10]
    rep = build_gate_f_report(_evidence("vanilla"), _evidence("arr_zero", units=swapped))
    assert rep["trace_elementwise_identical"] is False
    assert rep["all_pass"] is False


def test_completion_mask_difference_fails():
    ev = _evidence("arr_zero")
    ev.trace[7]["completion_mask"] = [1, 1, 1]
    rep = build_gate_f_report(_evidence("vanilla"), ev)
    assert rep["all_pass"] is False


def test_losses_use_the_authorized_thresholds():
    ok = build_gate_f_report(_evidence("vanilla"),
                             _evidence("arr_zero", losses=[1.0 + 1e-4] * 60))
    assert ok["loss_comparison"]["passed"] is True
    bad = build_gate_f_report(_evidence("vanilla"),
                              _evidence("arr_zero", losses=[1.0 + 1.01e-4] * 60))
    assert bad["loss_comparison"]["passed"] is False
    assert bad["all_pass"] is False


def test_parameter_snapshots_are_compared():
    """A divergence at ONE checkpoint fails that checkpoint and the whole gate."""

    diverged = {"checkpoint_30": {"w": [0.0, 1.0]},
                "checkpoint_60": {"w": [0.0, 2.0]}}
    rep = build_gate_f_report(_evidence("vanilla"),
                              _evidence("arr_zero", params=diverged))
    assert rep["parameter_comparison"]["checkpoint_60"]["passed"] is False
    assert rep["parameters_within_tolerance"] is False
    assert rep["all_pass"] is False


def test_missing_evidence_field_fails_closed():
    ev = _evidence("arr_zero")
    ev.parameter_snapshots = None
    rep = build_gate_f_report(_evidence("vanilla"), ev)
    assert rep["all_pass"] is False


def test_report_all_pass_must_be_derived():
    rep = build_gate_f_report(_evidence("vanilla"), _evidence("arr_zero"))
    rep["trace_elementwise_identical"] = False
    with pytest.raises(ValueError, match="derived"):
        validate_gate_f_report(rep)


def test_entrypoint_uses_arr_gatef_not_a_legacy_comparator():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "lora"))
    import train_posthoc_arr_qlora as entry
    assert entry.build_gate_f_report is build_gate_f_report


# ===========================================================================
# 5. LOGGER IS WIRED
# ===========================================================================

def test_executor_emits_log_entries_every_five_personal_updates():
    from authorship_shift.arr_logging import ArrTrainingLogger
    t = PinnedTrainer()
    rt = prepare_pinned_runtime(t)
    p = NumParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [3] * 60, [])
    logger = ArrTrainingLogger(beta=0.0, interval=5)
    ex = ArrExecutor(model=HookAwareModel(p), optimizer=NumOpt(p), timeline=tl,
                     beta=0.0, personal_source=_src(), replay_source=None,
                     accumulation_normalization=None, hooks=rt.hooks, logger=logger,
                     trainable_param_snapshot=lambda: {"w": [p.value]})
    ex.run()
    assert [e["personal_update"] for e in logger.entries] == list(range(5, 61, 5))


def test_adapter_update_norm_is_measured_not_hardcoded_zero():
    from authorship_shift.arr_logging import ArrTrainingLogger
    t = PinnedTrainer()
    rt = prepare_pinned_runtime(t)
    p = NumParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [3] * 60, [])
    logger = ArrTrainingLogger(beta=0.0, interval=5)
    ex = ArrExecutor(model=HookAwareModel(p), optimizer=NumOpt(p), timeline=tl,
                     beta=0.0, personal_source=_src(), replay_source=None,
                     accumulation_normalization=None, hooks=rt.hooks, logger=logger,
                     trainable_param_snapshot=lambda: {"w": [p.value]})
    ex.run()
    assert any(e["adapter_update_norm"] > 0 for e in logger.entries)


# ===========================================================================
# 6. THE EVALUATOR ACTUALLY EVALUATES
# ===========================================================================

class EvalModel:
    def __init__(self):
        self.training = True
        self.adapter_enabled = True
        self.modes_seen = []

    def eval(self):
        self.training = False

    def train(self, flag=True):
        self.training = flag

    def disable_adapter(self):
        outer = self

        class _Ctx:
            def __enter__(self):
                outer.adapter_enabled = False
                return outer

            def __exit__(self, *e):
                outer.adapter_enabled = True
                return False
        return _Ctx()

    def nll_sum(self, batch):
        self.modes_seen.append((self.training, self.adapter_enabled))
        return (2.0 if self.adapter_enabled else 4.0), 2


def _partition(n=3):
    return [{"example_id": "e%d" % i, "labels": [-100, 1, 1]} for i in range(n)]


def test_evaluator_runs_the_partition_with_the_adapter_disabled_for_l0():
    m = EvalModel()
    ev = evaluate_partition(m, _partition(), adapter_disabled=True,
                            nll_fn=lambda b: m.nll_sum(b), expected_cardinality=3)
    assert ev.total_tokens == 6
    assert ev.pooled_mean() == pytest.approx(12.0 / 6)
    assert all(enabled is False for _t, enabled in m.modes_seen)


def test_evaluator_runs_with_the_adapter_enabled_for_lv_and_la():
    m = EvalModel()
    ev = evaluate_partition(m, _partition(), adapter_disabled=False,
                            nll_fn=lambda b: m.nll_sum(b), expected_cardinality=3)
    assert ev.pooled_mean() == pytest.approx(6.0 / 6)
    assert all(enabled is True for _t, enabled in m.modes_seen)


def test_evaluator_uses_eval_mode_and_restores_training_state():
    m = EvalModel()
    m.train(True)
    evaluate_partition(m, _partition(), adapter_disabled=False,
                       nll_fn=lambda b: m.nll_sum(b), expected_cardinality=3)
    assert all(training is False for training, _e in m.modes_seen)
    assert m.training is True, "original training mode must be restored"


def test_evaluator_restores_state_even_on_exception():
    m = EvalModel()
    m.train(True)

    def boom(_b):
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError):
        evaluate_partition(m, _partition(), adapter_disabled=True, nll_fn=boom,
                           expected_cardinality=3)
    assert m.training is True
    assert m.adapter_enabled is True


def test_evaluator_rejects_wrong_partition_cardinality():
    m = EvalModel()
    with pytest.raises(ValueError, match="cardinality"):
        evaluate_partition(m, _partition(2), adapter_disabled=False,
                           nll_fn=lambda b: m.nll_sum(b), expected_cardinality=3)


def test_evaluator_rejects_duplicate_example_ids():
    m = EvalModel()
    part = _partition(2) + [{"example_id": "e0", "labels": [-100, 1, 1]}]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_partition(m, part, adapter_disabled=False,
                           nll_fn=lambda b: m.nll_sum(b), expected_cardinality=3)


def test_evaluator_refuses_a_holdout_partition():
    m = EvalModel()
    part = [{"example_id": "h0", "split": "holdout", "labels": [-100, 1]}]
    with pytest.raises(ValueError, match="holdout"):
        evaluate_partition(m, part, adapter_disabled=False,
                           nll_fn=lambda b: m.nll_sum(b), expected_cardinality=1)
