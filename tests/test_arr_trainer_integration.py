"""Runtime-mode gating and trace-safety configuration for the pinned Trainer.

The preparation/clip/hook orchestration tests that lived here in round 7 encoded
signatures that CONTRADICT the pinned source: they let ``_prepare_for_training``
return ``None`` and called ``_clip_grad_norm(model, bound)`` with two positionals.
That is precisely why a bridge could look correct and still raise at runtime.

Those tests are superseded by ``tests/test_arr_round8_integration.py``, whose fakes
mirror the exact pinned signatures -- returning distinct sentinel prepared objects
and accepting one model argument -- so discarding the return or adding an argument
now fails. What remains here is the configuration gating, which is unchanged.
"""

from __future__ import annotations

import pytest

from authorship_shift.arr_trainer_integration import (
    SUPPORTED_PREPARATION_MODE,
    TRACE_KEY,
    RuntimeModeError,
    TracingCollator,
    assert_supported_runtime,
    assert_trace_safe_dataloader_config,
)


class Args:
    def __init__(self, **kw):
        self.parallel_mode = kw.get("parallel_mode", "not_parallel")
        self.world_size = kw.get("world_size", 1)
        self.n_gpu = kw.get("n_gpu", 1)
        self.deepspeed = kw.get("deepspeed")
        self.fsdp = kw.get("fsdp", [])
        self.gradient_accumulation_steps = kw.get("gradient_accumulation_steps", 2)
        self.per_device_train_batch_size = kw.get("per_device_train_batch_size", 1)
        self.max_grad_norm = kw.get("max_grad_norm", 1.0)
        self.remove_unused_columns = kw.get("remove_unused_columns", False)
        self.dataloader_num_workers = kw.get("dataloader_num_workers", 0)
        self.dataloader_persistent_workers = kw.get("dataloader_persistent_workers", False)


# --- runtime gating --------------------------------------------------------

def test_reviewed_single_gpu_configuration_is_accepted():
    assert assert_supported_runtime(Args()) == SUPPORTED_PREPARATION_MODE


@pytest.mark.parametrize("kw", [
    {"world_size": 2}, {"n_gpu": 2}, {"deepspeed": {"stage": 2}},
    {"fsdp": ["full_shard"]}, {"parallel_mode": "distributed"},
])
def test_unreviewed_runtime_modes_fail_closed(kw):
    with pytest.raises(RuntimeModeError):
        assert_supported_runtime(Args(**kw))


def test_batch_size_and_accumulation_must_match_the_frozen_recipe():
    with pytest.raises(RuntimeModeError):
        assert_supported_runtime(Args(per_device_train_batch_size=2))
    with pytest.raises(RuntimeModeError):
        assert_supported_runtime(Args(gradient_accumulation_steps=4))


def test_max_grad_norm_must_be_the_frozen_bound_on_args():
    """_clip_grad_norm reads args.max_grad_norm; it takes no bound argument."""

    with pytest.raises(RuntimeModeError, match="max_grad_norm"):
        assert_supported_runtime(Args(max_grad_norm=0.5))


# --- trace-safe dataloader configuration ----------------------------------

def test_trace_config_accepts_the_reviewed_configuration():
    assert_trace_safe_dataloader_config(Args())


def test_trace_requires_remove_unused_columns_false():
    with pytest.raises(RuntimeModeError, match="remove_unused_columns"):
        assert_trace_safe_dataloader_config(Args(remove_unused_columns=True))


def test_trace_rejects_workers_and_persistent_workers():
    with pytest.raises(RuntimeModeError, match="workers"):
        assert_trace_safe_dataloader_config(Args(dataloader_num_workers=2))
    with pytest.raises(RuntimeModeError, match="persistent"):
        assert_trace_safe_dataloader_config(Args(dataloader_persistent_workers=True))


def test_trace_rejects_packing_and_liger():
    a = Args()
    a.packing = True
    with pytest.raises(RuntimeModeError, match="packing"):
        assert_trace_safe_dataloader_config(a)
    b = Args()
    b.use_liger_kernel = True
    with pytest.raises(RuntimeModeError, match="[Ll]iger"):
        assert_trace_safe_dataloader_config(b)


# --- collator wrapper ------------------------------------------------------

class DelegateCollator:
    """Stands in for TRL's DataCollatorForLanguageModeling."""

    def __init__(self):
        self.seen_keys: list[tuple] = []

    def __call__(self, features):
        self.seen_keys.append(tuple(sorted(features[0])))
        return {"input_ids": [[1, 2, 3]], "attention_mask": [[1, 1, 1]],
                "labels": [[-100, 2, 3]]}


def test_model_tensors_are_byte_identical_once_the_trace_key_is_removed():
    features = [{"id": "u007", "split": "train", "input_ids": [1, 2, 3]}]
    plain = DelegateCollator()(list(features))
    traced = TracingCollator(DelegateCollator())(list(features))
    assert traced.pop(TRACE_KEY) == "u007"
    assert traced == plain


def test_trace_key_travels_on_the_batch_not_via_a_last_id_lookup():
    tc = TracingCollator(DelegateCollator())
    first = tc([{"id": "uA", "input_ids": [1]}])
    second = tc([{"id": "uB", "input_ids": [2]}])
    assert first[TRACE_KEY] == "uA"
    assert second[TRACE_KEY] == "uB"
    assert not hasattr(tc, "last_id")


def test_delegate_never_receives_the_private_key():
    delegate = DelegateCollator()
    TracingCollator(delegate)([{"id": "u007", "input_ids": [1]}])
    assert all(TRACE_KEY not in keys for keys in delegate.seen_keys)


def test_input_feature_is_not_mutated():
    feature = {"id": "u007", "input_ids": [1]}
    TracingCollator(DelegateCollator())([feature])
    assert feature == {"id": "u007", "input_ids": [1]}


def test_multi_example_batches_fail_closed():
    with pytest.raises(RuntimeModeError):
        TracingCollator(DelegateCollator())([{"id": "a", "input_ids": [1]},
                                             {"id": "b", "input_ids": [2]}])


def test_absent_id_fails_closed_with_the_remove_unused_columns_hint():
    with pytest.raises(RuntimeModeError, match="remove_unused_columns"):
        TracingCollator(DelegateCollator())([{"input_ids": [1]}])


def test_shuffled_two_epoch_order_is_preserved():
    tc = TracingCollator(DelegateCollator())
    order = ["u03", "u01", "u02", "u02", "u03", "u01"]
    for unit in order:
        tc([{"id": unit, "input_ids": [1]}])
    assert tc.captured_ids == order


def test_tracing_consumes_no_rng():
    import random
    tc = TracingCollator(DelegateCollator())
    random.seed(1234)
    before = random.getstate()
    tc([{"id": "u1", "input_ids": [1]}])
    assert random.getstate() == before
