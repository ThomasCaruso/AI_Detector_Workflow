"""Tests for the ARR torch-side wiring, using injected tiny CPU fakes only.

Nothing here imports torch, downloads a model, or trains. The wiring is split so
that everything decidable without a GPU -- the SFTConfig field set, the personal
per-update token vector, Gate F comparison, replay block sourcing, atomic artifact
writing -- is a pure function or a plain-Python object that can be exercised here.
"""

from __future__ import annotations

import json

import pytest

from authorship_shift.arr_torch_runtime import (
    AtomicJsonWriter,
    FrozenReplayBlockSource,
    personal_token_vector_from_trace,
    sft_config_kwargs,
    validate_personal_token_vector,
)
from authorship_shift.arr_training import N_PERSONAL_UPDATES

VANILLA_CONFIG = {
    "base_model": "Qwen/Qwen3-8B",
    "base_model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
    "output_dir": "artifacts/lora/arr",
    "training": {
        "max_length": 2048, "learning_rate": 1e-4, "num_train_epochs": 2.0,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 2,
        "gradient_checkpointing": True, "seed": 20260826,
    },
}


# --- SFTConfig field parity with the frozen vanilla trainer ----------------

def test_sft_config_matches_the_frozen_vanilla_field_set():
    kw = sft_config_kwargs(VANILLA_CONFIG, bf16=True)
    assert kw["max_length"] == 2048
    assert kw["learning_rate"] == 1e-4
    assert kw["num_train_epochs"] == 2.0
    assert kw["per_device_train_batch_size"] == 1
    assert kw["gradient_accumulation_steps"] == 2
    assert kw["gradient_checkpointing"] is True
    assert kw["completion_only_loss"] is True
    assert kw["eval_strategy"] == "no"
    assert kw["save_strategy"] == "epoch"
    assert kw["logging_steps"] == 5
    assert kw["seed"] == 20260826
    assert kw["report_to"] == "none"


def test_sft_config_carries_the_frozen_clipping_bound():
    kw = sft_config_kwargs(VANILLA_CONFIG, bf16=True)
    assert kw["max_grad_norm"] == 1.0


def test_sft_config_precision_flags_are_mutually_exclusive():
    bf = sft_config_kwargs(VANILLA_CONFIG, bf16=True)
    fp = sft_config_kwargs(VANILLA_CONFIG, bf16=False)
    assert bf["bf16"] is True and bf["fp16"] is False
    assert fp["bf16"] is False and fp["fp16"] is True


# --- the per-update token vector (no floor division) -----------------------

def test_valid_vector_passes():
    vec = [100 + (i % 7) for i in range(60)]
    validate_personal_token_vector(vec, consumption_total=sum(vec))


def test_vector_must_have_exactly_sixty_entries():
    with pytest.raises(ValueError, match="60"):
        validate_personal_token_vector([100] * 59, consumption_total=5900)


def test_every_per_update_count_must_be_positive():
    vec = [100] * 60
    vec[17] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_personal_token_vector(vec, consumption_total=sum(vec))


def test_vector_sum_must_equal_the_independent_consumption_total():
    vec = [100] * 60
    with pytest.raises(ValueError, match="consumption total"):
        validate_personal_token_vector(vec, consumption_total=5999)


def test_floor_divided_vector_is_rejected_when_it_loses_the_remainder():
    """34_000 // 60 * 60 == 33_960, so the fabricated vector cannot balance."""

    fabricated = [34_000 // N_PERSONAL_UPDATES] * N_PERSONAL_UPDATES
    assert sum(fabricated) != 34_000
    with pytest.raises(ValueError, match="consumption total"):
        validate_personal_token_vector(fabricated, consumption_total=34_000)


def test_vector_is_built_from_the_trace_preserving_variation():
    trace = []
    for k in range(1, 61):
        for micro in range(2):
            trace.append({"personal_optimizer_update_index": k,
                          "loss_bearing_tokens": 10 * k + micro})
    vec = personal_token_vector_from_trace(trace)
    assert len(vec) == 60
    assert vec[0] == 10 * 1 + (10 * 1 + 1)
    assert vec[59] == 10 * 60 + (10 * 60 + 1)
    assert len(set(vec)) > 1, "variation must survive; a flat vector implies fabrication"


def test_vector_from_trace_requires_two_microbatches_per_update():
    trace = [{"personal_optimizer_update_index": 1, "loss_bearing_tokens": 5}]
    with pytest.raises(ValueError):
        personal_token_vector_from_trace(trace)


# The Gate F comparison tests that lived here exercised the legacy comparator,
# which round 8 DELETED in favour of the single implementation in
# authorship_shift.arr_gatef. Its coverage now lives in
# tests/test_arr_gatef_logging_eval.py and tests/test_arr_round8_integration.py,
# against the stricter authorized thresholds and the full evidence schema.


# --- frozen replay block source -------------------------------------------

def _blk(bid: str, n_loss: int, length: int = 16) -> dict:
    ids = [i + 1 for i in range(length)]
    labels = [-100] * length
    for i in range(length - n_loss, length):
        labels[i] = ids[i]
    return {"block_id": bid, "input_ids": ids,
            "attention_mask": [1] * length, "labels": labels}


def _manifest(*group_counts) -> dict:
    blocks, groups = {}, []
    for gi, counts in enumerate(group_counts):
        ids = []
        for mi, n in enumerate(counts):
            bid = "g%db%d" % (gi, mi)
            blocks[bid] = _blk(bid, n)
            ids.append(bid)
        groups.append({"blocks": ids, "loss_bearing_tokens": list(counts)})
    return {"block_length": 16, "nominal_capacity": 30,
            "groups": groups, "blocks": blocks}


def test_replay_source_emits_planned_microbatches_in_order():
    src = FrozenReplayBlockSource(_manifest((5, 5), (3, 3)))
    got = [src.next_microbatch() for _ in range(4)]
    assert [m.loss_bearing_tokens for m in got] == [5, 5, 3, 3]
    assert [m.block_ids for m in got] == [("g0b0",), ("g0b1",), ("g1b0",), ("g1b1",)]
    assert all(m.nominal_capacity == 30 for m in got)
    assert all(m.payload is not None for m in got)


def test_replay_source_uses_a_dedicated_generator_label():
    src = FrozenReplayBlockSource(_manifest((5, 5)), generator_label="replay-rng")
    assert src.generator_label == "replay-rng"
    assert src.draws_from_personal_sampler is False


def test_replay_source_refuses_a_group_with_an_empty_microbatch():
    bad = _manifest((5, 5))
    bad["groups"][0]["loss_bearing_tokens"] = [5, 0]
    with pytest.raises(ValueError, match="recomputed|non-empty"):
        FrozenReplayBlockSource(bad)


def test_replay_source_exhaustion_is_an_error_not_a_silent_wrap():
    src = FrozenReplayBlockSource(_manifest((5, 5), (3, 3)))
    for _ in range(4):
        src.next_microbatch()
    with pytest.raises(ValueError, match="exhausted"):
        src.next_microbatch()


# --- atomic artifact writing ----------------------------------------------

def test_atomic_writer_produces_readable_json_and_a_digest(tmp_path):
    target = tmp_path / "out" / "report.json"
    writer = AtomicJsonWriter()
    digest = writer.write(target, {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    assert len(digest) == 64


def test_atomic_writer_leaves_no_partial_file_when_serialisation_fails(tmp_path):
    target = tmp_path / "report.json"
    writer = AtomicJsonWriter()
    with pytest.raises(TypeError):
        writer.write(target, {"bad": object()})
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp*")) == []


def test_atomic_writer_refuses_to_clobber_by_default(tmp_path):
    target = tmp_path / "report.json"
    writer = AtomicJsonWriter()
    writer.write(target, {"a": 1})
    with pytest.raises(FileExistsError):
        writer.write(target, {"a": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
