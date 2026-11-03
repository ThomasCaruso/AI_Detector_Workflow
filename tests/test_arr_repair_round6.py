"""Round-6 counterexample tests: behaviour, not existence.

Round 5 was invalid as an audit -- it asserted that substrings appeared in source
files, which cannot establish causal correctness. Every test here drives real code
paths and fails against the round-5 implementation.

Torch is not installed in this environment, so payloads here are plain-Python
tensors-by-duck-typing and the model is a numeric autograd double. That proves
plumbing, ordering, normalization and accounting. Real tensor shapes and dtypes
remain Tier 2's responsibility on the pod.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from authorship_shift.arr_executor import (
    PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION,
    ArrExecutor,
    PersonalMicrobatch,
)
from authorship_shift.arr_gatef import validate_gate_f_report
from authorship_shift.arr_torch_runtime import (
    AtomicCheckpointWriter,
    AtomicJsonWriter,
    FrozenReplayBlockSource,
    authenticate_digest,
    build_replay_payload,
    shifted_loss_bearing_count,
    validate_replay_manifest,
)
from authorship_shift.arr_training import (
    N_REPLAY_GAPS,
    RKL_WINDOWS,
    bresenham_replay_placement,
    build_optimizer_timeline,
    personal_lr,
)

BOUND = PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION


# ===========================================================================
# 1. REAL REPLAY PAYLOAD
# ===========================================================================

def _block(block_id: str, n_loss: int, length: int = 8):
    """A block whose labels carry exactly n_loss shifted loss-bearing targets."""

    input_ids = [(i + 1) for i in range(length)]
    labels = [-100] * length
    # shifted targets are labels[1:], so mark the last n_loss positions
    for i in range(length - n_loss, length):
        labels[i] = input_ids[i]
    return {"block_id": block_id, "input_ids": input_ids,
            "attention_mask": [1] * length, "labels": labels}


def _manifest(groups):
    blocks = {}
    out_groups = []
    for gi, counts in enumerate(groups):
        ids = []
        for mi, n in enumerate(counts):
            bid = "b%d_%d" % (gi, mi)
            blocks[bid] = _block(bid, n)
            ids.append(bid)
        out_groups.append({"blocks": ids, "loss_bearing_tokens": list(counts)})
    return {"block_length": 8, "nominal_capacity": 14,
            "groups": out_groups, "blocks": blocks}


def test_replay_microbatch_carries_a_real_payload():
    src = FrozenReplayBlockSource(_manifest([(3, 3)]))
    mb = src.next_microbatch()
    assert mb.payload is not None, "round-5 attached payload=None and --execute crashed"
    for key in ("input_ids", "attention_mask", "labels"):
        assert key in mb.payload


def test_each_microbatch_gets_exactly_one_distinct_block():
    src = FrozenReplayBlockSource(_manifest([(3, 3)]))
    a, b = src.next_microbatch(), src.next_microbatch()
    assert a.block_ids == ("b0_0",)
    assert b.block_ids == ("b0_1",)
    assert a.block_ids != b.block_ids, "round-5 attached the same two-ID tuple to both"


def test_loss_bearing_count_is_recomputed_from_labels_not_trusted():
    counts = _manifest([(3, 3)])
    counts["groups"][0]["loss_bearing_tokens"] = [3, 5]  # manifest lies about the second
    with pytest.raises(ValueError, match="recomputed"):
        FrozenReplayBlockSource(counts)


def test_shifted_count_ignores_the_first_position():
    labels = [-100, 7, 7, -100]
    assert shifted_loss_bearing_count(labels) == 2
    assert shifted_loss_bearing_count([7, -100, -100, -100]) == 0


def test_padding_is_never_counted_toward_loss_bearing_tokens():
    blk = _block("x", 2, length=8)
    blk["labels"][0] = -100
    blk["attention_mask"] = [1, 1, 1, 1, 0, 0, 0, 0]
    payload = build_replay_payload(blk)
    assert shifted_loss_bearing_count(payload["labels"]) == 2


def test_manifest_validation_requires_block_data_and_digests():
    m = _manifest([(3, 3)])
    del m["blocks"]["b0_0"]
    with pytest.raises(ValueError, match="block"):
        validate_replay_manifest(m)


def test_manifest_validation_rejects_overlapping_source_intervals():
    m = _manifest([(3, 3)])
    m["blocks"]["b0_0"]["source_interval"] = [0, 8]
    m["blocks"]["b0_1"]["source_interval"] = [4, 12]
    with pytest.raises(ValueError, match="overlap"):
        validate_replay_manifest(m)


def test_manifest_validation_detects_a_tampered_block_hash():
    m = _manifest([(3, 3)])
    validate_replay_manifest(m, require_hashes=False)
    m["blocks"]["b0_0"]["token_sha256"] = "00" * 32
    with pytest.raises(ValueError, match="hash"):
        validate_replay_manifest(m, require_hashes=True)


# --- end to end: a real payload moves a parameter --------------------------

class NumericParam:
    def __init__(self):
        self.value = 0.0
        self.grad = 0.0


class NumericLoss:
    def __init__(self, value, param, dvalue):
        self.value = value
        self.param = param
        self.dvalue = dvalue

    def __truediv__(self, k):
        return NumericLoss(self.value / k, self.param, self.dvalue / k)

    def __mul__(self, k):
        return NumericLoss(self.value * k, self.param, self.dvalue * k)

    __rmul__ = __mul__

    def __add__(self, o):
        return NumericLoss(self.value + o.value, self.param, self.dvalue + o.dvalue)

    def backward(self):
        self.param.grad += self.dvalue


class PayloadDrivenModel:
    """Derives loss from the ACTUAL payload, so a None payload raises."""

    def __init__(self, param):
        self.param = param
        self.adapted_forwards = 0
        self.reference_forwards = 0
        self.call_order = []

    def _nll_from_payload(self, payload):
        n = shifted_loss_bearing_count(payload["labels"])
        return NumericLoss(float(n), self.param, float(n)), n

    def active_token_count(self, mb):
        return shifted_loss_bearing_count(mb.payload["labels"])

    def personal_components(self, mb, beta):
        from authorship_shift.arr_personal_loss import PersonalLossComponents
        n = shifted_loss_bearing_count(mb.payload["labels"])
        if beta:
            self.reference_forwards += 1
            self.call_order.append("reference")
        self.adapted_forwards += 1
        self.call_order.append("adapted")
        kl = NumericLoss(2.0, self.param, 2.0) if beta else NumericLoss(0.0, self.param, 0.0)
        return PersonalLossComponents(
            sft_nll_token_sum=NumericLoss(float(n), self.param, float(n)),
            sft_loss_mean=1.0, kl_token_sum=kl,
            kl_token_mean=float(kl.value) / n, active_completion_tokens=n)

    def replay_components(self, mb, hooks=None):
        self.adapted_forwards += 1
        self.call_order.append("replay")
        return self._nll_from_payload(mb.payload)



class SimpleOptimizer:
    def __init__(self, param):
        self.param = param
        self.param_groups = [{"lr": None}]

    def step(self):
        self.param.value -= self.param_groups[0]["lr"] * self.param.grad

    def zero_grad(self):
        self.param.grad = 0.0


def _personal_source(n=4):
    class S:
        def __init__(self):
            self.rng_draws = 0
            self.i = 0

        def next_microbatch(self):
            self.rng_draws += 1
            self.i += 1
            return PersonalMicrobatch(
                unit_or_source_id="u%02d" % self.i, epoch=1,
                within_epoch_position=self.i,
                payload=_block("p%02d" % self.i, 3))
    return S()


def test_executor_consumes_a_real_replay_payload_and_updates_a_parameter():
    param = NumericParam()
    tl = build_optimizer_timeline(bresenham_replay_placement(1), [6] * 60, [6])
    replay_rows = [r for r in tl if r.step_type == "REPLAY"]
    assert replay_rows, "timeline must contain a replay step"
    ex = ArrExecutor(
        model=PayloadDrivenModel(param), optimizer=SimpleOptimizer(param),
        timeline=[replay_rows[0]], beta=0.0,
        personal_source=_personal_source(),
        replay_source=FrozenReplayBlockSource(_manifest([(3, 3)])),
        accumulation_normalization=BOUND, clip_grad_fn=None)
    ex.run()
    assert ex.replay_tokens_consumed == 6
    assert param.value != 0.0


# ===========================================================================
# 2. KL ORDER, NORMALIZATION AND ACCOUNTING
# ===========================================================================

def _kl_executor(beta, param, n_updates=1):
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [6] * 60, [])
    model = PayloadDrivenModel(param)
    return ArrExecutor(
        model=model, optimizer=SimpleOptimizer(param), timeline=tl[:n_updates],
        beta=beta, personal_source=_personal_source(),
        replay_source=None, accumulation_normalization=BOUND,
        clip_grad_fn=None), model


def test_reference_forward_happens_before_the_adapted_forward():
    param = NumericParam()
    ex, model = _kl_executor(0.01, param)
    ex.run()
    first_ref = model.call_order.index("reference")
    first_adapted = model.call_order.index("adapted")
    assert first_ref < first_adapted, (
        "round-5 ran adapted -> reference -> adapted; the protocol requires "
        "reference first so SFT and KL share one adapted realization")


def test_exactly_one_adapted_forward_per_microbatch_at_positive_beta():
    param = NumericParam()
    ex, model = _kl_executor(0.01, param)
    ex.run()
    assert model.adapted_forwards == 2, (
        "two microbatches must produce exactly two adapted forwards; round-5 "
        "produced a second one inside kl_term")


def test_beta_zero_performs_one_adapted_forward_and_no_reference():
    param = NumericParam()
    ex, model = _kl_executor(0.0, param)
    ex.run()
    assert model.adapted_forwards == 2
    assert model.reference_forwards == 0


def test_kl_is_summed_then_divided_once_by_the_shared_token_count():
    """(SUM_SFT + beta*SUM_KL) / shared_count -- not KL divided twice."""

    param = NumericParam()
    ex, _m = _kl_executor(0.5, param)
    ex.run()
    # each microbatch: SFT sum d=3, KL sum d=2, tokens=3 -> shared count 6
    expected = ((3.0 + 3.0) + 0.5 * (2.0 + 2.0)) / 6.0
    assert ex.last_personal_group_grad == pytest.approx(expected)


def test_double_divided_kl_would_fail_this():
    param = NumericParam()
    ex, _m = _kl_executor(0.5, param)
    ex.run()
    double_divided = ((3.0 + 3.0) + 0.5 * ((2.0 / 3.0) + (2.0 / 3.0))) / 6.0
    assert ex.last_personal_group_grad != pytest.approx(double_divided)


def test_rkl_accumulator_is_populated_and_reports_nonempty():
    param = NumericParam()
    ex, _m = _kl_executor(0.01, param, n_updates=1)
    ex.run()
    assert ex.rkl is not None, "round-5 never instantiated RKLAccumulator"
    report = ex.rkl.report()
    assert report, "R_KL report must not be empty at beta > 0"
    assert set(RKL_WINDOWS) <= set(report)
    assert report["FULL"]["kl_sum"] > 0
    assert report["FULL"]["sft_nll_sum"] > 0


def test_rkl_records_raw_sums_not_normalized_values():
    param = NumericParam()
    ex, _m = _kl_executor(0.5, param, n_updates=1)
    ex.run()
    r = ex.rkl.report()
    assert r["FULL"]["sft_nll_sum"] == pytest.approx(6.0)
    assert r["FULL"]["kl_sum"] == pytest.approx(4.0)


def test_rkl_windows_partition_the_run():
    param = NumericParam()
    ex, _m = _kl_executor(0.01, param, n_updates=60)
    ex.run()
    r = ex.rkl.report()
    assert r["EARLY"]["contributions"] == 20
    assert r["MIDDLE"]["contributions"] == 20
    assert r["LATE"]["contributions"] == 20
    assert r["FULL"]["contributions"] == 60


def test_one_canonical_count_makes_a_mask_mismatch_structurally_impossible():
    """SFT and KL now share a single active_completion_tokens field."""

    param = NumericParam()
    ex, model = _kl_executor(0.01, param)
    ex.run()
    row = ex.group_log[0]
    assert row["sft_nll_sum"] > 0 and row["kl_sum"] > 0
    assert row["loss_bearing_tokens"] == sum(row["per_microbatch_loss_bearing_tokens"])


def test_prefetched_count_disagreeing_with_the_forward_aborts():
    class LyingModel(PayloadDrivenModel):
        def active_token_count(self, mb):
            return 999

    param = NumericParam()
    tl = build_optimizer_timeline([0] * N_REPLAY_GAPS, [6] * 60, [])
    ex = ArrExecutor(model=LyingModel(param), optimizer=SimpleOptimizer(param),
                     timeline=tl[:1], beta=0.01, personal_source=_personal_source(),
                     replay_source=None, accumulation_normalization=BOUND,
                     clip_grad_fn=None)
    with pytest.raises(ValueError, match="disagrees"):
        ex.run()


# ===========================================================================
# 3. GATE F FAIL-CLOSED  (migrated in round 8)
# ===========================================================================
# The external tolerance-contract tests here are SUPERSEDED. Round 8 replaced the
# contract artifact with the user-authorized precommitment held directly in
# authorship_shift.arr_gatef, and deleted GateFContract. Two checks survive, now
# against the single validator.


def test_gate_f_report_schema_requires_every_mandatory_check():
    with pytest.raises(ValueError, match="missing mandatory"):
        validate_gate_f_report({"all_pass": True})


def test_gate_f_all_pass_must_be_derived_not_supplied():
    from authorship_shift.arr_gatef import GATE_F_REPORT_CHECKS
    report = {k: True for k in GATE_F_REPORT_CHECKS}
    report["trace_elementwise_identical"] = False
    report["all_pass"] = True
    with pytest.raises(ValueError, match="derived"):
        validate_gate_f_report(report)


# ===========================================================================
# 5. AUTHENTICATION AND ATOMIC CHECKPOINTS
# ===========================================================================

def test_authenticate_digest_recomputes_and_compares(tmp_path):
    p = tmp_path / "a.json"
    p.write_text('{"x": 1}', encoding="utf-8")
    digest = authenticate_digest(p, None)
    authenticate_digest(p, digest)
    with pytest.raises(ValueError, match="digest mismatch"):
        authenticate_digest(p, "00" * 32)


def test_authenticate_digest_fails_closed_on_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        authenticate_digest(tmp_path / "absent", "00" * 32)


def test_tampered_file_is_detected(tmp_path):
    p = tmp_path / "a.json"
    p.write_text('{"x": 1}', encoding="utf-8")
    digest = authenticate_digest(p, None)
    p.write_text('{"x": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        authenticate_digest(p, digest)


def test_checkpoint_is_written_atomically_to_a_new_directory(tmp_path):
    saved = {}

    def save(target_dir):
        Path(target_dir).mkdir(parents=True, exist_ok=True)
        (Path(target_dir) / "adapter_model.safetensors").write_bytes(b"weights")
        saved["dir"] = target_dir

    writer = AtomicCheckpointWriter(save_fn=save, root=tmp_path)
    writer.write(personal_update=30, total_optimizer_step=47)
    final = tmp_path / "checkpoint-personal30-step047"
    assert final.is_dir()
    manifest = json.loads((final / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest["personal_update"] == 30
    assert manifest["total_optimizer_step"] == 47
    assert "adapter_model.safetensors" in manifest["file_sha256"]
    assert saved["dir"] != str(final), "save must land in a temp dir, not the final one"


def test_checkpoint_refuses_a_preexisting_target(tmp_path):
    (tmp_path / "checkpoint-personal30-step047").mkdir(parents=True)

    def save(target_dir):
        Path(target_dir).mkdir(parents=True, exist_ok=True)

    writer = AtomicCheckpointWriter(save_fn=save, root=tmp_path)
    with pytest.raises(FileExistsError):
        writer.write(personal_update=30, total_optimizer_step=47)


def test_checkpoint_cleans_temp_residue_when_saving_fails(tmp_path):
    def save(target_dir):
        Path(target_dir).mkdir(parents=True, exist_ok=True)
        raise RuntimeError("save blew up")

    writer = AtomicCheckpointWriter(save_fn=save, root=tmp_path)
    with pytest.raises(RuntimeError):
        writer.write(personal_update=60, total_optimizer_step=94)
    assert not (tmp_path / "checkpoint-personal60-step094").exists()
    assert list(tmp_path.glob("*.tmp*")) == []
