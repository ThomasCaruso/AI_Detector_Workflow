"""Round-9 regressions: the PRODUCTION paths, not helpers.

Round 8 drove helpers and a synthetic executor. These tests execute
``train_posthoc_arr_qlora.execute`` and ``_capture_evidence`` themselves, with
monkeypatched externals, and capture the real constructor keywords. A production
path that bypasses the canonical hooks, logger or snapshot fails here even though
the helper-level tests still pass.
"""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research" / "lora"))

import train_posthoc_arr_qlora as entry  # noqa: E402

from authorship_shift.arr_gatef import (  # noqa: E402
    TRACE_ROW_FIELDS,
    GateFEvidence,
    build_gate_f_report,
)
from authorship_shift.arr_torch_runtime import block_token_sha256  # noqa: E402


# ===========================================================================
# R9-B01 / R9-M01: the production execute constructor
# ===========================================================================

def _arr_executor_kwargs(func_name: str) -> list[str]:
    """The literal keywords the production source passes to ArrExecutor."""

    tree = ast.parse(io.open(entry.__file__, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            for call in ast.walk(node):
                if (isinstance(call, ast.Call)
                        and getattr(call.func, "id", "") == "ArrExecutor"):
                    return sorted(k.arg for k in call.keywords)
    raise AssertionError("no ArrExecutor construction found in %s" % func_name)


CANONICAL = {"hooks", "logger", "trainable_param_snapshot"}


def test_execute_constructs_the_executor_with_the_canonical_hooks_path():
    kwargs = set(_arr_executor_kwargs("execute"))
    missing = CANONICAL - kwargs
    assert not missing, (
        "production execute bypasses the canonical path; missing %r" % sorted(missing))


def test_execute_does_not_pass_the_bypass_fallback_fields():
    kwargs = set(_arr_executor_kwargs("execute"))
    bypass = {"accelerator", "lr_scheduler", "model_for_sync", "clip_grad_fn"}
    assert not (bypass & kwargs), (
        "execute still passes fallback fields %r alongside hooks" % sorted(bypass & kwargs))


def test_capture_evidence_also_uses_the_canonical_path():
    kwargs = set(_arr_executor_kwargs("_capture_evidence"))
    assert CANONICAL <= kwargs


class _Recorder:
    """Captures the ArrExecutor kwargs the production path actually uses."""

    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return _StubExecutor(**kwargs)


class _StubExecutor:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.personal_consumption_trace = []
        self.group_log = []
        self.replay_tokens_consumed = 0
        self.total_optimizer_step = 0
        self.personal_scheduler_steps = 60
        self.reference_forward_call_count = 0
        self.replay_microbatch_call_count = 0
        self.skipped_optimizer_steps = 0

        class _R:
            def report(self_inner):
                return {"FULL": {"kl_sum": 0.0, "sft_nll_sum": 1.0}}
        self.rkl = _R()

    def run(self):
        return self


def _install_fake_runtime(monkeypatch, recorder, logger, snapshot, hooks="HOOKS"):
    runtime = type("RT", (), {"hooks": hooks, "evidence": lambda self: {"mode": "x"}})()
    monkeypatch.setattr(entry, "ArrExecutor", recorder)
    monkeypatch.setattr(entry, "_build_runtime", lambda config, examples, beta: {
        "trainer": type("T", (), {"save_model": lambda self, d: None})(),
        "runtime": runtime, "model": "MODEL", "optimizer": "OPT",
        "accelerator": "ACC", "lr_scheduler": "SCHED",
        "personal_source": "SRC", "adapter": "ADAPTER",
        "clip_grad_fn": lambda: 0.0, "logger": logger,
        "param_snapshot": snapshot})
    return runtime


class _Logger:
    def __init__(self):
        self.entries = [{"personal_update": 5, "adapter_update_norm": 0.1}]


def _execute_args(tmp_path):
    import argparse
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps({"frozen": True}), encoding="utf-8")
    import hashlib
    psha = hashlib.sha256(protocol.read_bytes()).hexdigest()

    from authorship_shift.arr_gatef import GATE_F_REPORT_CHECKS
    report = {k: True for k in GATE_F_REPORT_CHECKS}
    report["all_pass"] = True
    gate = tmp_path / "gate_f.json"
    gate.write_text(json.dumps(report), encoding="utf-8")
    gsha = hashlib.sha256(gate.read_bytes()).hexdigest()

    # The block carries a REAL token digest, computed with the production helper.
    # Production authentication stays at require_hashes=True; the fixture is what
    # gets fixed, never the gate.
    block = {"block_id": "x", "input_ids": [1, 2], "attention_mask": [1, 1],
             "labels": [-100, 2]}
    block["token_sha256"] = block_token_sha256(block)
    manifest = tmp_path / "replay.json"
    manifest.write_text(json.dumps({"block_length": 8, "nominal_capacity": 14,
                                    "groups": [], "blocks": {"x": block}}),
                        encoding="utf-8")
    msha = hashlib.sha256(manifest.read_bytes()).hexdigest()

    vec = [3] * 60
    vfile = tmp_path / "vec.json"
    vfile.write_text(json.dumps({"personal_token_vector": vec,
                                 "consumption_total": sum(vec)}), encoding="utf-8")
    vsha = hashlib.sha256(vfile.read_bytes()).hexdigest()

    return argparse.Namespace(
        beta=0.01, rho=1.0, personal_token_vector=vfile,
        personal_token_vector_sha256=vsha, replay_manifest=manifest,
        replay_manifest_sha256=msha, artifact_dir=tmp_path / "out",
        gate_f=False, gate_f_report=gate, gate_f_report_sha256=gsha,
        vanilla_evidence=None, vanilla_evidence_sha256=None,
        arr_evidence=None, arr_evidence_sha256=None, gate_f_role=None,
        protocol_file=protocol, protocol_frozen_sha256=psha, execute=True)


def test_production_execute_passes_the_prepared_hooks_object(tmp_path, monkeypatch):
    rec = _Recorder()
    logger = _Logger()
    runtime = _install_fake_runtime(monkeypatch, rec, logger, lambda: {"w": [0.0]})
    monkeypatch.setattr(entry, "verify_train_dataset", lambda *a, **k: None)
    entry.execute({"training": {"learning_rate": 1e-4, "seed": 1}}, {}, [],
                  Path("d.jsonl"), _execute_args(tmp_path))
    assert rec.kwargs is not None, "execute never constructed an ArrExecutor"
    assert rec.kwargs.get("hooks") is runtime.hooks
    assert rec.kwargs.get("logger") is logger
    assert callable(rec.kwargs.get("trainable_param_snapshot"))


def test_production_execute_writes_the_training_log_artifact(tmp_path, monkeypatch):
    rec = _Recorder()
    logger = _Logger()
    _install_fake_runtime(monkeypatch, rec, logger, lambda: {"w": [0.0]})
    monkeypatch.setattr(entry, "verify_train_dataset", lambda *a, **k: None)
    out = tmp_path / "out"
    args = _execute_args(tmp_path)
    args.artifact_dir = out
    entry.execute({"training": {"learning_rate": 1e-4, "seed": 1}}, {}, [],
                  Path("d.jsonl"), args)
    log_file = out / "arr_training_log.json"
    assert log_file.exists(), "execute produced no training log artifact"
    payload = json.loads(log_file.read_text(encoding="utf-8"))
    assert payload["entries"] == logger.entries


def test_run_summary_verifies_rho_against_the_executor(tmp_path, monkeypatch):
    """A summary that only copies the compiled rho cannot detect divergence."""

    rec = _Recorder()
    _install_fake_runtime(monkeypatch, rec, _Logger(), lambda: {"w": [0.0]})
    monkeypatch.setattr(entry, "verify_train_dataset", lambda *a, **k: None)
    out = tmp_path / "out"
    args = _execute_args(tmp_path)
    args.artifact_dir = out
    entry.execute({"training": {"learning_rate": 1e-4, "seed": 1}}, {}, [],
                  Path("d.jsonl"), args)
    summary = json.loads((out / "arr_run_summary.json").read_text(encoding="utf-8"))
    assert "realized_rho_verified_against_executor" in summary
    assert summary["replay_tokens_consumed"] == 0


# ===========================================================================
# R9-B02: replay payloads must be model-ready tensors
# ===========================================================================

torch = pytest.importorskip("torch", reason="CPU torch required")

from authorship_shift.arr_personal_loss import TorchPersonalAdapter  # noqa: E402
from authorship_shift.arr_torch_runtime import FrozenReplayBlockSource  # noqa: E402


def _blk(bid, n_loss, length=8):
    ids = [i + 1 for i in range(length)]
    labels = [-100] * length
    for i in range(length - n_loss, length):
        labels[i] = ids[i]
    return {"block_id": bid, "input_ids": ids, "attention_mask": [1] * length,
            "labels": labels}


def _manifest():
    return {"block_length": 8, "nominal_capacity": 14,
            "groups": [{"blocks": ["a", "b"], "loss_bearing_tokens": [3, 3]}],
            "blocks": {"a": _blk("a", 3), "b": _blk("b", 3)}}


class TinyPeft(torch.nn.Module):
    def __init__(self, vocab=16, hidden=4):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.head = torch.nn.Linear(hidden, vocab, bias=False)
        self.lora = torch.nn.Linear(hidden, vocab, bias=False)
        self.embed.weight.requires_grad_(False)
        self.head.weight.requires_grad_(False)
        torch.nn.init.normal_(self.lora.weight, std=0.3)
        self.enabled = True

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        h = self.embed(input_ids)
        logits = self.head(h)
        if self.enabled:
            logits = logits + self.lora(h)
        return type("O", (), {"logits": logits})()

    def disable_adapter(self):
        m = self

        class C:
            def __enter__(s):
                m.enabled = False
                return m

            def __exit__(s, *e):
                m.enabled = True
                return False
        return C()


def test_replay_microbatch_payload_is_batched_tensors():
    mb = FrozenReplayBlockSource(_manifest()).next_microbatch()
    for key in ("input_ids", "attention_mask", "labels"):
        value = mb.payload[key]
        assert torch.is_tensor(value), "%s is %s, not a tensor" % (key, type(value).__name__)
        assert value.shape == (1, 8), "%s has shape %s, expected [1, 8]" % (key, tuple(value.shape))
        assert value.dtype == torch.long


def test_replay_payload_preserves_the_frozen_labels_exactly():
    manifest = _manifest()
    mb = FrozenReplayBlockSource(manifest).next_microbatch()
    assert mb.payload["labels"][0].tolist() == manifest["blocks"]["a"]["labels"]


def test_replay_payload_token_count_matches_the_plan():
    mb = FrozenReplayBlockSource(_manifest()).next_microbatch()
    labels = mb.payload["labels"]
    assert int((labels[..., 1:] != -100).sum()) == mb.loss_bearing_tokens == 3


def test_production_adapter_can_run_a_replay_forward_and_backward():
    model = TinyPeft()
    adapter = TorchPersonalAdapter(model)
    mb = FrozenReplayBlockSource(_manifest()).next_microbatch()
    loss_sum, active = adapter.replay_components(mb)
    assert active == 3
    assert torch.isfinite(loss_sum)
    (loss_sum / 14.0).backward()
    assert model.lora.weight.grad is not None
    assert model.lora.weight.grad.abs().sum() > 0


def test_replay_forward_uses_the_pinned_hooks_when_supplied():
    class Hooks:
        def __init__(self):
            self.prepared = 0
            self.contexts = 0

        def prepare_inputs(self, batch):
            self.prepared += 1
            return batch

        def loss_context(self):
            outer = self

            class C:
                def __enter__(s):
                    outer.contexts += 1
                    return None

                def __exit__(s, *e):
                    return False
            return C()

    hooks = Hooks()
    mb = FrozenReplayBlockSource(_manifest()).next_microbatch()
    TorchPersonalAdapter(TinyPeft()).replay_components(mb, hooks=hooks)
    assert hooks.prepared == 1
    assert hooks.contexts == 1


def test_replay_source_consumes_no_personal_rng():
    import random
    random.seed(99)
    before = random.getstate()
    FrozenReplayBlockSource(_manifest()).next_microbatch()
    assert random.getstate() == before


# ===========================================================================
# R9-B03: Gate F must compare two genuinely distinct execution paths
# ===========================================================================

def test_evidence_records_the_execution_path():
    ev = GateFEvidence(role="vanilla-capture", execution_path="vanilla_trainer")
    assert ev.execution_path == "vanilla_trainer"


def _full(path, role, **over):
    units = over.pop("units", None) or ["u%03d" % i for i in range(120)]
    rows = []
    for i, unit in enumerate(units):
        rows.append({"epoch": 1 + i // 60, "within_epoch_position": i % 60,
                     "global_microbatch_index": i, "accumulation_group_index": i // 2,
                     "personal_optimizer_update_index": i // 2 + 1,
                     "unit_or_source_id": unit, "loss_bearing_tokens": 3,
                     "target_token_ids": [1, 2, 3], "completion_mask": [0, 1, 1],
                     "input_tensor_digest": "d%03d" % i})
    from authorship_shift.arr_training import personal_lr
    kw = dict(role=role, execution_path=path, trace=rows, losses=[1.0] * 60,
              learning_rates=[personal_lr(k) for k in range(1, 61)],
              scheduler_step_indices=list(range(1, 61)),
              optimizer_hyperparameters={"lr": 1e-4},
              seed_configuration={"seed": 20260826, "torch_rng": "aa",
                                  "sampler": "seq"},
              reference_forward_call_count=0, replay_call_count=0,
              checkpoint_semantics={"30": 47, "60": 94},
              preparation_evidence={"mode": "single-gpu"},
              parameter_snapshots={"checkpoint_30": {"w": [0.0]},
                                   "checkpoint_60": {"w": [1.0]}})
    kw.update(over)
    return GateFEvidence(**kw)


def test_two_distinct_paths_pass():
    rep = build_gate_f_report(_full("vanilla_trainer", "vanilla-capture"),
                              _full("arr_capable_zero", "arr-zero-capture"))
    assert rep["execution_paths_distinct"] is True
    assert rep["all_pass"] is True


def test_self_comparison_is_rejected():
    """Both sides produced by ArrExecutor is not a Gate F result."""

    rep = build_gate_f_report(_full("arr_capable_zero", "vanilla-capture"),
                              _full("arr_capable_zero", "arr-zero-capture"))
    assert rep["execution_paths_distinct"] is False
    assert rep["all_pass"] is False


def test_comparator_requires_the_exact_two_path_names():
    rep = build_gate_f_report(_full("something_else", "vanilla-capture"),
                              _full("arr_capable_zero", "arr-zero-capture"))
    assert rep["all_pass"] is False


def test_missing_mandatory_trace_field_fails_not_compares_equal():
    """A field absent on BOTH sides must fail, never compare equal as None."""

    van = _full("vanilla_trainer", "vanilla-capture")
    arr = _full("arr_capable_zero", "arr-zero-capture")
    for row in van.trace:
        row.pop("input_tensor_digest")
    for row in arr.trace:
        row.pop("input_tensor_digest")
    rep = build_gate_f_report(van, arr)
    assert rep["trace_rows_complete"] is False
    assert rep["all_pass"] is False


def test_null_mandatory_trace_data_fails():
    van = _full("vanilla_trainer", "vanilla-capture")
    arr = _full("arr_capable_zero", "arr-zero-capture")
    van.trace[3]["target_token_ids"] = None
    arr.trace[3]["target_token_ids"] = None
    rep = build_gate_f_report(van, arr)
    assert rep["trace_rows_complete"] is False
    assert rep["all_pass"] is False


def test_completion_mask_difference_still_fails():
    arr = _full("arr_capable_zero", "arr-zero-capture")
    arr.trace[9]["completion_mask"] = [1, 1, 1]
    rep = build_gate_f_report(_full("vanilla_trainer", "vanilla-capture"), arr)
    assert rep["all_pass"] is False


def test_parameter_snapshots_must_cover_both_checkpoints():
    arr = _full("arr_capable_zero", "arr-zero-capture",
                parameter_snapshots={"checkpoint_60": {"w": [1.0]}})
    rep = build_gate_f_report(_full("vanilla_trainer", "vanilla-capture"), arr)
    assert rep["parameter_checkpoints_complete"] is False
    assert rep["all_pass"] is False


def test_parameter_report_records_both_metrics():
    rep = build_gate_f_report(_full("vanilla_trainer", "vanilla-capture"),
                              _full("arr_capable_zero", "arr-zero-capture"))
    for ck, cmp_ in rep["parameter_comparison"].items():
        assert "max_abs_parameter_difference" in cmp_
        assert "relative_l2_difference" in cmp_


def test_seed_configuration_must_be_complete():
    arr = _full("arr_capable_zero", "arr-zero-capture",
                seed_configuration={"seed": 20260826})
    rep = build_gate_f_report(_full("vanilla_trainer", "vanilla-capture"), arr)
    assert rep["seed_configuration_complete"] is False
    assert rep["all_pass"] is False


def test_capture_evidence_branches_on_role_in_source():
    tree = ast.parse(io.open(entry.__file__, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_capture_evidence":
            dumped = ast.dump(node)
            assert "execution_path" in dumped, (
                "_capture_evidence does not record an execution path, so both roles "
                "would be produced by the same executor")
            return
    raise AssertionError("_capture_evidence not found")
