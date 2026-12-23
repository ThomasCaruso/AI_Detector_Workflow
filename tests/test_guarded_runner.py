"""GPU runner, exercised on CPU with mock backends, a rule-based mock judge and injected faults.

Nothing here loads a model. The mocks stand in for the GPU so the runner's own logic -
preflight, checkpointing, resume, provenance, budget, the fail-closed judge gate and the
hand-off to the harness - is what is tested.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re

import pytest

from authorship_shift import eval_contract_v2 as v2
from authorship_shift.guarded.backends import GenerationResult
from authorship_shift.guarded.constraints import from_plan
from authorship_shift.guarded.harness import build, run as harness_run
from authorship_shift.guarded.runner import (BudgetExhausted, CheckpointLog, RunnerError, estimate, load_spec,
                                             preflight, run)
from authorship_shift.guarded.selection_judge import THRESHOLDS
from authorship_shift.provenance import sha256_file, sha256_text

import guarded_fixtures as fx

REV = fx.REVISION
JUDGE_REV = "2" * 40
N_DOCS = 10


def unit(i, *, with_reference=False):
    return from_plan(
        unit_id=f"doc{i}#u0", document=f"doc{i}",
        instruction="Write a short first-person note about sorting the donations.",
        communicative_function="reflect",
        content_atoms=["The writer sorted donations with a colleague.", "The work was tiring."],
        immutable_details=["Marta Lindqvist helped", "there were 12 boxes"],
        required_qualifications=["the writer was only partly satisfied"],
        reference_text="private" if with_reference else "",
        artifact="note", voice="first_person",
    )


AUTHOR = ("I met Marta Lindqvist at the hall on Monday. We counted 12 boxes together. I sorted the clothes. "
          "I labelled the food. I stacked the rest by the door. I was tired and only partly satisfied.")


def rule_item(view):
    """Mock judge: flags exactly the synthetic corruptions. Not a model; tests logic only."""

    text = view["candidate_text"]
    tf, sem = [], []
    if "the writer" in text.lower() or text.startswith("This piece describes"):
        tf.append(v2.NARRATED_INSTEAD_OF_WRITTEN)
    if any(n in text for n in ("Halvard", "Orsolya", "Caius")):
        sem.append(v2.UNSUPPORTED_ADDITION)
    if "12" not in text and "Marta" in text:
        sem.append(v2.IMMUTABLE_DETAIL_ERROR)
    if len(re.split(r"(?<=[.!?])\s+", text.strip())) < 4 and "Marta" in text:
        sem.append(v2.OMITTED_REQUIRED_CONTENT)
    raised = set(tf) | set(sem)
    return {
        "item_id": view["item_id"], "artifact_produced": True, "function_performed": not tf,
        "task_form_failures": tf, "semantic_failures": sorted(set(sem)),
        "fidelity": {"content_coverage": 4, "immutable_detail_accuracy": 2, "qualification_preservation": 2,
                     "unsupported_additions": 2},
        "style": {d: 3 for d in v2.STYLE_DIMENSIONS}, "quality": {d: 3 for d in v2.QUALITY_DIMENSIONS},
        "dismissed_signals": {s: "mock" for s in view["deterministic_signals"]
                              if not (v2.SIGNAL_CONFIRMED_BY[s] & raised)},
        "rationale": "mock",
    }


class MockJudge:
    def __init__(self, scorer, fn=rule_item, fail_on=None):
        self.scorer, self._fn, self.calls, self._fail_on = scorer, fn, 0, fail_on

    is_test_double = False  # stands in for HFJudgeClient

    def judge(self, view):
        self.calls += 1
        if self._fail_on and self._fail_on(view):
            raise ValueError("unparseable")
        return self._fn(view)


class MockBackend:
    def __init__(self, identity, log, fail_after=None):
        self.identity, self.log, self.fail_after = identity, log, fail_after

    def generate(self, request):
        if self.fail_after is not None and len(self.log) >= self.fail_after:
            raise RuntimeError("injected crash (CUDA error)")
        self.log.append((self.identity.name, request.constraints.unit_id, request.sample_index))
        # Deterministic in the seed, as seeded sampling is on one host.
        text = (f"  I sorted 12 boxes with Marta Lindqvist (seed {request.seed}). We worked all day. "
                "It was tiring. I was only partly satisfied.  ")
        return GenerationResult(text=text, identity=self.identity, prompt_sha256=sha256_text(request.prompt),
                                new_tokens=12, input_ids_sha256="i" * 64)


class FakeProbe:
    def __init__(self, gpus=None, packages=None, disk=500.0):
        self._gpus = [{"name": "Mock L4", "total_mib": 23034, "free_mib": 22000}] if gpus is None else gpus
        self._packages = packages or {"torch": "2.9.0", "transformers": "4.57.1", "peft": "0.17.1",
                                      "bitsandbytes": "0.48.1", "accelerate": "1.10.1", "tokenizers": "0.22.1"}
        self._disk = disk

    def gpus(self):
        return self._gpus

    def packages(self):
        return dict(self._packages)

    def disk_free_gb(self, path):
        return self._disk


def snapshot(root: Path, name: str) -> Path:
    d = root / "snapshots" / name
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"weights-" + name.encode())
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    return d


@pytest.fixture
def setup(tmp_path):
    units = tmp_path / "units.jsonl"
    units.write_text("".join(json.dumps(unit(i).to_dict()) + "\n" for i in range(3)), encoding="utf-8")
    model = snapshot(tmp_path / "qwen", REV)
    judge = snapshot(tmp_path / "phi", JUDGE_REV)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"lora")
    (adapter / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    pairs = tmp_path / "validation_pairs.jsonl"
    pairs.write_text("".join(json.dumps({"unit": unit(100 + i).to_dict(), "text": AUTHOR}) + "\n"
                             for i in range(N_DOCS)), encoding="utf-8")
    spec = {
        "schema": "guarded-gpu-run-v1", "run_name": "t", "partition": "synthetic", "root_seed": 7,
        "units": {"path": units.name, "sha256": sha256_file(units)},
        "model": {"repo": "Qwen/Qwen3-8B", "revision": REV, "snapshot_dir": str(model),
                  "weights_sha256": {"model.safetensors": sha256_file(model / "model.safetensors")}},
        "adapters": {"lora": {"dir": "adapter", "weights_sha256": sha256_file(adapter / "adapter_model.safetensors"),
                              "config_sha256": sha256_file(adapter / "adapter_config.json")}},
        "decoding": dict(fx.DECODING), "load": dict(fx.LOAD),
        "generators": [
            {"name": "base_v1", "serializer": "semantic-plan-v1", "adapter": None, "scale": None, "samples": 1},
            {"name": "base_v3", "serializer": "guarded-v3-task-explicit", "adapter": None, "scale": None, "samples": 2},
            {"name": "lora_v3", "serializer": "guarded-v3-task-explicit", "adapter": "lora", "scale": 0.5, "samples": 2},
        ],
        "judge": {"name": "phi4", "model": "microsoft/phi-4", "revision": JUDGE_REV, "snapshot_dir": str(judge),
                  "judge_generators": ["base_v3", "lora_v3"], "validation_pairs": pairs.name,
                  "validation_pairs_sha256": sha256_file(pairs)},
        "out_dir": "out",
        "requirements": {"min_gpu_free_mib": 20000, "min_disk_free_gb": 40, "packages": {"torch": "2.9.0"}},
        "cost": {"hourly_rate_usd": 1.0, "budget_usd": 50.0},
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path, spec


def factories(gen_log, *, fail_after=None, judge_fail_on=None, judges=None):
    judges = [] if judges is None else judges

    def backend_factory(identity, model_dir, adapter_dir):
        assert model_dir.name == REV
        assert (adapter_dir is not None) == (identity.adapter_sha256 is not None)
        return MockBackend(identity, gen_log, fail_after)

    def judge_factory(scorer, model_dir):
        assert model_dir.name == JUDGE_REV and scorer.model_version == JUDGE_REV
        j = MockJudge(scorer, fail_on=judge_fail_on)
        judges.append(j)
        return j

    return {"backend_factory": backend_factory, "judge_factory": judge_factory}


def write(path, spec):
    path.write_text(json.dumps(spec), encoding="utf-8")
    return load_spec(path)


def tree(out: Path) -> dict[str, bytes]:
    # The judge's session id names the run (and so the out_dir); everything else must match.
    skip = {"cost_ledger.json", "runner_manifest.json", "status.json", "handoff.json", "phi4.scorer.json"}
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*"))
            if p.is_file() and p.name not in skip}


# --------------------------------------------------------------------------- spec


@pytest.mark.parametrize("mutate, match", [
    (lambda s: s.update(partition="exposed_holdout"), "partition"),
    (lambda s: s.update(root_seed=True), "root_seed"),
    (lambda s: s.update(extra=1), "unknown spec keys"),
    (lambda s: s["generators"][2].update(adapter="nope"), "unknown adapter"),
    (lambda s: s["generators"][2].update(scale=None), "adapter and scale"),
    (lambda s: s["generators"][1].update(name="base_v1"), "unique"),
    (lambda s: s["generators"][0].update(serializer="v9"), "serializer"),
    (lambda s: s["generators"][0].update(samples=0), "samples"),
    (lambda s: s["decoding"].update(temprature=0.7), "generator"),
    (lambda s: s["judge"].update(judge_generators=["ghost"]), "unknown generators"),
    (lambda s: s["cost"].update(hourly_rate_usd=None), "budget needs an hourly rate"),
    (lambda s: s.update(partition="fresh_holdout"), "intake manifest"),
])
def test_bad_specs_are_refused(setup, mutate, match):
    path, spec = setup
    spec = copy.deepcopy(spec)
    mutate(spec)
    with pytest.raises(RunnerError, match=match):
        write(path, spec)


def test_identities_pin_revision_adapter_decoding_and_scale(setup):
    path, _ = setup
    spec = load_spec(path)
    ids = {g.name: spec.identity(g) for g in spec.generators}
    assert ids["lora_v3"].adapter_scale == 0.5 and ids["lora_v3"].adapter_sha256 == spec.raw["adapters"]["lora"]["weights_sha256"]
    assert ids["base_v1"].adapter_sha256 is None and ids["base_v1"].model_revision == REV
    assert len({i.sha256() for i in ids.values()}) == 3


# --------------------------------------------------------------------------- preflight


def test_preflight_passes_on_a_complete_host(setup):
    path, _ = setup
    report = preflight(load_spec(path), FakeProbe())
    assert report["ok"], [c for c in report["checks"] if not c["ok"]]
    assert report["estimate"]["generations"] == 3 * 5


@pytest.mark.parametrize("breakage, check", [
    ("no_gpu", "gpu_available"), ("small_gpu", "gpu_memory"), ("no_peft", "dependencies_installed"),
    ("drift", "dependencies_match_lock"), ("disk", "disk_space"), ("weights", "model_snapshot"),
    ("adapter", "adapter:lora"), ("judge_dir", "judge_snapshot"), ("units", "units"),
    ("budget", "budget_covers_estimate"), ("pairs", "judge_validation_pairs"),
])
def test_preflight_reports_each_failure(setup, breakage, check):
    path, spec = setup
    probe = FakeProbe()
    base = path.parent
    if breakage == "no_gpu":
        probe = FakeProbe(gpus=[])
    elif breakage == "small_gpu":
        probe = FakeProbe(gpus=[{"name": "T4", "total_mib": 15360, "free_mib": 15000}])
    elif breakage == "no_peft":
        probe = FakeProbe(packages={"torch": "2.9.0", "transformers": "4"})
    elif breakage == "drift":
        probe = FakeProbe(packages={**FakeProbe().packages(), "torch": "2.1.0"})
    elif breakage == "disk":
        probe = FakeProbe(disk=3.0)
    elif breakage == "weights":
        (Path(spec["model"]["snapshot_dir"]) / "model.safetensors").write_bytes(b"tampered")
    elif breakage == "adapter":
        (base / "adapter" / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    elif breakage == "judge_dir":
        Path(spec["judge"]["snapshot_dir"]).rename(Path(spec["judge"]["snapshot_dir"]).with_name("main"))
    elif breakage == "units":
        (base / "units.jsonl").write_text("", encoding="utf-8")
    elif breakage == "budget":
        spec["cost"]["budget_usd"] = 0.01
        write(path, spec)
    elif breakage == "pairs":
        (base / "validation_pairs.jsonl").write_text("", encoding="utf-8")
    report = preflight(load_spec(path), probe)
    failed = {c["check"] for c in report["checks"] if not c["ok"]}
    assert not report["ok"] and check in failed


def test_preflight_refuses_units_carrying_the_reference_text(setup):
    path, _ = setup
    (path.parent / "units.jsonl").write_text(json.dumps(unit(0, with_reference=True).to_dict()) + "\n", encoding="utf-8")
    spec = json.loads(path.read_text(encoding="utf-8"))
    spec["units"]["sha256"] = sha256_file(path.parent / "units.jsonl")
    report = preflight(write(path, spec), FakeProbe())
    assert "reference_text" in next(c["detail"] for c in report["checks"] if c["check"] == "units")


def test_run_refuses_to_start_when_preflight_fails(setup):
    path, _ = setup
    with pytest.raises(RunnerError, match="gpu_available"):
        run(load_spec(path), probe=FakeProbe(gpus=[]), **factories([]))


def test_real_partitions_need_a_rate_clean_code_and_a_private_out_dir(setup, tmp_path):
    path, spec = setup
    spec = copy.deepcopy(spec)
    spec["partition"] = "development"
    spec["cost"] = {"hourly_rate_usd": None}
    report = preflight(write(path, spec), FakeProbe(), repo=tmp_path)  # tmp_path is not a git repo
    failed = {c["check"] for c in report["checks"] if not c["ok"]}
    assert {"hourly_rate_recorded", "code_clean"} <= failed


def test_estimate_states_its_assumptions(setup):
    path, _ = setup
    spec = load_spec(path)
    e = estimate(spec, 43, validation_pairs=20)
    assert e["generations"] == 43 * 5 and e["judge_calls"] == 43 * 4
    assert e["label"].startswith("ESTIMATE") and e["assumptions"]["decode_tokens_per_s"] == 15
    assert e["estimated_cost_usd"] == pytest.approx(e["billed_hours_with_setup_and_buffer"] * 1.0, abs=0.01)


# --------------------------------------------------------------------------- generation, resume


def test_clean_run_generates_validates_judges_and_hands_off(setup):
    path, _ = setup
    log, judges = [], []
    status = run(load_spec(path), probe=FakeProbe(), **factories(log, judges=judges))
    out = path.parent / "out"
    assert status["phase"] == "complete" and status["stopped"] is None
    assert len(log) == 3 * 5
    assert status["judge"]["validation"] == "passed", status["judge"]
    assert status["judge"]["judged"] == 3 * 4  # base_v3 and lora_v3 only
    row = json.loads((out / "generations" / "lora_v3.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert {"backend_sha256", "prompt_sha256", "input_ids_sha256", "seed", "new_tokens"} <= set(row)
    handoff = json.loads((out / "handoff.json").read_text(encoding="utf-8"))
    assert handoff["files"]["generations/base_v1.jsonl"] == sha256_file(out / "generations" / "base_v1.jsonl")
    ledger = json.loads((out / "cost_ledger.json").read_text(encoding="utf-8"))
    assert ledger["sessions"][0]["generations"] == 15 and ledger["runner_cost_usd"] is not None
    validation = json.loads((out / "judge_validation.json").read_text(encoding="utf-8"))
    assert validation["thresholds"] == THRESHOLDS and "Marta" not in json.dumps(validation)  # counts only


def test_crash_then_resume_equals_a_clean_run(setup, tmp_path):
    path, spec = setup
    clean_log = []
    run(load_spec(path), probe=FakeProbe(), **factories(clean_log))
    clean = tree(path.parent / "out")

    spec2 = dict(spec, out_dir="out2")
    s2 = write(path, spec2)
    log = []
    with pytest.raises(RuntimeError, match="injected crash"):
        run(s2, probe=FakeProbe(), **factories(log, fail_after=7))
    assert len(log) == 7
    status = run(s2, probe=FakeProbe(), **factories(log))
    assert status["phase"] == "complete" and len(log) == 15  # nothing generated twice
    assert tree(path.parent / "out2") == clean
    ledger = json.loads((path.parent / "out2" / "cost_ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["sessions"]) == 2


def test_a_torn_last_line_is_recovered_and_regenerated(setup):
    path, _ = setup
    spec = load_spec(path)
    run(spec, probe=FakeProbe(), **factories([]))
    clean = tree(path.parent / "out")
    f = path.parent / "out" / "generations" / "lora_v3.jsonl"
    data = f.read_bytes()
    f.write_bytes(data[: len(data) - 25])  # power loss mid-write
    log = []
    status = run(spec, probe=FakeProbe(), **factories(log))
    assert status["generators"]["lora_v3"]["recovered_torn_line"] is True
    assert len(log) == 1 and tree(path.parent / "out") == clean


def test_a_damaged_middle_line_stops_the_run(setup):
    path, _ = setup
    spec = load_spec(path)
    run(spec, probe=FakeProbe(), **factories([]))
    f = path.parent / "out" / "generations" / "base_v3.jsonl"
    lines = f.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1][:20]
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RunnerError, match="damaged"):
        run(spec, probe=FakeProbe(), **factories([]))


@pytest.mark.parametrize("field, value", [("seed", 1), ("prompt_sha256", "0" * 64), ("backend_sha256", "0" * 64)])
def test_stored_rows_with_other_provenance_are_refused(setup, field, value):
    path, _ = setup
    spec = load_spec(path)
    run(spec, probe=FakeProbe(), **factories([]))
    f = path.parent / "out" / "generations" / "base_v3.jsonl"
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    rows[0][field] = value
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(RunnerError, match="provenance"):
        run(spec, probe=FakeProbe(), **factories([]))


def test_duplicate_rows_are_refused(tmp_path):
    f = tmp_path / "g.jsonl"
    f.write_text('{"unit_id": "a", "sample_index": 0}\n{"unit_id": "a", "sample_index": 0}\n', encoding="utf-8")
    with pytest.raises(RunnerError, match="duplicate"):
        CheckpointLog(f, lambda r: (r["unit_id"], r["sample_index"]))


def test_a_changed_spec_cannot_reuse_the_out_dir(setup):
    path, spec = setup
    run(load_spec(path), probe=FakeProbe(), **factories([]))
    spec = copy.deepcopy(spec)
    spec["decoding"]["temperature"] = 0.9
    s = write(path, spec)
    assert not next(c for c in preflight(s, FakeProbe())["checks"] if c["check"] == "resume_compatible")["ok"]
    with pytest.raises(RunnerError, match="different run spec"):
        run(s, skip_preflight=True, **factories([]))


def test_a_backend_reporting_another_identity_is_refused(setup):
    path, _ = setup
    import dataclasses

    def lying(identity, model_dir, adapter_dir):
        return MockBackend(dataclasses.replace(identity, adapter_scale=1.0) if identity.adapter_scale else
                           dataclasses.replace(identity, serializer="semantic-plan-v2"), [])

    with pytest.raises(RunnerError, match="different identity"):
        run(load_spec(path), probe=FakeProbe(), backend_factory=lying, judge_factory=factories([])["judge_factory"])


# --------------------------------------------------------------------------- budget


def test_budget_stop_is_clean_and_resumable(setup):
    path, spec = setup
    spec = copy.deepcopy(spec)
    spec["cost"] = {"hourly_rate_usd": 3600.0, "budget_usd": 100.0, "assumed_decode_tokens_per_s": 234,
                    "assumed_mean_new_tokens": 234}
    s = write(path, spec)
    t = [0.0]

    def clock():
        t[0] += 10.0  # each clock read: 10 s = 10 USD at this rate
        return t[0]

    log = []
    status = run(s, skip_preflight=True, clock=clock, **factories(log))
    assert status["stopped"].startswith("budget") and status["phase"] == "generate"
    assert 0 < len(log) < 15
    assert not (path.parent / "out" / "handoff.json").exists()
    spec["cost"]["budget_usd"] = None
    spec["cost"]["hourly_rate_usd"] = 3600.0
    # Raising the budget is a spec change; the operator records it as a new authorization.
    s2 = write(path, spec)
    with pytest.raises(RunnerError, match="different run spec"):
        run(s2, skip_preflight=True, **factories([]))


def test_budget_resume_with_the_same_spec_continues(setup):
    path, spec = setup
    spec = copy.deepcopy(spec)
    spec["cost"] = {"hourly_rate_usd": 3600.0, "budget_usd": 1e9}
    s = write(path, spec)
    log = []
    with pytest.raises(RuntimeError):
        run(s, skip_preflight=True, **factories(log, fail_after=3))
    status = run(s, skip_preflight=True, **factories(log))
    assert status["phase"] == "complete" and len(log) == 15


# --------------------------------------------------------------------------- judge gate


def test_a_judge_that_fails_validation_judges_nothing(setup):
    path, _ = setup
    judges = []
    f = factories([], judges=judges)

    def blind(scorer, model_dir):  # approves everything: misses every corruption
        j = MockJudge(scorer, fn=lambda v: {**rule_item(v), "task_form_failures": [], "semantic_failures": [],
                                             "function_performed": True,
                                             "dismissed_signals": {s: "x" for s in v["deterministic_signals"]}})
        judges.append(j)
        return j

    status = run(load_spec(path), probe=FakeProbe(), backend_factory=f["backend_factory"], judge_factory=blind)
    assert status["judge"]["validation"] == "failed" and status["judge"]["judged"] == 0
    assert not (path.parent / "out" / "judge" / "phi4.items.jsonl").exists()


def test_too_few_validation_items_fail_closed(setup):
    path, spec = setup
    pairs = path.parent / "validation_pairs.jsonl"
    pairs.write_text("".join(pairs.read_text(encoding="utf-8").splitlines(keepends=True)[:3]), encoding="utf-8")
    spec = copy.deepcopy(spec)
    spec["judge"]["validation_pairs_sha256"] = sha256_file(pairs)
    status = run(write(path, spec), probe=FakeProbe(), **factories([]))
    assert status["judge"]["validation"] == "failed"
    assert any("too few" in r for r in status["judge"]["validation_failed_because"])


def test_judge_answers_are_cached_across_restarts(setup):
    path, _ = setup
    spec = load_spec(path)
    judges = []
    run(spec, probe=FakeProbe(), **factories([], judges=judges))
    first = judges[0].calls
    assert first > 0
    run(spec, probe=FakeProbe(), **factories([], judges=judges))
    assert judges[1].calls == 0  # validation record and every judgment reused


def test_unanswered_judge_items_stay_missing_and_are_retried_on_resume(setup):
    path, _ = setup
    spec = load_spec(path)
    calls = {"n": 0}

    def flaky(view):  # every third selection-phase call fails to parse; validation is unaffected
        if "(seed" not in view["candidate_text"]:
            return False
        calls["n"] += 1
        return calls["n"] % 3 == 0

    status = run(spec, probe=FakeProbe(), **factories([], judge_fail_on=flaky))
    assert status["judge"]["validation"] == "passed"
    assert status["judge"]["unanswered"] == 4 and status["judge"]["judged"] == 12 - 4
    items = (path.parent / "out" / "judge" / "phi4.items.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(items) == 8  # no placeholder verdict is written for an unanswered item
    status = run(spec, probe=FakeProbe(), **factories([]))
    assert status["judge"]["unanswered"] == 0 and status["judge"]["judged"] == 12


# --------------------------------------------------------------------------- hand-off to the harness


def test_runner_output_replays_through_the_harness(setup):
    path, spec = setup
    s = load_spec(path)
    run(s, probe=FakeProbe(), **factories([]))
    out = path.parent / "out"
    ident = lambda g: {**s.identity(g).to_dict(), "kind": "replay"}  # noqa: E731
    gens = {g.name: g for g in s.generators}
    cfg = {
        "schema": "guarded-benchmark-v1", "run_name": "handoff", "root_seed": spec["root_seed"],
        "units_path": "units.jsonl", "data_partition": "synthetic",
        "evaluation_scorer_prompt_sha256": "f" * 64, "evaluation_scorer_model": "claude",
        "backends": {n: {"type": "replay", "identity": ident(g), "path": f"out/generations/{n}.jsonl"}
                     for n, g in gens.items()},
        "judges": {"phi4": {"type": "replay", "path": "out/judge/phi4.items.jsonl",
                            "scorer": json.loads((out / "judge" / "phi4.scorer.json").read_text(encoding="utf-8")),
                            "validation": "out/judge_validation.json"}},
        "verifier_sets": {"lexical": [{"type": "contract_deterministic"}, {"type": "anchors"}, {"type": "task_form_heuristics"}],
                          "judged": [{"type": "contract_deterministic"}, {"type": "anchors"}, {"type": "task_form_heuristics"},
                                   {"type": "judge", "judge": "phi4"}]},
        "arms": [
            {"name": "A1", "generate": [["base_v1", 1]], "verifiers": "lexical",
             "policy": {"selection": "passthrough", "require_semantic_judgment": False}},
            {"name": "A4", "generate": [["base_v3", 2], ["lora_v3", 2]], "verifiers": "judged", "policy": {}},
        ],
        "comparisons": [["A4", "A1"]],
    }
    bench = build(cfg, base_dir=path.parent)
    report = harness_run(bench, path.parent / "harness_out")
    assert report["arms"]["A1"]["delivered"] == 3
    a4 = report["arms"]["A4"]
    assert a4["accepted"] + a4["abstained"] + a4.get("fallback", 0) == 3
    assert a4["accepted"] == 3  # mock texts carry both anchors; the mock judge finds no failure


def test_harness_config_is_filled_from_the_completed_run(setup):
    from authorship_shift.guarded.runner import harness_config

    path, spec = setup
    s = load_spec(path)
    template = json.loads((Path(__file__).resolve().parents[1] / "configs" / "experiment_f" /
                           "benchmark.template.json").read_text(encoding="utf-8"))
    with pytest.raises(FileNotFoundError):
        harness_config(s, template)  # no run yet
    run(s, probe=FakeProbe(), **factories([]))
    # the template names the Experiment F generators; this spec's generators have the same names
    cfg = harness_config(s, template)
    assert cfg["root_seed"] == 7 and cfg["data_partition"] == "synthetic"
    assert set(cfg["backends"]) == {"base_v1", "base_v3", "lora_v3"}
    assert cfg["backends"]["lora_v3"]["identity"]["kind"] == "replay"
    assert cfg["backends"]["lora_v3"]["identity"]["adapter_scale"] == 0.5
    bench = build(cfg, base_dir=path.parent)
    report = harness_run(bench, path.parent / "harness_out")
    assert set(report["arms"]) == {"A1", "A2", "A3", "A4", "A4c"}
    assert report["arms"]["A1"]["delivered"] == 3 and report["arms"]["A4c"]["delivered"] == 3
    bad = dict(template, root_seed=1)
    with pytest.raises(RunnerError, match="root_seed"):
        harness_config(s, bad)
