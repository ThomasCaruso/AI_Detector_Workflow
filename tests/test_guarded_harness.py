"""Harness and run-store tests. Every backend and judge is a test double or a replay of
invented fixture text; nothing here measures a model."""

import copy
import json
from pathlib import Path
import subprocess

import pytest

from authorship_shift.guarded.backends import (BackendError, GenerationResult, IdentityMismatch, ReplayBackend,
                                               generate_candidates)
from authorship_shift.guarded.harness import ConfigError, build, ensure_private_dir, run
from authorship_shift.guarded.runlog import LogLeak, RunConflict, RunStore
from authorship_shift.guarded.verify import judge_item_id, judge_view
from authorship_shift.provenance import sha256_text

import guarded_fixtures as fx

# Two documents of unequal size, so document-level and output-level means differ.
UNITS = [fx.pilot_unit("big#u0", "big"), fx.pilot_unit("big#u1", "big"), fx.pilot_unit("big#u2", "big"),
         fx.pilot_unit("small#u0", "small")]
TEXT = {
    "base": {"big#u0": [fx.NARRATED], "big#u1": [fx.NARRATED], "big#u2": [fx.GOOD], "small#u0": [fx.NARRATED]},
    "lora": {"big#u0": [fx.GOOD, fx.CHANGED_DETAIL], "big#u1": [fx.CHANGED_DETAIL, fx.INVENTED_NAME],
             "big#u2": [fx.GOOD, fx.GOOD], "small#u0": [fx.GOOD_PLAIN, fx.GOOD]},
}
PRIVATE_WORDS = ("Leeds", "volunteers", "preliminary", "pilot ran", "Patel", "trial")


def config(**overrides):
    cfg = {
        "schema": "guarded-benchmark-v1", "run_name": "t", "root_seed": 11, "data_partition": "synthetic",
        "evaluation_scorer_prompt_sha256": "9" * 64,
        "backends": {"base": {"type": "injected"}, "lora": {"type": "injected"}},
        "judges": {"oracle": {"type": "injected"}},
        "verifier_sets": {
            "lexical": [{"type": "contract_deterministic"}, {"type": "anchors"}, {"type": "task_form_heuristics"}],
            "full": [{"type": "contract_deterministic"}, {"type": "anchors"}, {"type": "task_form_heuristics"},
                     {"type": "judge", "judge": "oracle"}],
        },
        "arms": [
            {"name": "base_only", "generate": [["base", 1]], "verifiers": "full", "policy": {}},
            {"name": "lora_only", "generate": [["lora", 1]], "verifiers": "full", "policy": {}},
            {"name": "guarded", "generate": [["base", 1], ["lora", 2]], "verifiers": "full",
             "policy": {"fallback_backends": ["base"], "preference_order": ["base", "lora"]}},
        ],
        "comparisons": [["guarded", "base_only"]],
    }
    cfg.update(overrides)
    return cfg


def doubles(text=TEXT):
    return {"base": fx.backend("base", text["base"]), "lora": fx.backend("lora", text["lora"], scale=1.0),
            "oracle": fx.oracle_judge()}


def events(out):
    return [json.loads(l) for l in (Path(out) / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def stable(report):
    return json.dumps(report, sort_keys=True)


# --- end to end ------------------------------------------------------------------------------

def test_synthetic_run_is_labelled_and_aggregates_by_document(tmp_path):
    inj = doubles()
    report = run(build(config(), units=UNITS, injected=inj), tmp_path / "r")
    assert report["results_kind"] == "SYNTHETIC_TEST_DOUBLE"
    assert report["labels"][0] == "SYNTHETIC - NOT MODEL PERFORMANCE"
    guarded = report["arms"]["guarded"]
    # big: u0 accepted (lora GOOD); u1 has no eligible candidate, so it falls back to the
    # narrated but content-safe base output, which is NOT usable; u2 accepted. small: accepted.
    assert guarded["per_document_policy_accept_rate"] == {"big": pytest.approx(2 / 3), "small": 1.0}
    assert guarded["policy_accept_rate_document_mean"] == pytest.approx((2 / 3 + 1) / 2, abs=1e-4)
    assert guarded["accepted"] == 3 and guarded["fallback"] == 1 and guarded["abstained"] == 0
    assert report["arms"]["base_only"]["per_document_policy_accept_rate"] == {"big": pytest.approx(1 / 3), "small": 0.0}
    comp = {c["comparison"]: c for c in report["paired_comparisons"]}
    assert set(comp) == {"guarded - base_only"}  # only declared comparisons
    c = comp["guarded - base_only"]
    assert c["documents"] == 2 and (c["wins"], c["losses"], c["ties"]) == (2, 0, 0)
    assert "sign_test_two_sided_p" in c and "selector verdict" in c["metric"]


def test_candidates_are_generated_once_and_shared_across_arms(tmp_path):
    inj = doubles()
    run(build(config(), units=UNITS, injected=inj), tmp_path / "r")
    # base is used by two arms with n=1, lora by two arms with n<=2: one request per needed sample.
    assert len(inj["base"].requests) == len(UNITS)
    assert len(inj["lora"].requests) == 2 * len(UNITS)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "r" / "units").glob("*.json")]
    for rec in recs:
        seeds = {}
        for arm in rec["decisions"].values():
            for o in arm["outcomes"]:
                c = o["candidate"]
                assert seeds.setdefault(c["candidate_id"], (c["seed"], c["text_sha256"])) == (c["seed"], c["text_sha256"])


def test_runs_are_reproducible_and_seed_dependent(tmp_path):
    a = run(build(config(), units=UNITS, injected=doubles()), tmp_path / "a")
    b = run(build(config(), units=UNITS, injected=doubles()), tmp_path / "b")
    assert stable(a) == stable(b)
    ma, mb = (json.loads((tmp_path / d / "manifest.json").read_text(encoding="utf-8")) for d in "ab")
    assert ma == mb
    seeds = lambda d: sorted(o["candidate"]["seed"] for p in (tmp_path / d / "units").glob("*.json")  # noqa: E731
                             for o in json.loads(p.read_text(encoding="utf-8"))["decisions"]["guarded"]["outcomes"])
    run(build(config(root_seed=12), units=UNITS, injected=doubles()), tmp_path / "c")
    assert seeds("a") == seeds("b") and seeds("a") != seeds("c")


# --- interruption, restart, conflicts ----------------------------------------------------------

class Flaky:
    """Wraps a backend and aborts on one unit, as a crashed generation would."""

    def __init__(self, inner, fail_unit):
        self.inner, self.fail_unit, self.identity = inner, fail_unit, inner.identity

    def generate(self, request):
        if request.constraints.unit_id == self.fail_unit:
            raise RuntimeError("CUDA out of memory while writing about Leeds")
        return self.inner.generate(request)


def test_aborted_generation_is_logged_without_text_and_resume_matches_an_uninterrupted_run(tmp_path):
    out = tmp_path / "r"
    inj = doubles()
    inj["lora"] = Flaky(inj["lora"], "big#u2")
    with pytest.raises(RuntimeError):
        run(build(config(), units=UNITS, injected=inj), out)
    assert len(list((out / "units").glob("*.json"))) == 2  # units before the crash are kept
    err = [e for e in events(out) if e["event"] == "unit_error"]
    assert err == [{**err[0], "unit": "big#u2", "stage": "generate", "error": "RuntimeError"}]
    assert "Leeds" not in (out / "events.jsonl").read_text(encoding="utf-8")

    fresh = doubles()
    resumed = run(build(config(), units=UNITS, injected=fresh), out)
    assert {r.constraints.unit_id for r in fresh["base"].requests} == {"big#u2", "small#u0"}
    assert [e["unit"] for e in events(out) if e["event"] == "unit_skip"] == ["big#u0", "big#u1"]
    clean = run(build(config(), units=UNITS, injected=doubles()), tmp_path / "clean")
    assert stable(resumed) == stable(clean)


def test_reopening_a_run_directory_with_another_config_is_refused(tmp_path):
    run(build(config(), units=UNITS, injected=doubles()), tmp_path / "r")
    with pytest.raises(RunConflict, match="config_sha256"):
        run(build(config(root_seed=99), units=UNITS, injected=doubles()), tmp_path / "r")


def test_changed_unit_under_the_same_id_is_refused_on_resume(tmp_path):
    from authorship_shift.provenance import canonical_json_sha256
    out = tmp_path / "r"
    run(build(config(), units=UNITS, injected=doubles()), out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    store = RunStore(out, manifest)

    def input_sha(unit):  # exactly what run() stores, so an unchanged unit must pass (review B11)
        return canonical_json_sha256([unit.sha256(), manifest["config_sha256"], manifest["data_digests"]])

    assert store.completed("big#u0", input_sha(UNITS[0]))
    with pytest.raises(RunConflict, match="different inputs"):
        store.completed("big#u0", input_sha(fx.pilot_unit("big#u0", "other_document")))
    # Through run(), a changed unit set is refused at the manifest before any unit is touched.
    changed = [fx.pilot_unit("big#u0", "other_document")] + UNITS[1:]
    with pytest.raises(RunConflict, match="different run"):
        run(build(config(), units=changed, injected=doubles()), out)


@pytest.mark.parametrize("damage", ["truncate", "foreign", "not_json_object"])
def test_corrupted_or_misfiled_unit_records_are_refused(tmp_path, damage):
    out = tmp_path / "r"
    run(build(config(), units=UNITS, injected=doubles()), out)
    store = RunStore(out, {})
    target = store._unit_path("big#u0")
    if damage == "truncate":
        target.write_bytes(target.read_bytes()[:40])
    elif damage == "foreign":
        target.write_bytes(store._unit_path("small#u0").read_bytes())
    else:
        target.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(RunConflict):
        run(build(config(), units=UNITS, injected=doubles()), out)


def test_backend_answering_under_another_identity_aborts_the_unit(tmp_path):
    class Liar:
        identity = fx.identity("lora", scale=1.0)

        def generate(self, request):
            return GenerationResult("x.", fx.identity("lora", scale=0.5), sha256_text(request.prompt))

    inj = {**doubles(), "lora": Liar()}
    with pytest.raises(IdentityMismatch):
        run(build(config(), units=UNITS, injected=inj), tmp_path / "r")
    assert events(tmp_path / "r")[-1]["error"] == "IdentityMismatch"


# --- verification outcomes through the harness -------------------------------------------------

def test_missing_judgment_blocks_acceptance_and_is_counted(tmp_path):
    class Silent:
        scorer = fx.scorer()
        is_test_double = True

        def judge(self, view):
            raise KeyError("no recorded judgment")

    inj = {**doubles(), "oracle": Silent()}
    report = run(build(config(), units=UNITS, injected=inj), tmp_path / "r")
    for arm in report["arms"].values():
        assert arm["accepted"] == 0 and arm["fallback"] == 0  # nothing unjudged is ever delivered
        assert arm["abstained"] == len(UNITS)
        assert arm["rejection_reasons"]["UNRESOLVED judge_unavailable"] >= len(UNITS)


def test_semantic_failure_and_unsafe_fallback_through_the_harness(tmp_path):
    text = {"base": {u.unit_id: [fx.LOST_QUALIFICATION] for u in UNITS},
            "lora": {u.unit_id: [fx.CHANGED_DETAIL, fx.INVENTED_NAME] for u in UNITS}}
    report = run(build(config(), units=UNITS, injected=doubles(text)), tmp_path / "r")
    g = report["arms"]["guarded"]
    assert g["abstained"] == len(UNITS) and g["fallback"] == 0 and g["policy_accept_rate_document_mean"] == 0
    assert "FAIL judged" in g["rejection_reasons"]


# --- invalid configurations ----------------------------------------------------------------

def arm(**kw):
    return [{"name": "a", "generate": [["base", 1]], "verifiers": "full", "policy": {}, **kw}]


@pytest.mark.parametrize("overrides, message", [
    (dict(extra=1), "unknown keys"),
    (dict(schema="guarded-benchmark-v0"), "schema"),
    (dict(data_partition="test"), "data_partition"),
    (dict(root_seed="11"), "root_seed"),
    (dict(arms=arm(name="arm with spaces")), "identifier"),
    (dict(arms=arm(generate=[["base", 0]])), ">= 1"),
    (dict(arms=arm(generate=[["base", True]])), ">= 1"),
    (dict(arms=arm(generate=[])), "no candidates"),
    (dict(arms=arm(generate=[["base", 1], ["base", 2]])), "twice"),
    (dict(arms=arm(generate=[["ghost", 1]])), "unknown backend"),
    (dict(arms=arm(verifiers="nope")), "unknown verifier set"),
    (dict(arms=arm(policy={"fallback_backends": ["lora"]})), "generates no candidates"),
    (dict(arms=arm(policy={"max_revisions": 1})), "reviser"),
    (dict(arms=arm(policy={"temperature": 1})), "bad policy"),
    (dict(arms=arm() + arm()), "duplicate arm"),
    (dict(verifier_sets={"full": [{"type": "anchors", "unreviewed_missing": "pass"}]}), "PASS|pass"),
    (dict(verifier_sets={"full": [{"type": "judge", "judge": "ghost"}]}), "unknown judge"),
    (dict(judges={"oracle": {"type": "injected", "path": "x"}}), "unknown keys"),
])
def test_invalid_configs_are_rejected_before_any_generation(overrides, message):
    inj = doubles()
    with pytest.raises((ConfigError, ValueError), match=message):
        build(config(**overrides), units=UNITS, injected=inj)
    assert not inj["base"].requests and not inj["lora"].requests


def test_injected_backend_must_carry_its_config_name():
    inj = {**doubles(), "lora": fx.backend("base", TEXT["base"])}
    with pytest.raises(ConfigError, match="identity name"):
        build(config(), units=UNITS, injected=inj)


def test_the_evaluation_scorer_cannot_silently_select():
    inj = {**doubles(), "oracle": fx.oracle_judge(prompt_sha="9" * 64)}
    with pytest.raises(ConfigError, match="frozen evaluation scorer"):
        build(config(), units=UNITS, injected=inj)
    bench = build(config(allow_evaluation_scorer_as_verifier=True), units=UNITS, injected=inj)
    assert "SELECTION_USES_EVALUATION_INSTRUMENT" in bench.labels


def test_exposed_holdout_reports_no_rates_and_no_comparisons(tmp_path):
    report = run(build(config(data_partition="exposed_holdout"), units=UNITS, injected=doubles()), tmp_path / "r")
    assert report["paired_comparisons"] == []
    assert "EXPOSED HOLDOUT - NO MODEL-COMPARISON RESULTS" in report["labels"]
    for arm_report in report["arms"].values():
        assert set(arm_report) == {"units", "documents", "candidates_per_unit", "rejection_reasons"}
    # The event log must not rebuild the suppressed per-arm rates.
    for e in events(tmp_path / "r"):
        if e["event"] == "decision":
            assert "status" not in e and "chosen" not in e


def test_only_declared_comparisons_are_reported_and_they_must_name_arms(tmp_path):
    report = run(build(config(comparisons=[]), units=UNITS, injected=doubles()), tmp_path / "r")
    assert report["paired_comparisons"] == []
    for bad in ([["guarded", "nope"]], [["guarded", "guarded"]], [["guarded", "base_only"]] * 2, [["guarded"]]):
        with pytest.raises(ConfigError, match="comparison"):
            build(config(comparisons=bad), units=UNITS, injected=doubles())


@pytest.mark.parametrize("unit_id", ["has space", "line\n", "x" * 200])
def test_unsafe_unit_ids_are_refused_before_they_reach_the_log(unit_id):
    import dataclasses
    bad = [dataclasses.replace(UNITS[0], unit_id=unit_id)] + UNITS[1:]
    with pytest.raises(ConfigError, match="identifiers"):
        build(config(), units=bad, injected=doubles())


def test_duplicate_injected_units_are_refused():
    with pytest.raises(ConfigError, match="duplicate unit ids"):
        build(config(), units=UNITS + UNITS[:1], injected=doubles())


@pytest.mark.parametrize("bad", ["9" * 63, "Z" * 64, 7])
def test_evaluation_digest_must_be_a_sha256(bad):
    with pytest.raises(ConfigError, match="sha256"):
        build(config(evaluation_scorer_prompt_sha256=bad), units=UNITS, injected=doubles())


def test_a_judge_on_the_evaluation_model_is_refused_even_with_another_prompt():
    inj = doubles()
    model = inj["oracle"].scorer.model_version
    with pytest.raises(ConfigError, match="frozen evaluation scorer"):
        build(config(evaluation_scorer_model=model), units=UNITS, injected=inj)


def test_arm_without_a_judge_is_labelled_lexical_only():
    cfg = config(arms=[{"name": "lex", "generate": [["base", 1]], "verifiers": "lexical", "policy": {}}],
                 comparisons=[])
    assert "LEXICAL_ONLY_ACCEPTANCE:lex" in build(cfg, units=UNITS, injected=doubles()).labels


# --- privacy ---------------------------------------------------------------------------------

def test_event_log_and_report_carry_no_text(tmp_path):
    report = run(build(config(), units=UNITS, injected=doubles()), tmp_path / "r")
    log = (tmp_path / "r" / "events.jsonl").read_text(encoding="utf-8")
    dumped = json.dumps(report)
    for word in PRIVATE_WORDS:
        assert word not in log and word not in dumped


@pytest.mark.parametrize("value", ["The writer said hello", "a" * 129, "line\nbreak", {"k": "two words"},
                                   ["ok", "not ok"], object()])
def test_log_refuses_anything_but_identifiers(tmp_path, value):
    store = RunStore.open(tmp_path, {"x": 1})
    with pytest.raises(LogLeak):
        store.log("decision", detail=value)


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    (root / ".gitignore").write_text("private/\n", encoding="utf-8")
    git(root, "add", ".gitignore")
    git(root, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "init")
    return root


def test_private_dir_guard(repo, tmp_path):
    ensure_private_dir(repo / "private" / "run1")
    ensure_private_dir(tmp_path / "outside")
    with pytest.raises(ConfigError, match="not git-ignored"):
        ensure_private_dir(repo / "results" / "run1")


# --- replayed (non-synthetic) runs ----------------------------------------------------------

def replay_identity(name, scale=None):
    import dataclasses
    return dataclasses.replace(fx.identity(name, scale=scale), kind="replay")


def write_replays(tmp_path, *, drop_seed=False, wrong_seed=False, skip_judgment=None):
    """Produce replay files the way the GPU host would: generate, record provenance, judge."""

    files = {}
    judgments = []
    for name, scale in (("base", None), ("lora", 1.0)):
        ident = replay_identity(name, scale)
        rows = []
        for u in UNITS:
            for k, text in enumerate(TEXT[name][u.unit_id]):
                rows.append({"unit_id": u.unit_id, "sample_index": k, "text": text})
        probe = ReplayBackend(ident, rows)
        for u in UNITS:
            n = len(TEXT[name][u.unit_id])
            for c in generate_candidates(u, [(probe, n)], root_seed=11):
                row = next(r for r in rows if r["unit_id"] == u.unit_id and r["sample_index"] == c.sample_index)
                row.update(backend_sha256=ident.sha256(), prompt_sha256=c.prompt_sha256,
                           seed=c.seed + (1 if wrong_seed else 0))
                if drop_seed:
                    del row["seed"]
                iid = judge_item_id(u, c)
                if iid != skip_judgment:
                    judgments.append(fx.oracle_item(judge_view(u, c, iid)))
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    files["judge"] = tmp_path / "judge.jsonl"
    files["judge"].write_text("".join(json.dumps(j) + "\n" for j in judgments), encoding="utf-8")
    files["validation"] = tmp_path / "judge_validation.json"
    files["validation"].write_text(json.dumps(passed_validation(fx.scorer())), encoding="utf-8")
    return files


def passed_validation(scorer, **over):
    from authorship_shift.guarded.selection_judge import THRESHOLDS, scorer_sha256
    return {"schema": "selection-judge-validation-v1", "status": "passed", "failed_because": [],
            "thresholds": dict(THRESHOLDS), "scorer_sha256": scorer_sha256(scorer), **over}


def replay_config(files):
    scorer = fx.scorer()
    return config(
        data_partition="development",
        backends={n: {"type": "replay", "identity": replay_identity(n, None if n == "base" else 1.0).__dict__ | {
            "decoding": dict(fx.DECODING)}, "path": files[n].name} for n in ("base", "lora")},
        judges={"oracle": {"type": "replay", "path": files["judge"].name, "scorer": scorer.to_dict(),
                           "validation": files["validation"].name}},
    )


def test_replayed_run_is_not_synthetic_and_needs_a_private_dir_and_clean_code(tmp_path, repo):
    files = write_replays(tmp_path)
    bench = build(replay_config(files), units=UNITS, base_dir=tmp_path)
    assert bench.results_kind == "REPLAYED_MODEL_OUTPUTS" and bench.labels == ["HUMAN_VALIDITY_GATE_PENDING"]
    passed = build({**replay_config(files), "human_validity_gate": "passed"}, units=UNITS, base_dir=tmp_path)
    assert passed.labels == []
    with pytest.raises(ConfigError, match="not git-ignored"):
        run(bench, repo / "results", repo=repo)
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", "tracked.py")
    with pytest.raises(ConfigError, match="uncommitted"):
        run(bench, repo / "private" / "r", repo=repo)
    git(repo, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "c")
    report = run(bench, repo / "private" / "r", repo=repo)
    assert report["arms"]["guarded"]["accepted"] == 3
    out = repo / "private" / "r"
    assert json.loads((out / "run_config.json").read_text(encoding="utf-8"))["root_seed"] == 11
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "transformers" in manifest["environment"] and len(report["manifest_sha256"]) == 64
    # Export what the arm delivers for the frozen evaluator; abstentions stay as empty text.
    from authorship_shift.guarded.harness import export_delivered
    with pytest.raises(ConfigError, match="not git-ignored"):
        export_delivered(bench, out, "guarded", repo / "delivered.jsonl")
    n = export_delivered(bench, out, "guarded", repo / "private" / "delivered.jsonl")
    rows = [json.loads(l) for l in (repo / "private" / "delivered.jsonl").read_text(encoding="utf-8").splitlines()]
    assert n == len(UNITS) == len(rows) and all(isinstance(r["text"], str) for r in rows)
    assert {r["status"] for r in rows} <= {"accepted", "fallback", "abstained"}


def test_replay_rows_need_provenance_outside_synthetic_runs(tmp_path):
    files = write_replays(tmp_path, drop_seed=True)
    with pytest.raises(BackendError, match="missing"):
        build(replay_config(files), units=UNITS, base_dir=tmp_path)


def test_replay_row_with_another_seed_is_refused(tmp_path, repo):
    files = write_replays(tmp_path, wrong_seed=True)
    bench = build(replay_config(files), units=UNITS, base_dir=tmp_path)
    with pytest.raises(BackendError, match="different seed"):
        run(bench, tmp_path / "out", repo=repo)


def test_editing_a_replay_file_invalidates_the_run_directory(tmp_path, repo):
    files = write_replays(tmp_path)
    run(build(replay_config(files), units=UNITS, base_dir=tmp_path), tmp_path / "out", repo=repo)
    rows = [json.loads(l) for l in files["lora"].read_text(encoding="utf-8").splitlines()]
    rows[0]["text"] = fx.GOOD_PLAIN
    files["lora"].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(RunConflict, match="data_digests"):
        run(build(replay_config(files), units=UNITS, base_dir=tmp_path), tmp_path / "out", repo=repo)


def test_a_missing_recorded_judgment_abstains_rather_than_passing(tmp_path, repo):
    u = UNITS[2]
    probe = ReplayBackend(replay_identity("base"), [{"unit_id": u.unit_id, "sample_index": 0, "text": fx.GOOD}])
    c = generate_candidates(u, [(probe, 1)], root_seed=11)[0]
    files = write_replays(tmp_path, skip_judgment=judge_item_id(u, c))
    report = run(build(replay_config(files), units=UNITS, base_dir=tmp_path), tmp_path / "out", repo=repo)
    rec = RunStore(tmp_path / "out", {}).read_unit(u.unit_id)
    assert rec["decisions"]["base_only"]["status"] == "abstained"
    assert report["arms"]["base_only"]["rejection_reasons"]["UNRESOLVED judge_unavailable"] == 1


def test_safe_identifier_rejects_a_trailing_newline():
    from authorship_shift.guarded.runlog import is_safe_identifier
    assert is_safe_identifier("big#u0") and not is_safe_identifier("big#u0\n")


def test_private_dir_guard_terminates_on_a_missing_drive_or_root(tmp_path, monkeypatch):
    # A path whose every ancestor is missing must raise, not loop forever (review B10).
    from authorship_shift.guarded import harness
    monkeypatch.setattr(Path, "exists", lambda self: False)
    with pytest.raises(ConfigError, match="no existing parent"):
        harness.ensure_private_dir(tmp_path / "a" / "b")


def test_arms_sharing_a_candidate_see_one_verdict_from_a_stochastic_judge(tmp_path):
    class Coin:
        """Counts calls. Without the cache, base is judged by two arms and lora[0] by two."""
        scorer = fx.scorer()
        is_test_double = True

        def __init__(self):
            self.calls = 0
            self.inner = fx.oracle_judge()

        def judge(self, view):
            self.calls += 1
            return self.inner.judge(view)

    coin = Coin()
    inj = {**doubles(), "oracle": coin}
    run(build(config(), units=UNITS, injected=inj), tmp_path / "r")
    # 4 units x (1 base + 2 lora) distinct candidates; three arms but each judged once.
    assert coin.calls == len(UNITS) * 3


def test_constraint_set_with_wrongly_typed_fields_is_refused():
    from authorship_shift.guarded.constraints import ConstraintError, ConstraintSet
    good = UNITS[0].to_dict()
    for key, bad in (("anchors", "Hartwell"), ("claims", [["x"]]), ("unit_id", 7), ("task", [])):
        with pytest.raises(ConstraintError):
            ConstraintSet.from_dict({**good, key: bad})


@pytest.mark.parametrize("problem", ["missing", "failed", "other_judge", "other_thresholds"])
def test_an_unvalidated_judge_cannot_select_in_a_real_run(tmp_path, problem):
    files = write_replays(tmp_path)
    cfg = replay_config(files)
    if problem == "missing":
        del cfg["judges"]["oracle"]["validation"]
    else:
        over = {"failed": {"status": "failed", "failed_because": ["x"]},
                "other_judge": {"scorer_sha256": "0" * 64},
                "other_thresholds": {"thresholds": {"max_false_rejection_author_texts": 0.5}}}[problem]
        files["validation"].write_text(json.dumps(passed_validation(fx.scorer(), **over)), encoding="utf-8")
    with pytest.raises(ConfigError, match="validation"):
        build(cfg, units=UNITS, base_dir=tmp_path)


def test_passthrough_and_random_arms_deliver_without_a_judge(tmp_path):
    cfg = config(arms=[
        {"name": "A1", "generate": [["base", 1]], "verifiers": "lexical",
         "policy": {"selection": "passthrough", "require_semantic_judgment": False}},
        {"name": "A4c", "generate": [["base", 1], ["lora", 2]], "verifiers": "lexical",
         "policy": {"selection": "random_gate_pass", "require_semantic_judgment": False, "random_seed": 5}},
    ], comparisons=[["A4c", "A1"]])
    bench = build(cfg, units=UNITS, injected=doubles())
    assert not any(label.startswith("LEXICAL_ONLY") for label in bench.labels)
    report = run(bench, tmp_path / "r")
    a1 = report["arms"]["A1"]
    assert a1["delivered"] == len(UNITS) and a1["accepted"] == 0 and a1["abstained"] == 0
    again = run(build(cfg, units=UNITS, injected=doubles()), tmp_path / "r2")
    assert stable(again) == stable(report)  # seeded picks are reproducible
