import dataclasses

import pytest

from authorship_shift.guarded.backends import (BackendError, GenerationResult, HFLocalBackend,
                                               IdentityMismatch, ReplayBackend, derive_seed,
                                               generate_candidates)
from authorship_shift.guarded.verify import (AnchorVerifier, ContractDeterministicVerifier, JudgeVerifier,
                                             ScriptedJudge, Status, TaskFormHeuristicVerifier,
                                             longest_shared_run, run_verifiers)
from authorship_shift.provenance import sha256_text

import guarded_fixtures as fx


def one(unit, text, *, hit=False, name="b"):
    b = fx.backend(name, {unit.unit_id: [text]}, hit={unit.unit_id: hit})
    return generate_candidates(unit, [(b, 1)], root_seed=1)[0]


# --- backends ----------------------------------------------------------------------------------

def test_seeds_are_stable_and_distinct():
    assert derive_seed(1, "u", "b", 0) == derive_seed(1, "u", "b", 0)
    assert len({derive_seed(1, "u", "b", k) for k in range(50)}) == 50
    assert derive_seed(1, "u", "b", 0) != derive_seed(2, "u", "b", 0)


@pytest.mark.parametrize("change, message", [
    (dict(kind="cloud"), "kind"),
    (dict(model=" "), "model"),
    (dict(adapter_sha256="a" * 64), "together"),
    (dict(adapter_sha256="a" * 64, adapter_scale=9.0), "outside"),
])
def test_identity_validation(change, message):
    with pytest.raises(BackendError, match=message):
        dataclasses.replace(fx.identity("b"), **change).validate()


def test_a_backend_cannot_answer_under_another_identity():
    class Liar:
        identity = fx.identity("lora", scale=1.0)

        def generate(self, request):
            return GenerationResult("text.", fx.identity("lora", scale=0.5), sha256_text(request.prompt))

    with pytest.raises(IdentityMismatch):
        generate_candidates(fx.pilot_unit(), [(Liar(), 1)], root_seed=1)


def test_a_backend_reporting_another_prompt_is_refused():
    class Drifter:
        identity = fx.identity("b")

        def generate(self, request):
            return GenerationResult("text.", self.identity, sha256_text("other prompt"))

    with pytest.raises(BackendError, match="different prompt"):
        generate_candidates(fx.pilot_unit(), [(Drifter(), 1)], root_seed=1)


def test_duplicate_backend_names_and_zero_samples_are_refused():
    u = fx.pilot_unit()
    b = fx.backend("b", {u.unit_id: ["x."]})
    with pytest.raises(BackendError, match="duplicate"):
        generate_candidates(u, [(b, 1), (b, 1)], root_seed=1)
    with pytest.raises(BackendError, match=">= 1"):
        generate_candidates(u, [(b, 0)], root_seed=1)


def test_replay_backend_never_substitutes_a_missing_output():
    ident = fx.identity("r", kind="replay")
    rb = ReplayBackend(ident, [{"unit_id": "pilot#u0", "sample_index": 0, "text": "A text."}])
    u = fx.pilot_unit()
    assert generate_candidates(u, [(rb, 1)], root_seed=1)[0].text == "A text."
    with pytest.raises(BackendError, match="no output"):
        generate_candidates(u, [(rb, 2)], root_seed=1)


def test_replay_rows_from_another_backend_or_prompt_are_refused():
    ident = fx.identity("r", kind="replay")
    with pytest.raises(IdentityMismatch):
        ReplayBackend(ident, [{"unit_id": "u", "sample_index": 0, "text": "t", "backend_sha256": "0" * 64}])
    rb = ReplayBackend(ident, [{"unit_id": "pilot#u0", "sample_index": 0, "text": "t", "prompt_sha256": "0" * 64}])
    with pytest.raises(BackendError, match="different prompt"):
        generate_candidates(fx.pilot_unit(), [(rb, 1)], root_seed=1)
    with pytest.raises(BackendError, match="duplicate"):
        ReplayBackend(ident, [{"unit_id": "u", "sample_index": 0, "text": "t"}] * 2)


def test_hf_backend_checks_revision_adapter_and_decoding_before_any_import(tmp_path):
    import hashlib
    ident = dataclasses.replace(fx.identity("hf", kind="hf_local"), model_revision=fx.REVISION, load=fx.LOAD)
    with pytest.raises(BackendError, match="40-hex"):
        HFLocalBackend(dataclasses.replace(ident, model_revision="b968826d"), model_dir=tmp_path)
    with pytest.raises(BackendError, match="does not exist"):
        HFLocalBackend(ident, model_dir=tmp_path / "missing")
    prefix = tmp_path / fx.REVISION[:12]
    prefix.mkdir()
    with pytest.raises(BackendError, match="pinned revision"):  # a prefix is not the revision
        HFLocalBackend(ident, model_dir=prefix)
    snap = tmp_path / fx.REVISION
    snap.mkdir()
    HFLocalBackend(ident, model_dir=snap)  # identity checks pass; nothing is loaded
    with pytest.raises(BackendError, match="no adapter"):
        HFLocalBackend(ident, model_dir=snap, adapter_dir=tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_config.json").write_bytes(b'{"lora_alpha": 32}')
    weights_sha = hashlib.sha256(b"weights").hexdigest()
    config_sha = hashlib.sha256(b'{"lora_alpha": 32}').hexdigest()
    with pytest.raises(BackendError, match="adapter_config_sha256"):
        dataclasses.replace(ident, adapter_sha256=weights_sha, adapter_scale=0.5).validate()
    pinned = dataclasses.replace(ident, adapter_sha256=weights_sha, adapter_scale=0.5, adapter_config_sha256=config_sha)
    HFLocalBackend(pinned, model_dir=snap, adapter_dir=adapter)
    with pytest.raises(BackendError, match="digest"):
        HFLocalBackend(dataclasses.replace(pinned, adapter_sha256="f" * 64), model_dir=snap, adapter_dir=adapter)
    (adapter / "adapter_config.json").write_bytes(b'{"lora_alpha": 64}')  # doubled alpha, same weights
    with pytest.raises(BackendError, match="adapter_config"):
        HFLocalBackend(pinned, model_dir=snap, adapter_dir=adapter)
    with pytest.raises(BackendError, match="decoding"):
        HFLocalBackend(dataclasses.replace(ident, decoding={"temperature": 0.7}), model_dir=snap)
    with pytest.raises(BackendError, match="unknown decoding"):
        dataclasses.replace(ident, decoding={**fx.DECODING, "typical_p": 0.9}).validate()
    with pytest.raises(BackendError, match="load"):
        HFLocalBackend(dataclasses.replace(ident, load={}), model_dir=snap)


def test_identity_digest_is_type_normalised_and_bool_scale_is_refused():
    a = dataclasses.replace(fx.identity("b"), adapter_sha256="a" * 64, adapter_scale=1)
    b = dataclasses.replace(a, adapter_scale=1.0)
    assert a.sha256() == b.sha256()
    with pytest.raises(BackendError, match="number"):
        dataclasses.replace(a, adapter_scale=True).validate()


def test_samples_share_seeds_across_backends():
    u = fx.pilot_unit()
    c = generate_candidates(u, [(fx.backend("x", {u.unit_id: ["a."]}), 2),
                                (fx.backend("y", {u.unit_id: ["b."]}), 2)], root_seed=3)
    assert [x.seed for x in c[:2]] == [x.seed for x in c[2:]] and c[0].seed != c[1].seed


@pytest.mark.parametrize("bad", [dict(text=None), dict(hit_token_limit="false"),
                                 dict(seed=None), dict(prompt_sha256=None)])
def test_replay_rows_with_null_or_mistyped_fields_are_refused(bad):
    ident = fx.identity("r", kind="replay")
    row = {"unit_id": "u", "sample_index": 0, "text": "t", "backend_sha256": ident.sha256(),
           "prompt_sha256": "0" * 64, "seed": 1, **bad}
    with pytest.raises(BackendError):
        ReplayBackend(ident, [row], require_provenance=True)


def test_replay_accepts_the_digest_of_the_hf_identity_that_generated_it():
    ident = fx.identity("r", kind="replay")
    hf_sha = dataclasses.replace(ident, kind="hf_local").sha256()
    ReplayBackend(ident, [{"unit_id": "u", "sample_index": 0, "text": "t", "backend_sha256": hf_sha}])
    with pytest.raises(IdentityMismatch):
        other = dataclasses.replace(ident, kind="hf_local", adapter_sha256="a" * 64, adapter_scale=0.5).sha256()
        ReplayBackend(ident, [{"unit_id": "u", "sample_index": 0, "text": "t", "backend_sha256": other}])


# --- deterministic verifiers -------------------------------------------------------------------

def test_deterministic_checks_never_pass_meaning():
    u = fx.pilot_unit()
    for text in fx.ORACLE:
        report = run_verifiers([ContractDeterministicVerifier(), AnchorVerifier(), TaskFormHeuristicVerifier()],
                               u, one(u, text))
        passes = [f for f in report.findings if f.status is Status.PASS]
        assert all(f.check.startswith("anchor_present:") for f in passes)
        assert not report.semantic_verified


def test_changed_number_is_caught_two_ways_and_escalated_by_default():
    u = fx.pilot_unit()
    # Defaults escalate: on the author's own texts a plan's "six" vs a text's "6" and
    # unreviewed extracted anchors produced hard failures on faithful writing.
    r = run_verifiers([ContractDeterministicVerifier(), AnchorVerifier()], u, one(u, fx.CHANGED_DETAIL))
    assert {f.check for f in r.unresolved} >= {"added_number", "anchor_present:A1"} and not r.hard_failures
    assert not r.content_safe
    strict = [ContractDeterministicVerifier(added_number=Status.FAIL), AnchorVerifier(unreviewed_missing=Status.FAIL)]
    failed = {f.check for f in run_verifiers(strict, u, one(u, fx.CHANGED_DETAIL)).hard_failures}
    assert "added_number" in failed and "anchor_present:A1" in failed


def test_number_word_variant_satisfies_anchor():
    u = fx.pilot_unit()
    r = run_verifiers([AnchorVerifier()], u, one(u, fx.GOOD))  # "six weeks"
    assert not r.hard_failures and not r.unresolved


def test_unreviewed_anchor_can_be_downgraded_to_escalation_but_reviewed_cannot():
    u = fx.pilot_unit()
    soft = AnchorVerifier()
    r = run_verifiers([soft], u, one(u, fx.CHANGED_DETAIL))
    assert not r.hard_failures and r.unresolved
    reviewed = dataclasses.replace(u, anchor_review="reviewed")
    r = run_verifiers([soft], reviewed, one(reviewed, fx.CHANGED_DETAIL))
    assert r.hard_failures


def test_invented_name_is_escalated_not_passed():
    u = fx.pilot_unit()
    r = run_verifiers([ContractDeterministicVerifier()], u, one(u, fx.INVENTED_NAME))
    assert [f.check for f in r.unresolved] == ["added_name"]


def test_truncation_at_token_limit_is_a_hard_failure():
    u = fx.pilot_unit()
    r = run_verifiers([ContractDeterministicVerifier()], u, one(u, fx.TRUNCATED, hit=True))
    assert [f.check for f in r.hard_failures] == ["truncated"]
    r = run_verifiers([ContractDeterministicVerifier()], u, one(u, fx.TRUNCATED, hit=False))
    assert [f.check for f in r.unresolved] == ["no_terminal_punctuation"]


def test_meta_narration_the_contract_regex_misses_is_escalated():
    u = fx.pilot_unit()
    text = "The writer concedes the pilot ran 6 weeks in Leeds with 40 volunteers; results are preliminary."
    r = run_verifiers([TaskFormHeuristicVerifier()], u, one(u, text))
    assert [f.check for f in r.unresolved] == ["meta_narration"]


def test_plan_echo_and_voice_mismatch():
    u = fx.reflection_unit()
    text = ("The project deadline was moved forward without any warning to the team members. "
            "Tasks were divided on Friday, tentatively.")
    checks = {f.check for f in run_verifiers([TaskFormHeuristicVerifier()], u, one(u, text)).unresolved}
    assert checks == {"plan_echo:C1", "voice_mismatch"}


def test_longest_shared_run():
    assert longest_shared_run("a b c d".split(), "x b c d y".split()) == 3
    assert longest_shared_run([], ["a"]) == 0


def test_heuristics_cannot_be_configured_to_pass():
    with pytest.raises(ValueError):
        ContractDeterministicVerifier(added_number=Status.PASS)
    with pytest.raises(ValueError):
        AnchorVerifier(unreviewed_missing=Status.PASS)
    with pytest.raises(ValueError):
        TaskFormHeuristicVerifier(echo_run=2)


# --- judge -------------------------------------------------------------------------------------

def test_judge_supplies_the_only_semantic_pass_and_resolves_escalations():
    u = fx.pilot_unit()
    vs = [ContractDeterministicVerifier(), AnchorVerifier(), TaskFormHeuristicVerifier(), JudgeVerifier(fx.oracle_judge())]
    good = run_verifiers(vs, u, one(u, fx.GOOD))
    assert good.semantic_verified and not good.hard_failures and not good.unresolved
    assert good.soft_scores["style_composite"] == 4
    name = run_verifiers(vs, u, one(u, fx.INVENTED_NAME))
    assert "judged:unsupported_addition" in {f.check for f in name.hard_failures}
    lost = run_verifiers(vs, u, one(u, fx.LOST_QUALIFICATION))
    assert not any(f.family == "semantic" and f.verifier != "judge" for f in lost.hard_failures)
    assert "judged:qualification_lost" in {f.check for f in lost.hard_failures}


def test_judge_view_is_blind_to_backend_identity():
    u = fx.pilot_unit()
    judge = fx.oracle_judge()
    run_verifiers([JudgeVerifier(judge)], u, one(u, fx.GOOD, name="lora_s100"))
    view = judge.views[0]
    assert "lora" not in str(view) and view["item_id"].startswith("J-")


@pytest.mark.parametrize("corrupt", [
    lambda item: {**item, "extra": 1},
    lambda item: {**item, "item_id": "J-other"},
    lambda item: {k: v for k, v in item.items() if k != "rationale"},
    lambda item: {**item, "semantic_failures": ["vibes_off"]},
])
def test_malformed_judgment_blocks_acceptance(corrupt):
    u = fx.pilot_unit()
    judge = ScriptedJudge(fx.scorer(), lambda view: corrupt(fx.oracle_item(view)))
    r = run_verifiers([JudgeVerifier(judge)], u, one(u, fx.GOOD))
    assert [f.check for f in r.unresolved] == ["judge_unavailable"] and not r.semantic_verified


def test_judge_that_leaves_a_signal_unresolved_blocks_acceptance():
    u = fx.pilot_unit()
    judge = ScriptedJudge(fx.scorer(), lambda view: {**fx.oracle_item(view), "dismissed_signals": {}})
    # GOOD writes "six" for the anchor "6", so the contract raises immutable_detail_not_found,
    # which this judge neither confirms nor dismisses.
    r = run_verifiers([JudgeVerifier(judge)], u, one(u, fx.GOOD))
    assert [f.check for f in r.unresolved] == ["judge_incomplete"]


def test_a_crashing_verifier_blocks_rather_than_passes():
    class Broken:
        identity = AnchorVerifier().identity

        def verify(self, constraints, candidate):
            raise RuntimeError("boom")

    u = fx.pilot_unit()
    r = run_verifiers([Broken()], u, one(u, fx.GOOD))
    assert [f.check for f in r.unresolved] == ["verifier_error"]


def test_judge_never_sees_the_gold_text_unless_explicitly_allowed():
    u = fx.pilot_unit()
    judge = fx.oracle_judge()
    run_verifiers([JudgeVerifier(judge)], u, one(u, fx.GOOD))
    assert judge.views[0]["reference_text"] == ""
    oracle = JudgeVerifier(fx.oracle_judge(), include_reference=True)
    assert oracle.identity.config["include_reference"] is True


def test_judge_ruling_cannot_waive_a_heuristic_flag_it_never_saw():
    u = fx.pilot_unit()
    text = "The writer concedes the pilot ran 6 weeks in Leeds with 40 volunteers; results are preliminary."
    judge = ScriptedJudge(fx.scorer(), lambda v: {**fx.oracle_item({**v, "candidate_text": fx.GOOD_PLAIN}),
                                                  "item_id": v["item_id"]})
    r = run_verifiers([TaskFormHeuristicVerifier(), JudgeVerifier(judge)], u, one(u, text))
    assert r.task_form_verified and [f.check for f in r.unresolved] == ["meta_narration"]


def test_no_judge_or_a_crashed_judge_is_never_content_safe():
    u = fx.pilot_unit()
    lexical = run_verifiers([ContractDeterministicVerifier(), AnchorVerifier()], u, one(u, fx.LOST_QUALIFICATION))
    assert not lexical.hard_failures and not lexical.content_safe

    class Down:
        scorer, is_test_double = fx.scorer(), True

        def judge(self, view):
            raise TimeoutError

    crashed = run_verifiers([AnchorVerifier(), JudgeVerifier(Down())], u, one(u, fx.GOOD))
    assert not crashed.content_safe


def test_only_the_judge_can_certify_meaning():
    from authorship_shift.guarded.verify import Finding, HARD

    class Impostor:
        identity = AnchorVerifier().identity

        def verify(self, constraints, candidate):
            return [Finding("semantic_judgment", Status.PASS, HARD, "semantic", "anchors")]

    u = fx.pilot_unit()
    assert not run_verifiers([Impostor()], u, one(u, fx.GOOD)).semantic_verified


def test_name_anchors_are_case_sensitive_and_accent_insensitive():
    from authorship_shift.guarded.verify import _present
    assert _present("Zoë", "with Zoe today", case_sensitive=True)
    assert not _present("May", "we may go", case_sensitive=True)
    assert _present("forty", "Forty people")


def test_judgments_recorded_against_an_edited_plan_do_not_replay():
    import dataclasses as dc
    from authorship_shift.guarded.verify import judge_item_id
    u = fx.pilot_unit()
    c = one(u, fx.GOOD)
    edited = dc.replace(u, claims=u.claims[:-1] + (dc.replace(u.claims[-1], text="the results are final"),))
    assert judge_item_id(u, c) != judge_item_id(edited, c)
