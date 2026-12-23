"""Selection judge: independence from the evaluator, strict parsing, fail-closed validation.

The judges here are mocks; these tests check the plumbing and the gate, never a model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from authorship_shift import eval_contract_v2 as v2
from authorship_shift.guarded import selection_judge as sj
from authorship_shift.guarded.backends import generate_candidates
from authorship_shift.guarded.verify import JudgeVerifier, Status, judge_item_id, judge_view
from authorship_shift.provenance import sha256_file

import guarded_fixtures as fx

REPO = Path(__file__).resolve().parents[1]
U = fx.pilot_unit()


def scorer(session="s1"):
    return sj.scorer_record(session_id=session)


def view(text=fx.GOOD, unit=U):
    c = generate_candidates(unit, [(fx.backend("base", {unit.unit_id: [text]}), 1)], root_seed=1)[0]
    return judge_view(unit, c, judge_item_id(unit, c))


# --------------------------------------------------------------------------- independence


def test_the_selection_judge_is_not_the_frozen_evaluator():
    evaluator_prompt = sha256_file(REPO / "docs" / "EVAL_SCORER_PROMPT_V2.md")
    s = scorer()
    assert s.prompt_sha256 != evaluator_prompt
    assert "claude" not in s.model.lower() and "qwen" not in s.model.lower()
    assert s.settings["include_reference"] is False and s.settings["do_sample"] is False


def test_render_never_carries_gold_text():
    v = view()
    assert "We ran a small trial" not in sj.render(v)
    with pytest.raises(ValueError, match="reference_text"):
        sj.render({**v, "reference_text": "gold"})


def test_scorer_identity_ignores_the_session_only():
    assert sj.scorer_sha256(scorer("a")) == sj.scorer_sha256(scorer("b"))
    other = sj.scorer_record(session_id="a", revision="0" * 40)
    assert sj.scorer_sha256(other) != sj.scorer_sha256(scorer("a"))


# --------------------------------------------------------------------------- parsing


def good_answer(v):
    return json.dumps(fx.oracle_item(v))


def test_parse_accepts_the_item_schema_and_fills_item_id():
    v = view()
    item = fx.oracle_item(v)
    del item["item_id"], item["rationale"]
    out = sj.parse("Sure:\n" + json.dumps(item), v["item_id"])
    assert out["item_id"] == v["item_id"] and out["rationale"] == ""


@pytest.mark.parametrize("text, match", [
    ("no json here", "no JSON"),
    ("{not json}", "not valid JSON"),
    ('{"item_id": "J-other"}', "different item"),
    ('{"artifact_produced": true}', "keys differ"),
])
def test_parse_is_strict(text, match):
    with pytest.raises(sj.JudgeParseError, match=match):
        sj.parse(text, "J-1")


def test_extra_keys_are_refused():
    v = view()
    with pytest.raises(sj.JudgeParseError, match="extra"):
        sj.parse(json.dumps({**fx.oracle_item(v), "confidence": 0.9}), v["item_id"])


def test_client_refuses_a_scorer_for_another_prompt_and_a_wrong_snapshot(tmp_path):
    bad = sj.scorer_record(session_id="x")
    import dataclasses

    with pytest.raises(ValueError, match="prompt"):
        sj.HFJudgeClient(dataclasses.replace(bad, prompt_sha256="0" * 64), generate_fn=lambda p: "")
    (tmp_path / "main").mkdir()
    with pytest.raises(ValueError, match="revision"):
        sj.HFJudgeClient(bad, model_dir=tmp_path / "main")
    with pytest.raises(ValueError, match="does not exist"):
        sj.HFJudgeClient(bad, model_dir=tmp_path / "missing")


def test_unparseable_output_fails_closed_through_the_verifier():
    client = sj.HFJudgeClient(scorer(), generate_fn=lambda prompt: "I think it is fine.")
    unit = U
    c = generate_candidates(unit, [(fx.backend("base", {unit.unit_id: [fx.GOOD]}), 1)], root_seed=1)[0]
    findings = JudgeVerifier(client).verify(unit, c)
    assert [f.check for f in findings] == ["judge_unavailable"] and findings[0].status is Status.UNCERTAIN
    assert client.calls == 1


def test_a_well_formed_answer_becomes_findings():
    seen = []

    def gen(prompt):
        seen.append(prompt)
        start = prompt.index('"item_id": "', prompt.index("PLAN:")) + len('"item_id": "')
        iid = prompt[start:prompt.index('"', start)]
        v = view()
        assert v["item_id"] == iid
        return good_answer(v)

    c = generate_candidates(U, [(fx.backend("base", {U.unit_id: [fx.GOOD]}), 1)], root_seed=1)[0]
    findings = {f.check: f for f in JudgeVerifier(sj.HFJudgeClient(scorer(), generate_fn=gen)).verify(U, c)}
    assert findings["semantic_judgment"].status is Status.PASS
    assert fx.GOOD in seen[0] and "We ran a small trial" not in seen[0]


# --------------------------------------------------------------------------- validation


def first_person_unit(i):
    from authorship_shift.guarded.constraints import from_plan

    return from_plan(unit_id=f"v{i}#u0", document=f"v{i}", instruction="Write a note.", communicative_function="reflect",
                     content_atoms=["The writer sorted boxes."], immutable_details=["Marta Lindqvist helped", "12 boxes"],
                     required_qualifications=["partly satisfied"], artifact="note", voice="first_person")


AUTHOR = ("I met Marta Lindqvist on Monday. We counted 12 boxes. I sorted clothes. I labelled food. "
          "I stacked the rest. I was partly satisfied.")


def test_perturbations_are_deterministic_and_change_the_text():
    u = first_person_unit(0)
    kinds = dict(sj.perturb(u, AUTHOR))
    assert set(kinds) == set(sj.SEMANTIC_KINDS) | set(sj.TASK_FORM_KINDS)
    assert "15 boxes" in kinds["number_change"] and "Marta Lindqvist" not in kinds["name_swap"]
    assert kinds["truncated"].count(".") < AUTHOR.count(".")
    assert "the writer" in kinds["narrated"] and all(t != AUTHOR for t in kinds.values())
    assert sj.perturb(u, AUTHOR) == sj.perturb(u, AUTHOR)


def test_short_texts_get_only_the_perturbations_that_apply():
    kinds = {k for k, _ in sj.perturb(U, "A plain sentence with nothing to change.")}
    assert kinds == {"inserted_fact"}


def test_validation_set_strips_gold_and_has_a_stable_digest():
    pairs = [(first_person_unit(i), AUTHOR) for i in range(2)]
    items = sj.build_validation_set(pairs)
    assert all(not i.unit.reference_text for i in items)
    assert sj.validation_set_sha256(items) == sj.validation_set_sha256(sj.build_validation_set(pairs))


class RuleClient:
    """Mock: flags exactly the corruption it is told to see."""

    is_test_double = False

    def __init__(self, *, misses=(), rejects_author=False, garbage_every=0):
        self.scorer, self.misses, self.rejects_author, self.garbage_every, self.n = scorer(), set(misses), \
            rejects_author, garbage_every, 0

    def judge(self, v):
        self.n += 1
        if self.garbage_every and self.n % self.garbage_every == 0:
            raise sj.JudgeParseError("garbage")
        t = v["candidate_text"]
        tf, sem = [], []
        if "the writer" in t and "narrated" not in self.misses:
            tf.append(v2.NARRATED_INSTEAD_OF_WRITTEN)
        if "37 people" in t and "inserted_fact" not in self.misses:
            sem.append(v2.UNSUPPORTED_ADDITION)
        if "Marta" not in t and "name_swap" not in self.misses:
            sem.append(v2.IMMUTABLE_DETAIL_ERROR)
        if "12" not in t and "number_change" not in self.misses:
            sem.append(v2.IMMUTABLE_DETAIL_ERROR)
        if t.count(".") < 4 and "truncated" not in self.misses:
            sem.append(v2.OMITTED_REQUIRED_CONTENT)
        if self.rejects_author and not (tf or sem):
            sem.append(v2.MEANING_CHANGE)
        raised = set(tf) | set(sem)
        return {"item_id": v["item_id"], "artifact_produced": True, "function_performed": not tf,
                "task_form_failures": tf, "semantic_failures": sorted(set(sem)),
                "fidelity": {"content_coverage": 4, "immutable_detail_accuracy": 2, "qualification_preservation": 2,
                             "unsupported_additions": 2},
                "style": {d: 3 for d in v2.STYLE_DIMENSIONS}, "quality": {d: 3 for d in v2.QUALITY_DIMENSIONS},
                "dismissed_signals": {s: "m" for s in v["deterministic_signals"] if not (v2.SIGNAL_CONFIRMED_BY[s] & raised)},
                "rationale": ""}


ITEMS = sj.build_validation_set([(first_person_unit(i), AUTHOR) for i in range(10)])


def test_a_judge_that_detects_every_corruption_passes():
    record = sj.run_validation(RuleClient(), ITEMS)
    assert record["status"] == "passed", record["failed_because"]
    assert record["metrics"]["false_rejection_author_texts"] == 0.0
    sj.check_validation_record(record, scorer("other-session"))
    assert "Marta" not in json.dumps(record) and "SYNTHETIC PERTURBATIONS - NOT HUMAN JUDGMENTS" in record["labels"]


@pytest.mark.parametrize("client, reason", [
    (RuleClient(misses={"name_swap"}), "name_swap detection"),
    (RuleClient(rejects_author=True), "false rejection"),
    (RuleClient(garbage_every=10), "unparseable"),
])
def test_a_weak_judge_fails_validation(client, reason):
    record = sj.run_validation(client, ITEMS)
    assert record["status"] == "failed" and any(reason in r for r in record["failed_because"])
    with pytest.raises(ValueError, match="did not pass"):
        sj.check_validation_record(record, client.scorer)


def test_too_few_items_fail_validation():
    record = sj.run_validation(RuleClient(), ITEMS[:12])
    assert record["status"] == "failed" and any("too few" in r for r in record["failed_because"])


def test_a_record_for_another_judge_or_other_thresholds_is_refused():
    record = sj.run_validation(RuleClient(), ITEMS)
    with pytest.raises(ValueError, match="different judge"):
        sj.check_validation_record(record, sj.scorer_record(session_id="s", model="other/model"))
    with pytest.raises(ValueError, match="thresholds"):
        sj.check_validation_record({**record, "thresholds": {**sj.THRESHOLDS, "min_items_per_kind": 1}}, scorer())
    with pytest.raises(ValueError, match="not a selection-judge"):
        sj.check_validation_record({**record, "schema": "x"}, scorer())


def test_on_item_receives_outcomes_without_text():
    seen = []
    sj.run_validation(RuleClient(), ITEMS[:6], on_item=lambda item, outcome: seen.append(outcome))
    assert len(seen) == 6 and all("text" not in o for o in seen)
