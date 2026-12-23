import dataclasses

import pytest

from authorship_shift.guarded.backends import generate_candidates
from authorship_shift.guarded.policy import (ABSTAINED, ACCEPTED, DELIVERED, FALLBACK, AcceptancePolicy, PolicyError,
                                             decide, gate_blocked)
from authorship_shift.guarded.verify import (AnchorVerifier, ContractDeterministicVerifier, JudgeVerifier,
                                             TaskFormHeuristicVerifier)

import guarded_fixtures as fx

U = fx.pilot_unit()


def cands(**texts_by_backend):
    plan = [(fx.backend(n, {U.unit_id: [t]}, scale=None if n == "base" else 1.0), 1)
            for n, t in texts_by_backend.items()]
    return generate_candidates(U, plan, root_seed=7)


def full():
    return [ContractDeterministicVerifier(), AnchorVerifier(), TaskFormHeuristicVerifier(),
            JudgeVerifier(fx.oracle_judge())]


def test_tradeoff_scenario_selects_the_candidate_that_passes_every_hard_check():
    d = decide(U, cands(base=fx.NARRATED, lora=fx.CHANGED_DETAIL, mid=fx.GOOD), full(),
               AcceptancePolicy(fallback_backends=("base",)))
    assert d.status == ACCEPTED and d.chosen.candidate.identity.name == "mid"


def test_style_never_rescues_a_content_failure():
    # CHANGED_DETAIL and INVENTED_NAME carry style 5; GOOD_PLAIN only 3.
    d = decide(U, cands(a=fx.CHANGED_DETAIL, b=fx.INVENTED_NAME, c=fx.GOOD_PLAIN), full(), AcceptancePolicy())
    assert d.chosen.candidate.identity.name == "c"


def test_fallback_returns_only_content_safe_output_and_is_not_usable():
    d = decide(U, cands(base=fx.NARRATED, lora=fx.CHANGED_DETAIL), full(),
               AcceptancePolicy(fallback_backends=("base",)))
    assert d.status == FALLBACK and d.chosen.candidate.identity.name == "base" and not d.usable


def test_abstains_when_no_fallback_is_content_safe():
    d = decide(U, cands(base=fx.LOST_QUALIFICATION, lora=fx.CHANGED_DETAIL), full(),
               AcceptancePolicy(fallback_backends=("base",)))
    assert d.status == ABSTAINED and d.chosen is None


def test_lexical_checks_alone_cannot_accept_under_the_default_policy():
    det = [ContractDeterministicVerifier(), AnchorVerifier()]
    d = decide(U, cands(mid=fx.GOOD_PLAIN), det, AcceptancePolicy())
    assert d.status == ABSTAINED
    assert any("NO semantic judgment" in r for r in d.outcomes[0].reasons)


def test_ties_break_toward_the_conservative_backend():
    d = decide(U, cands(lora=fx.GOOD, base=fx.GOOD), full(), AcceptancePolicy(preference_order=("base", "lora")))
    assert d.chosen.candidate.identity.name == "base"


class Reviser:
    def __init__(self, text):
        self.text, self.calls = text, 0

    def revise(self, constraints, candidate, report):
        self.calls += 1
        return dataclasses.replace(candidate, candidate_id=candidate.candidate_id + "-r", text=self.text,
                                   parent_id=candidate.candidate_id)


def test_repair_of_a_faithful_narrated_candidate_is_accepted_only_if_it_becomes_eligible():
    ok = decide(U, cands(base=fx.NARRATED), full(), AcceptancePolicy(max_revisions=1), reviser=Reviser(fx.GOOD))
    assert ok.status == ACCEPTED and ok.chosen.candidate.parent_id == "base-s0"
    drift = decide(U, cands(base=fx.NARRATED), full(), AcceptancePolicy(max_revisions=1),
                   reviser=Reviser(fx.CHANGED_DETAIL))
    assert drift.status == ABSTAINED and drift.revisions[0]["verdict"].startswith("rejected")


def test_revision_of_an_accepted_candidate_needs_a_soft_gain():
    flat = decide(U, cands(mid=fx.GOOD), full(), AcceptancePolicy(max_revisions=1), reviser=Reviser(fx.GOOD_PLAIN))
    assert flat.chosen.candidate.candidate_id == "mid-s0"
    assert flat.revisions[0]["verdict"] == "rejected: soft gain below minimum"


def test_policy_bounds():
    with pytest.raises(PolicyError, match="unbounded"):
        AcceptancePolicy(max_revisions=3).validate()
    with pytest.raises(PolicyError):
        AcceptancePolicy(min_soft_gain=0).validate()
    with pytest.raises(PolicyError, match="reviser"):
        decide(U, cands(mid=fx.GOOD), full(), AcceptancePolicy(max_revisions=1))
    c = cands(mid=fx.GOOD)[0]
    with pytest.raises(PolicyError, match="original"):
        decide(U, [dataclasses.replace(c, parent_id="x")], full(), AcceptancePolicy())


def test_ranking_puts_fidelity_before_style():
    from authorship_shift.guarded.verify import ScriptedJudge

    def item(view):
        out = fx.oracle_item({**view, "candidate_text": fx.GOOD})
        if view["candidate_text"] == fx.GOOD_PLAIN:  # stylish but thinner on content
            out["fidelity"] = {**out["fidelity"], "content_coverage": 2}
            out["style"] = {d: 5 for d in out["style"]}
        return {**out, "item_id": view["item_id"], "dismissed_signals": {
            s: "test" for s in view["deterministic_signals"]}}

    vs = [ContractDeterministicVerifier(), AnchorVerifier(), JudgeVerifier(ScriptedJudge(fx.scorer(), item))]
    d = decide(U, cands(a=fx.GOOD_PLAIN, b=fx.GOOD), vs, AcceptancePolicy())
    assert d.chosen.candidate.identity.name == "b"
    d = decide(U, cands(a=fx.GOOD_PLAIN, b=fx.GOOD), vs, AcceptancePolicy(rank_objectives=("style_composite",)))
    assert d.chosen.candidate.identity.name == "a"


@pytest.mark.parametrize("bad", [dict(min_soft_gain=float("nan")), dict(soft_objective="vibes"),
                                 dict(rank_objectives=()), dict(rank_objectives=("style",))])
def test_policy_rejects_unknown_objectives_and_nan(bad):
    with pytest.raises(PolicyError):
        AcceptancePolicy(**bad).validate()


def test_a_revision_cannot_reuse_an_existing_candidate_id():
    class Clone:
        def revise(self, constraints, candidate, report):
            return dataclasses.replace(candidate, text=fx.GOOD, parent_id=candidate.candidate_id)

    with pytest.raises(PolicyError, match="new candidate id"):
        decide(U, cands(base=fx.NARRATED), full(), AcceptancePolicy(max_revisions=1), reviser=Clone())


def test_fallback_never_returns_unjudged_text():
    class Down:
        scorer, is_test_double = fx.scorer(), True

        def judge(self, view):
            raise TimeoutError

    vs = [ContractDeterministicVerifier(), AnchorVerifier(), JudgeVerifier(Down())]
    d = decide(U, cands(base=fx.LOST_QUALIFICATION), vs, AcceptancePolicy(fallback_backends=("base",)))
    assert d.status == ABSTAINED


# --- selection modes for the comparison arms ---------------------------------------------------

LEXICAL = [ContractDeterministicVerifier(), AnchorVerifier(), TaskFormHeuristicVerifier()]


def no_judge(**over):
    return AcceptancePolicy(require_semantic_judgment=False, require_task_form_judgment=False, **over)


def test_passthrough_delivers_the_single_candidate_unfiltered():
    d = decide(U, cands(base=fx.CHANGED_DETAIL), LEXICAL, no_judge(selection="passthrough"))
    assert d.status == DELIVERED and d.chosen.candidate.text == fx.CHANGED_DETAIL.strip()


def test_passthrough_needs_exactly_one_candidate():
    with pytest.raises(PolicyError, match="exactly one"):
        decide(U, cands(a=fx.GOOD, b=fx.GOOD), LEXICAL, no_judge(selection="passthrough"))


@pytest.mark.parametrize("over", [{"fallback_backends": ("base",)}, {"max_revisions": 1},
                                  {"require_semantic_judgment": True}, {"random_seed": True}])
def test_non_guarded_modes_take_no_judge_fallback_or_revision(over):
    base = {"selection": "random_gate_pass", "require_semantic_judgment": False, "require_task_form_judgment": False}
    with pytest.raises(PolicyError):
        AcceptancePolicy(**{**base, **over}).validate()


def test_unknown_selection_is_refused():
    with pytest.raises(PolicyError, match="selection"):
        AcceptancePolicy(selection="best_of_n").validate()


def test_random_gate_pass_skips_gate_blocked_candidates_and_is_seeded():
    picks = set()
    for seed in range(12):
        d = decide(U, cands(a=fx.GOOD, b=fx.GOOD_PLAIN, c=fx.NARRATED), LEXICAL,
                   no_judge(selection="random_gate_pass", random_seed=seed))
        assert d.status == DELIVERED
        assert not gate_blocked(d.chosen.report)
        picks.add(d.chosen.candidate.identity.name)
        again = decide(U, cands(a=fx.GOOD, b=fx.GOOD_PLAIN, c=fx.NARRATED), LEXICAL,
                       no_judge(selection="random_gate_pass", random_seed=seed))
        assert again.chosen.candidate.candidate_id == d.chosen.candidate.candidate_id
    assert picks == {"a", "b"}  # the narrated text is gate-blocked; the pick varies with the seed


def test_random_gate_pass_abstains_when_every_candidate_is_blocked():
    d = decide(U, cands(a=fx.NARRATED), LEXICAL, no_judge(selection="random_gate_pass"))
    assert d.status == ABSTAINED and d.chosen is None
