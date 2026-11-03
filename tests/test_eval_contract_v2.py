"""Tests for eval-contract-v2. Synthetic texts and rows only; no corpus data."""

from __future__ import annotations

import pytest

from authorship_shift import eval_contract_v2 as v2
from authorship_shift.eval_contract_v2 import (
    ContractViolation,
    Judgment,
    ScorerRecord,
    TaskSpec,
    evaluate_output,
    evaluate_v1_row,
    summarize,
)

H = "a" * 64
SCORER = ScorerRecord(
    scorer_id="judge-1", scorer_kind="llm", model="example-judge", model_version="2026-01-01",
    prompt_sha256=H, rubric_sha256=H, settings={"temperature": 0.0}, session_id="s1",
)
FULL_FIDELITY = {"content_coverage": 4, "immutable_detail_accuracy": 2, "qualification_preservation": 2, "unsupported_additions": 2}
STRONG_STYLE = {d: 5 for d in v2.STYLE_DIMENSIONS}
WEAK_STYLE = {d: 2 for d in v2.STYLE_DIMENSIONS}

SOURCE = "The pilot ran for 6 weeks in Leeds with 40 volunteers. Results were preliminary."
SPEC = TaskSpec(
    unit_id="doc-a#u00", document="doc-a", communicative_function="summarize",
    source_text=SOURCE, immutable_details=("6 weeks", "40 volunteers"), min_words=10, max_words=60,
)
GOOD_TEXT = "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still preliminary."


def judged(**kwargs) -> Judgment:
    base = dict(scorer=SCORER, artifact_produced=True, function_performed=True, fidelity=FULL_FIDELITY, style=STRONG_STYLE)
    base.update(kwargs)
    return Judgment(**base)


# --- valid output ----------------------------------------------------------

def test_valid_output_is_usable_and_fidelity_in_scope():
    e = evaluate_output(SPEC, GOOD_TEXT, judged(), condition="adapter")

    assert e.task_compliant is True
    assert e.usable
    assert e.fidelity_in_scope and e.fidelity_total == 10
    assert e.signals == {}


# --- known failure 1: task failure that still scores high on fidelity --------

def test_high_fidelity_narration_is_a_task_form_failure_and_out_of_fidelity_scope():
    """The v1 failure: third-person narration of the plan scored 8-10 on fidelity."""

    text = "The writer frames the pilot as 6 weeks in Leeds with 40 volunteers, and the reflection concluded that results were preliminary."
    e = evaluate_output(
        SPEC, text,
        judged(function_performed=False, task_form_failures=frozenset({v2.NARRATED_INSTEAD_OF_WRITTEN})),
        condition="base",
    )

    assert e.fidelity_total == 10
    assert e.task_compliant is False
    assert not e.fidelity_in_scope
    assert not e.usable
    assert v2.NARRATED_INSTEAD_OF_WRITTEN in e.task_form_failures
    assert v2.SIGNAL_POSSIBLE_NARRATION in e.signals and e.unresolved_signals == ()


def test_narration_signal_left_unaddressed_blocks_usability():
    """A judge that passes narration without confirming or dismissing it is not trusted."""

    text = "The writer frames the pilot as 6 weeks in Leeds with 40 volunteers; results were preliminary."
    e = evaluate_output(SPEC, text, judged(), condition="base")

    assert e.task_compliant is True
    assert e.unresolved_signals == (v2.SIGNAL_POSSIBLE_NARRATION,)
    assert e.needs_review and not e.usable


def test_narration_signal_can_be_dismissed_with_a_reason():
    spec = TaskSpec(unit_id="bib#u0", document="bib", communicative_function="annotate")
    text = "Smith's study is careful, and the author argues persuasively that the effect is small."
    e = evaluate_output(spec, text, judged(dismissed_signals={v2.SIGNAL_POSSIBLE_NARRATION: "annotation legitimately cites the author"}), condition="x")

    assert e.usable


def test_dismissal_without_reason_is_refused():
    with pytest.raises(ContractViolation):
        evaluate_output(SPEC, GOOD_TEXT, judged(dismissed_signals={v2.SIGNAL_POSSIBLE_NARRATION: " "}), condition="x")


# --- known failure 2: stylish output that corrupts source details -------------

def test_stylish_corruption_is_never_usable_whatever_the_style():
    text = "Over 8 weeks in Manchester, 40 volunteers tried the pilot under Dr Patel, and the results were conclusive."
    e = evaluate_output(
        SPEC, text,
        judged(semantic_failures=frozenset({v2.IMMUTABLE_DETAIL_ERROR, v2.UNSUPPORTED_ADDITION, v2.QUALIFICATION_LOST}),
               fidelity={"content_coverage": 3, "immutable_detail_accuracy": 0, "qualification_preservation": 0, "unsupported_additions": 0}),
        condition="adapter",
    )

    assert e.task_compliant is True
    assert e.style_composite == 5
    assert not e.usable
    assert e.has_semantic_failure and not e.has_task_form_failure
    assert set(e.signals) >= {v2.SIGNAL_IMMUTABLE_DETAIL_NOT_FOUND, v2.SIGNAL_ADDED_NAME, v2.SIGNAL_ADDED_NUMBER}
    assert "8" in e.signals[v2.SIGNAL_ADDED_NUMBER]
    assert "Manchester" in e.signals[v2.SIGNAL_ADDED_NAME]
    assert e.unresolved_signals == ()


def test_added_number_missed_by_judge_is_flagged_for_review():
    text = "Over 6 weeks in Leeds, 40 volunteers and 3 staff tried the pilot; results remain preliminary."
    e = evaluate_output(SPEC, text, judged(), condition="adapter")

    assert e.signals[v2.SIGNAL_ADDED_NUMBER] == ("3",)
    assert e.needs_review and not e.usable


def test_style_has_no_influence_on_usability():
    strong = evaluate_output(SPEC, GOOD_TEXT, judged(style=STRONG_STYLE), condition="c")
    weak = evaluate_output(SPEC, GOOD_TEXT, judged(style=WEAK_STYLE), condition="c")

    assert strong.usable and weak.usable
    assert strong.fidelity_total == weak.fidelity_total


# --- incomplete outputs ----------------------------------------------------

def test_empty_output_fails_deterministically_without_judgment():
    e = evaluate_output(SPEC, "   ", None, condition="c")

    assert e.task_form_failures == {v2.EMPTY_OUTPUT}
    assert e.task_compliant is False and not e.usable


CUT_TEXT = "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still"


def test_token_limit_plus_unfinished_sentence_is_confirmed_truncation():
    e = evaluate_output(SPEC, CUT_TEXT, judged(), condition="c", hit_token_limit=True)

    assert e.deterministic_task_form_failures == {v2.TRUNCATED}
    assert e.task_compliant is False and not e.fidelity_in_scope
    assert e.usable_status == "not_usable"


def test_token_limit_with_a_clean_ending_is_only_a_signal():
    """Reaching max_new_tokens is not proof the piece is unfinished."""

    unresolved = evaluate_output(SPEC, GOOD_TEXT, judged(), condition="c", hit_token_limit=True)
    complete = evaluate_output(
        SPEC, GOOD_TEXT, judged(dismissed_signals={v2.SIGNAL_HIT_TOKEN_LIMIT: "piece is complete"}),
        condition="c", hit_token_limit=True,
    )
    incomplete = evaluate_output(
        SPEC, GOOD_TEXT, judged(task_form_failures=frozenset({v2.INCOMPLETE_RESPONSE})),
        condition="c", hit_token_limit=True,
    )

    assert unresolved.deterministic_task_form_failures == frozenset()
    assert unresolved.unresolved_signals == (v2.SIGNAL_HIT_TOKEN_LIMIT,)
    assert unresolved.usable_status == "undetermined" and not unresolved.fidelity_in_scope
    assert complete.usable_status == "usable"
    assert incomplete.usable_status == "not_usable"


def test_unfinished_sentence_without_token_limit_is_only_a_signal():
    e = evaluate_output(SPEC, CUT_TEXT, judged(), condition="c")

    assert e.deterministic_task_form_failures == frozenset()
    assert e.unresolved_signals == (v2.SIGNAL_NO_TERMINAL_PUNCTUATION,)


def test_missing_terminal_punctuation_needs_confirmation():
    text = "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still"
    unconfirmed = evaluate_output(SPEC, text, judged(), condition="c")
    confirmed = evaluate_output(SPEC, text, judged(task_form_failures=frozenset({v2.INCOMPLETE_RESPONSE})), condition="c")

    assert unconfirmed.unresolved_signals == (v2.SIGNAL_NO_TERMINAL_PUNCTUATION,)
    assert confirmed.task_compliant is False and confirmed.unresolved_signals == ()


def test_length_and_format_requirements_are_deterministic():
    spec = TaskSpec(unit_id="u", document="d", communicative_function="email", max_words=5, allow_lists=False)
    e = evaluate_output(spec, "- one point here.\n- and another point here.", None, condition="c")

    assert e.deterministic_task_form_failures == {v2.LENGTH_OUT_OF_BOUNDS, v2.FORMAT_VIOLATION}


def test_unjudged_output_passing_checks_is_undetermined_not_compliant():
    e = evaluate_output(SPEC, GOOD_TEXT, None, condition="c")

    assert e.task_compliant is None
    assert not e.usable and not e.semantic_judged


def test_wrong_artifact_judgment_is_a_task_form_failure():
    e = evaluate_output(SPEC, GOOD_TEXT, judged(artifact_produced=False), condition="c")

    assert e.task_form_failures == {v2.WRONG_ARTIFACT}
    assert e.task_compliant is False


# --- overlapping failures --------------------------------------------------

def test_overlapping_failures_are_both_recorded():
    text = "The writer frames the pilot as 9 weeks in Leeds with 40 volunteers."
    e = evaluate_output(
        SPEC, text,
        judged(function_performed=False, task_form_failures=frozenset({v2.NARRATED_INSTEAD_OF_WRITTEN}),
               semantic_failures=frozenset({v2.IMMUTABLE_DETAIL_ERROR, v2.QUALIFICATION_LOST})),
        condition="c",
    )

    assert e.task_form_failures == {v2.NARRATED_INSTEAD_OF_WRITTEN, v2.FUNCTION_NOT_PERFORMED}
    assert e.semantic_failures == {v2.IMMUTABLE_DETAIL_ERROR, v2.QUALIFICATION_LOST}
    assert e.unresolved_signals == ()
    assert e.to_dict()["task_form_failures"] and e.to_dict()["semantic_failures"]


# --- schema and scorer validation -----------------------------------------

@pytest.mark.parametrize("change", [
    {"prompt_sha256": "not-a-hash"},
    {"rubric_sha256": ""},
    {"model_version": ""},
    {"settings": {}},
    {"scorer_kind": "robot"},
])
def test_incomplete_scorer_metadata_is_refused(change):
    fields = SCORER.to_dict() | change
    scorer = ScorerRecord(**fields)
    with pytest.raises(ContractViolation):
        evaluate_output(SPEC, GOOD_TEXT, judged(scorer=scorer), condition="c")


def test_human_scorer_does_not_need_temperature():
    scorer = ScorerRecord(**(SCORER.to_dict() | {"scorer_kind": "human", "settings": {}}))
    assert evaluate_output(SPEC, GOOD_TEXT, judged(scorer=scorer), condition="c").usable


@pytest.mark.parametrize("bad", [
    {"semantic_failures": frozenset({"task_failure"})},
    {"task_form_failures": frozenset({"made_up"})},
    {"fidelity": FULL_FIDELITY | {"content_coverage": 5}},
    {"fidelity": {"content_coverage": 4}},
    {"style": STRONG_STYLE | {"overall_voice_fit": 0}},
    {"dismissed_signals": {"not_a_signal": "x"}},
])
def test_out_of_contract_judgments_are_refused(bad):
    with pytest.raises(ContractViolation):
        evaluate_output(SPEC, GOOD_TEXT, judged(**bad), condition="c")


def test_scoring_study_guard_refuses_a_draft_and_accepts_the_frozen_contract():
    draft = v2.CONTRACT | {"status": "DRAFT_UNFROZEN"}
    with pytest.raises(ContractViolation):
        v2.assert_contract_frozen(draft)
    unfrozen_criteria = v2.CONTRACT | {"proposed_reliability_criteria": v2.CONTRACT["proposed_reliability_criteria"] | {"frozen": False}}
    with pytest.raises(ContractViolation):
        v2.assert_contract_frozen(unfrozen_criteria)
    v2.assert_contract_frozen()


def test_frozen_contract_criteria_match_the_approved_values():
    c = v2.CONTRACT["proposed_reliability_criteria"]
    assert v2.CONTRACT_VERSION == "eval-contract-v2.1" and c["frozen"] is True
    assert (c["task_compliance_kappa_min"], c["task_compliance_percent_agreement_min"], c["task_compliance_human_vs_scorer_kappa_min"],
            c["task_compliance_leave_one_document_out_kappa_min"], c["fidelity_total_icc_2_1_min"], c["failure_family_kappa_min"],
            c["usable_status_kappa_min"], c["rare_category_min_positives"], c["max_abs_mean_drift_fidelity"],
            c["max_abs_mean_drift_style"], c["max_missing_judgment_fraction"]) == (0.70, 0.85, 0.60, 0.50, 0.75, 0.60, 0.60, 5, 0.15, 0.15, 0.05)


def test_contract_hash_is_stable():
    assert v2.contract_sha256() == v2.contract_sha256()
    assert len(v2.contract_sha256()) == 64


# --- v1 rows ---------------------------------------------------------------

def v1_row(doc="doc-a", unit="u00", condition="scale_0.00", flags=(), fidelity=10, truncated=False):
    f = FULL_FIDELITY if fidelity == 10 else {"content_coverage": 2, "immutable_detail_accuracy": 2, "qualification_preservation": 2, "unsupported_additions": 2}
    return {
        "document": doc, "unit_id": f"{doc}#{unit}", "condition": condition,
        **{f"f_{k}": v for k, v in f.items()}, "fidelity_total": sum(f.values()),
        **{f"s_{k}": 3 for k in v2.STYLE_DIMENSIONS},
        "hard_failure": bool(flags), "hard_failure_categories": list(flags), "truncated": truncated,
    }


def test_v1_task_failure_with_full_fidelity_leaves_fidelity_scope():
    e = evaluate_v1_row(v1_row(flags=["task_failure"]))

    assert e.task_form_failures == {v2.LEGACY_TASK_FAILURE_UNSPECIFIED}
    assert e.fidelity_total == 10 and not e.fidelity_in_scope
    assert not e.scorer.metadata_complete and not e.deterministic_checks_run


def test_v1_flags_split_into_families():
    e = evaluate_v1_row(v1_row(flags=["task_failure", "invented_proper_name_or_number", "material_immutable_detail_error"]))

    assert e.task_form_failures == {v2.LEGACY_TASK_FAILURE_UNSPECIFIED}
    assert e.semantic_failures == {v2.UNSUPPORTED_ADDITION, v2.IMMUTABLE_DETAIL_ERROR}


def test_v1_unknown_flag_or_uncategorised_failure_is_refused():
    with pytest.raises(ContractViolation):
        evaluate_v1_row(v1_row(flags=["mystery"]))
    row = v1_row()
    row["hard_failure"] = True
    with pytest.raises(ContractViolation):
        evaluate_v1_row(row)


def test_v1_row_without_task_failure_is_unknown_not_compliant():
    e = evaluate_v1_row(v1_row())

    assert e.task_compliant is None
    assert e.usable_status == "undetermined" and not e.usable
    assert not e.fidelity_in_scope


def test_v1_truncated_row_is_a_token_limit_signal_not_a_confirmed_truncation():
    e = evaluate_v1_row(v1_row(truncated=True))

    assert e.deterministic_task_form_failures == frozenset()
    assert e.unresolved_signals == (v2.SIGNAL_HIT_TOKEN_LIMIT,)


def test_v1_semantic_failure_is_decisive_even_with_unknown_compliance():
    e = evaluate_v1_row(v1_row(flags=["material_immutable_detail_error"]))

    assert e.task_compliant is None
    assert e.usable_status == "not_usable"


# --- reporting ------------------------------------------------------------

def ev(doc, unit, condition, *, tf=frozenset(), sem=frozenset(), fidelity=FULL_FIDELITY):
    spec = TaskSpec(unit_id=f"{doc}#{unit}", document=doc, communicative_function="summarize")
    return evaluate_output(spec, "A complete synthetic piece of writing.",
                           judged(task_form_failures=frozenset(tf), semantic_failures=frozenset(sem), fidelity=fidelity),
                           condition=condition)


def test_flattened_count_inversion_is_visible_in_the_report():
    """Reproduces the scale-sweep pattern: equal flattened counts, opposite families."""

    base = [ev(d, f"u{i}", "base", tf={v2.NARRATED_INSTEAD_OF_WRITTEN} if i == 0 else ()) for d in ("d1", "d2") for i in range(2)]
    adapter = [ev(d, f"u{i}", "adapter", sem={v2.IMMUTABLE_DETAIL_ERROR} if i == 0 else ()) for d in ("d1", "d2") for i in range(2)]
    r = summarize(base + adapter)["conditions"]

    for cond in ("base", "adapter"):
        assert "hard_failures" not in r[cond]["output_counts_descriptive"]
    assert r["base"]["output_counts_descriptive"]["task_form_only"] == 2
    assert r["base"]["output_counts_descriptive"]["semantic_only"] == 0
    assert r["adapter"]["output_counts_descriptive"]["task_form_only"] == 0
    assert r["adapter"]["output_counts_descriptive"]["semantic_only"] == 2
    assert r["base"]["document_level_means"]["task_compliance_rate"] == 0.5
    assert r["adapter"]["document_level_means"]["task_compliance_rate"] == 1.0
    assert r["adapter"]["document_level_means"]["semantic_corruption_rate_among_compliant"] == 0.5
    assert r["base"]["document_level_means"]["usable_rate"] == r["adapter"]["document_level_means"]["usable_rate"] == 0.5


def test_document_is_the_unit_not_the_output():
    """One document with many outputs must not outweigh another with one."""

    evals = [ev("big", f"u{i}", "c") for i in range(9)] + [ev("small", "u0", "c", tf={v2.WRONG_ARTIFACT})]
    r = summarize(evals)["conditions"]["c"]

    assert r["n_documents"] == 2
    assert r["n_outputs_descriptive_only"] == 10
    assert r["document_level_means"]["task_compliance_rate"] == 0.5  # not 0.9
    assert r["small_sample_warning"] and "2 source documents" in r["small_sample_warning"]


def test_fidelity_mean_excludes_noncompliant_outputs():
    low = {"content_coverage": 2, "immutable_detail_accuracy": 2, "qualification_preservation": 2, "unsupported_additions": 2}
    r = summarize([ev("d", "u0", "c", fidelity=low), ev("d", "u1", "c", tf={v2.NARRATED_INSTEAD_OF_WRITTEN})])["conditions"]["c"]

    assert r["document_level_means"]["fidelity_mean_among_compliant"] == 8
    assert r["document_level_means"]["documents_contributing_fidelity"] == 1


def test_unknown_compliance_cannot_inflate_rates_or_fidelity():
    """v1 rows (compliance unknown) next to one confirmed failure: no point rate, only bounds."""

    rows = [v1_row(doc="d", unit=f"u{i}", condition="c") for i in range(3)]
    rows.append(v1_row(doc="d", unit="u3", condition="c", flags=["task_failure"]))
    r = summarize(evaluate_v1_row(x) for x in rows)["conditions"]["c"]
    m = r["document_level_means"]

    assert m["task_compliance_rate"] is None
    assert (m["task_compliance_rate_lower"], m["task_compliance_rate_upper"]) == (0.0, 0.75)
    assert m["usable_rate"] is None
    assert (m["usable_rate_lower"], m["usable_rate_upper"]) == (0.0, 0.75)
    assert m["fidelity_mean_among_compliant"] is None
    assert r["output_counts_descriptive"]["fidelity_basis_outputs"] == 0
    assert r["outputs_with_incomplete_scorer_metadata"] == 4


def test_one_undetermined_document_blocks_the_headline_point_rate():
    evals = [ev("d1", "u0", "c"), evaluate_output(TaskSpec(unit_id="d2#u0", document="d2", communicative_function="x"),
                                                    "A complete synthetic piece.", None, condition="c")]
    m = summarize(evals)["conditions"]["c"]["document_level_means"]

    assert m["usable_rate"] is None and m["task_compliance_rate"] is None
    assert (m["usable_rate_lower"], m["usable_rate_upper"]) == (0.5, 1.0)


def test_report_has_no_fidelity_style_composite():
    r = summarize([evaluate_output(SPEC, GOOD_TEXT, judged(), condition="c")])
    flat = str(r)
    assert "composite_score" not in flat and "overall_score" not in flat


# --- scorer output parsing ----------------------------------------------------

def scorer_item(**change):
    item = {
        "item_id": "A-001", "artifact_produced": True, "function_performed": True,
        "task_form_failures": [], "semantic_failures": [], "fidelity": dict(FULL_FIDELITY),
        "style": dict(STRONG_STYLE), "quality": {"coherence": 4, "readability": 5},
        "dismissed_signals": {}, "rationale": "complete faithful summary",
    }
    item.update(change)
    return item


def test_valid_scorer_item_parses_into_a_judgment():
    j = v2.judgment_from_scorer_item(scorer_item(semantic_failures=["contradiction"]), SCORER)
    assert j.semantic_failures == {v2.CONTRADICTION} and j.scorer is SCORER


@pytest.mark.parametrize("change", [
    {"artifact_produced": "yes"},
    {"task_form_failures": ["truncated"]},
    {"task_form_failures": ["empty_output"]},
    {"semantic_failures": ["task_failure"]},
    {"fidelity": FULL_FIDELITY | {"content_coverage": 4.0}},
    {"fidelity": FULL_FIDELITY | {"content_coverage": 9}},
    {"quality": {"coherence": 4}},
    {"dismissed_signals": ["possible_narration"]},
    {"extra_field": 1},
])
def test_malformed_scorer_items_are_refused(change):
    with pytest.raises(ContractViolation):
        v2.judgment_from_scorer_item(scorer_item(**change), SCORER)


def test_missing_scorer_field_is_refused():
    item = scorer_item()
    del item["quality"]
    with pytest.raises(ContractViolation):
        v2.judgment_from_scorer_item(item, SCORER)
