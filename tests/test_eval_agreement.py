"""Tests for eval-contract-v2 scorer agreement. Synthetic labels only."""

from __future__ import annotations

import pytest

from authorship_shift import eval_contract_v2 as v2
from authorship_shift.eval_agreement import (
    cohen_kappa,
    compare_sessions,
    icc_2_1,
    positive_agreement,
    select_review_subset,
)
from authorship_shift.eval_contract_v2 import Judgment, ScorerRecord, TaskSpec, evaluate_output

H = "b" * 64


def scorer(session):
    return ScorerRecord(scorer_id="judge", scorer_kind="llm", model="example-judge", model_version="1",
                        prompt_sha256=H, rubric_sha256=H, settings={"temperature": 0.0}, session_id=session)


def fid(total):
    """A fidelity dict summing to ``total`` (0-10)."""
    cov = min(4, total)
    rest = total - cov
    parts = [min(2, max(0, rest - 2 * i)) for i in range(3)]
    return dict(zip(v2.FIDELITY_COMPONENTS, [cov, *parts]))


def ev(session, doc, unit, *, compliant=True, sem=False, fidelity=10, style=4, judged=True):
    spec = TaskSpec(unit_id=f"{doc}#{unit}", document=doc, communicative_function="summarize")
    if not judged:
        return evaluate_output(spec, "A complete synthetic piece.", None, condition="L")
    j = Judgment(
        scorer=scorer(session), artifact_produced=True, function_performed=compliant,
        semantic_failures=frozenset({v2.CONTRADICTION}) if sem else frozenset(),
        fidelity=fid(fidelity), style={d: style for d in v2.STYLE_DIMENSIONS},
    )
    return evaluate_output(spec, "A complete synthetic piece.", j, condition="L")


def grid(session, *, flip=(), fid_shift=0, style=4, drop=(), unknown=()):
    """8 documents x 5 units; unit 0 noncompliant, unit 1 semantic failure, fidelity varies."""
    out = []
    for d in range(8):
        for u in range(5):
            key = (d, u)
            if key in drop:
                continue
            compliant = u != 0
            if key in flip:
                compliant = not compliant
            out.append(ev(session, f"doc{d}", f"u{u}", compliant=compliant, sem=(u == 1),
                          fidelity=max(0, min(10, 4 + u + (d % 3) + fid_shift)), style=style,
                          judged=key not in unknown))
    return out


# --- primitives ------------------------------------------------------------

def test_cohen_kappa_textbook_value():
    r = cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0])
    assert r.percent_agreement == 0.75
    assert r.value == pytest.approx(0.5)


def test_kappa_is_not_estimable_for_a_single_shared_label():
    r = cohen_kappa([True] * 5, [True] * 5)
    assert r.value is None and "not estimable" in r.note


def test_icc_matches_shrout_fleiss_1979_case_2():
    rows = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    assert icc_2_1(rows) == pytest.approx(0.29, abs=0.005)


def test_icc_absolute_agreement_penalises_a_constant_offset():
    assert icc_2_1([[1, 1], [2, 2], [3, 3], [4, 4]]) == pytest.approx(1.0)
    assert icc_2_1([[1, 2], [2, 3], [3, 4], [4, 5]]) < 0.9


def test_positive_agreement_on_rare_labels():
    r = positive_agreement([True, False, False, False], [True, True, False, False])
    assert r.value == pytest.approx(2 / 3, abs=1e-4)


# --- stage ordering and criteria ------------------------------------------

def test_identical_sessions_pass():
    r = compare_sessions(grid("s1"), grid("s2"))
    assert r["verdict"] == "PASS"
    assert r["stage_1_task_compliance"]["kappa"]["value"] == 1.0
    assert r["stage_2_conditional"]["fidelity_icc_2_1"] == 1.0


def test_fidelity_agreement_uses_only_outputs_both_sessions_judged_compliant():
    a, b = grid("s1"), grid("s2", flip={(0, 2)})
    r = compare_sessions(a, b)
    both_a = sum(e.fidelity_in_scope for e in a)
    assert r["stage_2_conditional"]["fidelity_n_both_compliant"] == both_a - 1
    assert r["stage_1_task_compliance"]["disagreements_for_adjudication"] == [["doc0", "doc0#u2", "L"]]


def test_compliance_disagreement_fails_stage_one_even_with_perfect_fidelity():
    flips = {(d, 0) for d in range(5)} | {(d, 3) for d in range(3)}
    r = compare_sessions(grid("s1"), grid("s2", flip=flips))
    check = {c["criterion"]: c["status"] for c in r["checks"]}
    assert check["task_compliance_kappa_min"] == "fail"
    assert r["verdict"] == "FAIL"


def test_fidelity_drift_fails():
    r = compare_sessions(grid("s1"), grid("s2", fid_shift=-1))
    check = {c["criterion"]: c for c in r["checks"]}
    assert r["stage_2_conditional"]["fidelity_mean_drift_b_minus_a"] < 0
    assert check["max_abs_mean_drift_fidelity"]["status"] == "fail"


def test_style_drift_is_measured_separately():
    r = compare_sessions(grid("s1", style=4), grid("s2", style=3))
    check = {c["criterion"]: c["status"] for c in r["checks"]}
    assert check["max_abs_mean_drift_style"] == "fail"
    assert check["fidelity_total_icc_2_1_min"] == "pass"


def test_missing_and_unknown_judgments_count_against_the_session():
    expected = [(f"doc{d}", f"doc{d}#u{u}", "L") for d in range(8) for u in range(5)]
    r = compare_sessions(grid("s1"), grid("s2", drop={(0, 1), (1, 1)}, unknown={(2, 2)}), expected_keys=expected)
    assert r["missing_judgments"]["b"] == 3
    assert r["stage_1_task_compliance"]["n_paired_known"] == 37
    check = {c["criterion"]: c["status"] for c in r["checks"]}
    assert check["max_missing_judgment_fraction"] == "fail"  # 3/40 > 0.05


def test_rare_failure_family_is_descriptive_only():
    a = [ev("s1", f"doc{d}", f"u{u}", sem=(d == 0 and u == 0)) for d in range(8) for u in range(3)]
    b = [ev("s2", f"doc{d}", f"u{u}", sem=False) for d in range(8) for u in range(3)]
    r = compare_sessions(a, b)
    sem = next(f for f in r["stage_2_conditional"]["failure_families"] if f["family"] == "semantic")
    assert sem["rare"] and "positive_agreement" in sem
    check = {c["criterion"]: c["status"] for c in r["checks"]}
    assert check["semantic_failure_kappa_min"] == "descriptive"


def test_unestimable_required_metric_never_reports_pass():
    a = [ev("s1", f"doc{d}", "u0") for d in range(4)]
    b = [ev("s2", f"doc{d}", "u0") for d in range(4)]
    r = compare_sessions(a, b)
    assert r["stage_1_task_compliance"]["kappa"]["value"] is None
    assert r["verdict"] == "NOT_ESTIMABLE"


def test_human_vs_scorer_gates_only_on_compliance_kappa():
    r = compare_sessions(grid("s1"), grid("human", fid_shift=-2), role="human_vs_scorer")
    gated = [c["criterion"] for c in r["checks"] if c["status"] != "descriptive"]
    assert gated == ["max_missing_judgment_fraction", "task_compliance_human_vs_scorer_kappa_min"]
    assert r["verdict"] == "PASS"


def test_leave_one_document_out_and_per_document_agreement_are_reported():
    r = compare_sessions(grid("s1"), grid("s2", flip={(3, 0), (3, 2)}))
    s1 = r["stage_1_task_compliance"]
    assert s1["per_document_percent_agreement"]["doc3"]["percent_agreement"] == 0.6
    assert s1["leave_one_document_out_kappa_min"] is not None


def test_criteria_frozen_flag_is_reported():
    assert compare_sessions(grid("s1"), grid("s2"))["criteria_frozen"] is True


# --- human subset selection -------------------------------------------------

def items():
    strata = ["v1_task_form", "v1_semantic", "v1_clean"]
    return [
        {"key": f"doc{d}#u{u}|scale{s}", "document": f"doc{d}", "condition": f"scale{s}",
         "stratum": strata[(d + u + s) % 3]}
        for d in range(8) for u in range(2) for s in range(5)
    ]


def test_review_subset_is_deterministic_and_seed_dependent():
    assert select_review_subset(items(), 20, "seed-a") == select_review_subset(items(), 20, "seed-a")
    assert select_review_subset(items(), 20, "seed-a") != select_review_subset(items(), 20, "seed-b")


def test_review_subset_covers_every_document_and_balances_conditions():
    chosen = select_review_subset(items(), 20, "seed-a")
    by_key = {i["key"]: i for i in items()}
    docs = [by_key[k]["document"] for k in chosen]
    conds = [by_key[k]["condition"] for k in chosen]
    strata = [by_key[k]["stratum"] for k in chosen]
    assert len(chosen) == len(set(chosen)) == 20
    assert set(docs) == {f"doc{d}" for d in range(8)}
    assert max(docs.count(d) for d in set(docs)) - min(docs.count(d) for d in set(docs)) <= 1
    assert {conds.count(c) for c in set(conds)} == {4}
    assert max(strata.count(s) for s in set(strata)) - min(strata.count(s) for s in set(strata)) <= 1


def test_review_subset_refuses_duplicate_keys():
    with pytest.raises(ValueError):
        select_review_subset(items() + items()[:1], 5, "s")


# --- document bootstrap -------------------------------------------------------

def test_document_bootstrap_is_seeded_and_reports_intervals():
    from authorship_shift.eval_agreement import document_bootstrap

    a, b = grid("s1"), grid("s2", flip={(3, 0), (5, 2)}, fid_shift=0)
    r1 = document_bootstrap(a, b, reps=200, seed=7)
    r2 = document_bootstrap(a, b, reps=200, seed=7)
    assert r1 == r2
    assert r1["documents"] == 8
    lo, hi = r1["intervals_95"]["task_compliance_kappa"]
    assert lo <= hi <= 1.0


def test_document_bootstrap_counts_unestimable_replicates():
    from authorship_shift.eval_agreement import document_bootstrap

    a = [ev("s1", f"doc{d}", "u0") for d in range(3)]
    b = [ev("s2", f"doc{d}", "u0") for d in range(3)]
    r = document_bootstrap(a, b, reps=50, seed=1)
    assert r["intervals_95"]["task_compliance_kappa"] is None
    assert r["not_estimable_reps"]["task_compliance_kappa"] == 50
