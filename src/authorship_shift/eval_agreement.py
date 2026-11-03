"""Scorer agreement for eval-contract-v2, measured in contract order.

Stage 1 is task compliance: if two scoring sessions do not agree on which
outputs completed the task, they are not scoring fidelity on the same set and a
fidelity ICC would be meaningless. Stage 2 (fidelity, failure families, usable
status, drift) is therefore computed only after stage 1, and fidelity only on
outputs both sessions judged compliant.

Everything here is a pure function of two lists of ``OutputEvaluation`` records.
Nothing is scored, read from disk or written.

Statistics:

* Cohen's kappa for categorical labels. It is undefined when chance agreement is
  1 (both sessions used one identical label throughout); that is reported as not
  estimable rather than as 0 or 1.
* ICC(2,1): two-way random effects, absolute agreement, single rater
  (Shrout & Fleiss 1979, case 2). Absolute agreement is required because a
  scorer that is systematically 1 point harsher is a drift problem, not
  consistency.
* Rare binary categories (fewer positives than the contract minimum in either
  session) get positive specific agreement and are descriptive only: kappa on a
  handful of positives swings wildly with one disagreement.
* Leave-one-document-out kappa shows whether one document carries the result.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from statistics import mean
from typing import Any, Hashable, Iterable, Mapping, Sequence

from .eval_contract_v2 import CONTRACT, OutputEvaluation

Key = tuple[str, str, str]


@dataclass(frozen=True)
class Agreement:
    metric: str
    value: float | None
    n: int
    percent_agreement: float | None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> Agreement:
    if len(a) != len(b):
        raise ValueError("label sequences differ in length")
    n = len(a)
    if n == 0:
        return Agreement("cohen_kappa", None, 0, None, "no paired labels")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / (n * n)
    if expected == 1:
        return Agreement("cohen_kappa", None, n, round(observed, 4), "not estimable: both sessions used a single identical label")
    return Agreement("cohen_kappa", round((observed - expected) / (1 - expected), 4), n, round(observed, 4))


def positive_agreement(a: Sequence[bool], b: Sequence[bool]) -> Agreement:
    """2*both / (positives_a + positives_b): agreement on the presence of a rare label."""

    both = sum(x and y for x, y in zip(a, b))
    denom = sum(a) + sum(b)
    n = len(a)
    observed = round(sum(x == y for x, y in zip(a, b)) / n, 4) if n else None
    return Agreement("positive_agreement", round(2 * both / denom, 4) if denom else None, n, observed,
                     "" if denom else "no positives in either session")


def icc_2_1(rows: Sequence[Sequence[float]]) -> float | None:
    """ICC(2,1) for an n-targets x k-raters matrix. None if not estimable."""

    n = len(rows)
    if n < 2:
        return None
    k = len(rows[0])
    if k < 2 or any(len(r) != k for r in rows):
        raise ValueError("ICC needs a rectangular matrix with at least two raters")
    grand = mean(v for r in rows for v in r)
    row_means = [mean(r) for r in rows]
    col_means = [mean(r[j] for r in rows) for j in range(k)]
    ss_rows = k * sum((m - grand) ** 2 for m in row_means)
    ss_cols = n * sum((m - grand) ** 2 for m in col_means)
    ss_total = sum((v - grand) ** 2 for r in rows for v in r)
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return None if denom == 0 else round((msr - mse) / denom, 4)


def _key(e: OutputEvaluation) -> Key:
    return (e.document, e.unit_id, e.condition)


def _binary_family(name: str, a: list[bool], b: list[bool], min_pos: int) -> dict[str, Any]:
    rare = min(sum(a), sum(b)) < min_pos
    out = {"family": name, "positives_a": sum(a), "positives_b": sum(b), "rare": rare,
           "kappa": cohen_kappa(a, b).to_dict()}
    if rare:
        out["positive_agreement"] = positive_agreement(a, b).to_dict()
    return out


def _check(name: str, value: float | None, threshold: float, *, at_most: bool = False, descriptive: bool = False) -> dict[str, Any]:
    if descriptive:
        status = "descriptive"
    elif value is None:
        status = "not_estimable"
    else:
        status = "pass" if (value <= threshold if at_most else value >= threshold) else "fail"
    return {"criterion": name, "value": value, "threshold": threshold, "direction": "<=" if at_most else ">=", "status": status}


def compare_sessions(
    a: Iterable[OutputEvaluation], b: Iterable[OutputEvaluation], *,
    role: str = "session_vs_session",
    expected_keys: Iterable[Key] | None = None,
    criteria: Mapping[str, Any] = CONTRACT["proposed_reliability_criteria"],
) -> dict[str, Any]:
    """Compare two scorings of the same outputs. ``role`` is ``session_vs_session`` or ``human_vs_scorer``.

    For ``human_vs_scorer`` only stage-1 compliance kappa is pass/fail; with
    about 20 outputs every other quantity is descriptive.
    """

    if role not in ("session_vs_session", "human_vs_scorer"):
        raise ValueError(f"unknown role {role!r}")
    am = {_key(e): e for e in a}
    bm = {_key(e): e for e in b}
    expected = set(expected_keys) if expected_keys is not None else set(am) | set(bm)
    common = sorted(expected & set(am) & set(bm))
    min_pos = criteria["rare_category_min_positives"]
    human = role == "human_vs_scorer"

    # Missing judgments: absent records, or present but compliance left unknown.
    missing_a = sum(1 for k in expected if k not in am or am[k].task_compliant is None)
    missing_b = sum(1 for k in expected if k not in bm or bm[k].task_compliant is None)
    missing_frac = round(max(missing_a, missing_b) / len(expected), 4) if expected else None

    # ---- stage 1: task compliance ------------------------------------------
    both_known = [k for k in common if am[k].task_compliant is not None and bm[k].task_compliant is not None]
    ca = [am[k].task_compliant for k in both_known]
    cb = [bm[k].task_compliant for k in both_known]
    compliance = cohen_kappa(ca, cb)
    docs = sorted({k[0] for k in both_known})
    lodo = []
    for d in docs:
        keep = [i for i, k in enumerate(both_known) if k[0] != d]
        lodo.append(cohen_kappa([ca[i] for i in keep], [cb[i] for i in keep]).value)
    lodo_min = None if not lodo or any(v is None for v in lodo) else min(lodo)
    per_document = {}
    for d in docs:
        idx = [i for i, k in enumerate(both_known) if k[0] == d]
        per_document[d] = {"n": len(idx), "percent_agreement": round(sum(ca[i] == cb[i] for i in idx) / len(idx), 4)}
    disagreements = [list(k) for k, x, y in zip(both_known, ca, cb) if x != y]

    stage1 = {
        "n_paired_known": len(both_known),
        "kappa": compliance.to_dict(),
        "leave_one_document_out_kappa_min": lodo_min,
        "per_document_percent_agreement": per_document,
        "disagreements_for_adjudication": disagreements,
    }

    # ---- stage 2: conditional on stage 1 -----------------------------------
    in_scope = [k for k in common if am[k].fidelity_in_scope and bm[k].fidelity_in_scope]
    fid_rows = [[am[k].fidelity_total, bm[k].fidelity_total] for k in in_scope]
    fid_drift = round(mean(r[1] - r[0] for r in fid_rows), 4) if fid_rows else None
    styled = [k for k in common if am[k].style_composite is not None and bm[k].style_composite is not None]
    style_drift = round(mean(bm[k].style_composite - am[k].style_composite for k in styled), 4) if styled else None
    sem_judged = [k for k in common if am[k].semantic_judged and bm[k].semantic_judged]
    families = [
        _binary_family("task_form", [am[k].has_task_form_failure for k in common], [bm[k].has_task_form_failure for k in common], min_pos),
        _binary_family("semantic", [am[k].has_semantic_failure for k in sem_judged], [bm[k].has_semantic_failure for k in sem_judged], min_pos),
    ]
    usable = cohen_kappa([am[k].usable_status for k in common], [bm[k].usable_status for k in common])
    stage2 = {
        "fidelity_n_both_compliant": len(in_scope),
        "fidelity_icc_2_1": icc_2_1(fid_rows),
        "fidelity_mean_drift_b_minus_a": fid_drift,
        "style_n": len(styled),
        "style_mean_drift_b_minus_a": style_drift,
        "failure_families": families,
        "usable_status_kappa": usable.to_dict(),
    }

    checks = [
        _check("max_missing_judgment_fraction", missing_frac, criteria["max_missing_judgment_fraction"], at_most=True),
        _check(
            "task_compliance_human_vs_scorer_kappa_min" if human else "task_compliance_kappa_min",
            compliance.value,
            criteria["task_compliance_human_vs_scorer_kappa_min" if human else "task_compliance_kappa_min"],
        ),
        _check("task_compliance_percent_agreement_min", compliance.percent_agreement,
               criteria["task_compliance_percent_agreement_min"], descriptive=human),
        _check("task_compliance_leave_one_document_out_kappa_min", lodo_min,
               criteria["task_compliance_leave_one_document_out_kappa_min"], descriptive=human),
        _check("fidelity_total_icc_2_1_min", stage2["fidelity_icc_2_1"], criteria["fidelity_total_icc_2_1_min"], descriptive=human),
        _check("max_abs_mean_drift_fidelity", None if fid_drift is None else abs(fid_drift),
               criteria["max_abs_mean_drift_fidelity"], at_most=True, descriptive=human),
        _check("max_abs_mean_drift_style", None if style_drift is None else abs(style_drift),
               criteria["max_abs_mean_drift_style"], at_most=True, descriptive=human),
        _check("usable_status_kappa_min", usable.value, criteria["usable_status_kappa_min"], descriptive=human),
    ]
    for fam in families:
        checks.append(_check(f"{fam['family']}_failure_kappa_min", fam["kappa"]["value"],
                             criteria["failure_family_kappa_min"], descriptive=human or fam["rare"]))

    statuses = {c["status"] for c in checks}
    verdict = "FAIL" if "fail" in statuses else ("NOT_ESTIMABLE" if "not_estimable" in statuses else "PASS")
    return {
        "role": role,
        "n_expected": len(expected),
        "n_paired": len(common),
        "missing_judgments": {"a": missing_a, "b": missing_b, "max_fraction": missing_frac},
        "stage_1_task_compliance": stage1,
        "stage_2_conditional": stage2,
        "checks": checks,
        "verdict": verdict,
        "criteria_frozen": bool(criteria.get("frozen")),
    }


def select_review_subset(items: Sequence[Mapping[str, str]], n: int, seed: str) -> list[str]:
    """Deterministic stratified pick of ``n`` item keys for human review.

    Each item needs ``key``, ``document``, ``condition`` and ``stratum``.
    Documents are visited round-robin so every document is covered before any is
    revisited; within a document the item whose condition and stratum are least
    represented so far wins, ties broken by sha256(seed|key). Same input and
    seed always give the same subset.
    """

    if len({i["key"] for i in items}) != len(items):
        raise ValueError("item keys must be unique")
    rank = {i["key"]: sha256(f"{seed}|{i['key']}".encode()).hexdigest() for i in items}
    remaining = {d: [i for i in items if i["document"] == d] for d in sorted({i["document"] for i in items})}
    cond_count: Counter[str] = Counter()
    strat_count: Counter[str] = Counter()
    chosen: list[str] = []
    while len(chosen) < min(n, len(items)):
        for d, pool in remaining.items():
            if not pool or len(chosen) >= n:
                continue
            pick = min(pool, key=lambda i: (cond_count[i["condition"]], strat_count[i["stratum"]], rank[i["key"]]))
            pool.remove(pick)
            chosen.append(pick["key"])
            cond_count[pick["condition"]] += 1
            strat_count[pick["stratum"]] += 1
    return chosen


def document_bootstrap(
    a: Sequence[OutputEvaluation], b: Sequence[OutputEvaluation], *, reps: int = 2000, seed: int = 0,
) -> dict[str, Any]:
    """Percentile intervals from resampling whole source documents with replacement.

    Descriptive uncertainty only. With 8 documents the interval is coarse and
    can be unstable; replicates where a statistic is not estimable are counted
    and excluded, never imputed.
    """

    import random

    am = {_key(e): e for e in a}
    bm = {_key(e): e for e in b}
    common = sorted(set(am) & set(bm))
    docs = sorted({k[0] for k in common})
    by_doc = {d: [k for k in common if k[0] == d] for d in docs}
    rng = random.Random(seed)
    stats: dict[str, list[float]] = {"task_compliance_kappa": [], "fidelity_icc_2_1": []}
    not_estimable = Counter()
    for _ in range(reps):
        keys = [k for d in (rng.choice(docs) for _ in docs) for k in by_doc[d]]
        known = [k for k in keys if am[k].task_compliant is not None and bm[k].task_compliant is not None]
        kappa = cohen_kappa([am[k].task_compliant for k in known], [bm[k].task_compliant for k in known]).value
        rows = [[am[k].fidelity_total, bm[k].fidelity_total] for k in keys if am[k].fidelity_in_scope and bm[k].fidelity_in_scope]
        for name, value in (("task_compliance_kappa", kappa), ("fidelity_icc_2_1", icc_2_1(rows) if len(rows) >= 2 else None)):
            if value is None:
                not_estimable[name] += 1
            else:
                stats[name].append(value)

    def interval(values: list[float]) -> list[float] | None:
        if not values:
            return None
        values = sorted(values)
        return [round(values[int(0.025 * (len(values) - 1))], 4), round(values[int(0.975 * (len(values) - 1))], 4)]

    return {
        "method": "percentile bootstrap over source documents (cluster resampling)",
        "documents": len(docs), "reps": reps, "seed": seed,
        "intervals_95": {name: interval(v) for name, v in stats.items()},
        "not_estimable_reps": dict(not_estimable),
        "caveat": "descriptive only; with few documents the interval is coarse and not a gate",
    }
