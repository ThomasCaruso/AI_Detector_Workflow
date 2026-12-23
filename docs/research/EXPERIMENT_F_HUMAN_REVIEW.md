# Experiment F: independent human review (validity gate)

- **Version:** 1.0, frozen 2026-11-04. No Experiment F output exists yet; no fresh documents have been generated on; no outcome has been seen.
- **Implements:** `EXPERIMENT_DESIGN.md` §7 gate 1.
- **Why this exists:** the historical human sessions (H, then H2) were both exposed to AI per-item assessments, so the evaluator's agreement with an independent human could not be measured on historical outputs (`EVAL_V2_HUMAN_SESSION_CORRECTION.md` §6). The gate moves to fresh outputs.
- **Changes only through:** dated corrections in `EXPERIMENT_DESIGN.md` §12, made before the packet below is built.

## 1. Scorer

- One human scorer, named in the session record.
- The operator is eligible. A second person who did not write the documents is preferred but not required.
- The scorer must not have seen any AI per-item assessment of the sampled outputs before ingest.

## 2. Ordering rule (the exposure safeguard)

The frozen evaluator is a Claude model run by the operator, so the operator would see its per-item output while running it.

1. Generation finishes. Delivered outputs are fixed.
2. The human packet is drawn (§3) and its key sealed.
3. **If the operator is the human scorer,** the human session is scored and ingested **before** the evaluator is run on any output. If someone else scores, the evaluator may run first, but its per-item results are not shown to that person before ingest.
4. Only then is any evaluator result opened.

Do not paste the packet, the worksheet or the human scores into any AI assistant before ingest.

## 3. Sample

| | |
|---|---|
| Pool | Delivered stage-1 outputs of Experiment F (abstentions excluded; they are not scorable text) |
| n | 20 (`reliability_study.HUMAN_N`) |
| Procedure | `select_review_subset`, stratum = arm, documents round-robin (the frozen procedure, unchanged) |
| Seed | **`expF-human-20261104`**; order seed `expF-human-20261104-order` |
| Item ids | `F-01` … `F-20` |
| Blinding | One candidate per item. No arm, scale, seed, selection-judge verdict, evaluator verdict or detector value. Deterministic signals are shown, as the contract specifies. |
| Rubric | `docs/EVAL_CONTRACT_V2.md` and `docs/EVAL_SCORER_PROMPT_V2.md`, unchanged |
| Aid | An offline worksheet like `research/eval_v2/h2_worksheet.py`: checklist, schema and signal-rule checks only, no AI verdicts |

## 4. Gate

The human session is compared with the frozen evaluator on the same 20 outputs (`compare_sessions`, role `human_vs_scorer`).

The gate passes only if **all** of these hold:

| Criterion | Source | Requirement |
|---|---|---|
| `usable_status_kappa_min` | `EXPERIMENT_DESIGN.md` §7 gate 1 | ≥ 0.60 |
| `task_compliance_human_vs_scorer_kappa_min` | `EVAL_CONTRACT_V2.md` reliability criteria | ≥ 0.60 |
| `max_missing_judgment_fraction` | contract | ≤ 0.05 |

The design names usable-status κ, and the contract's human-vs-scorer check gates task-compliance κ. Requiring both weakens neither frozen statement. No threshold is changed.

Everything else (fidelity ICC, drift, failure-family κ) is reported descriptively.

## 5. Exposure and replacement

- If any AI per-item assessment of a sampled output reaches the human scorer before ingest, the session is **void**. Record it in a dated correction and do not ingest it.
- **One** replacement may be drawn: the same procedure over the delivered outputs minus the exposed ones, seed `expF-human-20261104-R1`.
- If the replacement is also exposed, or fewer than 20 unexposed outputs remain, the gate is **not estimable**.

## 6. Consequences

| Gate | Experiment F results |
|---|---|
| Pass | May drop `HUMAN_VALIDITY_GATE_PENDING`. The other §7 gates and §9 stop rules still apply. |
| Fail | Every automated result stays labelled `HUMAN_VALIDITY_GATE_PENDING` and is **exploratory**. No confirmatory model-comparison claim. |
| Not estimable, or not yet run | Same as fail. |

## 7. Known context (disclosed, not a gate)

On the historical outputs, a second Claude scoring (session C) agreed with session A on classification (task-compliance κ 0.873, semantic κ 1.0). It failed on calibration drift: fidelity +0.154 and style +0.242, against a 0.15 limit. Within Experiment F every arm is scored by the same frozen evaluator under one procedure, so this drift does not bias between-arm comparisons by itself. It does mean absolute fidelity and style levels should not be compared with other scoring sessions.
