# Correction record: eval-contract-v2 human session H → H2

- **Recorded:** 2026-11-04
- **Applies to:** the eval-contract-v2.1 scorer-reliability study (`docs/EVAL_CONTRACT_V2.md` §3, `research/eval_v2/reliability_study.py`, frozen at `f570800`).
- **Type:** **protocol deviation.** The frozen protocol defines no procedure for replacing an exposed human session. It does not forbid one either. This record exists so the deviation is auditable and is never presented as a sanctioned step.

## 1. What happened

- The original human packet is session H, items H-01 to H-20. It was selected by `select_review_subset` with seed `20261102` before any scoring, as the protocol requires.
- An AI-generated per-item assessment of all 20 items was then produced. It came from a Claude model outside this study and outside the frozen scorer setup.
- The operator read that assessment and agreed with it **before** any independent human scoring of the packet.

## 2. Consequence

- Session H can no longer serve as an independent human session. Human scores on those items would be anchored on an AI assessment.
- **Session H is preserved unchanged and is not ingested.** The packet, template, sealed key and freeze manifest are not modified. `reliability_h2_amendment.py build` verifies their digests, together with the frozen code, inputs, rubric and scorer prompt, before writing anything.
- **The AI assessment is not a human judgment.** It is not ingested into this study in any form, and it does not count as the human validity gate. It may be kept separately as an AI diagnostic.
- The exposure itself is recorded privately in `eval_v2_reliability/corrections/H1_exposure_record.json`, which is written once and never overwritten.

## 3. Replacement (session H2)

| | |
|---|---|
| Procedure | The unchanged frozen `select_review_subset`: stratified by v1 flag group, documents round-robin. It is run over the 75 study outputs **minus the 20 exposed session-H outputs**. |
| Selection seed | **`20261104-H2`**. Order seed `20261104-H2-order`. Both are fixed in this commit, before the subset is computed. |
| n | 20, item ids `R-01` to `R-20` |
| Eligible pool | 55 outputs. None of them had their individual v2 evaluations shown to the operator; only aggregate A-vs-B statistics were reported. |
| Blinding | As the protocol specifies: one candidate per item, no scale, label, v1 score, A/B verdict or detector value. |
| Files | Private, under `eval_v2_reliability/human_replacement_H2/`. A new directory; nothing in the original study tree changes. |
| Gate | Unchanged: task-compliance κ H2 vs A ≥ 0.60 (`task_compliance_human_vs_scorer_kappa_min`). Everything else is descriptive. |
| Unchanged | rubric, scorer prompt, contract, criteria and thresholds, sessions A and B, the A-vs-B result, all experiment results |

## 4. Limitations

1. **No output is fully unexposed.** All 75 outputs and their v1 scores were already known to the operator; protocol §3 states this and calls the study retrospective. H2 shares this limitation with H. What H2 avoids is exposure to a **v2-style per-item assessment**.
2. **Shared plans.** The five outputs of a unit share one plan. The operator saw AI verdicts on outputs from 12 of the 15 units, and 40 of the 55 eligible outputs belong to those units. Some H2 items will share a plan with an exposed item. The amendment manifest records how many.
3. **Different mix.** Removing the exposed items changes the pool. Its strata are 35 v1-clean, 14 v1-task-form and 6 v1-semantic. H2's stratum mix and per-document coverage will therefore differ from H's, and the semantic stratum is thin.
4. **Built 2026-11-04** at `6c0bef7`, packet sha256 `55b69264…`.
   - Selected: 20 items from 8 documents and 14 units (11 v1-clean, 6 v1-task-form, 3 v1-semantic).
   - **18 of the 20 share a unit with an exposed item.** Only 2 do not.
   - **One selected output has no valid session-A judgment.** Session A's response for it failed the schema twice, and the one permitted re-ask was used. The output stays in H2 because the selection procedure is not altered after the fact. H2 vs A therefore compares at most 19 items, and the missing A judgment counts against session A as the protocol specifies.
5. **One replacement only.** If H2 is exposed too, no further replacement can be drawn without heavy overlap of shared plans. The human comparison would then have to be reported as not estimable.

## 5. Scoring instructions for H2

- Score `human_packet_H2.md` alone, using `docs/EVAL_CONTRACT_V2.md`.
- **Do not use any AI assistant while scoring, and do not share the packet or your scores with one before ingestion.**
- Optional aid: `python research/eval_v2/h2_worksheet.py` builds an offline worksheet (`human_replacement_H2/H2_scoring_worksheet.html`). It walks each item through task form → facts/qualifications → signals → style, enforces the contract's signal rules and schema, and exports `human_response_H2.json`. It contains no AI verdicts and makes no network calls.
- Then run:
  ```
  python research/eval_v2/reliability_h2_amendment.py ingest --response <filled file>
  python research/eval_v2/reliability_h2_amendment.py analyze
  ```
  Results are labelled `PROTOCOL DEVIATION: REPLACEMENT HUMAN SESSION H2`.

## 6. H2 exposed: AI-scored session C (2026-11-04)

- **What happened:** the operator directed that the H2 packet be scored by Claude (claude-opus-5-5, the operator's interactive Claude Code session) instead of by a human. `reliability_h2_ai_session.py record-exposure` wrote `corrections/H2_exposure_record.json` before Claude read the packet.
- **Consequence:** H2 can no longer be an independent human session, and no further replacement is feasible (section 4, item 5). **The human validity gate (`task_compliance_human_vs_scorer_kappa_min`) is not estimable.** Claude's scoring was ingested as **AI session C**, never as human judgment. Nothing under `human/`, `sealed/`, the H2 packet, template or key changed.
- **What C vs A measures:** AI-vs-AI agreement on the 20 H2 outputs. Session A was scored by the same model, so this is same-model consistency (different context, same rubric). It is evidence of scorer stability. It is not evidence that the scorer matches human judgment. The scoring context had also seen the aggregate A-vs-B statistics and the H1 diagnostic, but no per-item verdicts on H2 outputs.
- **Result** (session_vs_session criteria, descriptive; `ai_session_C/results/reliability_C_vs_A.json`, sha256 `92359f58…`):

| | value | criterion |
|---|---|---|
| paired items | 19 of 20 (A missing 1) | missing ≤ 0.05: pass (0.05) |
| task-compliance κ | 0.873 (94.7% agreement, 1 disagreement) | ≥ 0.70: pass |
| leave-one-document-out κ min | 0.821 | ≥ 0.50: pass |
| task-form failure κ | 0.873 (A 6, C 5 positives) | ≥ 0.60: pass |
| semantic failure κ | 1.000 (9 / 9 positives) | ≥ 0.60: pass |
| usable-status κ | 1.000 | ≥ 0.60: pass |
| fidelity ICC(2,1) | 0.921 (n = 13) | ≥ 0.75: pass |
| fidelity mean drift (C − A) | +0.154 | ≤ 0.15: **fail** |
| style mean drift (C − A) | +0.242 | ≤ 0.15: **fail** |

Overall verdict under the session criteria: **FAIL**, on calibration drift only. C scores fidelity and style slightly higher than A. Classification agreement passes every check.
