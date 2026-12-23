# Readiness report: Experiment F, experiment-ready release

- **Date:** 2026-11-03
- **Branch:** `dev/constrained-generation`. Local only, never pushed.
- **Commits:** `d4bafcb` → `128772d` → `ec5ce2f` → `348a5b3` → `d9f5cc7` → `b3af16e` (engineering readiness) → this release.

## Bottom line

| Question | Answer |
|---|---|
| Is the code ready to run Experiment F? | **Yes.** The GPU-side runner, the review-queue and fresh-intake tooling, the blinded scoring pipeline and the pre-registered analysis are written, and tested locally with mocks and fault injection. |
| Is the *experiment* ready to launch? | **No.** It is blocked on fresh documents (none exist yet), GPU authorization, and, for arm A4 only, judge validation material. The human validity gate is still pending. |
| Has anything shown that Qwen improved? | **No.** No model was run, trained or compared. No GPU was rented and no weights were downloaded. |
| Protocol | `EXPERIMENT_DESIGN.md` **v1.0**, plus `configs/experiment_f/`. Its digest is recorded at launch step 0.11. |

## Readiness by arm

| Arm | Code | Config | Data | Status |
|---|---|---|---|---|
| A1 base + v1, passthrough | ready | ready | needs fresh documents | **Ready once fresh documents exist** |
| A2 base + v3, passthrough | ready | ready | needs fresh documents | **Ready once fresh documents exist** |
| A3 adapter 0.5 + v3, passthrough | ready (adapter digests pinned and checked at preflight) | ready | needs fresh documents | **Ready once fresh documents exist** |
| A4 guarded, phi-4 judge | ready (validation, fail-closed, resume) | ready | needs fresh documents **and** ≥ 10 number_change validation items (6 now) | **Blocked.** It would fail closed today, by design. |
| A4c random gate-pass control | ready | ready | needs fresh documents | **Ready once fresh documents exist** |
| A5 ARR / DITTO | not built | — | — | Conditional on §9. Not in scope. |

## What this release delivered

| Deliverable | Where |
|---|---|
| GPU inference runner: pinned config, preflight, checkpoint and resume, torn-line recovery, provenance checks, judge validation and judging, cost ledger, budget stop, handoff | `src/authorship_shift/guarded/runner.py` |
| Strict judge output keys | `src/authorship_shift/guarded/selection_judge.py` |
| Human review queue for the 30 `repair_plan` rows. It has no machine suggestions; decisions are applied with a reviewer, a date and a re-audit. | `src/authorship_shift/guarded/review_queue.py`; private queue file |
| Fresh-document intake: attestation, denylist, 8-gram leakage, salted split, four-layer plans, freeze | `src/authorship_shift/guarded/fresh_intake.py`; private `fresh_intake/` tool and denylist |
| Blinded per-item scoring packet, strict ingest, exact Wilcoxon, Holm, stage α, δ decisions | `src/authorship_shift/guarded/scoring.py` |
| Experiment F configs | `configs/experiment_f/` (gpu run, benchmark, analysis) |
| Protocol v1.0 | `docs/research/EXPERIMENT_DESIGN.md` |
| Judge independence and validation | `docs/research/SELECTION_JUDGE.md` |
| Launch procedure | `docs/research/LAUNCH_PROCEDURE.md` |
| Cost estimate and hardware choice | `docs/research/GPU_PLAN.md` |

## Verification

- **Full suite:** **1218 passed, 2 skipped** (`python -m pytest -q -p no:cacheprovider`, about 23 s).
  - The guarded tests alone: 287.
  - Previous release: 1082.
- **Fault injection and mocks** (`test_guarded_runner.py`) cover:
  - a crash mid-generation followed by resume, which is byte-equal to a clean run;
  - a torn final checkpoint line, which is recovered;
  - a damaged middle line, duplicate rows, and tampered provenance, which are refused;
  - a changed spec on an existing run, which is refused;
  - budget exhaustion;
  - judge exceptions, after which items stay missing and are retried on resume;
  - failed or too-small judge validation, after which nothing is judged;
  - every preflight failure;
  - an exposed-holdout partition, which is refused;
  - reference-text leakage, which is refused.
- **A real defect was found and fixed:** `exact_stats.sign_test_exact` silently treated `alternative="two-sided"` as one-sided. It now computes the two-sided test and refuses unknown alternatives (2 tests). Protocol changelog §12.

## Data and human-review requirements (aggregate counts only)

1. **Fresh documents.**
   - **≥ 20** for stage 1 (4 units each) and **≥ 43** for confirmation.
   - Each needs an attestation (4 booleans, name, date).
   - Each must pass the denylist, which holds 70 used document ids, 1,753 text hashes and 90 file hashes, and must have ≤ 5% 8-gram overlap.
   - Each needs a human-written four-layer plan, frozen before any generation.
2. **Review queue.**
   - 30 rows from 18 documents.
   - 56 issues: 37 pointer atoms, 19 unplanned identifiers. 5 rows have both.
   - 0 decided. Nothing was auto-repaired or marked approved.
3. **Judge validation material.**
   - number_change has 6 items, and 10 are needed.
   - It can be closed by review-queue decisions or by a fresh validation split (`SELECTION_JUDGE.md` §3).
   - Without it, A4 fails closed. A1–A3 and A4c are unaffected.
4. **Human validity gate.** *Updated 2026-11-04:* the historical packets H and H2 are both exposed, so the gate is not estimable on historical outputs. It now runs on 20 fresh Experiment F outputs under `EXPERIMENT_F_HUMAN_REVIEW.md` v1.0, after generation and before the evaluator is run. Until it passes, every result is labelled `HUMAN_VALIDITY_GATE_PENDING` and is exploratory.
5. **Operator scoring and adjudication after the run.**
   - Stage 1 needs up to 400 delivered outputs scored, with one evaluator call per unique item.
   - Adjudication per design §8.

## Cost estimate

Stage 1 is **≈ 11.2 billed hours, about $5.5, on an L4 24 GB at $0.49/h** (secure cloud) [E].
- If decoding runs at half the assumed speed, it is ≈ 21 h, about $10.5.
- Final from scratch is ≈ 18 h, about $8.9.

The assumptions, the RTX 4090 alternative and the price sources are in `GPU_PLAN.md` ("Tier 1 estimate with the runner"). Rates must be re-read at rental.

## Remaining blockers

| # | Blocker | Who | Blocks |
|---|---|---|---|
| 1 | Fresh documents, attestations and plans | you | every arm |
| 2 | GPU authorization: card, provider, rate, cap | you | every arm |
| 3 | Judge validation, number_change 6 of 10 | you (queue decisions or fresh validation documents) | A4 only |
| 4 | Human validity gate: 20 fresh F outputs, scored before the evaluator runs (`EXPERIMENT_F_HUMAN_REVIEW.md`) | you, after generation | any confirmatory claim |
| 5 | Exact evaluator model id for scoring (`evaluation_scorer_model`, scorer record) | you | scoring |
| 6 | Weight download (Qwen3-8B, phi-4) and digests on the host | at launch | preflight |
| 7 | D1: private ids on the pushed branch `origin/eval/competition-iteration-1` (needs a rewrite and force push) | your decision | publication only |
| 8 | D2: squash this branch before any push (early fixtures) | your decision | push only |

## Constraints honoured

- No GPU spend, training, paid API, weight download or push.
- No frozen record, evaluator threshold or judge-validation threshold modified.
- No simulated human scoring.
- No corpus text in tracked files: aggregates only, and the privacy scan was run on the tracked changes.
- No parameter was chosen after viewing outcomes; no outcomes exist.

## Rules for future changes

- Exception messages may interpolate ids, keys and kinds only, never field values.
- Any file holding candidate or plan text is written through `ensure_private_dir`.
- Lexical checks may fail or escalate a candidate but never certify meaning. Changing a gate default requires re-running the tier 0a calibration.
- Protocol changes go only through dated corrections in `EXPERIMENT_DESIGN.md` §12.
