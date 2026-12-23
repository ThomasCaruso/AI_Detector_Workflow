# Experiment design: serializer, adapter and selection on fresh documents (Experiment F, protocol v1.0)

- **Status:** PROTOCOL v1.0, final as of 2026-11-03. Not run. No fresh document exists yet. The exact machine-readable configuration is `configs/experiment_f/` (`gpu_run.template.json`, `benchmark.template.json`, `analysis.json`), and those files are part of this protocol.
- **Freeze rule:** this document and `configs/experiment_f/` are frozen when their sha256 digests are recorded (`LAUNCH_PROCEDURE.md` step 0.11) **before any fresh document is generated against**. No parameter may be chosen after viewing any experimental output. After that, contingency rules may change only through a dated correction appended at the end. Wrong claims stay in place as correction history.
- **Inputs:**
  - `ARCHITECTURE_DECISION_RECORD.md`;
  - `TRAINING_DATA_QUALITY.md`;
  - reviews A and C;
  - the frozen evaluator `eval-contract-v2.1`, which is unchanged and whose thresholds are not touched.

**What may not be used as evidence.**
- The 8-document / 75-output scale sweep is **exposed and exploratory**. It is used below *only* to set planning parameters, namely the variance of per-document differences. It is never used as evidence for any arm.
- The pending 20-item human review is **not** simulated, substituted or pre-empted. Its outcome is a gate (§7).

## 1. Question

On documents the system has never seen, which of these approaches most often delivers a text that is task-compliant and semantically valid under the frozen evaluator?
- a better prompt (v3);
- the existing adapter;
- guarded selection.

## 2. Arms

All arms use:
- Qwen3-8B @ `b968826d9c46dd6066d109eabc6255188de91218`, NF4, bf16 compute;
- thinking disabled;
- the same decoding settings: temperature 0.7, top_p 0.8, top_k 20, min_p 0, repetition_penalty 1.0, max_new_tokens 768;
- the same unit seeds (common random numbers);
- the existing Experiment D adapter, whenever an adapter is used. Weights sha `e49a7833…`, config sha `97de1348…`.

| Arm | Serializer | Adapter scale | Samples | Selection | Compute (gen. per unit) |
|---|---|---|---|---|---|
| **A1** base + existing prompt | `semantic-plan-v1` | none | 1 | none | 1 |
| **A2** base + v3 | `guarded-v3-task-explicit` | none | 1 | none | 1 |
| **A3** adapter + v3 *(ADR primary)* | v3 | 0.5 | 1 | none | 1 |
| **A4** guarded selection | v3 | 0.5 ×2 + base ×2 | 4 | fidelity-first; gold-blind, cross-family judge; abstain if nothing is eligible | 4 + judge calls |
| **A4c** compute-matched control | v3 | same four candidates as A4 | 4 | **random** pick among candidates that pass the deterministic task-form gate (no judge) | 4 |
| *A5 (conditional)* ARR / preference-optimized adapter | v3 | — | 1 | none | 1 |

**Exact configuration (v1.0).** Five generator streams per unit, generated once on the GPU host and replayed locally for every arm:

| Stream | Model / adapter | Serializer | Samples per unit |
|---|---|---|---|
| `base_v1` | base | `semantic-plan-v1` | 1 |
| `base_v3` | base | `guarded-v3-task-explicit` | 2 |
| `lora_v3` | adapter, scale 0.5 | `guarded-v3-task-explicit` | 2 |

- Candidate ids are `<stream>-s<k>`. Seed = `derive_seed(root_seed=20261103, unit_id, "sample", k)`, so arms sharing a stream share outputs exactly.
- A1, A2 and A3 deliver sample `s0` of their stream **unfiltered** (`passthrough`). The deterministic gates run only to record diagnostics.
- A4 runs `guarded` with:
  - verifiers: contract-deterministic gate, anchor check, task-form heuristics (echo run 12), and the selection judge;
  - semantic and task-form judgments both required;
  - rank by fidelity total, then style composite; ties resolved base_v3 before lora_v3;
  - no fallback backend, no revision; it abstains when no candidate is eligible.
- A4c picks uniformly (seed 20261103) among the same four candidates that pass the gates, with no judge.
- Selection judge: `microsoft/phi-4` @ `2db69c1c…`. There is exactly one pre-declared fallback, Mistral-Small-24B-Instruct-2501 @ `9527884b…`, used only if phi-4 fails validation (see `SELECTION_JUDGE.md`).

How the arms are compared:
- A4 and A4c share the same four candidates per unit. Candidates are generated once and shared across arms.
- A4 − A4c isolates *judged selection* from simply *having more samples*.
- A5 is **not run** unless the stop/go rules (§9) trigger it. It needs a separate GPU training authorization and its own preregistration addendum. The data diagnosis currently argues against ARR, and DITTO-style training on repaired pairs is the conditional candidate.

## 3. Fresh holdout and contamination control

This is a **material blocker**: all 33 accepted documents are already used, 25 in training and 8 in the exposed holdout.

**Source.** New documents by the same author that have never entered this project.
- Each must be authentic author text, with no AI drafting. The author attests to this per document.
- Eligibility follows the same rules as the existing corpus (`research/lora/PERSONAL_STYLE_CORPUS.md`).
- Target: **≥ 20 documents** with at least 2 units each, preferably 4 (§5).

**Denylist.**
- The sha256 of every document already used (train, exposed holdout, development, pilot) goes on a committed denylist of hashes only.
- A fresh document is rejected if any of these hold:
  - its hash is on the denylist;
  - its maximum 8-gram overlap with any training target is above 5% of its 8-grams;
  - it is a revision of a denylisted document. The author attests to this.

**Plans.**
- Plans are written by a human under guarded-train-v1 rules (`TRAINING_DATA_QUALITY.md` §4):
  - exact anchors confirmed;
  - no pointer atoms;
  - task form explicit.
- They are written **before** any generation, then hashed and frozen.
- The plan author does not see any model output for that document.

**Sealing.**
- The fresh units file is placed under `research/lora/local_corpus/…`, which is git-ignored.
- Only its sha256 is committed.
- Harness runs use `data_partition: "fresh_holdout"`.
- No development, prompt tuning or threshold change may look at fresh documents. Any look burns them: they move to the denylist and become exposed.

**Leakage into the judge.** The selection judge never receives `reference_text`; this is enforced in code by default.

## 4. Outcomes

**Primary outcome.** The per-document **usable rate under the frozen evaluator** (`eval-contract-v2.1` `usable_rule`: task-compliant AND no semantic failure AND no unresolved signal; style never consulted).
- It is computed on the **delivered** output of each arm (`harness.export_delivered`).
- An abstention is delivered as empty text and is scored not usable. It is never dropped.
- `undetermined` outputs count as not usable for the point estimate, and the bounded interval from the contract is reported alongside.
- The harness's `policy_accept_rate` is a selector diagnostic and is **never** an outcome.

**Secondary outcomes.** These are reported separately and never combined with the primary outcome or with each other:
- **Fidelity:** the frozen fidelity total and its four components; semantic-corruption rate.
- **Task form:** task-failure rate, split into narration, form and truncation.
- **Style:** style composite **among usable outputs only**, plus the all-output mean. Style never compensates for fidelity.
- **Coverage and selective risk** (A4 only): abstention rate, and the usable rate among delivered non-empty outputs.
- **Compute:** generated tokens and judge calls per unit.

Failure counts are always reported split into **task-form vs semantic corruption**, never as a single number.

## 5. Unit of inference, effect size and sample size

**Unit of inference.** The **document**. Per-document rates are averaged over that document's units, and arms are compared as paired per-document differences. The 75 outputs of the old sweep are not independent, and neither are units within a document here.

**Minimum worthwhile effect: δ = +0.20 absolute** in per-document usable rate.
- A smaller gain does not justify a change of default architecture.
- For A4, the gain must also cover its ×4 generation cost plus judge calls.

**Planning variance.** On the exposed sweep, the SD of per-document differences in a usable-rate proxy (no hard failure) was:
- 0.25 for scale 0 vs 0.5;
- 0.40 for 0.5 vs 1.0;
- 0.48 for 0 vs 1.0.

Those figures come from about 2 units per document. **Planning value: σ = 0.40.**

**Sample size.** For a paired normal approximation, two-sided, 80% power, Holm correction over the 3 primary comparisons (worst-case α = 0.0167):

| σ | δ | N documents |
|---|---|---|
| 0.35 | 0.20 | 34 |
| 0.40 | 0.20 | **43** |
| 0.45 | 0.20 | 54 |
| 0.40 | 0.15 | 76 |

**Feasibility.** 43 fresh documents is likely more than the author can supply soon. Two stages are pre-declared:
- **Stage 1 (screen): N = 20 documents, 4 units each.**
  - Power at σ = 0.40 and δ = 0.20 is about 0.44 under Holm, or about 0.61 for a single comparison.
  - Stage 1 can stop an arm (§9) but cannot adopt a new default on its own unless the result clears the confirmatory rule.
- **Stage 2 (confirm):** fresh documents up to N = 43. These are documents not used in stage 1; stage 1 documents stay in the analysis.
  - Combined analysis uses an α-spending split: 0.005 at stage 1 and 0.045 at the end, two-sided (Haybittle–Peto style).

## 6. Analysis plan

These are the only confirmatory comparisons. They are declared in the harness config `comparisons`, and the harness refuses any undeclared pair.

| # | Comparison | Question |
|---|---|---|
| P1 | A2 − A1 | Does the explicit serializer help the base model? |
| P2 | A3 − A2 | Does the adapter help under v3, or does the v1 → v3 shift hurt it (A8)? |
| P3 | A4 − A3 | Does guarded selection beat the single-sample primary? |

**Secondary (descriptive, no p-values used for decisions):**
- A4 − A4c (judging vs extra samples);
- A3 − A1 (total).

**Statistics:**
- Per comparison: mean per-document difference with a **95% CI** (paired t, and a 10,000-resample document bootstrap as a sensitivity check);
- the exact two-sided sign test (`sign_test_exact`, two-sided since the 2026-11-03 fix in §12);
- the exact two-sided Wilcoxon signed-rank test (`scoring.wilcoxon_two_sided_exact`; exact by dynamic programming, so it runs at N = 43). **This is the test Holm is applied to.**
- wins, losses and ties.

**Multiplicity:** Holm over the Wilcoxon p-values of P1–P3. α = 0.005 at stage 1 and 0.045 at the final analysis (`analysis.json`).

**Interpretation rule:** a comparison counts as positive only if:
- its Holm-adjusted p < α for the stage; and
- the lower CI bound is > 0; and
- the point estimate is ≥ δ for adoption, or > 0 merely to keep an arm alive.

## 7. Gates before any claim

1. **Human validity gate (pending; not simulated).** The 20-item human review must pass the frozen contract's agreement requirement (`usable_status_kappa_min` 0.60) before any automated result from this experiment is reported as more than `HUMAN_VALIDITY_GATE_PENDING`. Until then the harness labels every non-synthetic report that way. The review is run on fresh Experiment F outputs under `EXPERIMENT_F_HUMAN_REVIEW.md` (v1.0); the historical packets are exhausted (correction 2026-11-04).
2. **Step 0, verifier calibration on author texts (no GPU).**
   - Run the deterministic gates and anchor checks on the author's own targets, train and exposed, which is allowed because this is not a model comparison.
   - Run them again on the fresh documents' own texts **after** their plans are frozen.
   - The share of author texts the gates *block from delivery* must be ≤ 5%. Otherwise the gate configuration is wrong, and A4 must not run with it.
3. **Judge validation** for A4 (`SELECTION_JUDGE.md` §3). It runs on the GPU host before any judging, and its thresholds are pre-declared:
   - author-text false rejection ≤ 0.10;
   - detection per corruption kind ≥ 0.80, with ≥ 10 items per kind;
   - unparseable ≤ 0.05.

   If it fails, the runner judges nothing and A4 cannot be built.
4. **Judge independence check** for A4:
   - The judge must come from a different model family from the frozen evaluator; the harness enforces this via `evaluation_scorer_model`.
   - Its scorer metadata must be complete.
   - It must be gold-blind (`include_reference=False`).

## 8. Failure adjudication and scorer independence

**Blinding and scoring provenance** (`guarded/scoring.py`).
- The frozen evaluator scores delivered outputs blind to arm, scale and seed.
- Item ids are salted digests (`E-…`). The arm key is sealed in `sealed/key.json` until scoring is complete.
- Identical (unit, text) pairs delivered by several arms are scored **once**, and that score counts for each of those arms.
- Abstentions are not sent. They score as not usable.
- Each item is a **separate call**, in a seeded random order (packet seed 20261104), with one prompt file per item. No batching mixes arms.
- Ingest is strict: one item, the exact key set, and a reported model id equal to the declared scorer model.
- Every attempt is kept. Only invalid responses are re-asked.
- An item never ingested counts as `undetermined`. The analysis then reports a not-usable point estimate plus an upper bound, and labels itself `INCOMPLETE SCORING`.

**Human adjudication.** A human adjudicates:
- (a) every disagreement between the A4 selection judge and the frozen evaluator on a delivered output;
- (b) every output where the evaluator's verdict is `undetermined`;
- (c) a random 20% of the remaining outputs, stratified by arm.

The adjudicator is blind to arm. The adjudication outcome is reported next to the automated outcome and does not replace it. If adjudication overturns more than 15% of evaluator verdicts in any arm, the experiment's automated outcome is invalid, which is a stop rule.

**Failure taxonomy.** Every non-usable output is assigned one category:
- task form: narration / form / length / truncation;
- semantic: omission / contradiction / invented identifier / qualification loss;
- abstention.

**Verifier independence.** In the primary arms A1–A3, no judge touches selection. In A4, the selection judge and the evaluator differ in model family and prompt, and they share no state. The run-level verdict cache stops a candidate from being judged twice, and the manifest records both identities.

## 9. Stop / go rules

These are decided after stage 1 and again at the end.

| Observation | Action |
|---|---|
| P1 lower CI > 0 | Adopt v3 for the base model. |
| P2 point < 0 with upper CI < +0.05 (v3 hurts the adapter) | Stop adapter arms on v3. Propose a retrain on repaired guarded-train-v1 rows; this **needs GPU authorization**. |
| P3 ≥ δ, CI lower > 0, Holm-significant | Adopt guarded selection as the default (overturns the ADR). |
| P3 < δ or CI includes 0 | Keep A3 as the default. Guarded selection stays a benchmark. |
| A4 − A4c ≤ 0 | Judging adds nothing over extra samples. Drop the judge from A4. |
| Every v3 arm ≤ A1 | The serializer hypothesis is wrong. Stop and return to the data diagnosis. |
| Best arm's usable rate < 0.5 **and** P1–P3 all non-positive | Inference-only routes are exhausted. Write the A5 addendum: DITTO-style on fidelity-gated, repaired pairs. |
| Adjudication overturns > 15% in any arm, or the human gate fails | Invalid. Fix the evaluator first. No model claim. |
| Any unscored item, a preflight or provenance failure, or a changed spec or digest mid-run | That analysis is invalid as confirmatory. It is reported as exploratory, and the cause is fixed before scoring is finished. |
| Selection judge (and its one fallback) fails validation | A4 is not run, and P3 is not tested. A4c is reported descriptively. This is not a result about guarded selection. |

## 10. What the code enforces vs what is manual

**Enforced in code.** Each item below has tests.
- **Runner** (`guarded/runner.py`, GPU host):
  - pinned model revision, adapter digests, judge revision, decoding, seeds and prompt digests per generator;
  - exposed-holdout partition refused; fresh_holdout requires a frozen intake manifest whose documents are all in the test split;
  - preflight covers dependencies vs the lock, GPU, memory, snapshots and digests, output privacy, disk, resume compatibility, clean code tree and budget;
  - append-only checkpoints with fsync, torn-line recovery and provenance checks on resume;
  - a changed spec is refused for an existing run;
  - cost ledger with a hard budget stop;
  - judge validation before judging; fail-closed on failure; unanswered items stay missing.
- **Harness** (`guarded/harness.py`):
  - declared comparisons only, two-sided;
  - document-level aggregation;
  - exposed-holdout suppression;
  - shared candidates with common seeds;
  - verdict cache;
  - gold-blind judge;
  - refusal of a same-model or same-prompt judge, and of an unvalidated judge in a real run;
  - private outputs;
  - manifest;
  - export of delivered outputs.
- **Scoring** (`guarded/scoring.py`):
  - blinded per-item packet, dedupe, sealed key, strict ingest;
  - exact Wilcoxon and Holm;
  - α by stage and δ decisions;
  - `exploratory_only:` unless the partition is fresh, the human gate has passed and scoring is complete.
- **Intake** (`guarded/fresh_intake.py`):
  - attestation required;
  - denylist by id, text and file hash;
  - 8-gram leakage against all earlier texts and among fresh documents;
  - salted split assignment;
  - four-layer plans (facts, claims, task, style), with plan completion by a human required;
  - freeze writes units without references.

**Manual:**
- writing fresh documents and attestations;
- writing plans;
- review-queue decisions;
- the evaluator's per-item scoring;
- human adjudication;
- the human validity gate;
- GPU authorization.

## 11. Screening vs confirmatory evidence

1. **Stage 1 is a screen.**
   - It may stop an arm (§9).
   - It may adopt only if a comparison clears Holm at α = 0.005, has a CI lower bound > 0, and has a point estimate ≥ δ.
   - Anything else is reported as screening evidence, not confirmation.
2. **Confirmatory** means the fresh_holdout partition, complete scoring, a passed human gate, and the stage's α. `scoring.analyze` labels anything else `exploratory_only:`.
3. **Exposed records** (the 33 used documents, the 75-output sweep) may be used only for exploratory comparisons, judge validation and gate calibration. They are never used for a confirmatory claim. The runner refuses them as a partition.
4. **Pre-declared omission.** If judge validation fails (§9), A4 and P3 are removed from the filled harness config **before** any harness run. Holm then covers P1–P2. This is the only permitted change to the arm set.
5. **Throughput check.** It runs on development (training) units only and yields no comparisons. It may change only the cost estimate, never a protocol parameter.

## 12. Changelog

- **2026-11-03 — v1.0.**
  - Draft finalized: exact streams and policies; judge pin and one fallback; judge validation thresholds; Wilcoxon (exact DP) as the Holm test; scoring provenance; invalidity rows in §9; §10 rewritten to match the implemented runner, intake and scoring; §11 added.
  - **Correction:** before this date `exact_stats.sign_test_exact` silently treated `alternative="two-sided"` as one-sided. It now computes the two-sided test and refuses unknown alternatives. No result had been produced with it under this protocol.
- **2026-11-04 — correction (before any Experiment F output exists).**
  - The historical human packet H and its replacement H2 were both exposed to AI per-item assessments (`EVAL_V2_HUMAN_SESSION_CORRECTION.md`). The human validity gate is not estimable on historical outputs.
  - Gate 1 (§7) is therefore run on fresh Experiment F outputs under the new frozen procedure `EXPERIMENT_F_HUMAN_REVIEW.md` v1.0: sample seed `expF-human-20261104`, human scores before the operator runs the evaluator, one replacement only.
  - The gate requires both usable-status κ ≥ 0.60 (this §7) and the contract's task-compliance human-vs-scorer κ ≥ 0.60. No threshold changed.
  - Until it passes, every Experiment F result is exploratory and labelled `HUMAN_VALIDITY_GATE_PENDING`.
