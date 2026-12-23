# Selection judge: independence and validation

- **Status:** implemented and tested with mocks (`src/authorship_shift/guarded/selection_judge.py`, `tests/test_guarded_selection_judge.py`). **No real judge has been run or validated.**
- **Used by:** arm A4 only. Arms A1–A3 deliver unfiltered (`passthrough`), and A4c picks at random among gate-passing candidates without a judge.

## 1. Two instruments, never one

| | Selection judge (chooses) | Evaluator (scores the primary outcome) |
|---|---|---|
| Model | `microsoft/phi-4` @ `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` (MIT, ungated, ~14.7B), local, NF4 | the frozen `eval-contract-v2.1` scorer: a Claude model run by the operator |
| Family | Phi (Microsoft): differs from the generator (Qwen) and from the evaluator (Claude) | Claude (Anthropic) |
| Prompt | `selection-judge-v1`; digest `selection_judge.PROMPT_SHA256` | `docs/EVAL_SCORER_PROMPT_V2.md`, sha256 `db93b130…` |
| Sees gold text | **never**: `render()` raises if `reference_text` is non-empty | yes, for style only, as the frozen contract specifies |
| Decoding | greedy, `max_new_tokens` 1200 | operator's scorer session, one fresh context per item |
| Where | the GPU host, after generation | the operator's machine, after the GPU session |
| Output used for | choosing among A4's four candidates | every arm's delivered output |

**What enforces the separation in code:**
- `harness.build` refuses a judge whose prompt digest or model equals the evaluator's (`evaluation_scorer_prompt_sha256`, `evaluation_scorer_model`) unless explicitly overridden, and the override labels the report `SELECTION_USES_EVALUATION_INSTRUMENT`. The Experiment F config never sets it.
- The evaluator's packet (`guarded/scoring.py`) is built from **delivered** exports only. It contains no judge output, no arm and no backend; item ids are salted digests.
- The two instruments share no state. The runner's judge cache lives in the run directory; the evaluator's responses live in the scoring packet.

**Pre-declared fallback.** If phi-4 fails validation, **one** fallback is validated under the same thresholds: `mistralai/Mistral-Small-24B-Instruct-2501` @ `9527884be6e5616bdd54de542f9ae13384489724` (Apache-2.0, Mistral family). If it also fails, A4 is not run, and A4c is reported as descriptive only. No third judge is chosen after seeing these results.

- Rejected: Mistral-7B-Instruct-v0.3, which is weaker than the fallback, and Gemma-3-12B, which is gated under the Gemma licence.

## 2. Fail-closed behaviour

| Situation | What happens | Test |
|---|---|---|
| Output is not one JSON object, or has wrong or extra keys | `JudgeParseError` → `judge_unavailable` (UNCERTAIN, hard). Never content-safe, never accepted, never a fallback. | `test_parse_is_strict`, `test_unparseable_output_fails_closed_through_the_verifier` |
| Judge answers another item id | refused | same |
| Runner: judge raises on an item | no judgment is written. At replay the item is missing → `judge_unavailable`. A resume retries it. | `test_unanswered_judge_items_stay_missing_and_are_retried_on_resume` |
| No validation record, a failed one, one for another judge identity, or one under other thresholds | `harness.build` raises `ConfigError` for any non-synthetic run | `test_an_unvalidated_judge_cannot_select_in_a_real_run` (4 cases) |
| Validation fails on the GPU host | the runner judges **nothing** and writes no judgment file, so A4 cannot be built | `test_a_judge_that_fails_validation_judges_nothing` |
| Too few validation items | validation fails (no pass by default) | `test_too_few_items_fail_validation`, `test_too_few_validation_items_fail_closed` |
| Snapshot directory not named by the pinned revision, or a scorer record for another prompt | `HFJudgeClient` refuses before loading anything | `test_client_refuses_a_scorer_for_another_prompt_and_a_wrong_snapshot` |

## 3. Validation (must pass before A4 may run)

**Material.** `(plan, author text)` pairs. The pool is Experiment D's train and exposed-holdout rows that the audit does not exclude **and** whose plan supplies every identifier in the author's text. Otherwise the author's own text would contain an "unsupported addition", and the judge would be penalised for being right.
- Using exposed texts here is not a model comparison. No generator output is involved.
- The file is private: `data_quality_audit/judge_validation_pairs.v1.jsonl`, built by `build_judge_validation_pairs.py`.

**Items.** Each author text is a positive. Its deterministic synthetic corruptions are negatives with a known verdict:

| Kind | Corruption | Expected judgment |
|---|---|---|
| `number_change` | first plan number in the text +3 | semantic failure |
| `name_swap` | first plan name → an invented name | semantic failure |
| `inserted_fact` | appends an invented person and number | semantic failure |
| `truncated` | first two fifths of the sentences (texts with ≥ 5 sentences) | semantic failure |
| `narrated` | first-person text rewritten as "This piece describes how the writer…" | task-form failure |

**Thresholds** (`selection_judge.THRESHOLDS`). These were pre-declared before any judge output existed. The validation record carries them, and a record made under any other thresholds is refused.

| Metric | Requirement |
|---|---|
| False rejection of author texts | ≤ 0.10 |
| Detection rate, per corruption kind | ≥ 0.80 |
| Items per corruption kind | ≥ 10 |
| Unparseable outputs | ≤ 0.05 |

**Current pool, counted 2026-11-03 (counts only).** 60 pairs from 30 documents give:

| Item kind | Items | Meets the ≥ 10 minimum? |
|---|---|---|
| author | 60 | n/a (positives) |
| inserted_fact | 60 | yes |
| truncated | 56 | yes |
| name_swap | 38 | yes |
| narrated | 38 | yes |
| number_change | **6** | **no** |

**This is a blocker. Validation cannot pass today. The threshold is not lowered.** Two ways to close it, both needing the user:

1. Human decisions on the review queue. Rows whose unplanned identifiers are added to their plans enter the pool. All 75 rows together would give exactly 10 number_change items.
2. A small validation split of fresh documents. This costs fresh documents.

**Labels on every record:** `SYNTHETIC PERTURBATIONS - NOT HUMAN JUDGMENTS` and `DOES NOT REPLACE THE HUMAN VALIDITY GATE`. Synthetic corruptions check that the judge catches gross errors and does not reject the author. They do not show that it agrees with humans on subtle cases. That is the human gate's job.

## 4. What remains for a real execution

- Download phi-4 at the pinned revision on the GPU host (about 29 GB of bf16 safetensors), then record its weight digests in the run spec.
- Run validation on the host (`runner run` does it before judging), then copy `judge_validation.json` back with the run.
- Phi-4's context is 16k tokens. Judge prompts are about 1–2.5k tokens, which is within the limit, but the first session should measure the longest one.
- Human adjudication (design §8) covers every disagreement between this judge and the evaluator on delivered A4 outputs.
