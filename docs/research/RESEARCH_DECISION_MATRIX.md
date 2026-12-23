# Research comparison and decision matrix

Date: 2026-11-03. Context: Qwen3-8B, pinned at revision `b968826d9c46dd6066d109eabc6255188de91218`, plus a QLoRA adapter trained on 60 rows from 25 documents by one author. The task is to turn a semantic plan into the author's prose. The measured problem is a tradeoff on an exposed 8-document sweep (`TRAINING_DATA_QUALITY.md` §7):
- at adapter scale 0, outputs keep fidelity but fail task form;
- at scale 1.0, they gain style but lose fidelity, mostly through omission.

## Evidence labels

| Label | Meaning |
|---|---|
| **[PR]** | Read in the peer-reviewed full text. |
| **[CODE]** | Read in the released code; nothing was executed. External repos were treated as untrusted and only read. |
| **[API]** | Checked directly on 2026-11-03 against the GitHub or Hugging Face API. |
| **[PRIOR]** | Figure taken from an earlier research pass in this mission and **not re-verified** in this pass. |
| **[INF]** | Our inference. |
| **[OURS]** | Measured on our data. Exposed and exploratory unless stated otherwise. |

## Licence checks [API, 2026-11-03]

| Artifact | Licence field | Consequence |
|---|---|---|
| `Qwen/Qwen3-8B` @ `b968826d…` | `apache-2.0`; the revision sha resolves | Fine for research and derivative adapters. |
| `githigher/MASH` | none; the repo has no LICENSE file | All rights reserved by default. Do not copy code; reimplement ideas only. |
| `SALT-NLP/demonstrated-feedback` (DITTO) | none | Same: reimplement only. |
| `isi-nlp/STAMP` | MIT | Code may be reused with attribution. Its training uses CPO with no KL. |
| `Vince-Liuss/literary_style_model` (CoNLL 2026 GRPO) | MIT | Reusable. Built for long-form stories and large reward models. |
| TempParaphraser, CoPA | none [PRIOR] | Reimplement only. CoPA's paper claims MIT, but the repo has no LICENSE file. |

## Paper vs code discrepancies found

| Source | Discrepancy | Verified how |
|---|---|---|
| MASH (Findings ACL 2026) | Stage 3 (DPO) loads a plain `AutoModelForSeq2SeqLM` and does not load the style-fusion modules that stage 2 saves (`auxiliary_modules.pt`). The DPO stage therefore trains a model without the paper's style-injection architecture. | [CODE] `stage3_dpo_alignment.py` |
| MASH | Preference pairs are built by `zip()`-ing two files line by line, with no id join. One missing line misaligns every later pair. | [CODE] |
| MASH | DPO β is never set, so the default of whatever TRL version is installed applies; TRL is unpinned. | [CODE] |
| MASH | The stage-4 "refinement" is a paid frontier-model rewrite. It accepts an edit only if the detector says "human". It has no fidelity check. | [CODE] [PRIOR] |
| CoPA | The contrastive branch appears to run for the first generated token only, because of the sense of a `finished_aux` flag. A comma typo in a guarded block suggests that block was never exercised. | [CODE] [PRIOR]; not executed |
| STAMP | The paper calls the sampler the "reference model", but CPO is reference-free: there is no KL anchor. | [CODE] [PRIOR] |

## Decision matrix

The six candidate approaches named in the brief are scored on one axis each.

| | **MASH** (multi-stage style transfer, DPO on hard negatives) | **DITTO-style preference optimization** (author text = chosen, own samples = rejected) | **ARR: SFT + KL-to-base + replay** | **Qwen prompting + constrained inference (v3 serializer, explicit task form)** | **Inference-time candidate selection (best-of-N + gates)** | **Independent factual verification** (anchors + judge, separate from evaluator) |
|---|---|---|---|---|---|---|
| **Evidence for this problem** | Detector evasion on BART-base. Its own tables show BERTScore *falling* after DPO and repaired by a frontier rewrite [PR] [PRIOR]. Nothing on fidelity under style pressure. | Strongest small-data evidence: 7 demos per author, win rate against SFT (GPT-4 judge) 71.7 vs 56.8 and 82.5 vs 73.9 [PR] [PRIOR]. No fidelity metric; the task is open generation, not plan-to-prose. | Supported as a *forgetting* control. KL to base predicts forgetting (RL's Razor [ABS]). No evidence it protects within-task fidelity [PRIOR]. [OURS]: adapter scale is already a continuous base↔adapter interpolation, and it shows the tradeoff. | [OURS]: base scale 0 has fidelity 9.07 but 9/15 task-form failures; the plans are 19% meta-register and the serializer omits length, voice and artifact (`TRAINING_DATA_QUALITY.md`). This is the most direct fix for the measured cause. Not yet tested. | Gao et al.: best-of-N against one scorer over-optimizes quickly per unit of KL [ABS]. [OURS]: none; the harness exists but has never been run on a model. | Standard. The judge must not be the evaluator (Gao et al.; reviews A2 and C2). [OURS]: the lexical gates reject the author's own text at 20/60 → escalated in `ec5ce2f`. |
| **Data needs** | ~6k pairs per domain [PR]. Far beyond what we have. | Tens of demos (we have 60 rows from 25 docs), plus on-policy samples. Pairs must be fidelity-gated or they reward omission. | Our 60 rows plus public instruction data for replay. | None beyond repaired plans. | None. | The plans' anchors; a human-confirmed anchor set per unit. |
| **Compute needs** | ~7.5 h per domain on an RTX 3090 for BART-base [PR]; would be much larger at 8B. | Minutes per author on a 7B model [PR] [PRIOR]. For us, roughly 4 iterations × (sample + DPO); see the formula in `GPU_PLAN.md`. | One more QLoRA run (~2 min measured per run on an A40), plus replay tokens. | Inference only. | N× inference. | Judge calls, which may be paid. Not authorized now, so the plan uses recorded or local judging. |
| **Qwen3-8B fit** | Architecture: no (seq2seq fusion). Recipe: yes. | Yes (TRL DPO with LoRA; thinking disabled). | Yes; code exists as an unexecuted draft on `wip/arr-draft-2026-09-05`. | Yes; already the serving path. | Yes; implemented (`guarded/`). | Yes; implemented. |
| **Licensing** | No licence; reimplement only. | No licence; reimplement only (the method is simple). | Our code. | Apache-2.0 model. | Our code. | Our code; judge-provider terms apply. |
| **Main failure modes** | Detector-targeted (prohibited here). The fidelity loss is repaired by a paid model. | Rewards anything the author did that samples did not: length, omissions, *the 6 plan omissions* (Q6), and forgetting. Win rates come from a GPT-4 judge. | Pulls toward the base model, which is where task form fails. It is the same axis as adapter scale (A12). | The adapter was trained on the v1 serializer, so v3 is out of distribution for it (A8). The prompt alone may not fix the meta-register plans. | Selecting with the instrument that evaluates; rewarding the judge's biases; N× cost; style ranking rebuilds the tradeoff (A7, fixed). | False rejection of legitimate paraphrase. Judge leniency or session drift. Same-family judge and evaluator. |
| **Verdict** | **REJECT.** Its objective is detector evasion and its fidelity is repaired by a paid rewrite. | **BENCHMARK later**, only if the inference-only arms plateau, and only on fidelity-gated pairs built from **repaired** (guarded-train-v1) rows. | **REJECT as a next step.** It cannot be distinguished from a scale sweep without new data (A12). Re-open only if forgetting outside the task becomes a measured problem. | **ADOPT as the primary arm** (v3 serializer, explicit task form), combined with the existing adapter at 0.5. | **BENCHMARK** as one arm, compute-matched, with fidelity-first ranking. It is not the default architecture until it beats the single-sample arm on fresh data. | **ADAPT**: keep the anchor checks as *escalation only* plus a cross-family, gold-blind judge as a *selection* tool. The frozen evaluator remains separate. |

## Why not the other option on each axis

- **Why not train first?** The data diagnosis found under-specified inputs and about 10% plan omissions. It did not find bad targets. Retraining on the same rows with a new loss (DPO, ARR) carries the same under-specification forward. Fixing the inputs is cheaper and is a precondition for any later training.
- **Why is guarded selection not the default?** It has no efficacy evidence yet, it costs N×, and its gains depend on a judge we cannot yet show to be independent and calibrated. The human validity gate is pending. The simplest arm that could close the gap is a better prompt plus the existing adapter at 0.5, single sample.
- **Why keep verification at all?** It is the only way to stop an unsafe output from being delivered. Its first use is to measure false rejection on author texts, which needs no GPU.

See `ARCHITECTURE_DECISION_RECORD.md` for the decision and `EXPERIMENT_DESIGN.md` for the test that could overturn it.
