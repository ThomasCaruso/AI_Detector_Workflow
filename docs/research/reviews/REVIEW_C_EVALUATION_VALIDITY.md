# Review C: evaluation validity of `guarded/` against eval-contract-v2.1

**Reviewer:** an adversarial reviewer. The repo was treated as read-only.

**Target:** `dev/constrained-generation` at HEAD `128772d`. All `file:line` references are to HEAD.

**Concurrent edits.** During the review, another agent had uncommitted edits to `guarded/verify.py` and `guarded/constraints.py`: anchor accent folding, which shifts `verify.py` line numbers after about line 184. None of those edits touch the findings below.

**Evidence.**
- Probes: `scratchpad/review_tmp/probe.py` and `probe2.py`. They use synthetic fixtures only.
- Tests: `pytest tests/test_guarded_harness.py` gives 46 passed.
- Reliability result: `research/lora/local_corpus/.../eval_v2_reliability/results/reliability_A_vs_B.json`. Only summary numbers were read; no corpus text is quoted.
- Split metadata: `experiment_d/split/experiment_d_split.json`. Only document IDs and counts were read.

---

## Summary verdict

The harness is careful about provenance, but **it does not measure the primary endpoint**.

- What it calls "usable" is acceptance by the selection policy. That decision is made by a selector that is effectively the frozen instrument under another prompt hash.
- It is not the frozen contract's `usable` status, and the two diverge in both directions (verified).
- For best-of-N arms, selector false-passes inflate the reported rate, and the inflation grows with N.
- Re-scoring the chosen outputs with the same model family only partly removes that inflation, because the errors are correlated.
- Inference rests on a one-sided sign test over at most 8 documents, with all pairs and no correction. Power is about 0.26 even when an arm wins 70% of documents.
- There is currently **no fresh data at all**: 25 of the 33 accepted documents trained the D adapter and the other 8 are exposed.

The current design supports pipeline-logic claims and exploratory diagnostics. It supports no model-comparison claim.

---

## Findings (severity-ranked)

### C1: The reported "usable rate" is selection-policy acceptance, not the frozen contract's `usable` (CRITICAL, VERIFIED)

**Where:**
- `harness.py:384` (`by_doc[...].append(d["status"] == ACCEPTED)`);
- `harness.py:399-400` (`usable_rate_document_mean`, `per_document_usable_rate`);
- `policy.py:86-89` (`Decision.usable = status == ACCEPTED`);
- `policy.py:92-99` (eligibility);
- `verify.py:145` and `verify.py:172-174` (`added_number` defaults to a hard FAIL);
- `verify.py:334-370` (`JudgeVerifier` ignores `ev.task_form_failures` and `ev.usable`).

**Issue.** The harness labels policy acceptance with the frozen contract's word "usable". The frozen rule is in `eval_contract_v2.py:413-432` and `EVAL_CONTRACT_V2.md §2.5`: `task_compliant is True AND semantic_judged AND no semantic failure AND no unresolved signal`. Policy eligibility is a different predicate, and the probes show it diverges both ways:

| Probe | What happened | Policy result | Frozen contract result |
|---|---|---|---|
| P1: false accept | A verifier set containing only `{judge}` accepted a candidate that breaks the unit's `max_words`, with a list line. `JudgeVerifier` calls `evaluate_output` but only consults `unresolved_signals`. It never checks deterministic task-form failures, and the harness does not require `contract_deterministic` in a verifier set. | `ACCEPTED` | `not_usable` (`length_out_of_bounds`) |
| P8: false reject | A candidate contained a number; the judge dismissed the signal with a reason, as the contract permits. `ContractDeterministicVerifier` makes `added_number` a hard FAIL that no judge can override. | `ABSTAINED` | `usable` |

Further differences:
- `AnchorVerifier` makes a missing verbatim anchor a hard FAIL when `anchor_review == "reviewed"`. The contract treats `immutable_detail_not_found` as a dismissable signal.
- `UNCERTAIN` counts as a failure (a point rate). The contract would report the output as `undetermined`, with bounds and no point rate (`EVAL_CONTRACT_V2.md §2.5`).
- `FALLBACK` outputs count as not usable regardless of their content (`policy.py:86-89`). The frozen evaluator might score them usable.

**Consequence.** Any statement of the form "arm X has usable rate r" is a statement about the selection policy's own verdicts. The divergence is systematic: it depends on which verifiers each arm uses and on the backend's paraphrase habits, such as numerals versus words and anchors kept verbatim. So it can bias arm differences, not just add noise. It can easily be mistaken for the primary endpoint because the key names are the same.

**Fix.**
1. Rename the fields to `policy_accept_rate` (and `policy_accepted`). Reserve "usable" for frozen-evaluator outcomes.
2. Add a required evaluation stage. Export one *delivered* output per (unit, arm): the chosen candidate, the fallback text, or an explicit empty output for an abstention, which the contract's `empty_output` check fails deterministically.
3. Score those outputs with the frozen v2.1 instrument under its study protocol (C3). Compute the endpoint with `eval_contract_v2.summarize`, including bounds for undetermined outputs.
4. Report the policy-acceptance rate only as a secondary, operational metric. Also report the confusion table of policy decision against frozen status for each arm.

### C2: Selection and evaluation are not independent; the prompt-sha check is cosmetic (CRITICAL, VERIFIED mechanics, INFERENCE magnitude)

**Where:**
- `harness.py:149` (eval sha is a free config string);
- `harness.py:191` (judge `ScorerRecord` self-declared in config);
- `harness.py:206-214` (exact sha equality);
- `verify.py:292-309` (`judge_view` is the frozen scorer's item format);
- `verify.py:341` (judge output parsed by the frozen validator).

**Issue.**
1. The check compares two **operator-typed strings**. Neither digest is computed from `docs/EVAL_SCORER_PROMPT_V2.md`, and nothing verifies that replayed judgments were produced under the declared prompt.
2. Changing one hex digit, which in practice means one byte of the prompt, clears the guard with no label (probe P4: labels `['SYNTHETIC - NOT MODEL PERFORMANCE']` only).
3. The rubric sha, the model id and the model family are never compared.
4. By construction the selector receives *the same fields* as the frozen scorer, uses the same failure taxonomy and the same validator, and in practice will be the same model (`claude-opus-5-5`, per the reliability study).
5. The reliability study shows how closely the same model agrees with itself across fresh contexts:
   - 91.9% compliance agreement (κ 0.789);
   - 98.6% semantic-family agreement (κ 0.973);
   - usable-status κ 0.858.
6. When the selector passes a not-usable candidate, the evaluator therefore re-confirms that error with high probability. Re-scoring removes only the uncorrelated part of the selector error.

**Best-of-N amplification** (probe P7: a simple simulation with a 35% true-usable rate, an 8% false-pass rate and a 10% false-reject rate):

| N | Reported accept rate | True usable rate | Inflation |
|---|---|---|---|
| 1 | 0.369 | 0.317 | +0.052 |
| 2 | 0.601 | 0.515 | +0.085 |
| 4 | 0.840 | 0.722 | +0.119 |
| 8 | 0.974 | 0.835 | +0.138 |

The absolute inflation grows with N. A best-of-N arm therefore gains a structural advantage over a single-sample arm that is not about generation quality. The soft objective (`policy.py:102-107`, the judged style maximum) adds a winner's-curse bias to any style claim that the same judge family re-scores.

**Consequence.** A "guarded > single-sample" claim cannot be distinguished from "the selector's errors correlate with the evaluator's". This is true even if C1 is fixed, as long as the evaluator is the same model under a near-identical prompt.

**Fix.**
1. Compute `evaluation_scorer_prompt_sha256` from the frozen prompt file (and the rubric sha from the frozen rubric) inside `build`. Do not accept it from config.
2. Refuse a selector that matches the evaluator on (model family AND rubric sha), not only on prompt sha. Record selector and evaluator identities in the manifest.
3. Decide in advance, and preregister, one of:
   - (a) a selector from a different model family than the evaluator; or
   - (b) treat the primary endpoint as valid only on the **human-adjudicated** subset.
4. Whichever option is chosen, run a **human audit of accepted outputs, stratified by arm**: at least about 10 per arm, blind to arm. This estimates each arm's selector false-pass rate directly. The rate must be similar across arms for any arm difference to be attributed to generation.
5. Report each arm's number of candidates and judge calls (C4).

### C3: Shared candidates are re-judged in every arm, and session leniency is uncontrolled (HIGH, VERIFIED)

**Where:**
- `harness.py:5-7` (the docstring claims arm differences are "verification and selection only");
- `harness.py:341-343` (`decide` is called per arm, which re-runs every verifier, including the judge, on the same candidate);
- `policy.py` `assess`.

**Issue.** No judgment cache is keyed by `judge_item_id`. With a live, stochastic judge, the identical candidate gets independent verdicts in different arms. In probe P3, two identical arms on the same candidate gave per-document rates of 0.0 and 1.0.

The reliability study shows the noise is not symmetric:
- All 6 compliance disagreements were A flagging a failure and B passing it.
- Usable counts were 26 (A) against 31 (B) out of 75, a shift of about 6.7 percentage points from session alone.

That is the size of a plausible arm effect. If arms are judged in different sessions, or in different positions in a long sequence, session leniency gets confounded with arm.

**Consequence.** The common-random-numbers design (shared candidates) is undone at the verification step. Arm differences include judge noise and possibly session drift. The one-directional disagreement pattern means the bias has a sign, not just a variance.

**Fix.**
1. Judge each distinct `(unit, candidate_text)` exactly once per run, cache by item id, and reuse the verdict across arms. Assert this in a test.
2. For evaluation, follow the frozen §3 administration:
   - fresh contexts;
   - each context holds at most one output per comparison group (unit);
   - arms interleaved and randomised within each context.
3. Record the session ID for each judgment and report the arm×session balance.
4. Treat the human-review gate as required before any claim that the instrument is valid.

### C4: Unequal compute; best-of-N is compared with single-sample arms with no compute-matched control (HIGH, VERIFIED design, INFERENCE effect)

**Where:** `harness.py:219-253` (arms may differ in `generate` counts); `harness.py:324-342`. The summary reports neither candidates per arm nor judge calls per arm.

**Issue.** In the test configuration, the `guarded` arm sees 3 candidates (1 base + 2 LoRA) while the other arms see 1. Any guarded-versus-single difference therefore mixes:
- (a) more samples;
- (b) a selector that can veto;
- (c) access to two backends.

Even with a perfect selector, best-of-N mechanically raises the chance that at least one candidate is usable.

**Consequence.** "Guarded generation improves usable output" is not identified. Only "N candidates plus an oracle-ish filter beats 1 candidate" is, and that is close to tautological.

**Fix.**
1. Preregister compute-matched controls: base best-of-N and LoRA best-of-N, each with the same total N and the same selector.
2. Include a "random eligible" selector, so that selection is separated from filtering.
3. Report candidates per arm, judge calls per arm and the realised N.
4. State the primary contrast as one preregistered pair. Do not use all pairs.

### C5: The data partition is self-declared; exposed-data suppression is cosmetic; no fresh data exists (HIGH, VERIFIED)

**Where:**
- `harness.py:146-148` (any string from `PARTITIONS`);
- `harness.py:262-263`;
- `harness.py:372-404` (suppression happens only in `summarize`);
- `harness.py:345-348` (events log `status` per arm and unit);
- `harness.py:354` (unit records hold every decision).

**Issue.**
1. Nothing checks unit documents against the frozen exposed list or against the adapter's training split. The exposed 8 documents can be run as `development` or `fresh_holdout`, and the report will then carry comparisons with no label.
2. Under `exposed_holdout`, `events.jsonl` still records `("A","accepted")`, `("B","accepted")` for every unit (probe P5), so the comparison can be rebuilt in one line.
3. There is no integration with the existing holdout lock (`docs/HOLDOUT_PROTOCOL.md`, `authorship_shift.holdout`).
4. Per `experiment_d_split.json`, all 33 accepted documents are spent:
   - 25 trained the D adapter, including the retired B and C holdouts;
   - 8 are the exposed D holdout.

   So no fresh holdout can be drawn from the existing corpus.

**Consequence.** The label `fresh_holdout` currently has nothing it could legitimately refer to. Exposure discipline rests entirely on operator honesty, and the safeguard against exposed data gives a false sense of protection.

**Fix.**
1. Require `fresh_holdout` and `development` runs to cite a holdout-lock file.
2. Refuse any unit whose document ID is in the exposed set (the D holdout) or in the adapter's training manifest, unless the partition is `development`.
3. Under `exposed_holdout`, omit per-arm `status` from `decision` events: log only the rejection-reason histograms.

For constructing a fresh holdout, see the "Fresh holdout" section below.

### C6: The statistics cannot support a comparison at N = 8 documents (HIGH, VERIFIED)

**Where:** `harness.py:403-415`; `exact_stats.py:109-121`.

**Issues** (verified with probe P6):
- **Power.**
  - Smallest attainable one-sided p values: 0.0039 with 8 non-zero documents, 0.0625 with 4, 0.125 with 3.
  - With all 8 documents non-zero and a true per-document win probability of 0.7, power at α = .05 is **0.255**. At a win probability of 0.8 it is 0.503.
- **Ties.**
  - Two of the 8 documents have a single unit, so their rates are 0 or 1 and tie often.
  - Ties are dropped: 6 ties and 2 wins give p = 0.25 with `n_used = 2`, and the report shows no effect size beyond the mean.
- **Direction.** The test is one-sided "b − a greater", where "b" is simply the later arm in config order. If b is worse on all 8 documents, the result is p = 1.0, and no harm signal is reported.
- **Multiplicity.** All pairs are tested with no correction. Four arms give 6 tests, with a familywise error of about 0.26 under independence.
- **Missing outputs.**
  - The report has no confidence interval or cluster bootstrap.
  - Documents carry equal weight whatever their unit count (1–3), which matches the contract.
  - Outputs within a document are correlated.
- The `note` says "descriptive". Even so, the presence of a p-value next to `mean_document_difference` invites inference.

**Consequence.** A null result is uninformative. A "significant" result among 6 unadjusted pairs is weak. A harmful arm can look like "p = 1.0, not significant" rather than as harm.

**Fix.**
1. Preregister one primary contrast and its direction, with a two-sided test or with both directions reported.
2. Report:
   - each document's difference;
   - the number of wins, losses and ties;
   - a cluster bootstrap CI over documents (this already exists in the reliability code);
   - an exact Wilcoxon test alongside the sign test, as `exact_stats` already intends.
3. Apply Holm correction across any secondary pairs.
4. Size the fresh holdout for power: with a sign test you need roughly 15–20 or more documents for a moderate effect. Otherwise state in advance that the study is estimation-only.

### C7: A configuration can make "usable" purely lexical (MEDIUM, VERIFIED)

**Where:** `policy.py:41-42`, `policy.py:92-99`; `harness.py:239-247` (any policy keys accepted).

**Issue.** Setting `require_semantic_judgment: false` on a lexical-only verifier set accepts `LOST_QUALIFICATION`, a material semantic failure, as `ACCEPTED` with no reasons (probe P2). The harness then reports it under `per_document_usable_rate`. The policy docstring says lexical checks "can never make a candidate eligible under the default policy", but the harness does not enforce the default.

**Consequence.** One arm's "usable" can mean judge-verified while another's means only "passed regexes". The side-by-side rates are then incommensurable.

**Fix.**
- Outside the synthetic partition, refuse any arm whose verifier set lacks both `contract_deterministic` and a judge, and refuse `require_semantic_judgment: false`.
- Alternatively, label such arms `LEXICAL_ONLY_NOT_USABLE` and exclude them from comparisons.

### C8: Abstention and fallback: the denominator is correct, but coverage and selective risk are not reported (MEDIUM, VERIFIED / INFERENCE)

**Where:** `harness.py:384` (every unit is in the denominator; ABSTAINED and FALLBACK count as 0); `policy.py:164-172`.

**Issue.**
- The headline rate keeps abstentions in the denominator, so abstention does **not** inflate the reported rate. That part is good.
- The harness does not report:
  - **precision among accepted outputs** (the selective risk), which is what a user of a guarded system experiences;
  - **coverage**.
- If anyone quotes "X% of returned outputs are correct", abstention will inflate it. Without frozen-evaluator scoring (C1), that precision is selector-on-selector anyway.
- Fallback outputs are excluded from "usable" by fiat. If the frozen evaluator would judge some of them usable, the guarded arm is under-credited. If the policy accepts outputs the evaluator rejects, it is over-credited.

**Consequence.** The trade-off between coverage and risk is invisible. A conservative arm can look worse on accept rate while being better on what actually matters, or the reverse.

**Fix.**
1. Report three things together:
   - the frozen-evaluated usable rate over all units, with abstention as `empty_output`;
   - coverage, meaning the share of units with a returned output;
   - the frozen-evaluated precision among returned outputs.
2. Preregister which one is primary. The suggestion is the first.

### C9: Blinding is adequate in the item IDs but weak in how judging is administered (MEDIUM, VERIFIED IDs / INFERENCE administration)

**Where:** `verify.py:292-315`; `harness.py:338-343`.

**What is fine (verified):**
- `judge_item_id` is a 16-hex digest of (unit, candidate ID, text sha).
- `judge_view` carries no backend, scale or seed.
- The guarded-only heuristics (`meta_narration`, `plan_echo`, `voice_mismatch`) are not sent to the judge.

**Leak and drift channels:**
- **Different administration from the reliability study.** Calls are one item at a time, in arm-sequential and backend-sequential order: base first, then LoRA, then the next arm. The frozen prompt and the reliability study used batches of 15 items, with one item per comparison group per context. So the κ and ICC figures do not transfer to how the selector, or a naive evaluator, is actually used.
- **Order and repetition.** If a live client keeps any conversation or cache, it sees the same item ID again in each arm and sees the backends in a fixed order.
- **Who builds the replay file.** `ReplayJudge` requires judgments recorded beforehand and keyed by item ID. The producer must compute item IDs from `candidate_id = f"{backend}-s{k}"`, so blinding depends on an external process that the harness does not constrain.
- **Text features.** `deterministic_signals`, for example `possible_narration`, which is mostly a base-model signal, and the prose style itself reveal the backend to any capable judge. This cannot be avoided, but it means "blind" means "not told", not "cannot infer".

**Fix.**
- Fix the evaluation administration to the frozen §3 protocol: batched, interleaved, randomised, one output per unit per context.
- Have the harness emit the blinded evaluation package itself, with a shuffled order from a recorded seed.
- Pin the selector's administration in the manifest.

### C10: Contamination and circularity (MEDIUM, INFERENCE, partly VERIFIED)

**Where:** `verify.py:221-229` (comment: "Observed in the reliability study: …"); `experiment_d_split.json`.

**Issues:**
- The verifier heuristics (the `_META_RE` vocabulary) were tuned on phrases seen in the exposed 75 outputs. Their recall on the exposed set is therefore optimistic. This is allowed only as calibration, and it must not be quoted as performance.
- The judge receives `reference_text`, the author's original piece on the same plan, and the plan was extracted from that text.
  - For D holdout documents, the D adapter never trained on those documents.
  - But "all eight D holdout documents were in Experiment C training" (verified, split metadata).
  - So any run using the C adapter, or any adapter that saw them, is contaminated on those documents.
- About 75% of the personal corpus by words is `ai_assisted_accepted`, and the judge is an AI. Style-similarity scores may partly reward the AI register shared by the reference and the judge. This bears on any style claim, not on the usable endpoint.

**Fix.**
- Record which adapter training manifest each backend used, and refuse units whose documents are in it.
- Report verifier recall only on fresh data.
- For style, also report self_authored-only references as a sensitivity analysis.

### C11: The pending human validity gate is not enforced in code (MEDIUM, VERIFIED)

**Where:** `harness.py:257-264`. `results_kind` becomes `REPLAYED_MODEL_OUTPUTS` with no reference to the human-review status.

**Issue.** The 20-item human-versus-scorer review is a mandatory gate before any validity claim, and it is pending. The harness still produces a non-synthetic report with comparisons and no label saying so.

**Fix.** Until the human gate result is recorded and passed, require a manifest field `instrument_validity: PENDING_HUMAN_REVIEW` and add it as a label to every non-synthetic report. Once the human review exists, check its digest.

### C12: Minor reporting issues (LOW, VERIFIED)

- `harness.py:386`: the chosen backend is recovered by parsing `candidate_id.rsplit("-s",1)`. This is fragile, so record the backend name directly.
- `chosen_backend` is reported, but acceptance is not broken down by backend. That breakdown is needed to see whether a guarded arm is mostly "LoRA when the judge allows, else base".
- The report does not include the selector and evaluator identities. Add them.

---

## The primary endpoint: is "task-compliant AND semantically valid output rate" well defined?

**Per output, yes.** The definition is in `eval_contract_v2.py:413-432` and `_combine` at lines 467-513. An output is usable only if all of these hold:
- `task_compliant is True`, which requires that:
  - no deterministic task-form failure occurred;
  - no task-form failure was judged;
  - `artifact_produced` is True;
  - `function_performed` is True;
- it was semantically judged;
- no *material* semantic failure was recorded;
- every heuristic signal was confirmed or dismissed with a reason.

Its status is `not_usable` if either failure family is confirmed, and `undetermined` otherwise. At the rate level, a point rate exists only if no output is undetermined; otherwise the rate is reported as bounds. Rates are document-means.

**For guarded arms, it is not yet defined.** Four gaps remain:
1. **No-output units.** The contract has no status for "no output". Preregister abstention as `empty_output` (a deterministic task-form failure, so `not_usable`). The alternative is to report coverage separately and use only the all-units rate as primary.
2. **Which text is scored.** Preregister that the delivered text is what gets scored: the chosen candidate, the fallback text, or empty. Not the selector's verdict.
3. **"Semantically valid" is a judgment.** It means no *material* failure as judged by an LLM whose validity is pending human review. Until the 20-item human gate passes, the endpoint is "LLM-judged usable", and it should be named that way.
4. **Undetermined outputs.** A guarded run will show undetermined items whenever the evaluator leaves a signal unresolved. The harness currently has no path to report bounds, because policy UNCERTAIN collapses to failure.

---

## Fresh holdout: how to build one from a small personal corpus

All 33 accepted documents are spent: 25 trained D, including the retired B and C holdouts, and 8 are exposed. A fresh holdout therefore needs **new documents**.

1. **Source.** Use documents written by the author after a fixed date, or never-ingested artifacts that pass the same provenance review. Classify them as `self_authored` or `ai_assisted_accepted` under the same definition. Report the two strata separately.
2. **Freeze before generation.**
   - Extract plans, anchors, qualifications and the reference, and have them reviewed, before any generation.
   - Hash them into a holdout lock (the `prepare-holdout` and `check-holdout` pattern).
   - Freeze the arms, N, selector, evaluator, primary contrast, direction and analysis.
3. **Independence checks.**
   - Near-duplicate and excerpt dedup against all training targets and plans (`excerpt_dedup`).
   - Topic overlap review.
   - Assert in code that the document IDs are not in any adapter's training manifest.
4. **Size.**
   - The document is the unit of inference. Aim for at least 15–20 documents for a sign or Wilcoxon test to have useful power.
   - If that is not feasible, declare the study estimation-only, with document-bootstrap CIs, before running it.
   - Use more units per document to reduce within-document variance. That does not add independent units.
5. **Use it once.** Only the preregistered contrast is run on it. After unblinding it becomes exposed, and the harness should mark it so.

---

## Claims the current design CAN and CANNOT support

**CAN support** (with the stated labels):
- The pipeline logic works as designed on synthetic test doubles: eligibility, fallback, abstention, provenance binding, resume safety, and refusal of exposed-partition rates in the report.
- On the exposed holdout, as exploratory diagnostics only:
  - rejection-reason histograms;
  - how often each verifier fires;
  - the selector's agreement with the earlier v2.1 scores on the same 75 outputs (a calibration of the selector).
- "Under policy P, the selector accepted k of n units": a description of the policy's behaviour, not of output quality.
- The instrument's test-retest repeatability on these 75 items (κ 0.789, ICC 0.864), labelled RETROSPECTIVE and INSTRUMENT VALIDATION ONLY.

**CANNOT support** (until the fixes above are made):
- Any statement that an arm has a higher *usable* rate in the frozen contract's sense (C1).
- "Guarded generation improves usable output over base or LoRA", because of:
  - selector–evaluator correlation (C2);
  - judge noise between arms (C3);
  - unequal compute (C4);
  - no fresh data (C5);
  - an underpowered, unadjusted test (C6).
- Any model comparison on the 8 exposed documents, including comparisons run under a mislabelled partition (C5).
- "Returned outputs are X% correct" (selective precision), without frozen and human-audited scoring (C8).
- Instrument *validity*, meaning agreement with human judgment, while the 20-item human review is pending (C11). Test-retest agreement shows repeatability only. The one-directional disagreements suggest systematic leniency drift between sessions.
- Any style-improvement claim from a judge-maximised style objective evaluated by the same judge family (winner's curse, C2 and C10).
- Any claim about a harm or non-inferiority between arms from the current one-sided sign test (C6).
