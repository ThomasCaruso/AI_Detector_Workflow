# Review A: ML methodology, `guarded/` (commits d4bafcb, 128772d)

Reviewer stance: adversarial. Scope: whether the guarded inference architecture can actually fix the recorded fidelity/style tradeoff, and whether the harness can show that it does.

## How this was checked

- **Code reviewed.** I read `constraints.py`, `prompting.py`, `backends.py`, `verify.py`, `policy.py`, `harness.py`, `tests/guarded_fixtures.py`, `tests/test_guarded_policy.py` and the relevant parts of `eval_contract_v2.py`, `docs/EVAL_CONTRACT_V2.md`, `docs/EVAL_SCORER_PROMPT_V2.md`, `research/lora/train_posthoc_arr_qlora.py`, `arr_executor.py` and `arr_training.py`.
- **Working tree changed during the review.** The working tree has *uncommitted* edits to `guarded/constraints.py` and `guarded/verify.py`. Someone else is changing anchor extraction while this review runs. In that state `constraints.py:233` has a SyntaxError, so all four test files fail at collection. All results below therefore come from a clean `git archive 128772d` snapshot in the scratch directory, not from the working tree.
  - On that snapshot, the four guarded test files pass: **106 passed**.
- **Scratch scripts.** All live in `scratchpad/review_tmp/`. They produce statistics only and print no corpus text.
  - `anchor_stats.py` and `gold_gate.py` run the committed verifiers on the **author's own target texts** (Experiment D train and holdout).
  - `sweep_gates.py` runs the deterministic gates on the 75 scale-sweep outputs.
  - `probes.py` holds five behavioural probes of `policy`/`verify`.
  - `bon.py` simulates best-of-N acceptance.

### Key measured numbers (committed code, default verifier settings)

| Text checked against its own plan | Units | ≥1 hard FAIL | of which `anchor_present` FAIL | `added_number` FAIL |
|---|---|---|---|---|
| Author gold, D train | 60 | **20** | 13 | 7 |
| Author gold, D holdout | 15 | **6** (in 3/8 docs, *every* unit fails) | 6 | 0 |
| Sweep scale 0.00 | 15 | 3 | 2 | 1 |
| Sweep scale 0.50 | 15 | 4 | 4 | 1 |
| Sweep scale 1.00 (fidelity 7.33) | 15 | **6** | 4 | 1 |

- Of 25 holdout anchors, 6 do not appear in the author's own text. Of 149 train anchors, 20 do not. All of these misses are `name` anchors.
- Narration flags (contract regex or the guarded `meta_narration` regex): 9/15 at scale 0.00, 6/15 at 0.25, 2/15 at 0.50, 2/15 at 0.75, 0/15 at 1.00.
- 14/15 holdout units and 46/60 train units contain at least one plan item in meta register ("the writer …", "is named", and similar).
- 0/75 instructions mention first person.

---

## Findings

### A1 (critical): The harness's only outcome is the selection judge's own verdict, so it measures the selector, not the output

**Where:** `harness.py:371-417`, especially `:384` (`by_doc[...].append(d["status"] == ACCEPTED)`). `harness.run` (`:303-361`) never evaluates the delivered text with anything except the verifiers that chose it.

**Issue.** `usable_rate_document_mean` is "fraction of units where the arm's own judge said PASS on at least one candidate". No evaluator independent of the selector scores the chosen output. Paired comparisons (`:403-415`) compare these self-reports across arms.

**Consequence.** Best-of-N inflates the headline number mechanically, even with an uninformative judge (`bon.py`, verified):
- With an uninformative judge (TPR = FPR = 0.5) and a true good rate of 0.3:
  - accepted rate is 0.50 at N=1, 0.94 at N=4 and 1.00 at N=8;
  - precision of an accepted output stays at 0.30.
- With a decent judge (TPR 0.9, FPR 0.15) and p = 0.5, accepted rate goes from 0.53 (N=1) to 1.00 (N=8), while precision is fixed at 0.86.

So any arm with more samples, more backends or a more lenient judge "wins" the paired sign test. The harness cannot falsify the architecture. It can only confirm it.

**Fix.**
1. Add an evaluation stage after `decide`. Score every *delivered* output (accepted and fallback) with the frozen evaluator, on a model or session that is not the selector (see A2), and with human adjudication on a sample.
2. Make the primary metric "evaluator-usable delivered outputs per document". Count an abstention as not usable.
3. Report *precision among accepted* and *coverage* separately.
4. Record samples and judge calls per arm (see A10).

*Verified* (read and simulated).

### A2 (critical): The selection judge is the evaluator in disguise; separation is enforced only by a prompt digest

**Where:** `harness.py:207-214` compares only `judge.scorer.prompt_sha256 == eval_sha`. `verify.py:338-341` forces the judge's output through `v2.judgment_from_scorer_item`, which has the same keys, the same taxonomy and the same fidelity/style schema. `verify.py:292-309` builds a view that matches the frozen scorer's input.

**Issue.**
- Any whitespace change to the scorer prompt passes the guard, even with the same Claude model, the same rubric and the same `rubric_sha256`. `model`, `model_version` and `rubric_sha256` are never compared.
- By construction, the selection judge must emit the evaluator's schema, so in practice it will be the evaluator's rubric run by a sibling model.

**Consequence.**
- Errors are correlated. If the judge misses narration (the recorded scorer missed narration-regex hits in 5/15 base outputs in Experiment D), the evaluator will miss the same outputs.
- Best-of-N then selects exactly the outputs that exploit the shared blind spot. Measured fidelity improves while true fidelity does not.
- Test-retest reliability (κ 0.79, ICC 0.86) says nothing here. Reliability is not validity, and a consistent bias passes a test-retest check.

**Fix.**
1. Refuse a judge whose `(model, model_version)` *or* `rubric_sha256` matches the evaluator's, not just the prompt digest.
2. Use a different model family for selection, or a deliberately different instrument such as claim-by-claim entailment questions.
3. Before trusting any result, measure the judge's and the evaluator's error rates, and the correlation between their errors, on the pending 20-item human validity set, extended with the 5 known narration misses.

*Verified* (read). The degree of correlation is an *inference*.

### A3 (critical): The selection judge sees the author's gold text, and the soft objective is similarity to that gold text

**Where:**
- `verify.py:306` puts `"reference_text": constraints.reference_text` into the judge view.
- `docs/EVAL_SCORER_PROMPT_V2.md:18` defines `reference_text` as "a piece by the intended author on the same plan", that is, the held-out target. Style is scored against it (`EVAL_CONTRACT_V2.md:76`).
- `policy.py:461` has `soft_objective="style_composite"`, and `policy.py:520-525` uses it as the rank key.
- `ConstraintSet.style_profile` (`constraints.py:145`) exists but is never read anywhere in `guarded/` (grep-verified).

**Issue.** Selection is "pick the candidate closest to the answer key". That is oracle reranking.
- It cannot exist at deployment time: there is no gold text for a new plan.
- It inflates every style number the harness or a later evaluation reports.
- The gold also contains names and numbers that are absent from the plan (4/15 holdout golds raise `added_name`; 10/60 train golds do too). The judge, reading the gold, is primed to treat the same additions as acceptable. This weakens the semantic gate exactly where the training data is noisy.

**Fix.**
- The selection view must exclude `reference_text`.
- Base the style objective on `style_profile`, built only from *training* documents (exemplars, or a stylometric profile).
- Keep `reference_text` for the evaluator only.

*Verified* (read).

### A4 (high): The deterministic hard gates reject the author's own text as often as the worst model, so they add no discrimination

**Where:**
- `constraints.py:229-278`: `_NAME_RE` and `extract_anchors`, which turn every TitleCase run into a `name` anchor.
- `verify.py:194-214`: `AnchorVerifier(unreviewed_missing=FAIL)` is the default, and `harness.py:101` constructs it from config.
- `verify.py:145`: `added_number=FAIL`.

**Issue.**
- Anchors come from propositional "immutable details" in which capitalised multi-word spans are often topic labels and titles, not identifiers the author reproduced. 6/25 holdout anchors and 20/149 train anchors are absent from the author's own text.
- `added_number` is a hard FAIL on numeral/word variation. Probe P5 is verified: plan says "six", text says "6", and the result is a hard FAIL, because the `number_words` variants apply only to anchors, not to the contract's `added_number` signal.
- The author's gold fails one or more hard gates on 6/15 holdout units and 20/60 train units. Scale 1.00, the low-fidelity condition, fails on 6/15, the same as gold. Scale 0.00 fails on 3/15.

**Consequence.**
- The ceiling on the "usable" rate is about 60% per unit for perfect text. In 3/8 holdout documents no unit can ever be accepted.
- Rejection histograms will be dominated by extractor artefacts.
- All the real discrimination between 9.07 and 7.33 fidelity has to come from the LLM judge (A2). The architecture moves the problem into the judge instead of solving it.
- The uncommitted working-tree patch (single quotes, splitting on "and", possessives, accent folding) tunes the extractor against these same 75 exposed units. That is fitting the verifier to the evaluation data.

**Fix.**
1. Add the author gold as a mandatory **positive-control arm**, and report its pass rate as the ceiling.
2. Default unreviewed anchors to `UNCERTAIN`, not FAIL.
3. Make anchors hard only after human review (`anchor_review="reviewed"`).
4. Apply numeral/word normalisation to `added_number`.
5. Freeze extractor changes before any evaluation on fresh data.

*Verified* (ran `gold_gate.py`, `sweep_gates.py`, P5).

### A5 (high): Escalated narration and plan-echo flags are "resolved" by a judge that never sees them

**Where:**
- `verify.py:89-97`: `unresolved` treats any task-form UNCERTAIN as resolved once the judge issues *any* `task_form_judgment`.
- `verify.py:292-309`: `judge_view` passes only the *contract's* deterministic signals.
- The guarded `meta_narration`, `plan_echo:*` and `voice_mismatch` findings (`verify.py:260-275`) are never shown to the judge.

**Issue and consequence.**
- Probe P1 is verified. The text "The response closes on …" raises `meta_narration`. A judge that does not flag narration (the recorded behaviour) returns task_form PASS. The candidate is **ACCEPTED**, and the judge's view contained no narration signal.
- The headline recorded failure mode, narration, is routed back to the component that already missed it. The module docstring promises escalation, but in practice these flags are silently waived.
- `plan_echo` fires on 13/60 gold train texts. Its UNCERTAIN state is meaningless while it is auto-resolved.

**Fix.**
- Include every guarded heuristic finding in the judge view, and require an explicit `dismissed_signals` entry per finding, the way the contract does for its own signals.
- Alternatively, make high-precision patterns ("the writer argues", "the response closes on") a hard FAIL.
- Measure the precision and recall of both regexes against the human set.

*Verified* (ran).

### A6 (high): The "content-safe" fallback returns text that no one has judged semantically

**Where:**
- `verify.py:107-111`: `content_safe` checks only for *semantic-family* failures or unresolved findings.
- `run_verifiers` (`verify.py:128-130`) and `JudgeVerifier` (`:343`) put judge errors in family `"verifier"`.
- `policy.py:582-588` handles the fallback.

**Issue and consequence.**
- Probe P2 is verified. The judge raises an error, and a candidate with a lost qualification is returned as FALLBACK with `content_safe=True`.
- Probe P4 is verified. With no judge in the verifier set, the same text is returned as FALLBACK.
- This contradicts `policy.py:434-436` ("never an unfaithful one"). During an API outage the pipeline silently degrades to returning unverified base-model text.

**Fix.** `content_safe` must require `semantic_verified`. With no semantic PASS, the policy should abstain.

*Verified* (ran).

### A7 (high): Ranking survivors by style rebuilds the tradeoff inside the PASS band, and best-of-N makes it worse

**Where:**
- `verify.py:362`: semantic PASS means the failure list is empty, and `fidelity_total` is ignored for eligibility.
- `policy.py:520-525`: argmax of `style_composite`, with ties broken by preference order.

**Issue.**
- The recorded tradeoff is continuous: fidelity is 9.07 at scale 0.00, 8.53 at 0.50 and 7.33 at 1.00. A candidate at 7/10 with no *named* failure passes the gate.
- Among survivors the policy then prefers the most stylised one, which is the high-scale, lower-fidelity candidate. Probe P3 is verified: a candidate with fidelity 5/10 and style 4 is chosen over one with fidelity 10/10 and style 3.
- Judge false-passes tend to be the drifted, more stylised texts. If drift adds even +0.5 SD of style, style-argmax lowers precision as N grows (`bon.py`, simulated, FPR 0.2): 0.82 at N=1, 0.78 at N=4, 0.74 at N=8 and 0.70 at N=16.

**Fix.**
- Rank lexicographically, by `fidelity_total` first and style second, or require `fidelity_total` ≥ τ (for example 9/10).
- Let style choose only within a fidelity tie.
- Always report the chosen output's fidelity next to its style.

*Verified* (ran P3). The precision effect is a *simulation-based inference*.

### A8 (high): The v3 prompt conflicts with the adapter's training distribution, the training targets and the plans themselves

**Where:**
- `prompting.py:373-404`.
- The adapter was trained on `semantic-plan-v1` (the scale-sweep manifest shows `serializer_version: semantic-plan-v1`, and v1 is the default in `train_personal_qlora.py:219`).

**Issue.**
1. A LoRA trained on v1 prompts is evaluated under v3 prompts. That is out of distribution, and the measured 0.50 sweet spot need not transfer.
2. The v3 rule "Do not add names, numbers … the notes do not contain" (`:400-402`) contradicts what the adapter was optimised to do. 10/60 training targets add names and 7/60 add numbers. The prompt is fighting the weights, and at higher scales the weights should win.
3. "Never describe … 'the writer'" (`:380-382`) sits above a CONTENT TO EXPRESS list in which 14/15 holdout units contain meta-register items ("The writer …").
4. EXACT IDENTIFIERS (`:384-386`) forces reproduction of false anchors (A4). That pushes the model to insert topic-label phrases the author never wrote, which encourages plan echo.

**Consequence.** Any v3 × LoRA arm confounds prompt, adapter and their interaction. A gain or loss cannot be attributed to "constraint-first" design.

**Fix.**
- Run a factorial: serializer {v1, v3} × scale {0, 0.5}.
- Normalise plans out of meta register before prompting.
- Fix the data instead of the prompt: either move added names and numbers into the plan, or strip them from the targets.
- Retrain at least once on cleaned data with the v3 serializer.

*Verified* (read and counted). The OOD effect size is an *inference*.

### A9 (high): No fresh data exists, so the harness cannot yet produce a valid model comparison; the stats plan is weak

**Where:** `harness.py:47`, `:262-263` and `:403-415`.

**Issue.**
- All 75 units are exposed:
  - the 60 train units are memorised by the LoRA;
  - the 15 holdout units were used to choose scale 0.50, and are labelled "RETIRED D HOLDOUT".
- The harness correctly suppresses comparisons on `exposed_holdout`. That leaves `development`, which is the train set and is meaningless for LoRA arms, and `fresh_holdout`, which has no data yet.
- With 8 documents, an exact one-sided sign test has a minimum p of 1/256 and only if all 8 differences are non-zero. Ties are likely with 1-3 units per document.
- All pairwise comparisons are reported without correction. The direction is "later arm in the config − earlier arm" (`:408`), so the alternative depends on config order.

**Fix.**
- Collect a fresh document holdout of at least 20 documents (the contract's own `SMALL_SAMPLE_DOCUMENTS`).
- Preregister **one** primary comparison with a fixed direction, and a minimum effect size.
- Use a bootstrap CI over documents for the rate difference, not a sign test alone.

*Verified* (read and counted).

### A10 (medium): Compute is not matched between arms

**Where:** `harness.py:324-343`.

**Issue.** Arms can draw N candidates from k backends plus N×k judge calls, while the simplest baseline draws one. Cost is not recorded, normalised or compared. Shared candidates make the comparison *paired*, but not *fair*.

**Fix.**
- Record generated tokens and judge calls per arm.
- Compare the full pipeline against the strongest cheap baselines at equal N:
  - (a) v3 + scale 0.5, N=1, no selection;
  - (b) v3 + scale 0.5, best-of-N by `fidelity_total` alone.

*Verified* (read).

### A11 (medium): "Usable = accepted" is honest about yield, but nothing measures false rejection

**Where:** `policy.py:503-507` and `harness.py:384`.

**Issue.**
- Counting fallback and abstention as not usable is the right accounting, so abstention does not masquerade as safety *in the headline rate*.
- However, nothing reports how many abstentions threw away good text. The gold control fails 40% of holdout units (A4), so a large share of abstentions will be false rejections, and the rejection histogram will blame the model.

**Consequence.** Yield collapses, and the decision to accept the architecture would rest on the precision of a judge nobody has validated.

**Fix.**
- Report a coverage-versus-risk curve, sweeping the fidelity threshold.
- Report the false-reject rate on gold.
- Report the false-accept rate on known-bad outputs, using the 75 scored sweep outputs as a negative/positive calibration set. The repo's own rule allows this on the exposed holdout, because it calibrates verifiers rather than comparing models.

*Verified* (read and ran). The magnitude is an *inference*.

### A12 (medium): ARR (SFT + 0.01·KL(adapter‖base) + replay) is worth benchmarking only against the scale frontier, and it does not address the cause

**Where:** `research/lora/train_posthoc_arr_qlora.py:12-13` and `:666` (β default 0.01). R_KL is computed in `arr_training.py:365-394`.

**Issue.**
1. KL toward the base pulls along the same axis that LoRA scale already controls: distance from base behaviour. Vanilla is a *curve* (scales 0 → 1); ARR is a *point*. Beating vanilla@1.0 proves nothing. ARR must lie *above* the vanilla Pareto curve, with higher fidelity at matched style.
2. The fidelity loss is at least partly label noise. Training targets add names and numbers not in the plan (10/60 and 7/60), and teacher-forced SFT on those tokens still rewards additions. A 0.01-weighted KL at the same positions only dampens this.
3. β = 0.01 may be negligible relative to SFT NLL. R_KL is logged, but I found no pre-set "effective" threshold. *Inference*.
4. Generic next-token replay protects general language-model ability, not plan-following.

**Fix.**
- Benchmark ARR against vanilla at matched style or matched KL, using the existing sweep as the frontier.
- Add a **clean-target SFT** arm (fix the 10 + 7 targets, or annotate the additions into the plans) as the cheaper causal test.
- Preregister a minimum R_KL, or sweep β.

Read; points 1-2 *verified* as facts about the data and code; points 3-4 *inference*.

### A13 (medium): The voice and artifact constraints are inert on real data

**Where:**
- `constraints.py:291-292`: `artifact=None`, `voice="any"` by default.
- `prompting.py:375`: `artifact or "piece"`.
- `verify.py:272`.

**Issue.**
- None of the 75 instructions mention first person, so `voice_mismatch` never fires unless someone annotates voice.
- With no artifact, v3 says "Write the piece itself" while also telling the model never to describe "the piece".
- The task-form side of the "constraint-first" design therefore exists only in the fixtures.

**Fix.** Annotate voice and artifact per unit before any run, and refuse `voice="any"` outside synthetic runs.

*Verified* (read and counted).

### A14 (low): The tests prove plumbing under an oracle judge, not efficacy

**Where:** `tests/guarded_fixtures.py:85-109`.

**Issue.**
- Every policy test uses a judge that returns the ground-truth label.
- No test uses a noisy judge, a judge that misses narration, a judge outage feeding the fallback path (A6), or a style-versus-fidelity conflict (A7). Those are the cases where the design fails.

**Fix.** Add tests for P1-P4 (in `review_tmp/probes.py`) as regression tests, and add a seeded noisy-judge test asserting precision ≥ some value.

*Verified* (read).

### A15 (low, process): The working tree is unstable and may leak corpus content

**Issue.**
- The uncommitted edits to `guarded/constraints.py` currently fail to import, which breaks all guarded tests in the live tree.
- The new code comments in those edits appear to contain names and titles taken from the private corpus. I have not quoted them here. That conflicts with the corpus-privacy rule if committed.

**Fix.**
- Scrub corpus-derived examples from the comments before committing, and use invented examples as the fixtures do.
- Re-run the suite.

*Verified* (git diff, pytest collection error).

---

## Is the simplest alternative as good?

Probably yes, today. Look at what the evidence actually discriminates:
- The deterministic gates do not separate gold from scale 1.0 (A4).
- The narration gate defers to the judge (A5).
- The semantic gate *is* the judge (A2).
- The selection objective peeks at gold (A3).

So the guarded pipeline is "Claude-rubric best-of-N with oracle style reranking". The honest baseline is **v3 (or v1) + LoRA 0.50, N=1, no selection**, which already had 2/15 task-form failures and fidelity 8.53. The second baseline is **the same, best-of-N by `fidelity_total` from a judge that cannot see the reference**. Until the guarded pipeline beats both on a fresh holdout, judged by an instrument that is not the selector, its complexity is not justified.

## Minimum falsifying experiment

**Step 1: zero GPU and zero new data. Can run now on the exposed data as verifier calibration.**
- (a) Run the committed verifiers on the 15 gold holdout texts. This is the positive control; current result: 6/15 hard-fail.
- (b) Replay the frozen scorer's existing judgments for the 75 sweep outputs through `decide`, with `reference_text` removed.
- (c) Report false-reject on gold, and accept-rate by scale.
- **Falsifier:** if gold false-reject is above 20%, or accepted outputs at scale 1.0 are not less frequent than at 0.5, the gates are not fit for selection.

**Step 2: about 20 fresh documents, 1-3 units each, preregistered.**
- Arms:
  - **B0:** v3 + LoRA 0.5, N=1.
  - **B1:** v3 + LoRA 0.5, N=4, choose by judge `fidelity_total`.
  - **G:** guarded, {base, 0.5, 1.0} × N=4, judge from a different model family and blind to `reference_text`, fixes A5-A7 applied.
- The same total sample budget is reported for every arm.
- **Primary outcome:** per-document share of *delivered* outputs that are usable under the frozen evaluator (task-compliant, no semantic failure, fidelity ≥ 9). Abstention counts as not usable. A human adjudicates every evaluator-judge disagreement plus a random 20%.
- **Falsified** if G − B1 is ≤ 0 (bootstrap 95% CI over documents includes 0 at the preregistered margin), or if G's precision among accepted outputs is not higher than B0's usable rate.

## Overall verdict

**The architecture should not be approved as a fix for the tradeoff.** The engineering is careful: identity pinning, replay provenance, exposed-holdout suppression and paired candidate generation are all good. The *methodology*, however, measures the selector with itself (A1, A2), lets selection see the answer key (A3), and uses hard gates that reject the author 40% of the time (A4). It silently waives the escalations aimed at the main recorded failure (A5), and it re-introduces the tradeoff through style argmax (A7). As built, a positive result would be uninterpretable and a negative one would mostly reflect anchor artefacts.

## Top 3 changes

1. **Separate selection from evaluation, and evaluate the delivered output** (A1 + A2 + A3).
   - Remove `reference_text` from the selection view.
   - Require a different judge model and rubric.
   - Add an independent post-decision evaluation stage, and make *evaluator-usable delivered outputs per document* the primary metric.
2. **Calibrate the gates against the author's gold before using them** (A4 + A5 + A6).
   - Add the gold as a positive-control arm.
   - Unreviewed anchors become UNCERTAIN.
   - Show guarded heuristic flags to the judge and require explicit dismissal.
   - `content_safe` requires a semantic PASS.
3. **Make fidelity the primary ranking key and run compute-matched simple baselines on fresh data** (A7 + A9 + A10).
   - Rank lexicographically, `fidelity_total` then style.
   - Baselines B0/B1 at equal N.
   - Use a fresh holdout of at least 20 documents with one preregistered comparison. Fix the plan and target data (A8) in parallel, because that is the likely root cause.
