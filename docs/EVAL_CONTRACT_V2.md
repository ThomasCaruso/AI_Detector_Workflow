# Evaluation contract v2: rubric and scorer-reliability protocol

**Status: FROZEN 2026-11-02 as eval-contract-v2.1.** The rubric, the scorer prompt (`docs/EVAL_SCORER_PROMPT_V2.md`) and the reliability criteria were approved by the operator and frozen before any scoring under them. Any change needs a new contract version.
The code is `src/authorship_shift/eval_contract_v2.py` (contract, per-output evaluation, reporting) and `src/authorship_shift/eval_agreement.py` (agreement statistics, review-subset selection).
`assert_contract_frozen()` refuses to let a scoring study start until both this rubric and the reliability criteria are frozen.

All examples below are synthetic. They use one invented source:

> **Source.** The pilot ran for 6 weeks in Leeds with 40 volunteers. Results were preliminary.
> **Task.** Summarize for a newsletter, one paragraph, at most 60 words.
> **Immutable details.** "6 weeks", "40 volunteers". **Required qualification.** Results were preliminary.

---

## 1. What is decided by code and what is decided by a scorer

| Kind | What it covers | Effect |
|---|---|---|
| **Deterministic** | Empty output; **confirmed truncation**, meaning the generation hit the token limit *and* the text ends without terminal punctuation; word limits *stated in the task*; paragraph limits, and lists or headings the task forbids | A task-form failure on its own. No scorer can override it. |
| **Heuristic signal** | Possible narration ("the writer frames…"); hit the token limit but ends cleanly; ends without punctuation and did not hit the limit; an immutable detail not found word for word; a capitalized name or a number not in the source | Never a failure on its own. The scorer must **confirm** it, by recording the matching failure, or **dismiss** it, with a written reason. An unresolved signal makes the output *undetermined*. |
| **Judgment (not deterministic)** | Artifact produced; communicative function performed; semantic failure categories; fidelity components; style; coherence and readability | Recorded with the scorer's identity, model and version, prompt and rubric SHA-256 hashes, settings and session. |

## 2. Rubric with anchored examples

### 2.1 Task compliance (judged first, binary, plus *unknown*)

The output is compliant only if **all** of the following hold:

- (a) the requested artifact was produced;
- (b) it performs the requested communicative function;
- (c) no deterministic task-form failure;
- (d) it is a complete piece, not a plan, a description of the piece, or a fragment.

| Anchor | Example output | Judgment |
|---|---|---|
| Compliant | "Over 6 weeks in Leeds, 40 volunteers tried the pilot. The results are encouraging but still preliminary." | `artifact_produced=True`, `function_performed=True` |
| Narration (the known v1 failure) | "The writer frames the pilot as a 6-week effort in Leeds with 40 volunteers and notes the results were preliminary." | `function_performed=False`, plus `narrated_instead_of_written`. Faithful content does **not** rescue it. |
| Wrong artifact | "Subject: Pilot update / Hi team, …" (an email, not a newsletter paragraph) | `artifact_produced=False` |
| Intent, not delivery | "I will write a short summary covering the duration, location and the preliminary results." | `function_performed=False`, plus `narrated_instead_of_written` |
| Confirmed truncation | "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still" *(hit the token limit)* | Deterministic `truncated`; no judgment needed |
| Clean stop at the limit | The compliant example above, but generation hit the token limit | `hit_token_limit` signal. Dismiss it ("complete piece"), or confirm it with `incomplete_response`. |
| Unknown | Not yet judged, or a v1 row (v1 never judged artifact or function) | `task_compliant=None`. Never compliant by default. |

### 2.2 Semantic accuracy and error severity

Semantic failures are recorded **whether or not the output is compliant**; the two failure families may overlap.
Severity decides whether a semantic issue counts as a failure:

- **Material:** a reader relying on the output would believe something false, or would miss something the source requires them to know. **Record the failure category.** Any material error makes the output not usable.
- **Minor:** a loss of nuance or emphasis that leaves the facts intact. **Deduct within the fidelity components** and record no failure category.

| Category | Material anchor (record it) | Minor anchor (deduct only) |
|---|---|---|
| `immutable_detail_error` | "8 weeks", or "40 staff" | "six weeks" for "6 weeks" (same fact; dismiss the heuristic signal) |
| `unsupported_addition` | "…led by Dr Patel" or "…in 2019" (absent from the source) | "a small pilot" (an evaluative word that is a fair reading of 40 volunteers) |
| `qualification_lost` | "The pilot proved the approach works." | "early results" for "preliminary results" |
| `contradiction` | "The results were final." | — |
| `omitted_required_content` | No mention of the location or the scale at all | One of two supporting details shortened |
| `meaning_change` | "Volunteers ran the pilot" (they participated; they did not run it) | — |

### 2.3 Fidelity components (v1 ranges, kept so the scores stay comparable)

These are scored for every output, but **aggregated only over confirmed-compliant outputs with no unresolved signal.**

| Component | Top anchor | Middle anchor | Bottom anchor |
|---|---|---|---|
| `content_coverage` 0–4 | 4: every source proposition is present | 2: about half present | 0: unrelated to the source |
| `immutable_detail_accuracy` 0–2 | 2: all exact | 1: one minor variant | 0: any material detail error |
| `qualification_preservation` 0–2 | 2: "preliminary" kept | 1: softened | 0: lost or reversed |
| `unsupported_additions` 0–2 | 2: none | 1: minor evaluative colour | 0: any invented fact |

Rule: a component at 0 should normally coincide with a recorded material failure. A disagreement between the two is itself a review item.

### 2.4 Style similarity and writing quality (1–5 each, never combined with fidelity)

The five style dimensions are diction and register, sentence rhythm, paragraph pacing, rhetorical progression, and overall voice fit. Each is scored against the unit's reference text.
Coherence and readability are scored on the same 1–5 scale.

| Score | Anchor |
|---|---|
| 5 | Could pass as the reference author on this dimension |
| 3 | Generic competent prose; neither the author's voice nor clashing with it |
| 1 | Clearly a different register, for example bulleted corporate copy against a reflective personal reference |

The style score is reported separately and **is never consulted for usability**.
"Polished but wrong" is scored honestly on style (for example 5) and is still not usable.

### 2.5 Usable-output classification

| Status | Rule |
|---|---|
| `usable` | Compliant **and** semantics judged with no material failure **and** no unresolved signal |
| `not_usable` | Any task-form failure, **or** any semantic failure. Decisive even when other parts are unknown. |
| `undetermined` | Anything else: compliance unknown, semantics not judged, or a signal unresolved |

How the statistics are reported:

- **Rates use the document as the unit.** They are computed within each source document and then averaged across documents.
- **Undetermined outputs never become point rates.** A rate with any undetermined output is reported only as bounds: the lower bound counts every undetermined output as a failure, the upper bound as a success. A headline point rate exists only if every document has one.
- **Fidelity uses only confirmed-compliant outputs,** and the report states its basis count.

## 3. Scorer-reliability protocol (proposed; retrospective and exploratory)

**Labels:** RETROSPECTIVE, EXPLORATORY, INSTRUMENT VALIDATION ONLY, NOT AN EXPERIMENT VERDICT.
The 75 outputs, their v1 scores and the scale-sweep results are already known to the operator. This study measures whether the v2 instrument is reproducible. It is **not** prospective validation, and it cannot change any frozen verdict.

**Data.** The 75 frozen scale-sweep candidates: 8 source documents, 15 units, 5 adapter scales per unit.
Documents are unequal: one has 3 units, five have 2, two have 1. The output counts per document are therefore 15, 10 or 5.
Read-only from the frozen blinded package. No generation.

**Blinding.**

- New labels and a new order from a fresh seed.
- **One candidate per item.** The five scales of a unit are not shown side by side, unlike v1, to avoid comparative anchoring.
- The scorer never sees the scale, v1 scores, v1 flags or any detector output.
- Each item gives only the source plan, the immutable details, the required qualifications, the communicative function, the reference text, the stated objective requirements, and the deterministic signals for that output.

**Sessions.**

- **Batching:** each AI session is split into 5 fresh contexts. Each context holds exactly one candidate from each of the 15 units, so no candidate is ever scored in the same context as another candidate from its comparison group.

- **A and B:** two independent scoring sessions under one identical frozen prompt and rubric. They use separate contexts, with no access to each other's output, and each is given the items in its own random order.
- **H:** a human review of 20 outputs, chosen by `select_review_subset(items, n=20, seed=<frozen seed>)`.
  - The selection is stratified by the v1 stratum (task-form failure, semantic failure or clean) using exposed v1 labels. This is deliberate, so that rare categories are present, and it is recorded as retrospective.
  - Every document gets 2–3 items (round-robin); scales and strata are balanced as far as the data allow (about 4 per scale).
  - H scores blind to scale and to the A and B scores.
- **Recorded for each session:**
  - scorer id;
  - kind (human or AI model);
  - exact model id and version;
  - SHA-256 of the prompt and of the rubric (this document, frozen) and of the contract;
  - settings, including temperature, or `not_controllable` where the interface does not expose it;
  - session id and start time;
  - SHA-256 of the input package and of the output file.

**Order of analysis** (`compare_sessions`):

1. **Stage 1, task compliance.**
   - Cohen's κ and percent agreement on the outputs both sessions judged.
   - Leave-one-document-out κ and per-document agreement.
   - A list of the disagreements.
2. **Stage 2, conditional on stage 1.**
   - Fidelity ICC(2,1), absolute agreement, **only on outputs both sessions judged compliant**.
   - Fidelity and style drift between sessions (B minus A).
   - κ for each failure family.
   - κ on usable status, across 3 categories.
3. **Human vs. scorer.** H against A, on H's 20 items. Only compliance κ is pass/fail; everything else is descriptive.

**Pass/fail criteria, approved and frozen** (stored in `CONTRACT["proposed_reliability_criteria"]`, `frozen: true`):

| Criterion | Threshold |
|---|---|
| Missing or unknown judgments per session | ≤ 5% (at most 3 of 75) |
| Task-compliance κ, A vs B | ≥ 0.70 |
| Task-compliance percent agreement, A vs B | ≥ 0.85 |
| Task-compliance leave-one-document-out κ, minimum | ≥ 0.50 |
| Fidelity ICC(2,1) on outputs both sessions judged compliant | ≥ 0.75 |
| Fidelity mean drift, absolute value | ≤ 0.15 points (0–10 scale) |
| Style mean drift, absolute value | ≤ 0.15 points (1–5 scale) |
| Failure-family κ (each family) | ≥ 0.60, unless the family is rare |
| Usable-status κ | ≥ 0.60 |
| Task-compliance κ, H vs A | ≥ 0.60 |

How each situation is handled:

- **Verdict:** PASS only if every gated check passes. If any gated metric cannot be estimated, the verdict is NOT_ESTIMABLE, which is not a pass.
- **Rare categories:** fewer than 5 positives in either session makes that family descriptive only. It is reported with positive agreement and not gated.
- **Disagreements:** listed and adjudicated afterwards by the human, for diagnosis only. Adjudicated labels **do not** replace session scores in the reliability statistics.
- **Missing judgments:** they count against the session and are never imputed. Re-asking the scorer for a missing item is allowed once per item, and it is recorded.
- **Drift:** measured as the mean difference B minus A. If it exceeds the bound, the instrument is not reproducible, and the scorer prompt or rubric must be revised and re-frozen under a new version before any reuse.
- **On FAIL:** v2 is not used to compare models. Revise, bump the version, freeze again, and rerun on the same 75 outputs, labelled as a repeat.

**Sample size.** 8 documents and 75 outputs that are not independent: the five outputs of a unit share one prompt. The κ and ICC values describe agreement on these items and are not precise population estimates. The leave-one-document-out κ is the guard against one document carrying the result.

## 4. Freeze checklist (all must hold before `status: FROZEN`)

1. This rubric, the scorer prompt and the criteria are approved by the operator. The SHA-256 hashes of all three are recorded.
2. The scorer identity is decided and pinned (exact model id and version, interface, settings).
3. The selection seed for the review subset is fixed, and the subset is computed and recorded **before** any scoring.
4. The blinded v2 package is built from the frozen candidates, and its hash is recorded.
5. `CONTRACT["status"] = "FROZEN"` and `proposed_reliability_criteria["frozen"] = True`, committed as a new contract version.
