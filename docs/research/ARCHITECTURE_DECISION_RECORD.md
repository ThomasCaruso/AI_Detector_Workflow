# ADR-0003: Simplest defensible architecture after the guarded-generation build

- **Status:** Accepted *provisionally*. It will be revisited when the experiment in `EXPERIMENT_DESIGN.md` reports.
- **Date:** 2026-11-03
- **Supersedes:** nothing. It narrows how the `guarded/` package built in `d4bafcb`…`348a5b3` is used.
- **Inputs:**
  - `TRAINING_DATA_QUALITY.md`;
  - `RESEARCH_DECISION_MATRIX.md`;
  - the five reviews in `reviews/`;
  - the frozen contract `eval-contract-v2.1` (unchanged).

## Context

1. The existing adapter, trained on Experiment D's 60 rows, trades fidelity for style as its scale rises. On the exposed 8-document sweep:
   - scale 0 fails task form (9/15 task-form failures);
   - scale 1.0 loses fidelity (7.33 vs 9.07), mostly through omission.

   These are exploratory numbers that may not be used to choose an arm.
2. The training targets are sound. The plans and serializer are under-specified:
   - no length, voice or artifact is given;
   - 19% of atoms are in meta register;
   - 37 pointer atoms;
   - about 10% of rows omit facts from the plan.
3. The guarded architecture was built: constraint-first plans, independent verification, conservative selection, and a harness. The reviews found that, as first committed, it measured the selector rather than the output (A1/C1), let the judge see the gold text (A3), could deliver unjudged fallbacks (A6), and gated the author's own text out (A4). These defects are fixed in code. Its efficacy is **untested**.
4. No fresh holdout exists. The 20-item human validity review is pending. No GPU, training or paid API use is authorized.

## Decision

**Primary path, to be tested first.** Use the **v3 serializer** (explicit task form, exact anchors marked, pointer atoms resolved) with the **existing adapter at scale 0.5**, taking **one sample**.
- No new training.
- No selection loop.
- A deterministic gate only blocks *delivery* of clear task-form violations (lists or headings where they are not allowed, or truncation). It never certifies anything.

**Benchmark arm, kept but not the default.** Guarded selection: best-of-N, fidelity-first ranking, a gold-blind judge from a **different model family** from the evaluator, and abstention rather than unjudged fallback. It becomes the default only if it beats the primary path on fresh documents by the margin set in the experiment design, at equal or stated compute.

**Deferred.**
- DITTO-style preference optimization, run on repaired, fidelity-gated pairs, *only if* both inference arms plateau below the go threshold.
- ARR is not pursued (see the matrix).

**Rejected.** MASH (detector-targeted), and any detector-score objective.

**Kept invariant.**
- The frozen evaluator and its thresholds.
- The frozen records.
- The rule that lexical checks may fail or escalate but never certify meaning.
- The rule that selection and evaluation instruments are separate.

## Why this and not the current guarded architecture

- The cheapest intervention that addresses the *measured cause* is to fix what the model is told: length, voice, exact anchors and resolved pointers. Selection adds N× cost and a judge-validity problem, and the data diagnosis does not suggest it targets the cause.
- The guarded arm cannot be shown to work without a fresh holdout and a validated judge, and neither exists yet. Making it the default would be adopting a major architecture without evidence, which the constraints prohibit.
- The adapter at 0.5 is the region where the exposed sweep showed the fewest combined failures. That is **exploratory** and is used only to choose the starting point, not as a claim. The experiment re-tests 0.5 against base on fresh data.

## Consequences

**Positive**
- The first experiment is inference-only.
- It has four arms and the adapter is already trained.
- It needs no judge in the generation loop for the primary arm, so selection and evaluation independence is trivially satisfied there.

**Negative**
- If v3 is too far out of distribution for an adapter trained on v1 (A8), arm 3 may underperform base + v3. The design detects this (arm 2 vs arm 3), and the fix would be a retrain on guarded-train-v1, which costs GPU time.

**Open risks**
- The evaluator may itself be miscalibrated on author-style text. That is why the human validity gate must pass before any claim.
- Fresh documents may not be obtainable in sufficient number. Without them, no model claim can be made at all.

## Conditions that overturn this ADR

1. On fresh documents, the guarded arm beats the primary arm on the primary outcome by at least the minimum worthwhile effect, with the paired 95% CI excluding 0 → adopt guarded selection as the default.
2. The v3 + adapter arm is *worse* than base + v3 → retrain the adapter on repaired guarded-train-v1 rows. This needs GPU authorization.
3. Both v3 arms fail to beat base + existing prompt → the serializer hypothesis is wrong; return to the data diagnosis.
4. The human validity gate fails → no automated result counts. Fix the evaluator before anything else.
