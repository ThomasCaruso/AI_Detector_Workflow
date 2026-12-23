# Experiment F launch procedure

This is the single procedure for running Experiment F. **Do not start step 3 without written authorization of a GPU budget.** Every step names who does it.
- **U** is you, the author and operator.
- **C** is code that anyone may run locally for free.
- **GPU** runs on the rented host.

Private paths sit under `research/lora/local_corpus/personal_style/`, abbreviated `PS/`, which is git-ignored.

## 0. Preconditions

These steps need no GPU and can happen in any order.

| # | Action | Who | Done when |
|---|---|---|---|
| 0.1 | Write fresh documents: ≥ 20 for stage 1, ≥ 43 in total. Each must be authentic, never shown to any model, and not a revision of a used document. | U | texts exist locally |
| 0.2 | For each document, fill in `PS/fresh_intake/attest/<id>.json` with the four booleans from `fresh_intake.ATTESTATION_KEYS` plus `attested_by` and `attested_on`. | U | file per document |
| 0.3 | `python PS/fresh_intake/intake_tool.py register <id> <path>` for each document. Exposed or duplicate texts are refused. | C | registry lists all of them |
| 0.4 | `intake_tool.py check`: every document must have ≤ 5% 8-gram overlap with earlier texts and no near-duplicates. | C | `"ok": true` |
| 0.5 | `intake_tool.py split` (every document → test), then `intake_tool.py skeleton <id>` for each. | C | empty plans exist |
| 0.6 | Write each plan's four layers (facts with anchors, claims, task, style), set `"status": "complete"` and `authored_by`. **Do not look at any model output for these documents.** | U | all plans complete |
| 0.7 | `intake_tool.py freeze`. Record the printed manifest sha256. | C | `frozen/manifest.json` |
| 0.8 | Decide the review queue `PS/data_quality_audit/review_queue.v1.json` (30 rows, 56 issues), **or** accept that judge validation lacks number-change items (see 0.9). | U | decisions entered, or explicitly deferred |
| 0.9 | Rebuild the judge-validation pairs (as `…pairs.v2.jsonl`) if 0.8 added rows. Confirm `kinds_below_minimum` is empty. **If it is not empty, A4 will fail closed on the host**; A1–A3 and A4c still run. | C | counts printed |
| 0.10 | ~~Score the 20-item historical human packet.~~ Superseded 2026-11-04: the historical packets are exhausted. The gate runs after generation on fresh outputs (`EXPERIMENT_F_HUMAN_REVIEW.md`); until it passes, every result is labelled `HUMAN_VALIDITY_GATE_PENDING`. | U | procedure frozen (v1.0) |
| 0.11 | Commit everything tracked. The tree must be clean, because preflight checks `code_clean`. Record the sha256 of `docs/research/EXPERIMENT_DESIGN.md` and of the three `configs/experiment_f/*.json` files in the run notes; this freezes protocol v1.0. | U | `git status` clean, digests recorded |

## 1. Prepare the run spec (local, free)

1. `cp configs/experiment_f/gpu_run.template.json PS/runs/expf-stage1.spec.json`.
2. Fill every `<…>` placeholder:
   - the units path and sha from 0.7;
   - the intake manifest path and sha;
   - the validation pairs path and sha;
   - host snapshot directories and adapter directory;
   - `out_dir`;
   - the package pins from the environment lock;
   - `hourly_rate_usd`, the live rate at rental time;
   - `budget_usd`, the authorized cap.
3. Do not change `generators`, `decoding`, `load`, `root_seed` or `judge`. Those are frozen by the design.
4. `python -m authorship_shift.guarded.runner estimate PS/runs/expf-stage1.spec.json`. Confirm the estimate is within the authorization.

## 2. Authorization (U)

Grant a budget **in writing** naming:
- the card;
- the provider, which must offer a single-tenant VM and an encrypted volume deleted at the end;
- the hourly rate;
- the cap.

Indicative rates (October 2026, to be checked at rental):
- L4 24 GB: about $0.44–0.49/h at RunPod and about $0.80/h at AWS;
- RTX 4090: about $0.34–0.89/h.

## 3. GPU session

1. Rent the authorized card. Attach an encrypted volume.
2. Clone the repository at the committed revision. Do not push from the host.
3. Copy only these to the host:
   - the spec;
   - `frozen/units.test.jsonl`;
   - `frozen/manifest.json`;
   - the judge-validation pairs;
   - the adapter directory.
   - **Do not copy references or any other private file.**
4. Install the locked packages: torch, transformers, peft, bitsandbytes, accelerate, tokenizers.
5. Download the weights at their pinned revisions only:
   ```
   huggingface-cli download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
   huggingface-cli download microsoft/phi-4 --revision 2db69c1c3e91a05d2c64a3185acfbaf36f744e25
   ```
   Record each weight file's sha256 in `model.weights_sha256`.
6. **Optional, in the same session:** run a throughput check on development units. Use a second spec with `partition: development`, units drawn from the training rows, and its own `out_dir`. It yields no comparison results; it replaces [E] rates with [M].
7. `python -m authorship_shift.guarded.runner preflight SPEC`. Every check must be `ok`. On failure, fix the cause and rerun; never skip.
8. `python -m authorship_shift.guarded.runner run SPEC`. The runner does these in order:
   - generates 5 outputs per unit;
   - validates the judge;
   - judges A4's candidates, but only if validation passed.

   If it stops, check `status.json` and `cost_ledger.json`:
   - **Crash or interruption:** rerun the same command. Completed rows are verified and skipped, and a torn last line is recovered.
   - **Budget stop:** a resume needs a new authorization, and a changed spec is refused for the same `out_dir`. Either extend the budget by a new spec with a **new** `out_dir`, or stop.
9. Copy `out_dir` back (generations, judge, `judge_validation.json`, `handoff.json`, `runner_manifest.json`, `cost_ledger.json`).
10. Check the digests against `handoff.json`.
11. Destroy the volume and the VM. Record the final cost from the provider's bill next to `cost_ledger.json`.

## 4. Selection and export (local, free)

1. Fill the harness config:
   ```
   python -m authorship_shift.guarded.runner harness-config SPEC configs/experiment_f/benchmark.template.json PS/runs/expf-stage1.harness.json
   ```
   Then set `evaluation_scorer_model` to the exact evaluator model id you will use.
2. Run the harness with `python -m authorship_shift.guarded.harness` on that config, with the run directory under `PS/`.
   - `harness.build` refuses an unvalidated judge.
   - If validation failed, remove arm A4 and the comparison `A4 − A3` from the filled config **before** running, and record this as a design-sanctioned omission (design §11, item 4).
3. `export_delivered` each arm (A1, A2, A3, A4, A4c) to `PS/runs/expf-stage1/delivered/<arm>.jsonl`.

## 5. Primary outcome (operator's evaluator; no GPU)

1. Build the scoring packet:
   ```
   python -m authorship_shift.guarded.scoring packet --units frozen/units.test.jsonl \
       --references frozen/references.test.jsonl --delivered A1=… A2=… A3=… A4=… A4c=… \
       --out PS/runs/expf-stage1/scoring --seed 20261104
   ```
2. Score each `prompts/<item>.prompt.md` in a **fresh** scorer context, in `packet.json` order. Use one call per item, and never batch items across arms.
   - Save the final message to a file.
   - Ingest it with `scoring ingest --packet … --item … --response … --scorer scorer.json`. The scorer record names the exact model and must record `temperature`.
   - Re-ask only invalid items. Every attempt is kept.
3. Do not open `scoring/sealed/` until every item is ingested.
4. Run the analysis:
   ```
   python -m authorship_shift.guarded.scoring analyze --packet … --units … \
       --analysis configs/experiment_f/analysis.json --stage stage1 --partition fresh_holdout \
       --human-validity-gate <pending|passed>
   ```
5. Human adjudication per design §8:
   - every judge–evaluator disagreement on A4;
   - every `undetermined` output;
   - a random stratified 20%.
6. Apply the stop/go table in design §9. Write the result note with its labels unchanged.

## 6. Never

- Run `exposed_holdout` units through the runner. The spec refuses that partition.
- Change a threshold, seed, decoding key or arm after seeing any output. Corrections go in a dated appendix to the design.
- Push, publish delivered texts, or paste private text into chat or a tracked file.
