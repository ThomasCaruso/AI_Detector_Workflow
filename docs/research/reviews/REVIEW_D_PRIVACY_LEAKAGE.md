# Review D: privacy and leakage (branch `dev/constrained-generation`, commit `ec5ce2f`)

Reviewer stance: adversarial. Question: can private corpus material (author texts, plans, source
documents, document identities) leave the machine through the code, the logs, the run artefacts,
the documentation, or git?

The delegated review agent stopped on a rate limit before it wrote a report. This review was redone
inline, with scans that print only counts and file names. No corpus text is quoted below.

## How this was checked

- **Tracked-file scan.** `scratchpad/leakscan.py` builds three indicator sets from the private Experiment D rows (60 train + 15 holdout):
  - multi-word proper-name runs from the targets;
  - all 8-grams of the targets;
  - distinctive `source_id`s (two or more hyphens).

  It then scans every tracked text file at `HEAD`, `origin/main` and `origin/eval/competition-iteration-1` with `git show`, never the working tree.
- **Review-report scan.** The scratch review reports (A, B, C, E) and the research notes were scanned for target names, document ids and target 6-grams before they were copied into `docs/research/reviews/`.
- **Code read.** Every write path in `guarded/` (event log, unit records, report, run config, export) and every exception message that interpolates a value were read.
- **Remote state.** Remote state was read with `git branch -vv` and `git branch -r --contains`. Nothing was fetched or pushed.

## Findings

| ID | Severity | Where | Issue | Consequence | Fix / status |
|---|---|---|---|---|---|
| D1 | **high** (already public) | `research/lora/PERSONAL_STYLE_EXPERIMENT_B_RESULT.md:156`, on the **pushed** branch `origin/eval/competition-iteration-1` | Three private document ids are listed by name. One is the title of a public work the author wrote about; two reveal assignment topics. | A reader of the public repo learns which coursework documents are in the private corpus. This is metadata, not text, but it identifies the author's work. | **Not fixed. Needs your decision.** Removing it from public history needs a history rewrite and a force push, and neither is authorized. Options: (a) accept, since it is metadata only; (b) open a follow-up commit that replaces the ids with opaque hashes (stops further spread, but history keeps them); (c) rewrite history and force-push (this invalidates the frozen-commit references). I recommend (b) plus an id-hashing rule for future docs. |
| D2 | medium (local only) | Commits `d4bafcb`, `128772d` on the **unpushed** branch `dev/constrained-generation` | Test fixtures and code comments carried names and one phrase taken from the corpus: cited authors, a source title and a quoted phrase. They were scrubbed in `ec5ce2f`, but the earlier commits still contain them. | If the branch is pushed as is, its history exposes them. | Scrubbed at HEAD. **Before any push, squash the branch** (or rewrite those two commits) so the history never contains them. A push is not authorized now; this is a pre-push gate. |
| D3 | fixed | `verify.py` `judge_view` | The selection judge received `reference_text`, the author's own text. The judge may be a remote API. | Private author text was sent to a third-party service on every judged candidate. It also caused oracle reranking (review A3). | `ec5ce2f`: `reference_text` is withheld unless `include_reference=True`, and that flag enters the verifier identity digest. |
| D4 | fixed | `harness.export_delivered` (new) | The delivered-output file contains candidate text. | If written in the work tree, it can be committed. | `ec5ce2f`: the destination is checked with `ensure_private_dir`, so a non-ignored path raises. Covered by a test. |
| D5 | fixed | `harness.run`, events log | On the exposed holdout the event log recorded per-arm status and chosen candidate per unit. | Suppressing rates in `report.json` was cosmetic, because rates could be rebuilt from `events.jsonl` (review B17). This is result leakage, not text leakage. | `ec5ce2f`: decision events carry only unit and arm on an exposed holdout. Covered by a test. |
| D6 | fixed | `runlog._SAFE_STR` | `re.match` with `$` accepted a trailing newline, so the identifier gate admitted multi-line values (review B21). | A value ending in a newline could split a log line, and a crafted unit id could inject a fake event. | `ec5ce2f`: `fullmatch`. Unit and document ids are validated at `build()`, so an unsafe id can no longer make the error handler raise `LogLeak` and mask the real error. |
| D7 | low | `harness.ensure_private_dir` | The guard relies on `git check-ignore`. If git is missing, or the directory is outside any work tree, it allows the write. | Outside a work tree nothing can be committed by git, which is acceptable. A sync folder (OneDrive/Dropbox) is not detected. | Accepted. Documented in the GPU plan: run directories go under `research/lora/local_corpus/…`, which is ignored and is not a synced folder on this machine. |
| D8 | low | `constraints.ConstraintSet.from_dict` → `ConstraintError(f"malformed constraint set: {exc}")` | A `TypeError` message names the field, not the value. | No text leaks today. A future validator that interpolates `value` would leak it into tracebacks and CI logs. | Accepted. Rule added to the readiness report: exception messages may interpolate ids, keys and kinds only. |
| D9 | low | `tests/test_personal_extraction.py` (tracked, also on the pushed branch) | One 8-gram matches a private target. It is a generic assignment opener ("the community … choosing to research is"). | Not identifying. | No action. |
| D10 | info | Private audit (`research/lora/local_corpus/personal_style/data_quality_audit/`) | `audit_items.json` and the converted `guarded-train-v1` file contain plan text and targets. | — | The directory is git-ignored (verified with `git check-ignore`). Only aggregate counts appear in `docs/research/TRAINING_DATA_QUALITY.md`. |

## What the scans found (counts only)

| Ref | Files with target name runs | Files with target 8-grams | Files with distinctive doc ids |
|---|---|---|---|
| `HEAD` (`ec5ce2f`) | 0 | 1 (D9) | 1 (D1) |
| `origin/main` | 0 | 0 | 0 |
| `origin/eval/competition-iteration-1` | 0 | 1 (D9) | 1 (D1) |

The review reports copied into `docs/research/reviews/` contained one corpus-derived name, in review B. It was replaced with an invented name before the copy.

**Scan limits.**
- The indicators come from the Experiment D rows only. Extracted source documents and generated outputs were not used as indicators.
- Names were matched only as multi-word runs, so a single surname elsewhere would be missed.
- The scan is a screen, not a proof of absence.

## Rules carried forward

1. Docs use opaque document ids, not filename-derived slugs.
2. No corpus-derived token appears in code, tests or comments. Fixtures are invented.
3. The selection judge never receives `reference_text` by default.
4. Any file holding candidate or plan text is written through `ensure_private_dir`.
5. Before any push of `dev/constrained-generation`: squash the branch (D2), then rerun `leakscan.py` against the branch tip.
