# Critical reviews of the guarded architecture: index and fix status

Five reviews were run separately. Each reviewer was told to find defects, not to confirm the design.

| Review | Scope | Report |
|---|---|---|
| A | ML methodology: can this architecture fix the fidelity/style tradeoff? | [REVIEW_A_ML_METHODOLOGY.md](REVIEW_A_ML_METHODOLOGY.md) |
| B | Code correctness | [REVIEW_B_CODE_CORRECTNESS.md](REVIEW_B_CODE_CORRECTNESS.md) |
| C | Evaluation validity | [REVIEW_C_EVALUATION_VALIDITY.md](REVIEW_C_EVALUATION_VALIDITY.md) |
| D | Privacy and leakage | [REVIEW_D_PRIVACY_LEAKAGE.md](REVIEW_D_PRIVACY_LEAKAGE.md) |
| E | Reproducibility | [REVIEW_E_REPRODUCIBILITY.md](REVIEW_E_REPRODUCIBILITY.md) |

How the reviews were run:
- Reviews A, B, C and E were run by separate agents against commits `d4bafcb`/`128772d`.
- Review D was redone inline after its agent hit a rate limit.
- Before these reports were copied here, they were scanned for corpus-derived content. One name in review B was replaced with an invented one.

Line numbers in the reports refer to the commit each one reviewed.

## Fix status

Statuses refer to commits `ec5ce2f` and `348a5b3`. "Open" means not fixed in code. Each open item has a reason.

### Critical

| ID | Finding | Status |
|---|---|---|
| A1 / C1 | The only outcome is the selector's own verdict. | **Fixed.** Renamed to `policy_accept_rate` and labelled in every comparison. `export_delivered()` writes what each arm delivers so the frozen evaluator can score it; abstention is delivered as empty text. The experiment's primary outcome is the evaluator's score, not the policy's (`EXPERIMENT_DESIGN.md`). |
| A2 / C2 | Selection judge equals the evaluator. | **Fixed in code.** The evaluation digest must be sha256; `evaluation_scorer_model` refuses a judge on the same model even when the prompt differs; incomplete scorer metadata is refused in real runs. The design requires a judge from a different model family. |
| A3 | The judge saw gold `reference_text`. | **Fixed.** Withheld by default; the flag is part of the verifier identity. |
| E1 | Implicit decoding and quantization settings. | **Fixed.** Closed decoding schema with every key passed to `generate`; explicit NF4/dtype load. |
| E2 | No environment versions in the manifest. | **Fixed.** `environment_versions()` is recorded in the manifest. |

### High

| ID | Finding | Status |
|---|---|---|
| A4 | Hard gates fail the author's own texts (20/60 train, 6/15 holdout). | **Mitigated.** Missing-anchor and added-number findings now escalate to the judge instead of failing. The remaining gate rate on author texts must be measured before use (experiment step 0). |
| A5 / B8 | Heuristic flags were waived by a judge that never saw them. | **Fixed.** `judge_resolvable=False`. |
| A6 / B1 | An unjudged fallback was delivered. | **Fixed.** `content_safe` requires an affirmative judge pass. |
| A7 | Ranking by style rebuilt the tradeoff. | **Fixed.** Ranking is lexicographic, fidelity first. |
| A8 | The v3 prompt conflicts with the adapter, data and plans. | **Open by design.** This is the question the experiment answers (arms 2 and 3). Not fixable without data. |
| A9 / C5 | No fresh holdout. | **Open, material blocker.** All 33 accepted documents are used (25 train, 8 exposed). New documents are needed (`EXPERIMENT_DESIGN.md` §3). |
| C3 / B5 | Shared candidates re-judged per arm. | **Fixed.** Run-level verdict cache. |
| C4 / A10 | Unequal compute between arms. | **Fixed in reporting** (`candidates_per_unit`). The design adds compute-matched arms. |
| C6 | Statistics too weak at 8 documents. | **Fixed in code.** Only declared comparisons are tested, two-sided, with win/loss/tie counts. The design sets N from a power calculation. |
| E3 | Run not re-buildable from its artefacts. | **Fixed.** `run_config.json` is written and the manifest digest is stored in the report. |
| E4 | No honest digest for GPU-produced replay rows. | **Fixed.** Replay accepts the hf_local identity digest of the same configuration. |
| E5, E6 | Replay field types; adapter config not pinned. | **Fixed.** |
| E7 / B14 | Code identity read from the caller's working directory. | **Fixed.** Read from the package repository. |

### Medium

| ID | Finding | Status |
|---|---|---|
| B2, B4, B6, B13, B19, B20, B22, B23, B24 | | **Fixed.** |
| B3 / C7 | A purely lexical arm was not labelled. | **Fixed.** `LEXICAL_ONLY_ACCEPTANCE:<arms>` label. |
| B7 | False anchors from extraction. | **Mostly fixed** (quoted titles, possessives, "X and Y" lists, case). Open, low impact: trailing-comma spans; "1,2" given a thousands variant; O'Brien-style names. |
| B9 | An unsafe unit id masked the real error. | **Fixed.** Unit ids are validated at `build()`. |
| B10 | Infinite loop on a missing drive. | **Fixed.** |
| B11 | Tests passing for the wrong reason. | **Fixed.** Both tests rewritten; the listed gaps are now covered. |
| B12 | `from_dict` did no type checks. | **Fixed.** |
| C8 | Coverage and selective risk not reported. | **Partly fixed.** Accepted/fallback/abstained counts are reported. Selective risk needs the evaluator's scores (design §6). |
| C9 | Per-item vs batched judging administration. | **Design.** Per-item calls, randomized order, no cross-arm batching (§8). |
| C10 | Contamination. | **Design.** Document denylist and n-gram audit (§3). |
| C11 | Human validity gate not enforced. | **Fixed.** `HUMAN_VALIDITY_GATE_PENDING` label until the config says `passed`. |
| E8 | Resume across commits. | **By design.** The commit is in the manifest, so a new commit yields a different manifest and the resume is refused. Documented. |
| E9 | Independent seeds across backends. | **Fixed.** Common random numbers. |
| E10 | Tokenized prompt (input ids) not digested. | **Open.** Belongs in the GPU-side producer, which is not written yet (`GPU_PLAN.md` §5). |
| E11, E12, E13 | | **Fixed.** |

### Low

| ID | Finding | Status |
|---|---|---|
| E14 | CRLF/LF digests. | **Partly fixed.** `units_source` recorded. Private inputs are untracked and copied byte-for-byte. Open: no `.gitattributes`. |
| E15 | Report not self-describing; verifier versions fixed at "1". | **Fixed.** |
| B15–B18, B21 | | **Fixed.** |
| A11–A14 | | **Addressed in the design** (false-rejection measurement on author texts; ARR only against the scale frontier; voice/artifact now serialized by guarded-train-v1; efficacy is not claimed from tests). |
| A15 | Corpus names in comments and tests. | **Fixed at HEAD.** Earlier local commits still contain them; squash before any push (D2). |

### Privacy (D)

| ID | Status |
|---|---|
| D1 | Private document ids in a doc on a **pushed** branch. **Needs your decision**; see the report. |
| D2 | Squash the branch before any push. |
| D3–D6 | Fixed. |
| D7–D10 | Accepted with rules. |
