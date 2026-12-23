# Review B: code correctness of `guarded/` at `128772d`

**Scope:** `src/authorship_shift/guarded/*`, at HEAD `128772d` on `dev/constrained-generation`.

**Method:** I read every module, the four test files, the fixtures and the frozen `eval_contract_v2.py`. I then wrote adversarial probes and ran them against an exact export of HEAD (`git archive 128772d`). The probes are in `scratchpad/review_tmp/probe1.py` and `probe2.py`; the snapshot is in `review_tmp/head/`. The guarded suite passes at HEAD: 106 passed.

**The working tree changed during the review.** While I was reviewing, the working-tree copies of `constraints.py` and `verify.py` changed (uncommitted). Something, probably another agent, added `_SQUOTE_RE`, `_name_parts`, possessive stripping and a Unicode `_fold` in `_present`. All findings and line numbers below are for HEAD `128772d`. Where the uncommitted diff touches a finding, I say so.

## Severity summary

| ID | Sev | Area | Status |
|---|---|---|---|
| B1 | **high** | Fallback treats a crashed or incomplete judge as "content-safe" | VERIFIED |
| B2 | **high** | `require_provenance` is satisfied by `null` provenance fields | VERIFIED |
| B3 | medium | The policy config can switch off the semantic gate, so lexical checks alone ACCEPT; no label | VERIFIED |
| B4 | medium | The judge item id does not bind the judged view, so a stale replayed judgment is reused after constraints change | VERIFIED |
| B5 | medium | Shared candidates are re-judged once per arm; a live judge makes arm differences include judge noise | VERIFIED |
| B6 | medium | `added_number` is a hard FAIL by default, which rejects faithful digit/word paraphrases and overrides the contract's "signal" semantics | VERIFIED |
| B7 | medium | Anchor extraction emits false anchors (precision violations) that hard-FAIL faithful candidates | VERIFIED |
| B8 | medium | A heuristic escalation is "resolved" by a judge that never saw it | VERIFIED |
| B9 | medium | A `unit_id` that is not identifier-safe crashes the run after generation; the LogLeak is raised inside the `except` and masks the real error | VERIFIED |
| B10 | medium | `ensure_private_dir` loops forever when the out dir is on a non-existent drive (Windows) | VERIFIED |
| B11 | medium | A test passes for the wrong reason (`test_changed_unit_under_the_same_id_is_refused_on_resume`); the missing-judge test hides B1 | VERIFIED |
| B12 | low-med | `from_dict` does no type validation: string `variants` are split into single characters; string booleans are accepted | VERIFIED |
| B13 | low-med | `semantic_judgment` PASS is not structurally restricted to a judge verifier | VERIFIED |
| B14 | low-med | The code identity defaults to the process cwd, not the code's repo | VERIFIED (by reading) |
| B15 | low | The reviser output is under-validated (duplicate candidate id, foreign `unit_id`) | VERIFIED |
| B16 | low | `build(units=…)` does not reject duplicate unit ids, so units are double-counted | VERIFIED |
| B17 | low | Exposed holdout: the per-arm status of every unit is in `events.jsonl` | VERIFIED |
| B18 | low | `evaluation_scorer_prompt_sha256` is not validated; a typo silently disables the instrument guard | VERIFIED |
| B19 | low | Identity hash canonicalisation: `1` vs `1.0` and `True` vs `1` compare equal but hash differently | VERIFIED |
| B20 | low | Replay coerces bad values: a `null` text becomes `"None"`; `"false"` becomes `hit_token_limit=True` | VERIFIED |
| B21 | low | `_SAFE_STR` uses `$`, which accepts a trailing newline | VERIFIED |
| B22 | low | Policy/config validation gaps: NaN `min_soft_gain`, unknown `soft_objective`, unvalidated `preference_order` | VERIFIED |
| B23 | low | Name anchors match case-insensitively, so "May" is satisfied by the modal verb "may" | VERIFIED |
| B24 | low | The HF revision pin is a directory-name prefix only | SUSPECTED (by reading) |

---

## B1: fallback returns never-judged or unresolved content as "content-safe" (HIGH, VERIFIED)

**Where:** `verify.py:107-111` (`content_safe`) and `policy.py:164-170`.

**Issue:** `content_safe` only looks for findings with `family == "semantic"`. Verifier failures are recorded with `family == "verifier"`: `verifier_error`, `judge_unavailable` and `judge_incomplete`. So `content_safe` ignores them, and a candidate whose judge crashed counts as content-safe. The fallback chain then returns it, with the note "returned content-safe output … NOT usable as-is".

`content_safe` is defined as the absence of negative evidence. It does not require positive semantic verification. A judge that leaves `added_name` neither confirmed nor dismissed still "resolves" the semantic family (`_judged_families`), so `content_safe` stays True.

**Reproduction** (`probe1.py` P1, P1b; harness check):
```
base=LOST_QUALIFICATION, judge raises TimeoutError, fallback_backends=("base",)
-> fallback "Over 6 weeks in Leeds, 40 volunteers proved that the approach works." | content_safe: True
   (oracle label: qualification_lost)
P1b: judge says semantic pass but leaves added_name ("Dr Patel") unresolved -> fallback chosen
   findings: added_name uncertain/semantic, judge_incomplete uncertain/verifier
Harness, judge down for every unit: guarded arm -> accepted 0, fallback 4, abstained 0
```

**Consequence:** This breaks the invariant "a fallback must be content-safe, else abstain". In the worst case, judge outage, every unit falls back to text whose meaning was never checked, and it is labelled content-safe. The existing test `test_missing_judgment_blocks_acceptance_and_is_counted` only asserts `accepted == 0`, so it hides this.

**Fix:**
- `content_safe` should return False whenever there is any unresolved `verifier`-family finding.
- When a judge is in the verifier set, `content_safe` should also require `semantic_verified`.
- A `judge_incomplete` finding should make the candidate not content-safe.
- Add tests for fallback with a judge that is down and with a judge that is incomplete.

## B2: replay provenance can be satisfied with `null` (HIGH, VERIFIED)

**Where:** `backends.py:203`, with `206`, `228` and `230`.

**Issue:** `require_provenance` only checks that each key is present (`k not in row`). The later identity, prompt and seed checks all accept `None` (`not in (None, …)`). A row with `"backend_sha256": null, "prompt_sha256": null, "seed": null` therefore passes strict mode and skips every provenance check.

**Reproduction** (P3):
```
ReplayBackend(ident, [{..., "backend_sha256": None, "prompt_sha256": None, "seed": None}], require_provenance=True)
-> accepted row with null provenance: Anything.
```

**Consequence:** For non-synthetic runs, the guarantee is that replay cannot attribute an output to a backend, prompt or seed it did not come from. A replay file written with nulls (for example by a generic exporter) defeats that guarantee silently.

**Fix:** In strict mode, require non-null values of the right type: a 64-hex `backend_sha256` and `prompt_sha256`, and an `int` (not `bool`) `seed`. Then make the checks in `generate` strict whenever `require_provenance` is set.

## B3: the semantic gate can be disabled from config and nothing is labelled (MEDIUM, VERIFIED)

**Where:** `harness.py:239-247`, `policy.py:41` and `policy.py:95`.

**Issue:** A JSON arm can set `"policy": {"require_semantic_judgment": false}` together with the lexical verifier set. `build()` accepts this, and lexical checks alone then ACCEPT a candidate, which the report counts as usable. No label marks the report. The module docstring only promises that this cannot happen "under the default policy", but the harness reports the result as a usable rate with no caveat.

**Reproduction** (`probe2.py` H2): the arm is lexical, every candidate is LOST_QUALIFICATION, and `require_semantic_judgment=false`.
```
accepted: 4 usable mean: 1.0 labels: ['SYNTHETIC - NOT MODEL PERFORMANCE']
```
At the policy level (P2) the result is `accepted True`.

**Consequence:** Without a judge, the reported usable rates are just lexical pass rates of semantically corrupt text.

**Fix:** Either refuse `require_semantic_judgment=false` in the harness, or allow it only with a label such as `LEXICAL_ACCEPTANCE - MEANING NOT VERIFIED` and suppress usable rates. Also refuse it when the verifier set contains no judge.

## B4: a judge item id does not bind what was judged (MEDIUM, VERIFIED)

**Where:** `verify.py:312-315` (`judge_item_id`) and `ReplayJudge`.

**Issue:** The item id is `hash(unit_id, candidate_id, text_sha256)`. The judge view also contains claims, anchors (as immutable details), `reference_text`, the instruction and the deterministic signals. None of these are in the id. Under the v1 and v2 serializers, anchors and `reference_text` are not in the prompt either, so changing them leaves both the replayed candidate and its replayed judgment valid.

**Reproduction** (P12): change `reference_text` and drop an anchor.
```
item id same: True   v1 prompt same: True   judge views differ: True
```

**Consequence:** After `units.jsonl` is edited, for example by reviewing or annotating anchors, a fresh run directory accepts judgments that were made against the old view. The run-dir manifest only prevents resuming into the old directory.

**Fix:** Include `canonical_json_sha256(view without item_id)` in the item id, or store a `view_sha256` with each recorded judgment and check it in `JudgeVerifier`.

## B5: arms re-judge shared candidates (MEDIUM, VERIFIED)

**Where:** `harness.py:341-343`, and `JudgeVerifier.verify`, which has no cache.

**Issue:** Candidates are shared across arms, but verification runs again for each arm. In the default test config there were 12 distinct candidates and 20 judge calls (H1).

**Consequence:** With a live, non-deterministic judge, the same candidate can be judged differently in different arms. The harness docstring says arm differences are "differences in verification and selection only, not sampling luck"; in practice they also include judge sampling noise, which biases paired comparisons. It also costs extra API spend.

**Fix:** Cache findings per `(candidate_id, text_sha256, verifier identity sha)` within a unit, or verify the pooled candidates once per verifier set and reuse the reports.

## B6: `added_number` is a hard FAIL by default (MEDIUM, VERIFIED)

**Where:** `verify.py:145` (default `added_number=Status.FAIL`) and `verify.py:172-174`.

**Issue:** The frozen contract calls `added_number` a heuristic signal that "must be confirmed by the matching judged failure or dismissed". The guarded verifier instead turns it into a hard FAIL that no judge dismissal can lift. The plan says "six weeks" and "forty volunteers"; the candidate writes "6 weeks" and "40 volunteers".

**Reproduction** (P9):
```
[('added_number', 'fail', ('40', '6'))]
```

**Consequence:** Faithful candidates are rejected. Other triggers include list numerals, years and ordinals. This is the same kind of precision problem the module warns about ("a false anchor turns a correct candidate into a hard failure").

**Fix:**
- Make UNCERTAIN the default, which resolves via the judge and `judge_incomplete`.
- Or, before failing, subtract numbers whose word form appears in the permitted text (using `number_words` in reverse).
- At minimum, document the deviation from the contract.

## B7: false anchors from extraction (MEDIUM, VERIFIED)

**Where:** `constraints.py:230` (`_QUOTE_RE`), `232-241` (`_NAME_RE` / `_NON_NAMES`) and `272` (number variants).

**Reproduction** (P5, P5b, at HEAD):
```
'"ok" means the reviewer accepted it, "no" means rejected' -> quote 'means the reviewer accepted it,'
'Participants were 40 adults'   -> name 'Participants'   (also 'However', any capitalised sentence opener)
"the essay is Nunez's"       -> name "Nunez's"     -> candidate "...by Nunez..." FAILs
'she called it "a total mess," then left' -> quote 'a total mess,'  (trailing comma required)
'items 1,2 were dropped'        -> number '1,2' with variant 'twelve'
'the author is O’Brien'         -> name 'Brien' (truncated)
'the agent is 007'              -> variant 'seven'
Faithful "Forty adults took part in the study." vs anchor 'Participants' -> anchor_present:A2 FAIL
```

**Issue:**
- `_QUOTE_RE` pairs the closing quote of one quotation with the opening quote of the next, capturing the text between them.
- Trailing punctuation inside a quotation stays part of the anchor.
- `_NON_NAMES` covers only a few sentence-initial words.
- The possessive is kept in the name.
- A digit list loses its commas and becomes a number word.

**Consequence:** Correct candidates hard-fail. With `anchor_review="unreviewed"` the default is still `unreviewed_missing=FAIL`.

**Fix:**
- Require that the opening quote is not preceded by a word character, and strip trailing `,.;:` from captures.
- Skip TitleCase words in clause-initial position. `added_detail._is_clause_initial` already exists for this.
- Strip possessives.
- Only produce number words for tokens without a separator.
- Consider defaulting `unreviewed_missing` to UNCERTAIN.

**Note:** The uncommitted diff addresses possessives and multi-name splitting. It does not fix the cross-quote capture, the trailing comma, sentence openers, `1,2`→`twelve` or `O’Brien`.

## B8: heuristic escalations are "resolved" by a judge that never saw them (MEDIUM, VERIFIED)

**Where:** `verify.py:78-97` (`_judged_families` / `unresolved`) and `verify.py:292-309` (`judge_view`).

**Issue:** `TaskFormHeuristicVerifier` escalates `meta_narration`, `plan_echo` and `voice_mismatch` "to the judge". `judge_view` only passes the contract's deterministic signals, so the judge is never told about these escalations. Even so, any `task_form_judgment` (PASS or FAIL) marks every task-form UNCERTAIN as resolved.

**Reproduction** (P15): with the text "The response closes on 6 weeks…", the judge sees `deterministic_signals: []` and `unresolved: []`, while the `meta_narration` finding is present.

**Consequence:** The escalation has no effect whenever a judge is present. Combined with B6, this means the system rejects aggressively on numbers but passes narration silently.

**Fix:** Pass the guarded-only escalations into the view, perhaps under a separate key so the frozen scorer schema is untouched. Resolve a finding only when the judge addressed that specific check, rather than resolving the whole family.

## B9: a unit id that is not identifier-safe crashes after generation, and the real error is masked (MEDIUM, VERIFIED)

**Where:** `harness.py:345` and `harness.py:352`, with `runlog.py:30`.

**Issue:** `build()` never checks that `unit_id` is identifier-safe. The decision log raises `LogLeak` inside the `try`. The `except` handler then logs `unit_error` with the same unsafe id and raises `LogLeak` again. Any id with a space, any non-ASCII character or more than 128 characters fails, for example `"pilot u0"` or `"Café#u0"`.

**Reproduction** (H5):
```
LogLeak | context: LogLeak | backend requests made: 3
```

**Consequence:** The run dies only after the GPU or API generation has been spent, and the original error is hidden.

**Fix:** Validate `unit_id` (and `document`, if it is ever logged) with `is_safe_identifier` in `build()` / `load_units`, or log `sha256_text(unit_id)[:16]`.

## B10: `ensure_private_dir` hangs on a non-existent drive (MEDIUM, VERIFIED)

**Where:** `harness.py:287-288`.

**Issue:** `while not probe.exists(): probe = probe.parent`. On Windows, `Path("Q:/").parent == Path("Q:/")`, so the loop never ends.

**Reproduction** (H11): `ensure_private_dir('Q:/nope/run')` triggered `subprocess.TimeoutExpired` after 20 s.

**Consequence:** A real run hangs forever on a mistyped `--out` path, for example an unmounted external drive.

**Fix:** Stop the loop when `probe.parent == probe` and raise a ConfigError.

## B11: tests that pass for the wrong reason, and gaps (MEDIUM, VERIFIED)

### `test_changed_unit_under_the_same_id_is_refused_on_resume`

**Where:** `tests/test_guarded_harness.py:151-157`.

**Issue:** The test passes `changed.sha256()` to `completed()`. The harness stores `input_sha = H(unit_sha, config_sha, data_digests)`, not the unit sha. Any unit sha differs from the stored value, so the test raises for an unchanged unit too. H7 shows `unchanged unit -> RunConflict`.

Through `run()`, the real protection is the manifest `units_sha256`, which raises `RunConflict` "belongs to a different run". So the per-unit input check is effectively unreachable via `run()` and is untested.

### `test_missing_judgment_blocks_acceptance_and_is_counted`

**Where:** `tests/test_guarded_harness.py:190`.

**Issue:** The test does not assert `fallback == 0`. The guarded arm returns 4 fallbacks of unjudged text (B1).

### Untested paths

- Fallback with a judge that is down or incomplete.
- Strict replay with null provenance.
- Two arms sharing a verifier set with a live judge.
- Unsafe unit ids.
- Out dir on a missing drive.
- A config with `require_semantic_judgment=false`.
- A stale replayed judgment after a unit edit.
- `from_dict` with wrongly typed fields.

## B12: `from_dict` does not validate types (LOW-MEDIUM, VERIFIED)

**Where:** `constraints.py:190` and `validate()`.

**Issue:**
- `"variants": "six"` becomes `('s','i','x')`. Anchor `6` is then "present" in "I think it went well." because the variant `i` matches the word `I` case-insensitively (P7: `anchor_present:A1 pass`).
- `"allow_lists": "false"` is kept as a truthy string, so lists are allowed.
- `"required": "no"` counts as required.
- An integer `anchor_id` raises `AttributeError` instead of `ConstraintError`.

**Fix:** Type-check every field: strings, a list of strings, real `bool`s and `int`s. Wrap the errors as `ConstraintError`.

## B13: a semantic PASS is accepted from any verifier (LOW-MEDIUM, VERIFIED)

**Where:** `verify.py:100-101` and `78-82`.

**Issue:** `semantic_verified` accepts any finding with `check=="semantic_judgment"` and status PASS, whatever its `verifier` or verifier identity kind. `run_verifiers` does not check that deterministic verifiers emit no PASS outside `anchor_present:*`.

**Reproduction** (P13): a "deterministic" verifier that emits `semantic_judgment` PASS gets LOST_QUALIFICATION **accepted**.

**Consequence:** The "lexical can't pass meaning" invariant holds only by convention.

**Fix:** In `run_verifiers`, refuse (that is, convert to `verifier_error`) any PASS from a verifier whose identity kind is not `judge`/`test_double`, unless it is `anchor_present:*`. Also tie `semantic_verified` and `_judged_families` to the judge identity rather than the string `"judge"`.

## B14: the code identity comes from the cwd repo (LOW-MEDIUM, VERIFIED by reading)

**Where:** `harness.py:310` and `harness.py:429`.

**Issue:** `main()` calls `run(bench, args.out)` without `repo`, so `code_identity(None)` runs git in the process cwd. Run from the data or private-corpus repo, the manifest records that repo's commit and dirty state as the "code".

**Fix:** Default `repo` to the package's own location, `Path(__file__).resolve().parents[3]`.

## B15: the reviser output is under-validated (LOW, VERIFIED)

**Where:** `policy.py:143-158`.

**Issue:** Only `parent_id` is checked. A revision may reuse an existing `candidate_id` and a foreign `unit_id`, and it keeps the parent's backend identity, seed and prompt sha, so the provenance claims the backend produced it.

**Reproduction** (P14): outcomes are `['base-s0','lora-s0','lora-s0']`, and the chosen candidate has `unit_id='other'`.

**Note:** The harness currently refuses revisions, which limits the impact.

**Fix:** Require a unique id and the same `unit_id`. Give revisions a distinct reviser identity.

## B16: duplicate units passed directly to `build` (LOW, VERIFIED)

**Where:** `harness.py:160`.

**Issue:** `load_units` checks for duplicate unit ids, but `build(units=…)` does not. The duplicate is skipped at run time, but `summarize` still counts it: H6 reports `units: 5` for 4 distinct units, and per-document rates are re-weighted.

**Fix:** Check id uniqueness in `build`.

## B17: the exposed holdout leaks per-arm outcomes in the event log (LOW, VERIFIED)

**Where:** `harness.py:345`.

**Issue:** The report suppresses rates on the exposed holdout, but `events.jsonl` logs the status of every (unit, arm). H9 recovers the full per-arm accepted/abstained/fallback counts from it, as do the unit records.

**Fix:** On the exposed holdout, omit `status`/`chosen` from decision events, or document that only `report.json` is suppressed.

## B18: the evaluation-scorer digest is not validated (LOW, VERIFIED)

**Where:** `harness.py:149`.

**Issue:** H4 builds successfully with `evaluation_scorer_prompt_sha256: "TODO"` and a judge whose prompt is the evaluation prompt; no label is added.

**Fix:** Require 64 lowercase hex characters.

## B19: hash canonicalisation of identities (LOW, VERIFIED)

**Where:** `backends.py:69-75`.

**Issue:** `adapter_scale` `1` vs `1.0` and `do_sample` `True` vs `1` compare equal (so `==` passes) but give different `sha256()` (P11).

**Consequence:** Replay rows can raise a spurious `IdentityMismatch`, and manifests can conflict spuriously. This fails safe.

**Fix:** Normalise in `validate`/`to_dict`: scale becomes `float`, and decoding values get their declared types.

## B20: replay coerces bad values (LOW, VERIFIED)

**Where:** `backends.py:232-235`.

**Issue:** A `"text": null` row becomes the candidate text `"None"`; a missing output is replaced by a string. `"hit_token_limit": "false"` becomes `True`. `new_tokens` is not validated.

**Fix:** Require `isinstance(text, str)`, a real `bool` and `int|None`.

## B21: `_SAFE_STR` accepts a trailing newline (LOW, VERIFIED)

**Where:** `runlog.py:30`.

**Issue:** `^…$` with `re.match` accepts `"abc\n"` (H8). This leaks no text, because `json.dumps` escapes it, but it is a regex flaw in a privacy guard.

**Fix:** Use `\Z` or `fullmatch`.

## B22: validation gaps in policy and config (LOW, VERIFIED)

**Where:** `policy.py:49-55`.

**Issue:**
- `min_soft_gain=nan` passes validation (P10). After that, `after - before < nan` is always False, so every revision "gains".
- `max_revisions` is not type-checked (`1.5` causes a TypeError in slicing).
- An unknown `soft_objective` such as `"style_compsite"` is accepted (H3) and silently turns selection into backend-preference order.
- `preference_order` names are not checked against the backends.

**Fix:** Use `math.isfinite`, `type(x) is int`, an allow-list of soft objectives, and a membership check.

## B23: case-insensitive name anchors (LOW, VERIFIED)

**Where:** `verify.py:186-188`.

**Issue:** The name anchor `May` is "present" in "Anyone may attend" (P6). PASS here only means "present", and the judge still runs, but the deterministic missing-name check is defeated.

**Note:** The uncommitted `_fold` keeps case folding and adds accent folding, so the same issue applies and becomes slightly wider: `Núñez` vs `Nunez` now matches.

**Fix:** For `kind == "name"`, match case-sensitively, or at least require the first letter to be uppercase.

## B24: a weak HF revision pin (LOW, SUSPECTED by reading)

**Where:** `backends.py:295`.

**Issue:** `model_dir.name.startswith(identity.model_revision)` accepts a one-character revision such as "b". It checks only the folder name, never the files.

**Fix:** Require a 40-hex revision and compare it for equality. Optionally hash `config.json` and the weight index.

---

## Checked and found sound

These invariants held under probing at HEAD:
- Identity and prompt mismatch rejection in `generate_candidates`.
- A replay row that is absent raises an error.
- A malformed or partial judge item, or a wrong item id, becomes `judge_unavailable`.
- A verifier exception becomes `verifier_error`, which blocks acceptance.
- Revisions are depth-1, and the `parent_id` check works.
- Hard gates come before soft ranking; `-inf` ranks candidates without a score last.
- Fallback is never `usable`.
- Unit-record restart and corruption detection work, and record paths are hashed, so they are safe on Windows.
- The `derive_seed` encoding is unambiguous.
- `ConstraintSet` round-trip hashing is stable.
- The v1/v2 prompts are byte-identical to `plan_serialization`.
