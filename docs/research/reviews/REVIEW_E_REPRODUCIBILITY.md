# Review E: Reproducibility of guarded generation

Repo `C:\Users\Tommy\dev\AuthorshipShift`, branch `dev/constrained-generation`, HEAD `128772d`.
Scope: `src/authorship_shift/guarded/{backends,runlog,harness,verify}.py`, `provenance.py`, `lora_scaling.py`, `docs/REPRODUCIBILITY.md`, `pyproject.toml`, `research/lora/requirements.txt`. I compared against the earlier Experiment D and scale-sweep protocol artifacts, reading only their structure and key names.

Baseline: `python -m pytest -q -p no:cacheprovider tests/test_guarded_*.py` gives **106 passed**.
I wrote probes in `scratchpad/review_tmp/probe_e.py`. They only touch temp dirs. Each probe result below is labelled P1 to P13.

## Verdict

The answer is **no**. A guarded run cannot be reproduced from its run directory, even if "reproduce" only means re-deriving the same decisions from replay files.

- **What the manifest does well:** it binds a run directory to a set of digests, and the restart refusal logic is sound. Re-running replayed inputs into a fresh directory gives byte-identical `report.json` and unit records (P10).
- **Missing preimages:** the manifest stores digests without their preimages. The config, the backend identities and the verifier identities are not stored, only their digests.
- **Generation environment:** nothing about the generation environment is recorded.
- **Unverified chain:** the provenance chain from a replayed row back to verified weights is declarative only.
- **Silent divergence:** some decoding and loading settings are silently not applied, or silently differ from the earlier studies that this work builds on.

## Findings (severity-ranked)

### E1 — critical — `backends.py:310-313, 329-331, 354-355`
**Issue:** `HFLocalBackend` requires 5 decoding keys and passes only those 5 to `model.generate`. It accepts any other key in `identity.decoding` and silently ignores it (P4: `top_k`, `min_p`, `repetition_penalty` and `load_in_4bit` were all accepted).

Everything that is not passed falls back to `generation_config.json` in the snapshot. For Qwen3 that file sets its own `top_k` and other defaults. Quantization is also not expressible: the model loads with `torch_dtype="auto"` and no quantization config.

The scale-sweep generation that produced the adapter-strength result differed on several points:
- it loaded the base in 4-bit NF4 with bf16 compute;
- it passed `top_k`, `min_p` and `repetition_penalty` explicitly;
- it used `add_special_tokens=False`.

**Consequence:**
- A guarded arm whose identity says "lora @ 0.5" is a different model and sampler from the scale sweep's 0.5. A QLoRA adapter on a bf16 base differs from the same adapter on an NF4 base.
- The identity digest *claims* settings that were never applied. Two identities that differ only in an ignored key get different digests but identical behaviour, and the reverse also happens.
- Cross-study claims ("run LoRA at ~0.50-0.75", "byte-identical prompts to Experiments B-D", `prompting.py:4`) do not carry over.

**Fix:**
- Define a closed schema for decoding keys and reject unknown keys.
- Pass every sampling parameter explicitly, including `top_k`, `min_p` and `repetition_penalty`, and set `generation_config` to a fully specified `GenerationConfig` so nothing is inherited from the snapshot.
- Add explicit `quantization` (none / nf4 + compute dtype + double-quant), `torch_dtype` and `attn_implementation` fields to the identity, and apply them.
- Record the effective `model.generation_config.to_dict()` after loading.

**Status:** VERIFIED by probe (ignored keys accepted) and by reading the code (only 5 kwargs passed; no quantization config).

### E2 — critical — `harness.py:307-316`, `runlog.py:41-53`
**Issue:** the manifest records the commit, the dirty flag and the Python version. It records no runtime environment:
- versions of torch, transformers, peft, accelerate, bitsandbytes and tokenizers;
- CUDA and cuDNN versions, the driver, and the GPU model and count;
- the dtype and attention implementation in use.

`pyproject.toml` has `dependencies = []`. `research/lora/requirements.txt` uses floor pins (`transformers>=4.51.0`, `peft>=0.19.1`, with trl, datasets and accelerate unpinned). The project already knows how to do better: Experiment D has an environment manifest with exact pins, and the scale sweep has a `requirements-lock-a40-scale.txt` whose digest is in its generation manifest. The guarded harness regresses from that precedent.

**Consequence:**
- A restart under a different transformers or torch version is silently accepted, because the manifest matches. One run directory can then mix outputs from two library versions.
- Sampled decoding is not reproducible across library versions in any case (sampling kernels, chat-template rendering, the generation-config merge rules).

**Fix:** put an `environment` block in the manifest that resumes are refused on:
- the `importlib.metadata` versions of the ML stack;
- `torch.version.cuda`, `torch.backends.cudnn.version()` and `torch.cuda.get_device_name()`/count;
- the driver (`nvidia-smi`);
- the sha256 of the `pip freeze` output (or of a committed lock file).

Commit an exact lock file for the GPU host.

**Status:** VERIFIED (P9 manifest keys: `backends, code, config_sha256, data_digests, labels, results_kind, schema, units_sha256, verifiers`).

### E3 — high — `harness.py:307-321, 353-359`
**Issue:** the run directory holds `manifest.json`, `units/`, `events.jsonl` and `report.json` (P9). The manifest stores only:
- `config_sha256` but not the config itself;
- `backends: {name: sha256}` but not the identity dicts (model, revision, adapter digest, scale, serializer, decoding);
- `verifiers: {arm: [sha256]}` but not the verifier configs or the judge `ScorerRecord`.

This is worst for an injected `HFLocalBackend`: the config only says `{"type": "injected"}`, so its identity appears nowhere in plaintext. The units file path, the config path and the replay and judge file paths are not recorded either. `report.json` carries no `manifest_sha256`, so a copied-out report cannot be tied back to its manifest.

**Consequence:** you cannot tell from the run directory which model revision, adapter, scale or decoding produced the results. Recovering them means finding the right config file elsewhere and hoping it hashes to the same value. A run can be audited only if someone kept the preimages.

**Fix:**
- Write `config.json` (the canonical config) into the run dir.
- Store the full `BackendIdentity.to_dict()` and `VerifierIdentity` dicts in the manifest, keeping the digests alongside.
- Record the input file paths alongside their digests.
- Embed `manifest_sha256` in `report.json` and in every unit record.

**Status:** VERIFIED.

### E4 — high — `backends.py:197, 206`; no GPU-side producer exists
**Issue:** `ReplayBackend` requires `identity.kind == "replay"`, and each row's `backend_sha256` must equal the sha of that *replay* identity. `kind` is part of the digest. A row produced by the `HFLocalBackend` that actually checked the snapshot revision and adapter digest carries a `kind="hf_local"` identity, so its honest digest can never match. The host therefore has to stamp rows with the sha of a different identity than the one that generated them. The tests do exactly this: `write_replays` builds a replay-kind probe.

Nothing on the replay side re-verifies anything:
- the `model_revision` and `adapter_sha256` in a replay identity are plain declared strings;
- no generation manifest (environment, snapshot file digests, adapter config) is required or linked;
- no script in the repo produces guarded replay files; `harness.main` cannot build `hf_local` (`harness.py:179`).

**Consequence:** replay provenance proves that rows match a *declared* identity. It does not prove the rows came from the pinned weights. "Tie an output to the exact weights" is not achieved.

**Fix:**
- Bind each replay file to a host-side generation manifest that holds:
  - the hf_local identity dict and its sha;
  - the environment block (E2);
  - per-file digests of the snapshot (`*.safetensors`, `config.json`, `generation_config.json`, `tokenizer*`, `chat_template*`);
  - the digests of `adapter_model.safetensors` and `adapter_config.json`;
  - the generation script's sha and commit.
- Have the replay identity reference `source_identity_sha256` (the hf_local sha) and require it to match the generation manifest, instead of comparing against a replay-kind sha.
- Commit the generation entry point.

**Status:** VERIFIED (reading plus the test fixture pattern).

### E5 — high — `backends.py:201-207, 228-231`
**Issue:** strict provenance checks that each key is *present*, not that it is non-null. A row with `"backend_sha256": null, "prompt_sha256": null, "seed": null` passes `require_provenance=True`, and each later check is `not in (None, expected)`, so null passes it too.

**Consequence:** a replay file can carry no provenance at all and still be accepted in a `development` or `fresh_holdout` run.

**Fix:** in strict mode, require non-null values of the correct type (64-hex strings, int seed) and compare them with `!=`.

**Status:** VERIFIED (P3: null provenance accepted).

### E6 — high — `backends.py:302-307`, `lora_scaling.py:63-74`
**Issue:** the adapter digest covers `adapter_model.safetensors` only. `adapter_config.json` is not hashed, yet it defines:
- `lora_alpha` and `r`, which set the baseline `scaling` that `LoraScaler` multiplies;
- `use_rslora` and `use_dora`;
- `target_modules`;
- `base_model_name_or_path`.

`LoraScaler` semantics are "factor × alpha/r as loaded". The identity's `adapter_scale` is therefore relative to an unhashed value. The scale-sweep script did hash `adapter_config.json`, and re-checked both files after the run.

**Consequence:** doubling `lora_alpha` on disk doubles the effective residual under an identical identity (P4: accepted).

**Fix:**
- Hash both files into `adapter_sha256`, or add `adapter_config_sha256` to the identity.
- After `LoraScaler.apply`, record the effective scaling per layer (for example the min and max of `scaler.current()`) and the number of LoRA layers.
- Assert the adapter files are unchanged after generation.

**Status:** VERIFIED.

### E7 — high — `runlog.py:44-53`, `harness.py:310, 429`
**Issue:** `code_identity(repo=None)` runs `git` in the process cwd. It does not use the location of the imported `authorship_shift` package. The CLI always passes `repo=None`.
- From a cwd inside *another* git repo, the manifest records that repo's commit and clean flag (P6).
- From a non-repo cwd it records `unknown`/dirty, which fails closed for real runs; that part is fine.
- If the package is pip-installed non-editable on the GPU host, the imported code is not the work tree at all, but a clean cwd checkout would still be reported.

Separately, `--untracked-files=no` means a new untracked module that the run imports does not mark the tree dirty (P7).

**Consequence:** the manifest's commit can name code that did not run.

**Fix:**
- Resolve the repo from `Path(authorship_shift.__file__)`.
- Assert that `git rev-parse --show-toplevel` contains that file, and that the package was not installed from a wheel (check `direct_url.json` or that `__file__` is under the toplevel).
- Include untracked `*.py` under `src/` in the dirty check.
- Record the sha256 of the guarded module files themselves.

**Status:** VERIFIED (P6, P7). The GPU non-editable-install case is SUSPECTED.

### E8 — medium — `runlog.py:85-94`, `harness.py:310`
**Issue:** the restart semantics compare the whole manifest. Any new commit, and even a Python patch upgrade (`code.python`), makes a resume refuse with `differs in ['code']` (P8). In the other direction, a changed library environment is accepted (E2).

**Consequence:**
- For replay scoring, a full redo is cheap and the refusal is correct.
- For paid generation, a harmless hotfix (a logging fix, for example) mid-run forces a full regeneration in a new directory.
- The real threat to reproducibility (a library or driver change) passes unnoticed.

The direction of the strictness is inverted relative to cost.

**Fix:**
- Keep refusing by default.
- Add an explicit, recorded `--resume-across-commit <reason>` that appends an amendment (old commit, new commit, `git diff --stat` digest, timestamp) to the manifest and stamps the commit and environment into every unit record. Analysis can then partition by code version.
- Never allow resuming across an environment change.
- Drop `python` from the equality check or move it into the environment block (E2) deliberately.

**Status:** VERIFIED (refusal); the trade-off is a judgement.

### E9 — medium — `backends.py:161`
**Issue:** `derive_seed(root_seed, unit_id, backend.name, k)` is order-independent and stable across Python versions (sha256 over `json.dumps`, no hash salt). Batch order does not matter, because generation is batch-1 with `torch.manual_seed(seed)` immediately before each `generate`.

However, the seed is keyed on the backend **name**:
- `base`, `lora@0.5` and `lora@0.75` therefore draw *different* seeds for the same unit and sample;
- Experiment D and the scale sweep froze seeds "identical across all conditions/scales per unit", using a different rule as well;
- renaming a backend in the config changes every seed.

**Consequence:**
- Paired arm comparisons pick up sampling noise that the earlier studies deliberately removed.
- No guarded arm can regenerate the frozen D or scale-sweep outputs, even with v1 prompts.

**Fix:**
- Make seed sharing across backends a config choice that is recorded, with "shared per (unit, k)" as the default for comparisons.
- Offer the frozen D rule as a named seed algorithm.
- Record the algorithm name in the manifest.

**Status:** VERIFIED (reading; P5).

### E10 — medium — `backends.py:323-360`
**Issue:** CUDA nondeterminism is not addressed:
- there is no `torch.use_deterministic_algorithms(True)` and no `CUBLAS_WORKSPACE_CONFIG`;
- `device_map="auto"` can shard across GPUs;
- `attn_implementation` is not pinned (sdpa, eager and flash give different logits);
- dtype comes from `auto`.

`torch.manual_seed` does seed every CUDA device, so seeding itself is applied correctly. Even so, bf16 sampled decoding is not expected to be bit-identical across GPU models, drivers or library versions. The run also stores neither the raw output token ids nor the rendered chat string. It keeps only the stripped decoded text (`generate_candidates` strips it at line 172) and the sha of the *pre-template* user prompt.

**Consequence:**
- Exact bit-for-bit regeneration is not achievable in practice.
- A change to the chat template or tokenizer is invisible to `prompt_sha256`.
- `enable_thinking` is applied, but its effect on the rendered input is not attested.

**Fix:**
- Treat replay as the reproducibility mechanism: outputs are the artifact, and regeneration is statistical, not exact.
- Record `sha256(rendered_chat)`, `sha256(input_ids)`, `sha256(output_ids)` and the raw (unstripped) text sha per candidate.
- Pin `attn_implementation`, an explicit dtype and a single device.
- Set deterministic flags and record them.
- Run a same-host regeneration check on 2-3 units before the paid run.

**Status:** VERIFIED (reading); the cross-hardware nondeterminism is SUSPECTED (standard behaviour, not tested here).

### E11 — medium — `backends.py:295-298`
**Issue:** the revision check is `model_dir.name.startswith(identity.model_revision)`, and `model_revision` only has to be non-empty. A one-character revision `"d"` matched snapshot `deadbeef...` (P4). Snapshot *contents* are never verified, so a manually copied directory with the right name passes. `identity.model` is never checked against the loaded `config.json`.

**Consequence:** a weak pin, and a weaker one if the HF cache was populated by copying instead of by the hub.

**Fix:**
- Require a full 40-hex revision and an exact name match.
- Hash the snapshot's weight, tokenizer, config and generation-config files into a recorded `snapshot_files_sha256`.
- Check `_name_or_path` and `architectures`.

**Status:** VERIFIED.

### E12 — medium — `eval_contract_v2.py:204-206`, `verify.py:323`, `harness.py:188-197`
**Issue:**
- A replay judge whose `ScorerRecord` has `metadata_complete=False` skips validation. It was accepted in a `development` (non-synthetic) run with no label (P11).
- The judge identity uses `model_version` as declared, and nothing checks it against a provider-returned model id in the replay rows.
- `judge_item_id` (`verify.py:315`) hashes `unit_id`, `candidate_id` and text, but not the judge view. Editing a claim under the same `unit_id` leaves the item ids unchanged (P12). Stale judgments made against the old constraints would be accepted if the judge file digest is unchanged, for example when the units file was edited but the judge file was reused.

**Consequence:** judge provenance can be absent, and judgments can be silently stale relative to the constraints.

**Fix:**
- Refuse `metadata_complete=False` outside synthetic runs.
- Require each judgment row to carry `view_sha256 = canonical_json_sha256(judge_view(...))`, plus the provider's response model id, and check both.

**Status:** VERIFIED.

### E13 — medium — `backends.py:69-75`, `provenance.py:21-23`
**Issue:** `BackendIdentity.__eq__` and `.sha256()` disagree:
- `temperature: 1` equals `1.0` and `do_sample: 1` equals `True` under dataclass equality, but their digests differ (P1);
- the generation path checks equality (`backends.py:163`), the replay path checks the digest (`:206`) and the manifest stores the digest.

`canonical_json_sha256` is otherwise stable for finite floats: CPython uses shortest-repr floats and code-point key ordering, consistent across 3.x and across platforms. It does accept `NaN` and `Infinity`, emitted as non-standard JSON, for decoding values, and a non-Python verifier cannot reproduce those.

**Consequence:**
- The same config written as `1` on Windows and `1.0` by the host's generator gives different digests. The result is spurious `IdentityMismatch` or `RunConflict`.
- Equal identities can have different digests.

**Fix:**
- Normalise the identity at construction: floats for `temperature`, `top_p` and `adapter_scale`; ints for token counts; bools for flags.
- Compare by digest everywhere.
- Use `allow_nan=False` in `canonical_json_sha256`.

**Status:** VERIFIED.

### E14 — low — `harness.py:114-115, 155-158`
**Issue:**
- **Raw-byte digests vs line endings:** data-file digests are taken over raw bytes. This repo has `core.autocrlf=true` and no `.gitattributes`, and 181 tracked files are already LF in the index but CRLF in the working tree. Any units, replay or judge file that travels through git therefore digests differently on Windows and Linux. The private inputs are untracked and copied byte-for-byte today, so the current risk is limited.
- **In-memory units:** when units are passed in memory (`build(units=...)`), no file digest is recorded. `units_sha256` covers content, but the manifest does not say the units were not loaded from `units_path`.

**Consequence:** spurious cross-platform conflicts, and ambiguity about the source of the units.

**Fix:**
- Add `*.jsonl -text` to `.gitattributes`, or digest canonicalised content alongside the bytes.
- Record `units_source: "file"|"in_memory"`.

**Status:** VERIFIED (git config / ls-files); impact SUSPECTED.

### E15 — low — `runlog.py:137`, `harness.py:356-359`
**Issue:**
- `events.jsonl` carries wall-clock timestamps. That is fine for an ops log, and it is excluded from the report.
- `report.json` is deterministic (P10: byte-equal across two fresh runs). It does not embed the manifest digest, the code commit or the generation time, so it is not self-describing (see E3).
- Verifier `version` strings are hard-coded to `"1"` (`verify.py:198, 254`), so a logic change in `AnchorVerifier` is visible only through the commit.

**Fix:**
- Embed the manifest sha in the report.
- Bump the verifier versions on logic changes, or derive them from the module sha.

**Status:** VERIFIED.

## Answers to the specific questions

- **Bit-for-bit reproduction from the manifest:** no.
  - The manifest lacks preimages (E3) and the environment (E2).
  - Decoding and quantization are partly implicit (E1).
  - GPU sampling is not deterministic across hosts (E10).
  - Re-scoring from replay files *is* deterministic (P10).
- **Is `derive_seed` applied?** Yes. `torch.manual_seed(request.seed)` runs immediately before each batch-1 `generate` call (`backends.py:353`), which seeds all CUDA devices. Results do not depend on batch order. They do depend on the backend name (E9).
- **Float stability:** stable for finite values across CPython versions and platforms. NaN and Infinity are accepted, and int/float/bool aliasing breaks equality-versus-digest (E13).
- **Stability of identity digests:** stable given identical JSON types (UTF-8, `sort_keys`, compact separators).
- **The `repo=None` default:** wrong when run from another directory (E7).
- **Replay provenance:** not sufficient to tie an output to the exact weights (E4, E5, E6).
- **Restart after a commit:** refused, which is safe but costly for generation. A restart after a library change is accepted, which is unsafe (E8).

## Minimum manifest before any paid GPU run

Refuse to start unless every item is present, and refuse to resume if any of them changes.

- [ ] Full canonical config written into the run dir, plus `config_sha256`.
- [ ] Full `BackendIdentity` dict per backend (not only its sha), with:
  - [ ] a closed decoding schema: temperature, top_p, top_k, min_p, repetition_penalty, max_new_tokens, do_sample, enable_thinking and any others, all applied explicitly;
  - [ ] the effective `generation_config.to_dict()` after loading.
- [ ] Model: the full 40-hex revision, plus per-file sha256 of the snapshot (weights, `config.json`, `generation_config.json`, tokenizer files, chat template).
- [ ] Load settings: `torch_dtype`, quantization config (or explicitly none), `attn_implementation`, device map, and deterministic flags.
- [ ] Adapter: sha256 of `adapter_model.safetensors` **and** `adapter_config.json`; `adapter_scale`; the effective per-layer scaling summary after `LoraScaler.apply`; the LoRA layer count; a post-run check that the adapter files are unchanged.
- [ ] Environment: exact versions of python, torch, transformers, peft, accelerate, bitsandbytes and tokenizers; the CUDA and cuDNN versions, driver, GPU name and count; the sha of `pip freeze` or of a committed lock file.
- [ ] Code: the commit and dirty flag *of the imported package's repo* (untracked `src/**/*.py` included), the sha of the generation entry-point script, and the module shas of `guarded/*`.
- [ ] Seeds: `root_seed`, the seed-algorithm name, and whether seeds are shared across backends.
- [ ] Data: digests (bytes and canonical content) and source paths for the units, replay and judge files, plus `units_sha256`.
- [ ] Per-candidate: the sha of the pre-template prompt, the sha of the rendered chat string, the input-ids sha, the output-ids sha, the raw text sha, the seed, `new_tokens` and `hit_token_limit`.
- [ ] Judge: the full `ScorerRecord` with `metadata_complete=True`, the provider-reported model id per row, and a per-row `view_sha256`.
- [ ] Verifier identity dicts, with versions bumped on logic changes.
- [ ] The manifest sha embedded in `report.json` and in every unit record; and a same-host regeneration smoke check on 2-3 units, recorded before the full run.
