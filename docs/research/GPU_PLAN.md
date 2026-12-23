# GPU budget and plan

**Status: no GPU rental, training or paid API use is authorized.** This document only plans and costs the work. Each paid step below needs its own explicit authorization.

## Labels

- **[M]** measured. The source file is named. Private manifests sit under the git-ignored `research/lora/local_corpus/`.
- **[S]** vendor or model specification, checked directly where noted.
- **[E]** estimate, with the formula shown. Every [E] figure must be replaced by a measurement at the first GPU session.

## 1. Pinned inputs

| Item | Value | Source |
|---|---|---|
| Base model | `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, Apache-2.0 | [S] Hugging Face API, 2026-11-03 |
| Architecture | 36 layers, 32 query heads, 8 KV heads, head_dim 128, hidden 4096, vocab 151,936, untied embeddings, bf16 | [S] `config.json` at the pinned revision |
| Existing adapter | Experiment D QLoRA. Weights sha256 `e49a7833…`, `adapter_config.json` sha256 `97de1348…` | [M] scale-sweep generation manifest |
| Software lock (sweep) | torch 2.13.0+cu130, transformers 5.15.1, peft 0.20.0, bitsandbytes 0.50.1, accelerate 1.14.0 | [M] scale-sweep lock |
| Load | NF4 4-bit, bf16 compute, thinking disabled | [M] |

## 2. Measured figures

| Quantity | Value | Source |
|---|---|---|
| QLoRA training runtime, Experiment D (60 rows) | 107.7 s and 114.9 s (two runs) | [M] Experiment D training manifests, `train_runtime_s` |
| QLoRA training peak VRAM | 11,399 MiB and 11,549 MiB | [M] `peak_vram_mib` |
| GPU of record | NVIDIA A40, 46,068 MiB | [M] |
| Generated tokens per output (75 outputs) | mean 234, max 768 (the cap), total 17,548; 2 of 75 hit the cap | [M] `scale_raw_generation.json` |
| Generation wall-clock time | **not recorded** | no measurement exists; see [E] below |

## 3. Formulas

**Inference memory (NF4, batch b, context T tokens) [E]:**

```
weights   ≈ 2·V·d·2 B (embed + untied lm_head, bf16)  +  (P − 2·V·d)·~0.53 B (NF4 + quant constants)
          = 2·151936·4096·2  +  (8.19e9 − 1.245e9)·0.53   ≈ 2.49 GB + 3.68 GB ≈ 6.2 GB
KV cache  = 2 · L · H_kv · d_head · 2 B · T · b = 2·36·8·128·2 · T · b = 147,456 B per token per sequence
          (T = 1,500, b = 1 → 0.22 GB;  b = 8 → 1.8 GB)
adapter   ≈ < 0.2 GB;   CUDA context + allocator slack ≈ 1–2 GB
peak      ≈ 8–10 GB at b ≤ 8
```

Even a 16 GB card fits this. 24 GB is comfortable.

**Training memory:**
- [M] 11.4 GB peak for this QLoRA configuration.
- [E] A DPO step keeps a reference policy. With LoRA, the reference is the same base with the adapter disabled, so it costs no extra weights but roughly doubles the forward-pass activations. Estimate **≈ 14–18 GB**. A 24 GB card is the minimum to try; A40/L40S-class cards are safe.

**Generation time [E]:**

```
t_gen ≈ load_time + Σ_outputs (prefill + new_tokens / decode_rate) / batch_efficiency
```

- Decode is memory-bandwidth-bound. Every token reads all weights (≈ 6.2 GB):
  - the ceiling is decode_rate ≤ bandwidth / 6.2 GB;
  - bitsandbytes NF4 dequantisation through HF `generate` usually reaches only a small fraction of that ceiling.
- **Planning value: 15 tokens/s per sequence at batch 1 on an A40 [E].**
- Batching (b = 4–8) should raise throughput 2–5× [E], at the cost of more variance in padding and seeds. Seeds stay per sequence, so batching does not break reproducibility. It does change numerics slightly, so record the batch size in the manifest.

**Cost:**

```
cost = (t_setup + t_gen + t_train + t_buffer) [hours] × hourly_rate
```

- t_setup = environment install + weight download + verification. The previous session needed one stopped-and-resumed install [M]. Plan **0.5 h**.
- t_buffer = 25% of the rest.
- Hourly rates vary by provider and over time. Read the live rate at authorization time; never use a number from this document.

## 4. GPU choice: the A40 is not assumed

| GPU | VRAM [S] | Memory bandwidth [S] | Fits inference? | Fits QLoRA (11.4 GB)? | Fits DPO (est. 14–18 GB)? | Note |
|---|---|---|---|---|---|---|
| L4 | 24 GB | ~300 GB/s | yes | yes | marginal | Cheapest per hour, slowest decode. Good for step 1 if the rate is low. |
| A10 / A10G | 24 GB | ~600 GB/s | yes | yes | marginal | |
| RTX 4090 / 3090 (community clouds) | 24 GB | ~1,000 / ~940 GB/s | yes | yes | marginal | Fast decode per dollar. Check reliability and data-handling terms (private corpus). |
| A40 | 48 GB | ~700 GB/s | yes | yes | yes | The environment of record, so it minimizes numerical drift against earlier runs. |
| L40S | 48 GB | ~860 GB/s | yes | yes | yes | |
| A100 / H100 | 40–80 GB | 1.5–3.3 TB/s | yes | yes | yes | Overkill at this scale unless the hourly rate is close. |

**Selection rule:** choose the card that minimizes `hourly_rate × (t_setup + estimated hours)` among those that fit.
- Prefer the **A40 for any run whose outputs are compared with the earlier A40 outputs**. Different hardware and kernels change sampled tokens even with the same seed.
- For a fresh experiment in which every arm runs on the same card in one session, any card that fits is valid. All arms must share one card and one software lock.

**Privacy constraint on provider choice.** The prompts contain private plans. Use a provider with a single-tenant VM and an encrypted volume that is deleted at the end of the session. Peer-to-peer marketplaces are out unless the host's terms are acceptable to you.

## 5. Work by tier

### Tier 0: no GPU (can run now, free)

| Step | What | Could it change the architecture decision? |
|---|---|---|
| 0a | **Verifier calibration on author texts:** run the deterministic gates (`ec5ce2f` defaults) on all 75 author targets, train and exposed. Measure the delivery-block rate, which must be ≤ 5% (design §7.2). | **Yes.** If the gates block more than 5% of the author's own text, A4 cannot run as designed. This is the cheapest decisive experiment. |
| 0b | Repair plans for the 30 `repair_plan` rows (human), to a new versioned file. **QUEUED 2026-11-03:** the private review queue lists 30 rows and 56 issues, with no machine suggestions. It now waits on human decisions (`guarded/review_queue.py`). | Prerequisite for A5. It would also unblock judge validation (number_change items). |
| 0c | Write the **GPU-side replay producer**. It runs `HFLocalBackend` over a units file and writes replay rows with full provenance, including an input-ids digest (review E10). Test it with a tiny CPU model or a mock. **DONE 2026-11-03:** `guarded/runner.py` covers preflight, resumable generation, judge validation and judging, and the cost ledger. It has mock and fault-injection tests. | Prerequisite for tier 1. |
| 0d | Collect fresh documents and attestations, write and freeze plans, build the denylist. | **The blocker for every model claim.** |
| 0e | Freeze `EXPERIMENT_DESIGN.md`. **v1.0 final 2026-11-03.** Its digest is recorded at launch step 0.11. | |

### Tier 1: inference only (needs authorization and fresh documents)

**Step 1, stage-1 screen.** 20 fresh documents × 4 units = 80 units.
- Generations per unit: base-v1 ×1, base-v3 ×2, adapter-0.5-v3 ×2 = **5** (A4 and A4c reuse these). Total: **400 outputs**.
- Tokens: 400 × 234 ≈ **94k new tokens** [E, from the M mean].
- Time [E]:
  - at 15 tok/s with batch 1: ≈ 1.7 h;
  - with batch 4 at ≈ 2.5× throughput: ≈ 0.7 h;
  - plus two model loads (base, and base + adapter) ≈ 0.1 h.
- **Plan 1.5 h of GPU time, plus 0.5 h setup and 25% buffer, ≈ 2.5 h** [E].
- *Superseded 2026-11-03 by "Tier 1 estimate with the runner" below.* The judge was first costed here as ≈ 0.5–1 h. That was too low, because phi-4 (14.7B) decodes slower than an 8B model and must run validation first.

**Optional cheaper first GPU step: throughput and producer check.**
- Run on **synthetic or training-partition units** with `data_partition: development`. It yields no comparison results.
- Purpose: replace every [E] in this document with [M], and verify the producer, the manifest and the determinism of replay.
- **≈ 0.5–0.75 h** on the cheapest card that fits.
- Do this before step 1, in the same rental session if possible.

### Tier 1 estimate with the runner (2026-11-03) [E]

`python -m authorship_shift.guarded.runner estimate SPEC` computes these figures from the spec's labelled assumptions. They are:
- generation at 15 tok/s with a mean of 234 new tokens [M mean, E rate];
- phi-4 judging at 10 tok/s with 350 output tokens per call [E];
- 0.03 h per model load;
- 0.5 h setup;
- 25% buffer.

Judge validation is about 360 items (60 pairs; author text plus corruptions) and runs once per session before judging. The judge sees only A4's four candidates per unit.

| Scenario | Generations | Judge calls | Billed hours | L4 at $0.49/h | RTX 4090 at $0.89/h |
|---|---|---|---|---|---|
| Throughput check (8 development units) | 40 | 32 (+ validation) | 5.8 | ≈ $2.8 | ≈ $5.2 |
| **Stage 1** (20 docs × 4 units = 80) | 400 | 320 (+ validation) | **11.2** (gen 1.7, judge 6.6) | **≈ $5.5** | ≈ $10.0 |
| Stage 1, slow (8 tok/s gen, 5 tok/s judge) | 400 | 320 | 21.4 | ≈ $10.5 | ≈ $19.0 |
| Final (43 docs × 4 = 172 units, if run from scratch) | 860 | 688 | 18.2 | ≈ $8.9 | ≈ $16.2 |

**Memory.**
- Qwen3-8B NF4 ≈ 6.2 GB [M], plus the KV cache.
- phi-4 NF4 ≈ 9–12 GB [E].
- They run one after the other; the runner releases GPU memory between phases. A **24 GB card fits**, and the spec requires 20,000 MiB free.

**Cheapest suitable card: NVIDIA L4 24 GB** on a single-tenant (secure-cloud) instance. Indicative rates, checked 2026-11-03 and to be re-read at rental:
- RunPod L4 ≈ $0.44/h community, $0.49/h secure;
- AWS L4 ≈ $0.80/h;
- RTX 4090 ≈ $0.34–0.89/h depending on provider.

Community or peer hosts are excluded on privacy grounds (§4). The A40 is needed only to compare against the earlier A40 outputs, which Experiment F does not do.

Sources:
- https://www.hostinger.com/tutorials/?p=158956
- https://computeprices.com/providers/runpod/gpus/rtx4090
- https://dev.to/jovan_chan_9500711396d4e6/cloud-gpu-pricing-compared-runpod-vs-vastai-vs-lambda-labs-2026-35bn

The budget is enforced by the runner. `budget_usd` in the spec stops the run before a phase whose estimate would exceed it (`BudgetExhausted`).

### Tier 2: adapter training (conditional; separate authorization)

**Retrain on repaired guarded-train-v1 rows.** Triggered only by design §9 (P2 negative).
- Training [M]: about 2 min per run on an A40, at 11.4 GB.
- A 3-seed retrain with a scale re-check on development data: training ≈ 0.1 h plus evaluation generation ≈ 0.5 h.
- **Plan about 1.5 h including setup** [E].

### Tier 3: preference optimization (conditional; separate authorization)

**DITTO-style DPO on fidelity-gated pairs from repaired rows.** Triggered only by design §9.

Shape: K iterations (≤ 4; DITTO's gains plateau at about 4 [PRIOR]) × (sample m candidates for each of R rows → gate → pairs → DPO epoch).

```
t ≈ K · [ R·m·234 / decode_rate  +  t_dpo ]
  with R = 59 admitted+repaired rows, m = 4, decode 15 tok/s (batch 1):  ≈ K · (0.85 h + t_dpo)
  t_dpo [E] ≈ 2–3× the measured SFT step (reference forward + pair) ≈ 4–6 min
→ K = 4: ≈ 3.5–4 h at batch 1, ≈ 1.5–2 h batched; plus evaluation on fresh documents (tier 1 cost again)
```

- Memory: ≈ 14–18 GB [E]. A 48 GB card is safe.
- This is the most expensive tier and the one with the weakest evidence for our task (`RESEARCH_DECISION_MATRIX.md`). It runs last, if at all.

### Tier 0a result (run 2026-11-03, no GPU) [M]

The gates were run on all 75 author targets (60 train, 15 exposed holdout), each checked against its own guarded-train-v1 plan. The script and per-row output are private: `research/lora/local_corpus/personal_style/data_quality_audit/calibrate_gates_on_author_texts.py`. This is not a model comparison; no model output was read.

| Gate configuration | Author texts blocked from delivery | Escalated to the judge |
|---|---|---|
| `ec5ce2f` defaults (`plan_echo` run ≥ 8 tokens, not judge-resolvable) | **14/75 (18.7%)**, all from `plan_echo` | 19/75 |
| `echo_run` = 12 (new default) | **1/75 (1.3%)** | 19/75 (added name 12, added number 7, missing terminal punctuation 1) |

- **Finding.** At the committed default, the guarded arm would have withheld about 1 in 5 of the author's own texts. That fails the ≤ 5% bar in design §7.2. The cause: the plans were extracted from these texts, so shared runs of 8–11 tokens are ordinary authorship, not echo. The default was raised to 12. Anchor checks block nothing: 0 missing anchors.
- **Caveat.** The threshold is calibrated in-sample. The fresh-document check re-tests it out of sample.
- **Remaining load.** 25% of author texts still need a judge ruling, on added names or numbers. A4's delivery rate therefore depends on the judge not over-rejecting these. Judge false rejection on author texts must be measured once a judge is available. A local judge needs no paid API.

## 6. Order

1. **Tier 0a now.** It is free and could rule out the guarded arm.
2. Tiers 0b–0e. Tier 0d (fresh documents) is the gating item.
3. One GPU session, after authorization: the throughput/producer check, then the step 1 screen.
4. Decide using design §9. Tiers 2 and 3 run only if the rules say so, each after its own authorization.

## 7. Minimum manifest for any GPU session

This comes from review E's checklist, and the harness enforces most of it.
- Model revision and snapshot directory name.
- Adapter weights and config digests.
- Every decoding key, quantization and compute dtype.
- torch, transformers, peft, bitsandbytes, accelerate and tokenizers versions.
- CUDA and driver versions, and the GPU model.
- Batch size.
- Seeds per output.
- Prompt sha and input-ids sha per output.
- Code commit with a clean tracked tree.
- Units-file sha and partition.
- Wall-clock time per stage, so later plans can cite [M] instead of [E].
