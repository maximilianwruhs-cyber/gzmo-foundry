# Frozen-Weight Compressed KV-Cache Sidecars (`CKV-002`): 26.8x–39.1x KV VRAM Compression + Aligned-Q STE Codebook Refinement

> **Scope:** All metrics below are scoped to their exact hardware/test surface (GPU kernel parity, CPU calibration fixtures, and live `sm_120` native `llama.cpp` `fattn.cu` WikiText-2 perplexity on `GZ-Qwen3.5-9B`). Long-context `16K` RULER retrieval and native `Dory2.0-4B` branch merge are the next milestones and are not claimed here.

---

## Why We Built This

Hybrid architectures (combining linear-attention / SSM / sliding-window blocks with a small number of global full-attention layers) already cut memory dramatically — yet at `32K–256K` context or high concurrency (`16–32` simultaneous slots), the remaining full-attention KV cache still dominates VRAM on a single `16 GiB` GPU.

**`CKV-002`** is an **inference-only, frozen-weight compressed KV-cache sidecar** designed for hybrid models (`Dory2.0-4B`, `GZ-Qwen3.5-9B`, `GZ-Nemotron-Bolt-E4B`):

- **100% frozen base weights:** `.gguf` and PyTorch checkpoints are never modified. All calibration state lives in a compact external `.ckv` sidecar (`<= 16 MiB` binary `CKV2` C++ loader cap; `<= 32 MiB` Python cache).
- **Opt-in at runtime:** Enabled only when explicitly passed at serve time; standard upstream serving is untouched.
- **Hybrid-aware:** Compresses **only** the declared global full-attention layers, leaving linear-attention / SSM / sliding-window / MTP states native and exact.
- **Exact hot tokens + compressed cold store:** Keeps the attention-sink prefix (`4` tokens) and recent sliding window (`136` tokens) in full precision, while compressing older ("cold") tokens via per-KV-head orthogonal rotation (OPQ) + multi-stage residual vector quantization (RVQ, 1–3 stages, beam-4 joint encoding on stages 0–1 + greedy stage-2 residual).
- **Speculative-decoding safe:** Supports exact per-slot rollback for rejected draft tokens without corrupting committed KV state.

---

## What Is Verified Today

### 1. Cross-GPU CUDA Decode Parity & VRAM Compression (`sm_75` Tesla T4 & `sm_120` RTX 5070 Ti)
- **Numerical parity:** Exact match between reference and CUDA decode (`max_abs_err <= 3.73e-08`, `cos = 1.00000000`).
- **Total per-layer KV VRAM reduction at `128K` context (incl. exact hot window):** **`26.8x–39.1x`** across the three target hybrid geometries (`26.84x` `Dory2.0-4B`, `39.14x` `GZ-Qwen3.5-9B` & `GZ-Nemotron-Bolt-E4B`).
- **Decode speedup over naive FP16 baseline (Tesla T4, `4K–128K` sweep):** **`3.47x–6.93x`**.

### 2. Opt-In Aligned-Q Causal STE Codebook Refinement (CPU Calibration Path)
Standard RVQ calibration fits K and V codebooks with unweighted reconstruction MSE (ignoring how queries actually attend). We added an opt-in **frozen-model Straight-Through Estimator (STE) refinement pass** to the binary `CKV2` sidecar calibrator:

- **Strict query alignment (never K-for-Q):** Accepts an optional aligned post-RoPE query archive bound to the exact K/V dump via SHA-256 (`ckvd_sha256` + per-layer `q_<layer_id>`). Rejects missing, mismatched, truncated, or non-finite queries fail-fast.
- **Rotated-space causal objective:** Rotates queries by each KV head's learned orthogonal `Rk` (preserving exact GQA `Q K^T` logits) and optimizes K/V codebooks with Adam + cosine LR to minimize **layer-local causal attention KL divergence + normalized attention-output MSE**, retaining the best finite codebooks.
- **Deterministic CPU verification:** On a deterministic synthetic multi-head GQA fixture (`64` tokens, `4` Q heads / `2` KV heads, `D=16`, `C=4`, `kg=vg=4`, `3` STE steps), independently reloading the exported FP16 `CKV2` sidecar confirmed every stage updated and reduced decoded causal attention KL + normalized output MSE:

| RVQ Stages | Updated K / V FP16 Entries | Reloaded Causal KL + Norm MSE (`steps=0 → 3`) |
| --- | ---: | --- |
| 1-stage | `128 / 128` | `2.8101 → 2.7485` |
| 2-stage | `256 / 256` | `1.8722 → 1.7788` |
| 3-stage (default) | `384 / 384` | `1.5211 → 1.3740` |

- Byte-for-byte deterministic across repeated runs, Q-sensitive (perturbing only Q changes exported `kb`/`vb` while leaving `Rk`/`Rv` bit-identical), and backward-compatible with `steps=0` legacy calibration.

### 3. Live Real-Model `llama.cpp` `fattn.cu` GPU Perplexity (`GZ-Qwen3.5-9B`, `sm_120` RTX 5070 Ti)
Calibrated on a zero-leakage public corpus (`calib_public_v1.txt`: `292` paragraphs, `0` 13-gram overlaps across `12` eval files / `482,588` unique 13-grams) and evaluated end-to-end on `wikitext-2-raw/wiki.test.raw` with `llama-perplexity` (`CUDA ARCHS = 1200`, `-fa on`, `--ckv-artifact`):

| Context / Chunks | KV Mode / Sidecar (`GZ-Qwen3.5-9B-Phase2Tier2OPD`) | WikiText-2 PPL | Delta vs. FP16 | Live `fattn.cu` GPU Dispatches |
| --- | --- | ---: | ---: | ---: |
| `n_ctx=1024` (`4` chunks) | `FP16` baseline | **`7.8183 ± 0.443`** | `0.00%` | — |
| `n_ctx=1024` (`4` chunks) | `Q8_0` / `Q4_0` | `7.8171` / `7.8393` | `-0.02%` / `+0.27%` | — |
| `n_ctx=1024` (`4` chunks) | `CKV2 512B` (`v07` → `v09_ste`) | `10.4281 → 10.3955` | `+32.96%` | `28,256` |
| `n_ctx=1024` (`4` chunks) | `CKV2 2048B 8k` (`v07`) | `9.9294 ± 0.580` | `+27.00%` | `28,256` |
| `n_ctx=1024` (`4` chunks) | **`CKV2 4096B 8k` (`v07 → ste48 → ste96`)** | **`8.2450 → 8.2157 → 8.2110`** | **`+5.02%`** | `28,256` |
| `n_ctx=4096` (`2` chunks) | `FP16` baseline (`56.4s`) | **`7.9330 ± 0.314`** | `0.00%` | — |
| `n_ctx=4096` (`2` chunks) | **`CKV2 4096B 8k v09_ste96` (`12.6 MiB`, `120.1s`)** | **`8.4576 ± 0.339`** | **`+6.61%`** | **`63,280`** |

- **Monotonic STE gain on real weights:** Aligned-Q STE strictly reduced real-model WikiText-2 PPL at `4096B` (`8.2450 → 8.2157` at 48 steps → `8.2110` at 96 steps), with `0` NaNs across `63,280` live GPU dispatches at `4K` context.
- **Open items:** `Bolt-E4B` at ultra-tight `512B–576B` without STE degraded (`117.0 → 252.7` PPL) and needs larger budgets + Aligned-Q STE; `Dory2.0-4B` native `llama-perplexity` E2E awaits merging the `dory2` architecture branch into the `CKV-002` CUDA branch.

---

## Honest Roofline Diagnosis & What's Next

Profiling our v1 CUDA decode kernel on `Dory2.0-4B` at `S=32,768, B=1` revealed a huge remaining speedup opportunity:

- Current v1 cold-KV bandwidth utilization is only **`0.13%–0.26%` of peak DRAM bandwidth** (`4.32 ms/layer` on RTX 5070 Ti; `5.76 ms/layer` on Tesla T4 for `Dory2.0-4B`, `D=128`) — meaning v1 is latency- and shared-memory-atomic-bound, not bandwidth-bound.
- **Next engineering milestones:**
  1. **CUDA Kernel v2:** FlashDecoding-style Split-KV + LSE combine, GQA head-group packing (1 CTA per KV head), shared-memory FP16 `Q_lut`, interleaved SoA 16-byte loads, and warp-privatized histograms (targeting `~60–150 us/layer` at `32K` on `sm_120`).
  2. **Remaining real-model evaluations:** Merge the `dory2` architecture patch into the `CKV-002` CUDA branch, run larger-budget Aligned-Q STE calibration on `GZ-Nemotron-Bolt-E4B`, and publish `16K` `RULER` / `Needle-in-a-Haystack` retrieval + NVML energy receipts alongside public `.ckv` sidecars.

Feedback, kernel optimization ideas, and KV-quantization comparisons (TurboQuant / QJL / CommVQ / KVQuant / KVTuner) are very welcome!
