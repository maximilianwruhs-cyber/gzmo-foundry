# Sovereign Edge Energy & Quantization Laws (2026)

*Hardware-verified empirical laws from bare-metal `2× RTX 5070 Ti 16 GiB` (`sm_120a`) NVML telemetry, `ext-bench` (`n=2,140`), and the sealed Hard Un-Saturated Gate (`n=912`: `MATH-500 L4–L5`, `AIME 24/25`, `LiveCodeBench v5/v6`, `BigCodeBench-Hard`, `RULER/NoLiMa 16K`).*

- **Lab:** [GZMO Sovereign Edge Lab (`www.gzmo.at`)](https://www.gzmo.at)
- **Interactive Pareto Explorer:** [gzmo/sovereign-edge-pareto-showcase](https://huggingface.co/spaces/gzmo/sovereign-edge-pareto-showcase)
- **4-Tier Hydra Router Showcase:** [gzmo/sovereign-hydra-4tier](https://huggingface.co/spaces/gzmo/sovereign-hydra-4tier)
- **Raw Telemetry Dataset:** [gzmo/sovereign-edge-nvml-telemetry](https://huggingface.co/datasets/gzmo/sovereign-edge-nvml-telemetry)

---

## Law 1 — The `IQ3_XS` Energy Paradox (Smaller GGUF ≠ Lower Joules)

Optimizing solely for average bits-per-parameter can **increase** physical GPU energy per solved task when the lower-bit format uses slower lookup-table dequantization kernels.

| `Qwen3.5-9B` Variant | Size | Hard Gate (`912`) | Hard-Gate Mean Energy | Tier-1 Batched (`-np 8`) |
|---|---:|---:|---:|---:|
| **`MTPQ8-FFNQ5KM-imatrix` (`Wave10`)** | `7.53 GiB` | `37.72%` (`344`) | `398.6 J` (`0.946 corr/kJ`) | **`35.4 J` · `551.9 tok/s`** |
| **`Phase2Tier2OPD` (`MTPQ8-FFNQ5KM`)** ⭐ | `7.53 GiB` | **`38.71%` (`353`)** | **`394.9 J` (`0.980 corr/kJ`)** | **`35.4 J`** |
| `RCO4` (`4.002 bpp`: `134× IQ3_XS`, `26× Q4_K`, `40× Q8_0`) | `6.10 GiB` (`-1.43 GiB`) | `35.64%` (`325`, `-2.08 pp`) | `415.5 J` (`+17.0 J`) | `45.9 J` · `490.4 tok/s` (`-11%`) |

**Takeaway:** Unless VRAM capacity forces `<7 GiB`, `Q5_K_M` FFN + `Q8_0` Attention/MTP strictly dominates `IQ3_XS` on both accuracy and physical Joules. To beat `Q5_K_M` below 5 bpp on Blackwell (`sm_120a`), use **native hardware FP4 Tensor Cores (`NVFP4` E2M1 + UE4M3 block-16)** rather than software LUT `IQ3_XS`.

---

## Law 2 — Intact MTP Preservation (`blk.32.*`) & QR `TSV-M` Merging

- **Never export `Qwen3.5` via standard HF `merge_and_save_fp32()`:** It silently strips `mtp.layers.0.*` (`blk.32.*`), disabling `--spec-type draft-mtp`.
- **Never hard-CE fine-tune the `blk.32.*` MTP head:** Overfits speculative acceptance and **doubles energy** (`100.2 J → 200.8 J`).
- **What works:** Same-base `r=16` specialist LoRAs (`|cos| = 0.0117–0.0168`, ~98.5% orthogonal) merged via exact low-rank **QR `TSV-M` + Procrustes whitening** (`21s` CPU, `max_abs_err = 8.11e-05`) while copying all `527` non-LoRA tensors verbatim. Result: **`35.4 J` batched (`27.55 corr/kJ`, `12.72×` vs raw `Q8_0`)** and **`999.0 tok/s`** dual-GPU DP.

---

## Law 3 — Looped `Dory2` Even-Depth & `last_loop` Self-Speculation Law

- **Exact Depth Optimum (`L=4`):** `Dory2.0-4B` peaks at even `L=4` (**`91.07%` `ext-bench`**, **`40.46%` Hard Gate**). Odd `L=3` is strictly dominated, and extrapolating to `L=6` without stochastic-depth training collapses **`-15 pp`**.
- **GGUF Header Default Gotcha:** Shipped `Dory2` GGUFs default to `dory2.num_loops=4` and `dory2.recurrent_kv_cache_mode=per_loop` (`2.5×` attention KV memory). Always pass **`--override-kv dory2.recurrent_kv_cache_mode=str:last_loop`** (`dory2.num_loops=int:4` is a no-op).
- **Zero-Extra-Weight `L=1 → L=4` Self-Speculation:** Using `L=1` of the same `3.55–3.66 GiB` weights as the lossless speculative draft (`--spec-dory-draft-loops 1 --spec-draft-n-max 6`) cuts energy `-21.2%` interactive (`351.5 → 277.0 J`) and **`1.98×` batched (`177.5 J`)** — cheaper per task than interactive `L=2` (`218.8 J`).
- **Never off-policy SFT looped Dory2:** Degrades `GSM8K` (`-0.56 pp`); use pure on-policy `DAPO` / `OPD` / `RLVR`.

---

## Law 4 — `DFlash` Speculative Decoding Is the #1 Zero-Training Energy Lever

| Model + DFlash Drafter | Spec Flag (`llama-qwen4`) | Speedup | Energy Delta (NVML) | Efficiency (`corr/kJ`) |
|---|---|---:|---:|---:|
| **`GZ-Nemotron-Bolt-E4B` + `DFlash Q8_0`** (`AIME 24/25`) | `--spec-draft-n-max 7` (`block=8`) | **`2.37×`** (`241.7 → 573.1 tok/s`) | **`-67.2%`** (`653.5 → 214.1 J`) | **`3.05×`** (lossless `14/60`) |
| **`GZ-Muse-Glimmer-30B` + `DFlash-2 Q4_K`** (`LCB-40`) | `--spec-draft-n-max 8..15` (`block=16`) | **`1.70×`** (`103.5 → 175.7 tok/s`) | **`-49.1%`** (`1,056.2 → 537.7 J`) | **`2.31×`** (`16 → 19/40`) |

- **CLI Law (`llama-qwen4`):** `--draft-max` was removed; always pass **`--spec-draft-n-max N`**.

---

## Law 5 — Zero-Oracle 4-Tier Hydra Domain Routing Law (`496/912 = 54.39%`)

| System (`n=912` Sealed Hard-Gate) | MATH-500 L4–5 | AIME 24/25 | LiveCodeBench v5/v6 | BCB-Hard | RULER 16K | **Combined** |
|---|---:|---:|---:|---:|---:|---:|
| Best Single Edge Model (`GZ-Dory2-4B`) | `53.82%` | `21.67%` | `35.96%` | `4.73%` | `98.0%` | `40.46%` (`369`) |
| Zero-Oracle Hydra `T1–T2` (`Qwen3.5 + Dory2 + Bolt+DFlash`) | — | — | — | — | — | `47.37%` (`432`) |
| + `T3` (`GZ-Muse-Glimmer-30B + DFlash-2`, GPU 0) | **`78.24%`** (`205`) | **`46.67%`** (`28`) | `44.74%` (`153`) | `4.05%` (`6`) | **`100.0%`** | `53.95%` (`492`) |
| Blind `+T4` (`NemoChonk-95B` on all unresolved items) | `76.34%` (`200`) | `36.67%` (`22`) | **`45.91%`** (`157`) | `4.05%` (`6`) | `100.0%` | `53.18%` (`485`) |
| **Optimal 4-Tier Hydra (`T3` Math + `T4` `bwrap`-Coding)** ⭐ | **`78.24%`** (`205`) | **`46.67%`** (`28`) | **`45.91%`** (`157`) | `4.05%` (`6`) | **`100.0%`** | **`54.39%` (`496`, `+13.93 pp`)** |

**Routing Law:** Only escalate to `95B IQ2_XXS` where an **execution verifier (`bwrap` public tests)** gates acceptance (`Coding`). Never let an ultra-compressed `2-bit` 95B model blindly override a `30B IQ3_XXS` model on unverified Math.

---

## Law 6 — The `BigCodeBench-Hard` Scaling Illusion (`~4%` Across `4B → 95B`)

Across `4B` (`Dory2`), `9B` (`Qwen3.5`), `30B` (`Muse-Glimmer`), and `95B` (`NemoChonk`), `BigCodeBench-Hard` remained locked at **`4.05%–5.41%` (`6–8 / 148`)** with **zero rescues** from `30B` or `95B`. This proves `BigCodeBench-Hard` is **not** a parameter-count or generic-reasoning bottleneck — it is a **multi-library Python API contract & edge-case distribution gap** (`matplotlib`/`scipy`/`pandas`/`sklearn`/`PIL`/`regex`), requiring executable multi-library RLVR.

---

## Law 7 — Production `16K–32K` Serving & `CKV2` Tail Protection Laws

- **Host-RAM Prompt Cache OOM:** Always pass **`--cache-ram 0`** to `llama-server` on `16K–32K` evals (default host-RAM prompt cache allocates `~1 GiB/entry` per server and can wedge swap).
- **Per-Slot Context Sizing:** On `16K` prompts (`RULER/NoLiMa 16K`), `-np 4 -c 24576` (`6,144` tok/slot) triggers `HTTP 400`; use **`-np 2 -c 36864` (`18,432` tok/slot) + `--cache-ram 0`**.
- **Compressed-KV (`CKV2`) Tail Protection:** In `Dory2`, shrinking tail attention layers `[33, 42]` from `256 → 128` codebook groups collapses `RULER-VT` (`10/10 → 1/10`); tail layers `[33, 42]` **must stay at `≥256` groups** while calibrating prelude layers with aligned-Q causal KL + normalized attention-output MSE STE distillation.
