# GZMO Foundry — Sovereign Edge LLM Companion

<p>
  <a href="https://gzmo.at/#foundry"><img src="https://img.shields.io/badge/VRAM_Picker-gzmo.at%2F%23foundry-F59E0B?style=flat-square" alt="VRAM Picker" /></a>
  <a href="https://huggingface.co/gzmo"><img src="https://img.shields.io/badge/Hugging_Face-26,364+_Downloads-FFD21E?style=flat-square&logo=huggingface&logoColor=0B0D14" alt="Hugging Face" /></a>
  <a href="https://gzmo.at/sponsor"><img src="https://img.shields.io/badge/%E2%99%A5_Sponsor-Back_the_Lab-FF4D6D?style=flat-square" alt="Sponsor" /></a>
  <a href="https://ko-fi.com/gzmo_ai"><img src="https://img.shields.io/badge/Ko--fi-0%25_Fee-34D399?style=flat-square&logo=ko-fi&logoColor=0B0D14" alt="Ko-fi" /></a>
  <a href="https://x.com/MaxMohnfeld"><img src="https://img.shields.io/badge/X-@MaxMohnfeld-0B0D14?style=flat-square&logo=x&logoColor=white" alt="X @MaxMohnfeld" /></a>
</p>

Public engineering companion for the **`gzmo/GZ-*` Sovereign Edge GGUF** ecosystem on Hugging Face (`26,364+` downloads). Contains the runnable Zero-Oracle 4-Tier Hydra router, hardware-verified NVML energy/quantization laws, `CKV-002` sidecar perplexity receipts, and copy-paste `llama-server` serving commands.

## Contents

| Path | Description |
|---|---|
| [`router/hydra_router.py`](./router/hydra_router.py) | Runnable Zero-Oracle 4-Tier Hydra router (`496/912 = 54.39%` Hard Gate, `4/4` self-test) |
| [`reports/ENERGY_AND_QUANTIZATION_LAWS.md`](./reports/ENERGY_AND_QUANTIZATION_LAWS.md) | Hardware-verified RTX 5070 Ti NVML laws (`IQ3_XS` Energy Paradox, `MTP-KL`, `DFlash` multipliers) |
| [`reports/CKV002_SIDECAR_REPORT.md`](./reports/CKV002_SIDECAR_REPORT.md) | Real-model `sm_120` `fattn.cu` `CKV-002` KV-compression perplexity & `DFlash` stacking receipts |
| [`data/telemetry.jsonl`](./data/telemetry.jsonl) | 15-row NVML energy & throughput sweep telemetry |
| [`data/hard_gate_912.jsonl`](./data/hard_gate_912.jsonl) | 55-row `n=912` Hard Gate accuracy & Joules ledger |

## Quickstart: Verified Serving Commands

### 4–8 GiB Edge GPU (`GZ-Nemotron-Bolt-E4B` + `DFlash Q8_0` · `3.05× corr/kJ`)
```bash
llama-server -hf gzmo/GZ-Nemotron-Bolt-E4B-GGUF \
  --spec-draft-n-max 7 --cache-ram 0
```

### 16 GiB Single GPU (`GZ-Qwen3.5-9B` `MTP-KL-Q5_K_M` · `1.014 corr/kJ`)
```bash
llama-server -hf gzmo/GZ-Qwen3.5-9B-GGUF:MTP-KL-Q5_K_M \
  --ctx-size 16384 --cache-ram 0
```

### Looped nGPT (`GZ-Dory2-4B` · Mandatory Serving Flag)
```bash
llama-server -hf gzmo/GZ-Dory2-4B-GGUF \
  --override-kv dory2.recurrent_kv_cache_mode=str:last_loop
```

### Verify Hydra Router Invariants Locally
```bash
python3 router/hydra_router.py --self-test
```

## Issues, Benchmarks & Sponsorship
- Found a serving flag quirk or want to share NVML numbers on your GPU? Open an [Issue](https://github.com/maximilianwruhs-cyber/gzmo-foundry/issues) or [Discussion](https://github.com/maximilianwruhs-cyber/gzmo-foundry/discussions).
- Back ongoing compute & electricity costs via [♥ Sponsor (`gzmo.at/sponsor`)](https://gzmo.at/sponsor) or [Ko-fi (`ko-fi.com/gzmo_ai`)](https://ko-fi.com/gzmo_ai).
