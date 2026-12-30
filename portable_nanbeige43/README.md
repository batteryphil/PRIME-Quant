---
license: apache-2.0
base_model: Nanbeige/Nanbeige4.3-3B
base_model_relation: quantized
library_name: transformers
pipeline_tag: text-generation
language:
  - en
  - zh
tags:
  - prime-quant
  - vault
  - fastkan
  - 4-bit
  - gptq
  - looped-transformer
  - long-context
  - speculative-decoding
  - rocm
  - cuda
  - triton
  - openai-compatible
---

# Nanbeige4.3-3B-PRIME-VAULT (`2.35 GB` Schur-GPTQ `P4_G32` + RDNA4 HIP Graph + `T=5` Spec + `VAULT` 32K O(1) KV)

**Run [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (22 physical layers × 2 recurrent loops = 44 effective layers) in ~`2.75–3.21 GB` resident VRAM (`3.14 GB` peak through `32K` context with VAULT!) at `62.5 tok/s` pure `T=1` (`5.4×` faster than HF BF16) and `73.1–115.3 tok/s` with lossless `T=5` prompt-lookup speculative decoding (`259.7 agg tok/s` at `B=8`), with `100%` MMLU parity, `19/20 (95%)` GSM8K (with FastKAN), `10/10` cognitive traps, and a 1-command OpenAI API server.**

> **100% Free & Open Source ([Apache License 2.0](LICENSE))** — free for personal, academic, research, and commercial use with zero royalties. Full `PRIME-Quant` source code & kernels: [`github.com/batteryphil/PRIME-Quant`](https://github.com/batteryphil/PRIME-Quant). Upstream model weights & architecture are Apache 2.0 (see [NOTICE](NOTICE)).

---

## 1. 30-Second Quick Start

Works out of the box on **AMD ROCm GPUs** (fused RDNA4 HIP Graph + Split-KV GQA + `sudot4` `T=5` speculative verification + AOTriton SDPA) and **NVIDIA CUDA GPUs** (Triton fused kernels + PyTorch fallback):

```bash
pip install -U torch transformers safetensors huggingface-hub sentencepiece protobuf triton

huggingface-cli download batteryphil/Nanbeige4.3-3B-PRIME-VAULT --local-dir ./Nanbeige4.3-3B-PRIME-VAULT
cd ./Nanbeige4.3-3B-PRIME-VAULT

# One-shot prompt (HIP Graph + lossless T=5 spec_mode=auto ON by default):
python run_nanbeige_prime.py -p "What is 17 * 23? Answer briefly."

# Reasoning / math word-problem boost (enables bundled 2.17M FastKAN bridge: 19/20 GSM8K, 73.0 WT2 PPL):
python run_nanbeige_prime.py --kan-mode on --think -p "Solve step-by-step: ..."

# Interactive terminal chat (/think, /nothink, /kan off|auto|on, /spec auto|on|off, /reset, /stats, /quit):
python run_nanbeige_prime.py --interactive

# 32K+ Long-Context Mode in ~3.14 GB peak VRAM via VAULT O(1) KV + Shingle Recall:
python run_nanbeige_prime.py --vault-budget 2048 --interactive

# Built-in OpenAI-Compatible API Server (http://127.0.0.1:8080/v1, model: prime-vault/nanbeige4.3-3b):
python run_nanbeige_prime.py --serve --port 8080
```

*(Tip: `run_nanbeige_prime.py` auto-downloads missing repo files on first run, sets `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` for AMD RDNA4, enables full-step HIP Graph + `--spec-mode auto` by default on ROCm P4, and supports `--no-hip-graph` / `--spec-mode off` opt-outs.)*

---

## 2. What Is Inside This Release

| Component | Size | Role |
|---|---:|---|
| **`nanbeige43_3b_p4_gptq.safetensors`** | `2.35 GB` | **Dual-Pass Schur-GPTQ `P4_G32`** (`4.50 bpw`) quantized weights using Loop-0 + Loop-1 Hessians, GQA `H_128` V/O Hadamard transforms, and SwiGLU channel balancing |
| **`nanbeige43_kan_bridge.pt`** | `4.34 MB` | **`2.17M`-param FastKAN** Loop-0 → Loop-1 recurrence bridge (`rank=256`, `grid=8`, zero-init residual projection) |
| **`nanbeige_hip_kernels.py`** | `77 KB` | **Native RDNA4 (`gfx1200`) HIP C++ kernels**: P4 embedding, RMSNorm, fused QKV + SwiGLU (`gate+up+SiLU`), RoPE+KV write (BF16/INT8), graph-safe Split-KV GQA decode, in-graph argmax, and `T=M` `sudot4` batched/verify kernels |
| **`nanbeige_spec_drafter.py`** | `7 KB` | Zero-VRAM cursor-guided `PromptLookupSuffixDrafter` (`n=5..2` with adaptive cooldown) & exact lossless `verify_speculative_logits` |
| **`nanbeige_prime_runner.py`** | `61 KB` | Load-time QKV weight fusion (`0 MB` extra VRAM), full-step `T=1` & `T=5` HIP Graphs, INT8 KV, and **VAULT** `O(1)` budgeted KV cache with 64-token segment offloading & shingle recall |
| **`prime_quant/`** | `280 KB` | Standalone `PrimeLiveModule` runtime with RDNA4 HIP GEMV (`hip_rdna4.py`) + Triton kernels (`live_runtime.py`) |
| **`run_nanbeige_prime.py`** | `20 KB` | Zero-setup CLI, streaming interactive chat, and OpenAI-compatible `/v1/chat/completions` HTTP server |

---

## 3. Verified Benchmarks (AMD Radeon RX 9060 XT `16 GB`, ROCm 7.2)

### Core Quality & Speed vs. Unquantized BF16

| Variant / Runtime | Resident / Peak VRAM | Decode (`T=1` / Workload) | Prefill (`2K` / `4K`) | WT2 PPL (`32`) | Code PPL | MMLU-57 | GSM8K-20 | HumanEval-16 | Traps (no-think / think) | Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HF `BF16` Eager | `8,341 MB` / — | `11.5–11.6 tok/s` | — | — | — | — | — | — | — | — |
| `FastRunner(BF16)` | `9,079` / `9,932 MB` | `15.75 tok/s` | `2,099` / — `tok/s` | `77.69` | `8.63` | **`70.18%`** (`40/57`) | `17/20` (no-think) | **`16/16`** | `7/10` / `9/10` | **`5/5`** |
| `PRIME-P4` Eager Baseline | `2,749` / `4,106 MB` | `28.05–29.03 tok/s` | `756` / `401 tok/s` | `87.55` | `9.46` | **`70.18%`** (`40/57`) | `16/20` (no-think) | `15/16` (`28.1 tok/s`) | `8/10` / **`10/10`** | **`5/5`** |
| **PRIME-P4 + RDNA4 HIP Graph + `T=5` Spec (`auto`)** | **`2,748` / `4,105 MB`** | **`62.5 tok/s`** (`T=1`) · **`73.1–115.3 tok/s`** (spec) | **`2,710` / `2,475 tok/s`** | `87.55` | `9.46` | **`70.18%`** (`40/57`) | `15/20` (`75.7 tok/s`) · `16/20` think (`75.0 tok/s`) | `15/16` (**`115.3 tok/s`**) | **`9/10`** / **`10/10`** | **`5/5`** |
| **PRIME-P4 + FastKAN (`0.75`) + HIP Graph** | **`2,752` / `4,109 MB`** | **`61.7 tok/s`** (`T=1`) · **`73.7 tok/s`** (spec) | — | **`73.00`** | **`8.38`** | `66.67%` (`38/57`) | **`19/20`** (`250.6` avg tok, `0` trunc) | `15/16` | **`9/10`** / `9/10` | `4/5` |

### Workload, Context, INT8-KV & Multi-Request Batching Highlights (`bench_final.json`)

- **5 Real-World Workloads (`spec_mode=auto`, mean `73.08 tok/s`):** Math Reasoning **`68.30 tok/s`**, Python Code **`67.40 tok/s`**, RAG Doc QA **`63.05 tok/s`**, XML Tool Call **`96.23 tok/s`**, Thinking CoT **`70.40 tok/s`** (and **`102.90 tok/s`** on code refactoring).
- **INT8-KV (`kv_quant=int8` with on-the-fly Split-KV dequant):** **`62.59 tok/s`** (`ctx=64`) → **`52.97 tok/s`** (`ctx=4096`), **`3.07×–3.18×`** faster than eager INT8-KV (`19.71 → 17.25 tok/s`) and slightly faster than BF16-KV (`52.33 tok/s` @ 4K).
- **Batched `sudot4` Decode (`ctx=128`):** `B=1` **`62.93 tok/s`** · `B=2` **`111.80 agg tok/s`** · `B=4` **`198.40 agg tok/s`** · `B=8` **`259.69 agg tok/s`** (`4.36×` over baseline `59.56`).

### Why `FastKAN` Is Opt-In (`--kan-mode off` by default, `--kan-mode on` for Math/CoT)

Because `Nanbeige4.3-3B` reuses the same `22` layers twice per token, Dual-Pass Schur-GPTQ over both `Loop 0` and `Loop 1` activations recovers **`100%` of BF16 MMLU (`40/57`)**, **`10/10` think traps**, and **`5/5` tool-calling accuracy**, making `--kan-mode off` the best overall default. Enabling the bundled **FastKAN bridge** (`--kan-mode on`, `kan_scale=0.75`) pushes **GSM8K up to `19/20 (95%)`** with **`0` truncations** and beats even BF16 on WikiText-2/Code PPL, while slightly perturbing strict MMLU (`40 -> 38/57`), tool schemas (`5/5 -> 4/5`), and 1-step arithmetic. In `--interactive` chat or via `kan_mode` in `/v1/chat/completions`, you can toggle `/kan off`, `/kan auto` (`<think>`-only), or `/kan on` dynamically without reloading weights.

### Long-Context Haystack (`8K → 32K`) with VAULT (`--vault-budget 2048`)

| Config | 8K Haystack | 16K Haystack | 24K Haystack | 32K Haystack |
|---|---|---|---|---|
| `BF16` (`BF16` KV) | Hit (`1.44 GB` KV, `10.80 GB` pk) | Hit (`2.88 GB` KV, `13.18 GB` pk) | **CUDA OOM** | **CUDA OOM** |
| `PRIME-P4` + `INT8` KV | Hit (`0.73 GB` KV, `4.13 GB` pk) | Hit (`1.46 GB` KV, `5.84 GB` pk) | **CUDA OOM** | **CUDA OOM** |
| **`PRIME-P4` + `VAULT-2048` + HIP Graph** | **Hit (`234 MB` KV, `3.14 GB` pk, `45.9 tok/s` burst / `58.7 tok/s` steady)** | **Hit (`234 MB` KV, `3.14 GB` pk, `48.9 tok/s` burst / `58.7 tok/s` steady)** | **Hit (`234 MB` KV, `3.14 GB` pk, `48.7 tok/s`)** | **Hit (`234 MB` KV, `3.14 GB` pk, `46.6 tok/s`)** |

---

## 4. Citation / Attribution

- Upstream base model: [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (Apache 2.0)
- PRIME-Quant, RDNA4 HIP Graph + `T=5` `sudot4` speculative runtime, VAULT O(1) KV cache & FastKAN Recurrence Bridge: Philip Bartsch (`@batteryphil`, November–December 2026). Full raw evaluation logs are archived in `benchmarks/`.
