# PRIME-Quant (`PRIMAL`)

**Prime-Harmonic 2-Bit & 4-Bit Neural Quantization, Schur-Metric Asymmetric Cholesky-GPTQ, Shadowless `PRIMAL` Distillation, and Wave32 / Triton / SIMD Kernels for LLMs & 2D/3D Diffusion Transformers.**

*Author: Philip Bartsch (`batteryphil`) — **100% Open Source (Apache-2.0)**, free for personal, academic, research, and commercial use.*

---

## 1. Overview & Motivation

Uniform integer grids (`INT4` `[-8..+7]` and symmetric 2-bit `[-3, -1, +1, +3]`) waste dynamic range on heavy-tailed Gaussian/Laplace neural weight blocks (`G = 32` or `G = 64`): uniform steps under-resolve the high-probability core near zero while clipping or over-allocating levels in the tails, and symmetric codebooks ignore empirical small-block skewness.

**PRIME-Quant** replaces uniform integer grids with **Prime-Harmonic signed-scale (`±d` FP16) codebooks** paired with **hardware-native 1-cycle register lookup kernels** and **regime-aware second-order / shadowless discrete optimization**:

| Codebook | Effective Bits / Weight | Discrete Levels (`c_i`) | Scale Format | Hardware Decode Primitive | Primary Regime |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **`P2_G32`** | **`2.50 bpw`** (`G=32`) | `[-23, -7, +5, +17]` | Signed `FP16` `±d` | `amd_bfe(0x1105F9E9u, c<<3, 8)` / `pshufb` | Autoregressive LLM body (`85.94%` of `Llama-3 8B`) |
| **`Q2_G32`** | **`2.50 bpw`** (`G=32`) | `[-2, -1, 0, +1]` | Signed `FP16` `±d` | `(crumb - 2)` arithmetic / Triton | Sparse `Conv2d` / `Linear` 2D Diffusion UNets (`SDXL`) |
| **`P4_G32` / `P4_G64`** | **`4.50` / `4.25 bpw`** | `[-127, -101, -80, -62, -46, -33, -21, -10, 0, +10, +21, +33, +46, +62, +80, +101]` | Signed `FP16` `±d` | `P4_C0..C3` `amd_bfe` / Triton / `pshufb` / `tbl` | **100% Zero-BF16** 3D Video DiT (`Wan 2.2` + `UMT5-XXL`) & LLM `QKV` / Vocab |

### Why Signed-Scale Prime Codebooks Win

1. **Optimal Voronoi Spacing + `+1.85 dB` Raw SNR over Uniform `INT4`:**
   - In **`P4_G32` / `P4_G64`**, adjacent step deltas `[26, 21, 18, 16, 13, 12, 11, 10, 10, 11, 12, 13, 16, 18, 21]` place dense resolution around zero (`0, ±10, ±21, ±33`) and logarithmically expanding prime-harmonic steps in the tails (`-127, +101`), outperforming uniform symmetric `INT4` by **`+1.85 dB`** across Gaussian/Laplace Transformer weights.
   - In **`P2_G32`** (`[-23, -7, +5, +17]`), the outer-to-inner magnitude ratios `|-23 / -7| = 3.286` and `|+17 / +5| = 3.400` straddle the exact 4-level Gaussian Lloyd-Max ratio (`3.336`), vs `3.000` for uniform `[-3, -1, +1, +3]`.
2. **Zero-Bit Skewness Polarity Alignment (`±d`):**
   - Every IEEE-754 `FP16` block scale `d` already carries a sign bit. In small `G = 32` blocks, the positive maximum and negative minimum rarely match in magnitude (`E[max / second_extremum] ≈ 1.32`). Evaluating candidate scales across both `+d` and `-d` (`28` ratios across `±max/127` and `±max/101` for `P4`; `±max/23` and `±max/17` for `P2`) aligns the wider rail (`-127` or `-23`) with whichever tail is heavier at **zero extra bits per weight**.

---

## 2. Verified Production Benchmarks

All benchmarks below were measured on an **AMD Radeon RX 9060 XT (`16 GB` GDDR6, `gfx1200` RDNA4)**:

### A. Single-Pass Autoregressive LLM — `Llama-3 8B` (`STH3` v2 Wave32 SWAR)
- **Recipe:** `85.94%` `P2_G32` (`2.50 bpw`) Transformer body + `P4_G64` (`4.25 bpw`) `embed_tokens`, `lm_head`, `Q/K/V`, and super-weight shield `L{0, 1, 31}.down_proj`.

| Stage / Checkpoint | Weight Size | Compression vs BF16 | Held-Out WikiText-2 Token-PPL | Decode Throughput (`gfx1200`) |
| :--- | :---: | :---: | :---: | :---: |
| `BF16` Reference (`16-bit`) | `16.06 GB` | `1.00x` | `12.6503` | — |
| Naive `RTN` `P2_G32` | `2.955 GB` (`2.752 GiB`) | `5.43x` | `45.6100` | `93.1 tok/s` |
| + `GQA H_128` + `SwiGLU` Eq + **Schur Two-Pass `GPTQ`** | `2.955 GB` (`2.752 GiB`) | `5.43x` | `22.9612` | `93.1 tok/s` |
| + Stage-A 8-Window **Shadowless `PRIMAL`** | `2.955 GB` (`2.752 GiB`) | `5.43x` | `21.3931` | `93.1 tok/s` |
| + Stage-B Upper-8-Layer **Top-128 + Tail Token-KL `PRIMAL`** (`2,814` flips) | **`2.955 GB` (`2.752 GiB`)** | **`5.43x`** | **`18.6014`** | **`93.1 tok/s`** |

### B. 480-Evaluation 3D Video Diffusion — `Wan 2.2 TI2V-5B` + `UMT5-XXL` (`100%` Full `P4_0`, **Zero `BF16` Matrices**)
- **Public HuggingFace Showcase:** [`batteryphil/Wan2.2-TI2V-5B-PRIME-Quant`](https://huggingface.co/batteryphil/Wan2.2-TI2V-5B-PRIME-Quant) *(Apache-2.0 upstream)*
- **Recipe:** `476 / 476` heavy weight matrices (`169 / 169` in `5.68B` `UMT5-XXL` including `[256384, 4096]` `shared` vocab + `307 / 307` in `5.00B` `Wan 2.2` 3D DiT including `patch_embedding` `Conv3d`, `condition_embedder`, all `30` DiT blocks, and `proj_out`) compressed to `P4_G32` (`4.50 bpw`), **zero unquantized `BF16` weight matrices**.

| Component / Stack | `BF16` VRAM | `v1` Partial Quant | **`v2` 100% Full `P4_0`** | Min Block Weight SNR | Held-Out Video `PSNR` / `SSIM` & Speed (`RX 9060 XT`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`UMT5-XXL` (`5.68B`, `169/169` `P4_0`)** | `11,361.8 MB` | `4,705.5 MB` *(BF16 vocab)* | **`3,195.9 MB`** (`3.56x`) | — | `-0.04 dB` delta vs `BF16` UMT5 |
| **`Wan 2.2` 3D DiT (`5.00B`, `307/307` `P4_0`)** | `10,023.0 MB` | `2,855.2 MB` | **`2,818.4 MB`** (`3.56x`) | **`22.15 dB`** (`22.58 dB` mean; **`53.72 dB`** `time_proj`) | **I2V (`832×480`, 33f): `29.37 dB` / `0.9849` SSIM** (`99.9 dB` Frame-0, **`88.49s`** vs `257.41s` BF16 = **`2.91×` faster**) |
| **Combined Resident VRAM** | `21.38 GB` *(OOM on 16 GB)* | `7.56 GB` | **`6.01 GB`** (**`-15.37 GB`**) | **`+5.74 dB` higher floor** | **T2V (`832×480`, 33f):** **`88.07s`** vs `101.25s` BF16 (**`1.15×` faster**, `9.73 GB` peak, **0 CPU offload**) |

### C. From-Scratch `P4_G32` & `P2_G32` Pretraining — `10.13M` TinyStories Llama (`84.42%` Quantized Body)
- **Setup:** 6-layer Llama-style Transformer (`d=384`, `6Q/2KV` GQA, SwiGLU `896`, RoPE, RMSNorm, `4096`-vocab BPE, `2,000` steps = `16.38M` unique TinyStories tokens) trained from random initialization with [`PrimeScratchLinear`](prime_quant/scratch_train.py) (zero FP32 master weights) and [`PrimeQATLinear`](prime_quant/scratch_train.py), then exported via `save_prime_safetensors()` and re-hydrated into `torch.device("meta")` via `load_prime_safetensors()`.

| Mode | Held-Out Val Loss | Val PPL | Meta-Reload Δ | Body Train Mem | Bytes / Param | Disk / VRAM | Train Throughput (`gfx1200`) | `±d` Polarity Split |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bf16`** (baseline) | `2.0335` | `7.64` | — | `102.63 MB` | `12.00` | `20.26 MB` | `147.6k tok/s` | — |
| **`qat_p4`** (`P4_G32`, `4.50 bpw`) | **`2.0266`** | **`7.59`** | `0.00067` | `102.63 MB` | `12.00` | **`7.98 MB`** | `86.3k tok/s` | `+62.0% / -38.0%` |
| **`qat_p2`** (`P2_G32`, `2.50 bpw`) | **`2.0954`** | **`8.13`** | `0.01072` | `102.63 MB` | `12.00` | **`5.84 MB`** | `86.4k tok/s` | `+49.9% / -50.1%` |
| **`shadowless_p4`** (**0 FP32 master**) | **`2.0781`** | **`7.99`** | **`0.00003`** | **`21.54 MB`** (`4.76x`) | **`2.52`** | **`7.98 MB`** | `75.3k tok/s` | `+61.0% / -39.0%` |
| **`shadowless_p2`** (**0 FP32 master**) | **`2.1527`** | **`8.61`** | **`0.00004`** | **`21.54 MB`** (`4.76x`) | **`2.52`** | **`5.84 MB`** | `76.3k tok/s` | `+49.9% / -50.1%` |

### D. 3-Pass Looped Multimodal MoE — `Inkling-2-Mini` (`26.4B` / `5.4B` Active, `99.85%` Quantized, `100%` on 16 GB GPU)
- **Public HuggingFace Showcases:** [`batteryphil/Inkling-2-Mini-PRIME-Quant`](https://huggingface.co/batteryphil/Inkling-2-Mini-PRIME-Quant) *(solo)* & [`batteryphil/Inkling-2-Mini-Swarm-PRIME-Quant`](https://huggingface.co/batteryphil/Inkling-2-Mini-Swarm-PRIME-Quant) *(4-agent SmolSwarm off 1 GPU copy, `--delta base` default)* *(Apache-2.0 upstream)*
- **Setup:** Thinking Machines' `Inkling-2-Mini` (`24` physical layers, `3x`-looped middle core `L6..17` = `48` logical passes, `128` top-8 experts/layer, `23`-layer ViT; `52.8 GB` BF16 / `20.16 GB` official NVFP4+MXFP8) compressed with [`pipelines/quantize_inkling2_p2.py`](pipelines/quantize_inkling2_p2.py) and executed 100% resident on an **RX 9060 XT (`16 GB`)** via pure-Triton L0-LUT `P2_G32`/`P4_G32` GEMV + parallel-K FP32 MoE + fused Inkling-2 decode kernels ([`pipelines/inkling2_kernels.py`](pipelines/inkling2_kernels.py)) + single-HIP-graph runner ([`pipelines/chat_inkling2_p2.py`](pipelines/chat_inkling2_p2.py)). Only `0.15%` (`124.6 MB`: rank-64 `message_gate`, MoE routers, short-conv/sink/norms) stays BF16/FP32.

| Variant | Size / VRAM | Compression vs BF16 | Mean KLD (`1,849` toks) | Top-1 Agree (Overall / Python / C++) | Decode (`4K` / `16K` ctx) | Adversarial 15-Test DAG Arena |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Unquantized `BF16`** *(24-core + GPU hybrid)* | `52.8 GB` *(12.1G GPU + 40.7G RAM)* | `1.00x` | `0.0000` *(PPL `2.1416`)* | `100%` | `2.62 tok/s` *(offload)* | `4/6` Stage A *(92.5 min, 4.5K cap)* |
| **Official `NVFP4+MXFP8`** *(Blackwell / 32 GB+ rec.)* | `20.16 GB` | `2.62x` | — | — | *OOM on 16 GB* | — |
| **`PRIME-Quant maxcomp`** *(all 24 MoE `P2_G32`)* | **`8.83 GB`** *(100% GPU)* | **`5.98x`** | `0.1138` *(PPL `2.2143`)* | `91.35%` / `95.39%` / `96.90%` | **`56.23 tok/s`** (`4K`) | Fits 12 GB GPUs |
| **`PRIME-Quant loop_top8`** *(16 MoE `P2` + top-8 `P4`)* | **`10.87 GB`** *(100% GPU)* | **`4.86x`** | **`0.0542`** *(PPL `2.1542`)* | **`93.35%` / `97.50%` / `97.61%`** | **`54.22` / `48.6 tok/s`** | **`6/6` + `14/15`** *(13.8 min; `0/6` trunc @ 16K)* |
| **`PRIME-Quant p3_loop12` + KAN (`0.75`)** ⭐ *(Part 1 fast stack)* | **`11.97 GB`** *(+7 MB KAN)* | **`4.41x`** | — | `1.324` code PPL | **`82.8 tok/s`** *(eff. SWE)* / `165 tok/s` *(spec)* | **`135/160` (`84.38%`, `0` TO)** `BBW-Local` Solo / **`29/60` final, `39/60` raw** Hard-6 Swarm |

### E. 12B Rectified-Flow Image Diffusion — `FLUX.1-schnell` + `T5-XXL` (`100%` Full `P4_0`, **Zero `BF16` Matrices**)
- **Public HuggingFace Showcase:** [`batteryphil/FLUX.1-schnell-PRIME-Quant`](https://huggingface.co/batteryphil/FLUX.1-schnell-PRIME-Quant) *(Apache-2.0 upstream)*
- **Recipe:** `671 / 671` heavy weight matrices (`169 / 169` in `4.76B` `T5-XXL` + `502 / 502` in `12B` `FluxTransformer2DModel` MMDiT) compressed to `P4_G32` (`4.50 bpw`) via [`pipelines/quantize_flux_schnell_full_p4.py`](pipelines/quantize_flux_schnell_full_p4.py) with verified exact `H_64`/`H_128` Dual-Stream (`51.8 / 53.0 dB`) and Single-Stream (`58.4 / 58.1 dB`) Walsh-Hadamard rotations, `46.12 dB` `time_text_embed` `PRIMAL`, and all-256-token Co-Adapted `context_embedder` `PRIMAL`.

| Metric (`1024×1024`, 4 steps, RX 9060 XT) | `BF16` Baseline *(Sequential CPU Offload)* | **`PRIME-Quant` (`100% V3_P4_0`, Zero CPU Offload)** |
| :--- | :---: | :---: |
| **Disk Size (`T5-XXL` + `12B` MMDiT)** | `~33.7 GB` | **`9.37 GB`** (`2.68 GB` + `6.69 GB` — **`3.60×` smaller**) |
| **GPU-Resident / Peak PyTorch VRAM** | Cannot fit 16 GB *(layer swap)* | **`9.49 GB`** resident / **`11.01 GB`** peak *(512px tiled BF16 VAE)* |
| **Warm Time / `1024×1024` Image** | `19.92 s` (`181.38 s` cold #1) | **`9.24 s`** (**`2.16×` faster**; **`2.4 s`** for all 4 MMDiT steps) |
| **Visual & Metric Parity vs. `BF16`** | Reference | **6-prompt mean `18.94 dB` / `0.7097` SSIM** (Portrait **`23.88 dB` / `0.8430`**, Brass `'PRIME QUANT 2026'` **`0.8678` SSIM**, `768×1344` & `1344×768` verified) |

### F. Single-Image 3D Mesh Generation — `TripoSG` (`1.5B` Rectified-Flow DiT + `DINOv2-Large`, `100%` Full `P4_0`)
- **Public HuggingFace Showcase:** [`batteryphil/TripoSG-PRIME-Quant`](https://huggingface.co/batteryphil/TripoSG-PRIME-Quant) *(MIT upstream)*
- **Recipe:** `368 / 368` linear layers (`144 / 144` in `DINOv2-Large` + `224 / 224` in `1.5B` `TripoSGDiTModel`) compressed to `V3_P4_0` via [`pipelines/quantize_triposg_full_p4.py`](pipelines/quantize_triposg_full_p4.py) with exact `H_64` DINOv2 (`67.1 dB`, `0.9849` cos), interleaved-QKV/KV `H_128` DiT rotations (`52.5 dB`), `55.17 dB` `time_proj` `PRIMAL`, and pure-PyTorch/ROCm `skimage` marching cubes (zero CUDA `diso` dependency).

| Metric (`30` steps, `256³` Marching Cubes, RX 9060 XT) | `BF16` Baseline | **`PRIME-Quant` (`100% V3_P4_0`)** |
| :--- | :---: | :---: |
| **Disk Size (`DINOv2-Large` + `1.5B` DiT)** | `6.98 GB` FP32 / `3.49 GB` BF16 | **`0.98 GB`** (`174.7 MB` + `810.8 MB` — **`7.1×` vs FP32**) |
| **GPU-Resident / Peak VRAM** | `3,897 MB` / `5,048 MB` | **`1,479 MB`** resident / **`2,661 MB`** peak |
| **3D Geometry Parity vs. `BF16`** | Reference | Knight Helmet **`0.00869` Chamfer-L1 / `92.35%` F@0.02 / `99.28%` F@0.05**; Sci-Fi Mech **`100.00%` F@0.05** (`3/3` watertight `.glb`) |

### G. Full-Song 48 kHz Stereo Music & Vocals — `ACE-Step v1.5 XL Turbo` (`4B` DiT + `Qwen3` Encoders, `100%` Full `P4_0`)
- **Public HuggingFace Showcase:** [`batteryphil/ACE-Step-1.5-XL-Turbo-PRIME-Quant`](https://huggingface.co/batteryphil/ACE-Step-1.5-XL-Turbo-PRIME-Quant) *(MIT upstream)*
- **Recipe:** `643 / 643` linear layers (`197` Qwen3 Text Encoder + `87` Condition Encoder + `359` 4B Diffusion Transformer) compressed to `V3_P4_0` via [`pipelines/quantize_acestep_xl_full_p4.py`](pipelines/quantize_acestep_xl_full_p4.py) with GQA `H_128` rotations (`52.6 / 46.0 / 48.4 dB`), `43.86 dB` `time_embed` `PRIMAL`, and Co-Adapted `condition_embedder` `PRIMAL`.

| Metric (`30s` 48 kHz Stereo Song, 8 steps, RX 9060 XT) | `BF16` Baseline | **`PRIME-Quant` (`100% V3_P4_0`, Zero CPU Offload)** |
| :--- | :---: | :---: |
| **Disk Size (`Text` + `Cond` + `4B` DiT)** | `11.11 GB` | **`3.03 GB`** (`335 MB` + `344 MB` + `2.35 GB` — **`3.67×` smaller**) |
| **GPU-Resident / Peak VRAM (incl. Oobleck VAE)** | `11.11 GB` / `8.32 GB` *(offloaded)* | **`3.31 GB`** resident / **`7.16 GB`** peak *(zero offload)* |
| **Warm Time / 30s Stereo Song** | `24.77 s` | **`19.04 s`** (**`1.30×` faster**; all 8 DiT steps in **`1.56 s`**, **`2.2×` faster DiT**) |
| **Audio Mel-Spectrogram Parity vs. `BF16`** | Reference | **Mean Mel SSIM `0.9331`** (Synthwave vocal **`0.9765` / `24.59 dB` / `-0.15 dB` RMS Δ**; Acoustic vocal **`0.9031`**; Orchestral **`0.9196`**) |

---

## 3. Core Mathematical Formulation & Regime Guide

### 3.1 Critical Regime Discovery: Single-Pass LLMs vs Iterative Diffusion ODEs

A central empirical finding of **PRIME-Quant** is that **autoregressive Transformers** and **multi-step rectified-flow / diffusion ODEs** sit in fundamentally different error-propagation regimes:

1. **Autoregressive LLMs (`32` causal layers evaluated once per token):**
   - Each layer sees a fixed stationary activation covariance $H = \frac{1}{N} X^\top X$.
   - Triangular **Schur-Metric Asymmetric Cholesky-GPTQ** (`alpha_asym = 0.55`) reduces `Llama-3 8B` 2-bit WikiText-2 perplexity from `45.61` $\to$ `22.96`, and two-stage **Shadowless `PRIMAL` + Top-128/Tail Token-KL** drives it down to **`18.60`**.
2. **Iterative 3D Diffusion Transformers (`30 blocks × 16 steps × 2 CFG = 960` network evaluations per video):**
   - Unregularized triangular GPTQ column error feedback inflates raw weight perturbation $\|\Delta W\|_F^2$ by `+25%..+35%` along low-eigenvalue directions of a finite calibration sample. Across `480` sequential nonlinear ODE steps, off-manifold latent drift enters those uncalibrated directions and compounds into anatomical morphing (`16.41 dB` worst-case weight SNR).
   - Conversely, **Exact Orthogonal `H_64` / `H_128` Per-Head Walsh-Hadamard Rotation + Isotropic 28-Ratio `P4_G32`** guarantees **`0%` Frobenius inflation** (`22.58 dB` mean weight SNR, `22.15 dB` minimum across all 300 DiT linear layers), while **Targeted Kronecker `PRIMAL`** heals the two global conditioning bottlenecks:
     - **4,096-Timestep AdaLN `time_embedder + time_proj` `PRIMAL`** (`1,024` anchor samples at exact `t = 0` for TI2V Frame-0 conditioning + `3,072` samples across `(0, 1000)` $\implies$ **`49.60 dB`** validation SNR).
     - **Cross-Modal Co-Adapted `text_embedder` `PRIMAL`** (trains quantized `DiT.condition_embedder.text_embedder` directly from quantized `Full-P4 UMT5` outputs onto `FP32 UMT5 -> BF16 text_embedder` targets, canceling cross-modal drift).

> **Important Note on Orthogonal vs Diagonal Pre-Transforms at Small Group Size (`G = 32`):**
> Never apply non-orthogonal per-column diagonal `SmoothQuant` scaling before small-group (`G = 32`) weight-only quantization. Multiplying columns inside a 32-element group by varying factors $s_j \in [0.35, 2.85]$ inflates intra-group crest factors (`-1.04 dB` weight SNR loss). Strictly orthogonal Sylvester-Hadamard head rotations ($H_d^\top = H_d$, $H_d^2 = I_d$) preserve Euclidean norms identically ($\|H_d x\|_2 = \|x\|_2$) while Gaussianizing heavy-tailed channel outliers.

### 3.2 Scale-Invariant Schur-Metric Asymmetric Cholesky-GPTQ

Implemented in [`prime_quant/gptq.py`](prime_quant/gptq.py):

1. **Exact Reverse-Cholesky Upper Factor (`9x` faster, `< 1.4e-15` FP64 accuracy):**
   Given damped input covariance $\tilde{H} = H + \lambda \,\mathrm{diag}(H)$, the upper-triangular inverse Cholesky factor satisfying $U^\top U = \tilde{H}^{-1}$ is obtained without sequential column inversions via:
   $$L_{\text{rev}} = \mathrm{cholesky}\!\left(\mathrm{flip}(\tilde{H}, [0,1])\right), \qquad U = \mathrm{flip}\!\left(L_{\text{rev}}^{-1}, [0,1]\right).$$
2. **Teacher-Student Asymmetric Cross-Covariance Drift Correction (`G_ts`):**
   With $G_{ts} = \frac{1}{N} X_{\text{teacher}}^\top X_{\text{student}}$:
   $$W_{\text{work}} = W + \alpha_{\text{asym}} \, W (G_{ts} - H) (\tilde{H} + \lambda_a D)^{-1}.$$
3. **Exact Group Schur-Complement Metric ($P_g$) & Pass-2 Scale Polish:**
   Within each $G$-column block $g$, $P_g = (U_{gg}^\top U_{gg})^{-1} = U_{gg}^{-1} U_{gg}^{-\top}$ weights candidate signed `FP16` scales across all 28 polarity/clipping ratios before the intra-group error-feedback sweep, followed by closed-form Pass-2 scale polish gated monotonically per row against multi-ratio RTN.

### 3.3 Shadowless `PRIMAL` Discrete + Log-Scale Optimization & Top-K/Tail KL

Implemented in [`prime_quant/primal.py`](prime_quant/primal.py) (PTQ healing) and [`prime_quant/scratch_train.py`](prime_quant/scratch_train.py) (from-scratch pretraining):

- **Zero Master Weights:** Stores only compressed indices `q` (`uint8`/`int8`), `int8` vote accumulators `vote_buf`, and per-group scales (`log_mul` for PTQ; scale-invariant polarity-flippable `d_scale_unit * d_mul` for from-scratch training via `FP16` STE `d_cont + (d_f16 - d_cont).detach()`).
- **Kronecker Fisher Preconditioning:** Normalizes raw weight gradients by factored curvature $\tilde{g}_{\text{out}, i}\,\tilde{h}_{\text{in}, j}$ and local non-uniform codebook step width $|d_{i,g}|\,\Delta c(q_{i,j})$, applying dead-zone proximal thresholding $\tau_{\text{dead}}$ and stochastic rounding into `vote_buf`, with zero-sync $O(N)$ priority-weighted thinning in `PrimeScratchLinear.commit_votes()`.
- **Exact Top-K + Tail-Bucket Token-KL (`topk_tail_kl_loss`):** Computes exact KL divergence using only Top-128 teacher logits (`FP16`) + exact `logsumexp` (`25 MB` RAM total across `32,768` tokens vs `16.8 GB` for full `128,256`-vocab logits) by routing all remaining `V - K` tokens into an exact complement tail probability $p_{\text{tail}} = 1 - \sum_{k=1}^K p_{\text{top}, k}$.

---

## 4. Repository Layout

```text
PRIME-Quant/
├── prime_quant/
│   ├── __init__.py          # Unified public API exports
│   ├── codebooks.py         # P2_G32, Q2_G32, P4_G32/G64 LUTs, OpenCL hex constants & bit-packers
│   ├── transforms.py        # FP64 MHA/GQA Walsh-Hadamard head rotations & SwiGLU equilibration
│   ├── gptq.py              # Schur-Metric Asymmetric Cholesky-GPTQ + <260 MB 16K-row vocab streaming
│   ├── primal.py            # Shadowless PrimalLUTLinear, FastKroneckerP4Module & Top-K/Tail KL
│   ├── scratch_train.py     # From-scratch PrimeScratchLinear (0 master weights) & PrimeQATLinear
│   └── live_runtime.py      # In-VRAM PrimeLiveModule, Triton JIT unpackers & meta SafeTensors v2 I/O
├── kernels/
│   ├── prime_swar_opencl.cl # AMDGPU Wave32 (gfx1200 RDNA4 / gfx1013 RDNA2) OpenCL GEMV & INT8 quant
│   └── prime_simd_cpu.h     # Freestanding C99 x86_64 AVX2 (pshufb) + ARM64 NEON (tbl) CPU kernels
├── pipelines/
│   ├── quantize_llama3_p2_primal.py   # End-to-end Llama-3 8B -> 2.75 GiB STH3 v2 P2_G32 + PRIMAL
│   ├── quantize_wan22_full_p4.py      # End-to-end 100% Full P4_0 Wan 2.2 TI2V-5B + UMT5-XXL builder
│   ├── bench_wan22_prime_hf.py        # Wan 2.2 TI2V-5B BF16 vs PRIME-Quant T2V parity & visual suite
│   ├── quantize_flux_schnell_full_p4.py # End-to-end 100% Full P4_0 FLUX.1-schnell 12B + T5-XXL builder
│   ├── bench_flux_schnell_prime_hf.py # FLUX.1-schnell 6-prompt 1024x1024 BF16 vs PRIME-Quant parity suite
│   ├── stress_test_hf_showcase.py     # Multi-aspect/typography FLUX + end-to-end FLUX->Wan2.2 I2V suite
│   ├── quantize_sdxl_q2_p4_primal.py  # End-to-end 2-bit Q2_G32 / 4-bit P4_G32 SDXL UNet builder
│   ├── quantize_inkling2_p2.py        # End-to-end Inkling-2-Mini 26.4B MoE -> 8.83 GB / 10.87 GB P2/P4
│   ├── inkling2_kernels.py            # Fused Triton decode kernels (ShortConv, MsgGate, AttnRes, DecodeAttn)
│   ├── chat_inkling2_p2.py            # Single-HIP-Graph 52-56 tok/s Inkling-2-Mini inference & chat runner
│   └── train_tinystories_10m_scratch.py # 10M TinyStories BF16 vs QAT vs Shadowless P4/P2 benchmark
├── benchmarks/
│   └── verified_results.json          # Verified PPL, SNR, KLD, PSNR/SSIM, VRAM & tok/s metrics
├── tests/
│   └── test_prime_quant.py            # Unit, Triton GPU, SafeTensors meta, PRIMAL, Scratch, MoE & SIMD tests
├── pyproject.toml
└── LICENSE
```

---

## 5. Quickstart & Usage

### Run the Full Test Suite (Python + GPU Triton + C99 AVX2 SIMD)
```bash
pytest tests/test_prime_quant.py -v
```

### 1. Quantize `Wan 2.2 TI2V-5B` + `UMT5-XXL` to 100% Full `P4_0` (`6.01 GB` Total VRAM, Zero BF16)
```bash
python pipelines/quantize_wan22_full_p4.py \
    --model-path /path/to/Wan2.2-TI2V-5B-Diffusers \
    --out-dir ./checkpoints_wan22_p4
```

Load directly into `torch.device("meta")` skeletons in `< 1.5s`:
```python
import torch
from transformers import AutoConfig, UMT5EncoderModel
from diffusers import WanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
from prime_quant import load_prime_safetensors

te_cfg = AutoConfig.from_pretrained("/path/to/Wan2.2-TI2V-5B-Diffusers", subfolder="text_encoder")
with torch.device("meta"):
    text_encoder = UMT5EncoderModel(te_cfg)
load_prime_safetensors(text_encoder, "./checkpoints_wan22_p4/wan22_umt5_xxl_full_p4.safetensors", device="cuda")

dit_cfg = WanTransformer3DModel.load_config("/path/to/Wan2.2-TI2V-5B-Diffusers", subfolder="transformer")
with torch.device("meta"):
    transformer = WanTransformer3DModel.from_config(dit_cfg)
transformer.rope = WanRotaryPosEmbed(dit_cfg["attention_head_dim"], tuple(dit_cfg["patch_size"]), dit_cfg["rope_max_seq_len"])
load_prime_safetensors(transformer, "./checkpoints_wan22_p4/wan22_ti2v_5b_dit_full_p4.safetensors", device="cuda")
```

### 2. Quantize & Distill `Llama-3 8B` to `2.75 GiB` Pure-Prime `P2_G32` (`STH3` v2)
```bash
python pipelines/quantize_llama3_p2_primal.py \
    --model-path /path/to/Meta-Llama-3-8B-Instruct \
    --wikitext-parquet-dir /path/to/wikitext-2-raw-v1 \
    --out-bin ./llama3_8b_p2_primal_swar.bin
```

### 3. Quantize & Heal `SDXL` `UNet2DConditionModel` (`2.50 bpw` `Q2_G32` or `4.50 bpw` `P4_G32`)
```bash
python pipelines/quantize_sdxl_q2_p4_primal.py \
    --model-path /path/to/stable-diffusion-xl-base-1.0 \
    --out-safetensors ./sdxl_unet_q2_primal.safetensors \
    --bits 2
```

### 4. Train a `10M` TinyStories Llama From Scratch at `P4_G32` & `P2_G32` (QAT-STE & Zero-Master-Weight Shadowless)
```bash
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python pipelines/train_tinystories_10m_scratch.py \
    --out-dir ./tinystories_10m_out \
    --steps 2000 \
    --eval-every 500
```

### 5. Quantize & Run `Inkling-2-Mini` (`26.4B` MoE -> `8.83 GB` / `10.87 GB`, `52-56 tok/s` on 16 GB GPU)
```bash
# Quantize (loop_top8 hybrid: 10.87 GB VRAM, 0.0542 KLD, 97.5% Python Top-1)
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python pipelines/quantize_inkling2_p2.py \
    --model-path /path/to/Inkling-2-Mini \
    --out-safetensors ./inkling2_mini_p2_looptop8.safetensors \
    --protect-layers 5,8,9,11,12,14,15,16

# Run 100% on 16 GB GPU (single HIP/CUDA graph, up to 16K context)
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python pipelines/chat_inkling2_p2.py \
    --src-model /path/to/Inkling-2-Mini \
    --checkpoint ./inkling2_mini_p2_looptop8.safetensors \
    --max-cache-len 16384 --max-new-tokens 8192 --max-thinking-tokens 900 \
    --interactive
```

### 6. Quantize & Benchmark `FLUX.1-schnell` (`12B` MMDiT + `4.76B` T5-XXL -> `9.37 GB`, Zero CPU Offload)
```bash
# Quantize all 671/671 linear layers (169 T5-XXL + 502 12B MMDiT) to V3_P4_0
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python pipelines/quantize_flux_schnell_full_p4.py \
    --model-path /path/to/FLUX.1-schnell \
    --out-dir ./checkpoints_flux_schnell_p4

# Run 6-prompt 1024x1024 BF16 vs. 100% GPU-resident PRIME-Quant parity benchmark
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python pipelines/bench_flux_schnell_prime_hf.py \
    --model-path /path/to/FLUX.1-schnell \
    --ckpt-dir ./checkpoints_flux_schnell_p4
```

### 7. Quantize & Run `Nanbeige4.3-3B-PRIME-VAULT` (`2.35 GB` `P4_G32`, `62.5–115.3 tok/s` RDNA4 HIP Graph + `T=5` Spec + `32K` VAULT)
```bash
# Run standalone CLI / OpenAI server (auto-downloads from batteryphil/Nanbeige4.3-3B-PRIME-VAULT)
# Full-step RDNA4 HIP Graph + lossless T=5 prompt-lookup speculative verify ON by default:
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python portable_nanbeige43/run_nanbeige_prime.py -p "What is 17 * 23? Answer briefly."

# Enable bundled 2.17M FastKAN inter-loop bridge (19/20 GSM8K) or VAULT 32K O(1) KV (~3.14 GB peak VRAM):
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python portable_nanbeige43/run_nanbeige_prime.py --kan-mode on --think -p "Solve..."
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python portable_nanbeige43/run_nanbeige_prime.py --vault-budget 2048 --serve --port 8080
```

---

### 8. `InklingSmartEngine` + Mid-Thought TIR Daily Driver (`91.94%` Unseen Accuracy)

`prime-quant/inkling-2-mini` (`inkling2_mini_p3_loop12.safetensors`, served via [`pipelines/prime_quant_server.py`](pipelines/prime_quant_server.py) on `127.0.0.1:8088`) now routes coding, stateful Python tracing, math, and multi-constraint logic prompts automatically through [`InklingSmartEngine`](pipelines/inkling_smart_engine.py) + [`InterleavedTIRRunner`](pipelines/inkling_tir.py) while keeping casual chat, long file summarization (`>2400` chars), JSON extraction, and `smart_mode="off"` on the zero-overhead single-pass path (`~85–87 tok/s` HIP graph).

Verified head-to-head on **62 strictly unseen tasks** (`20` `code_trace` `seed=202612` + `10` `GSM8K test` + `32` `eval32` across `math_mod`, `logic_trap`, `code_trace`, `code_write`) and **10 WikiText-2 validation passages** on **RX 9060 XT (`benchmarks/intelligence_campaign_results.json`)**:

| Mode / Architecture | Combined (`62`) | Suite A (`30`) | Suite B (`eval32`) | WT2 PPL | Speed (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`base_p3`** (native 3-pass HIP graph) | `48/62` (`77.42%`) | `22/30` (`12/20` + `10/10`) | `26/32` (`81.25%`) | `7.5607` | `87.10–87.51` |
| **`track_a_steermoe_als`** (`ALS alpha=0.25`) | `48/62` (`77.42%`) | `22/30` (`12/20` + `10/10`) | `26/32` (`81.25%`) | **`7.5600`** | **`87.20–87.45`** |
| **`track_b_router_msg`** (native core GRPO) | `49/62` (`79.03%`) | `23/30` (`13/20` + `10/10`) | `26/32` (`81.25%`) | `7.5966` | `87.18–87.51` |
| **`track_c_tir`** (`base_p3` + mid-thought Python) | **`57/62` (`91.94%`)** | **`30/30` (`100.0%`)** | **`27/32` (`84.38%`)** | `7.5607` | `86.78–86.83` |
| **`combined_winner`** (`track_b` + `TIR`) | **`57/62` (`91.94%`)** | **`30/30` (`100.0%`)** | **`27/32` (`84.38%`)** | `7.5966` | `86.75–86.91` |

```bash
# Live daily driver (`prime-quant/inkling-2-mini-swarm` default; pure base p3_loop12 + KAN 0.75, no native delta)
systemctl --user restart prime-quant-server.service
python benchmarks/bench_intelligence_campaign.py
```

---

### 9. Part 1 Lossless Speedups & Decentralized 4-Agent `SmolSwarm` (`135/160` Full-16 Solo, `39/60` Raw Hard-6 Swarm)

All speedups below operate at **`0 MB` extra GPU VRAM** on a single **16 GB RX 9060 XT (ROCm 7.2)** using pure base `p3_loop12 + FastKAN 0.75` (no native delta by default):
- **Shared byte-identical swarm prefix** across `architect`, `builder_a`, `builder_b`, `verifier` (`pipelines/inkling_swarm.py`, `--- AGENT ROLE ---` marker).
- **8-slot LRU CPU-RAM exact KV prefix snapshot cache** (`pipelines/vault_inkling_cache.py`, synchronous `.detach().cpu().clone()` safe on ROCm & CUDA).
- **`T=5` batched HIP-Graph speculative decoding with `KAN 0.75`** + rolling `8,192`-token cross-turn suffix corpus (`pipelines/speculative_inkling2.py`, `pipelines/chat_inkling2_p2.py`).

#### `BBW-Local` (`180s` timeout, `max_tokens=4096`, separate from Unbiased Bob's private 86-task BBW)
- **Full 16-Task Solo Greedy (`inkling_p3_minimal_greedy_fast`):** **`135/160` (`84.38%`) final & raw**, `11/16` perfect `10/10`s, **`0/16` timeouts**, `0` JSON/parse errors, `12.91m` (`774.3s`), **`82.8 tok/s`** effective, `14,441.9 MiB` peak VRAM — beats pre-speedup Solo Greedy (`125/160` final / `130/160` raw, `52.1 tok/s`, `15,976.6 MiB`) by **`+10` final / `+5` raw / `1.59×` speed / `-1,535 MiB` VRAM** and Unsloth `IQ3_XXS` Greedy (`128/160`, `43.8 tok/s`, `23.03m`) by **`+7` pts / `1.89×` speed**.
- **Hard-6 4-Agent Swarm A/B (`--delta base` vs `--delta v1`):**
  - **Base Swarm Fast (`--delta base`, default):** **`29/60` (`48.33%`) final, `39/60` (`65.00%`) raw** (all-time raw Hard-6 record; `3/6` TO, `58.4 tok/s`, `14,684.0 MiB`) — **`+93%` final** vs pre-speedup Base Swarm (`15/60`, `6/6` TO, `37.9 tok/s`) and **`+12` final / `+7` raw** vs `S2v1 Swarm Fast` (`17/60` final / `32/60` raw, `4/6` TO, `63.4 tok/s`). Ties Unsloth Greedy Hard-6 (`29/60`) even with `-15` TO penalty.
- **Public HF repos synced to pure base `p3_loop12 + KAN 0.75`:** [`batteryphil/Inkling-2-Mini-Swarm-PRIME-Quant`](https://huggingface.co/batteryphil/Inkling-2-Mini-Swarm-PRIME-Quant) and [`batteryphil/Inkling-2-Mini-PRIME-Quant`](https://huggingface.co/batteryphil/Inkling-2-Mini-PRIME-Quant).
- **Negative experiments logged cleanly (disabled by default):** Naive serial LoopSpec (`P1→T=5`, `pipelines/probe_loopspec.py`) lost (`0.56×–0.79×`); EAGLE-3 v1 (`10.43M` / `20.9 MB`, `pipelines/inkling_eagle3.py`, opt-in `--eagle-drafter`) ran `0.44×–0.70×` slower live due to `9.62 ms` eager `draft_k4`.

---

## 10. License

**Apache License 2.0** — 100% free and open source for everyone (personal, academic, research, and commercial use, with zero royalties or restrictions). See [`LICENSE`](LICENSE). Upstream quantized base models retain their respective upstream licenses (noted in each HuggingFace model card).
