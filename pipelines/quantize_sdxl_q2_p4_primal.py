#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
2-Bit (`Q2_G32`) & 4-Bit (`P4_G32`) SDXL UNet Quantizer + Native-Trajectory `PRIMAL` Healer
===========================================================================================
Compresses a `2.57B` `StableDiffusionXLPipeline` `UNet2DConditionModel` (`5.14 GB` FP16) into:
  - **2-Bit Hybrid Mode (`--bits 2`, `~860 MB` VRAM, `5.97x` smaller):**
    `Q2_G32` (`[-2, -1, 0, +1] * ±d`, `2.50 bpw`) across interior `Conv2d` & `Linear` blocks +
    `P4_G32` (`[-127..+101] * ±d`, `4.50 bpw`) on `time_embedding`, `add_embedding`, `downsamplers`,
    `upsamplers`, `conv_shortcut`, outer blocks (`down_blocks.0`, `up_blocks.2`), and cross-attn `K/V`.
  - **4-Bit Full Prime Mode (`--bits 4`, `~1.45 GB` VRAM, `3.54x` smaller):**
    `P4_G32` (`4.50 bpw`) across all quantized `Conv2d` and `Linear` layers.

Key Algorithmic Steps:
  1. Tap-isolated `Conv2d` `[C_out * kH * kW, C_in]` mapping (`weight_to_2d_tap_separated`).
  2. Native `768x1024` trajectory input Hessian capture + Schur-Metric `gptq_quantize_prime`.
  3. Shadowless `FastKroneckerP4Module` CFG-guided `L1 + MSE` trajectory `PRIMAL` polish (with frozen
     `GroupNorm` parameters so high-frequency micro-texture stays grain-free).
  4. SafeTensors v2 export (`save_prime_safetensors`) loadable into a `torch.device("meta")` UNet
     skeleton in `<0.1s` via `load_prime_safetensors`.

Usage:
    python pipelines/quantize_sdxl_q2_p4_primal.py \
        --model-path /path/to/sdxl-base-1.0 \
        --out-safetensors ./sdxl_unet_q2_primal.safetensors \
        --bits 2
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (  # noqa: E402
    FastKroneckerP4Module,
    get_submod,
    gptq_quantize_prime,
    load_prime_safetensors,
    reconstruct_from_2d,
    save_prime_safetensors,
    set_submod,
    weight_to_2d_tap_separated,
)

CALIB_PROMPTS: List[str] = [
    "RAW portrait photograph in warm golden sunrise light in a lavender meadow, natural skin texture, 85mm DSLR f/1.4",
    "Photorealistic library study lit by warm table lamps, detailed books and leather armchair, crisp shadows, 35mm lens",
    "Cinematic night street photography in Tokyo, neon reflections on wet asphalt, clear umbrella, subtle film grain",
    "Architectural photograph of a modern glass cliffside residence above turquoise ocean surf at sunset, 8k photorealistic",
    "Misty alpine lake surrounded by tall pine mountains at dawn, mirror water reflection, crisp foreground granite rocks",
    "Close-up studio portrait with soft natural window daylight, sharp iris catchlights, fine fabric weave",
    "Sunlit minimalist interior with floor-to-ceiling windows and natural oak flooring, architectural digest photography",
    "Coastal sunset photograph along wet sand, ocean spray catching warm golden rim light, 50mm prime lens",
]

NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, plastic texture, airbrushed, cgi, deformed anatomy, watermark, text"
)


def _to_cpu_rec(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_to_cpu_rec(v) for v in obj)
    if isinstance(obj, list):
        return [_to_cpu_rec(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_cpu_rec(v) for k, v in obj.items()}
    return obj


def _to_dev_rec(obj: Any, device: str, float_dtype: Optional[torch.dtype] = None) -> Any:
    if isinstance(obj, torch.Tensor):
        if float_dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=float_dtype).clone()
        return obj.to(device=device).clone()
    if isinstance(obj, tuple):
        return tuple(_to_dev_rec(v, device, float_dtype) for v in obj)
    if isinstance(obj, list):
        return [_to_dev_rec(v, device, float_dtype) for v in obj]
    if isinstance(obj, dict):
        return {k: _to_dev_rec(v, device, float_dtype) for k, v in obj.items()}
    return obj


def classify_sdxl_unet_module(name: str, mod: nn.Module, bits: int = 2) -> Optional[str]:
    if not isinstance(mod, (nn.Linear, nn.Conv2d)):
        return None
    if mod.weight.numel() < 16384 or name in ("conv_in", "conv_out"):
        return None
    if isinstance(mod, nn.Conv2d) and mod.groups != 1:
        return None
    if bits == 4:
        return "p4_0"
    if (
        name.startswith(("time_embedding", "add_embedding"))
        or "conv_shortcut" in name
        or "downsamplers" in name
        or "upsamplers" in name
        or name.startswith("down_blocks.0.")
        or name.startswith("up_blocks.2.")
        or ".time_emb_proj" in name
        or ".attn2.to_k" in name
        or ".attn2.to_v" in name
    ):
        return "p4_0"
    return "q2_0"


def build_sdxl_unet_prime(
    model_path: str,
    out_safetensors: str,
    bits: int = 2,
    steps_infer: int = 8,
    primal_steps: int = 40,
    device: str = "cuda",
) -> Dict[str, Any]:
    from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel

    t0 = time.perf_counter()
    pipe = StableDiffusionXLPipeline.from_pretrained(model_path, torch_dtype=torch.float16, use_safetensors=True, local_files_only=True)
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)

    target_mods: Dict[str, str] = {}
    for name, mod in pipe.unet.named_modules():
        fmt = classify_sdxl_unet_module(name, mod, bits=bits)
        if fmt is not None:
            target_mods[name] = fmt

    hessians_gpu: Dict[str, torch.Tensor] = {}
    h_counts: Dict[str, int] = {}
    snaps_sdxl: List[Tuple[Any, Any, torch.Tensor]] = []
    hooks = []
    call_idx = [0]

    def _make_in_hook(mname: str, mod_obj: nn.Module):
        def _hk(_m, inp):
            if (call_idx[0] % 2) != 0:
                return
            x = inp[0].detach()
            if isinstance(mod_obj, nn.Linear):
                xf = x.reshape(-1, x.shape[-1])
            elif isinstance(mod_obj, nn.Conv2d) and mod_obj.groups == 1 and mod_obj.weight.shape[1] >= 32:
                xf = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
            else:
                return
            if xf.shape[1] > 4096:
                return
            if xf.shape[0] > 256:
                xf = xf[torch.randint(0, xf.shape[0], (256,), device=xf.device)]
            xf32 = xf.float()
            hc = xf32.T @ xf32
            hessians_gpu[mname] = hc if mname not in hessians_gpu else (hessians_gpu[mname] + hc)
            h_counts[mname] = h_counts.get(mname, 0) + int(xf32.shape[0])
        return _hk

    for mname in target_mods:
        m_obj = get_submod(pipe.unet, mname)
        hooks.append(m_obj.register_forward_pre_hook(_make_in_hook(mname, m_obj)))

    def _snap_hook(_m, args, kwargs, output):
        ci = call_idx[0]
        call_idx[0] += 1
        if (ci % 2) == 0:
            out_t = output[0] if isinstance(output, tuple) else output.sample
            snaps_sdxl.append((_to_cpu_rec(args), _to_cpu_rec(kwargs), out_t.detach().float().cpu()))

    hooks.append(pipe.unet.register_forward_hook(_snap_hook, with_kwargs=True))

    with torch.no_grad():
        for ci, cpr in enumerate(CALIB_PROMPTS):
            gen = torch.Generator(device=device).manual_seed(9100 + ci)
            _ = pipe(prompt=cpr, negative_prompt=NEGATIVE_PROMPT, width=768, height=1024, num_inference_steps=steps_infer, guidance_scale=5.0, generator=gen)

    for hk in hooks:
        hk.remove()
    hooks.clear()

    hessians_cpu = {k: (v.detach().clone() / float(max(1, h_counts[k]))).cpu() for k, v in hessians_gpu.items()}
    hessians_gpu.clear()
    pipe.text_encoder.to("cpu")
    pipe.text_encoder_2.to("cpu")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()

    q_specs_gptq: Dict[str, Tuple[str, bool, torch.Tensor, torch.Tensor]] = {}
    for mname, fmt in target_mods.items():
        mod = get_submod(pipe.unet, mname)
        w2_pad, _, cols, orig_shape, tap_perm = weight_to_2d_tap_separated(mod)
        hm = hessians_cpu.pop(mname, None)
        q_c, d_c, w2_deq = gptq_quantize_prime(
            w2_pad, cols, fmt=fmt, group_size=32, H_in=hm, device=device, max_frob_ratio=1.35
        )
        mod.weight.data.copy_(reconstruct_from_2d(w2_deq[:, :cols], orig_shape, tap_perm, mod.weight.dtype).to(mod.weight.device))
        q_specs_gptq[mname] = (fmt, tap_perm, q_c, d_c)
    gc.collect()
    torch.cuda.empty_cache()

    # Preserve exact FP16 mantissa of frozen unquantized layers (`conv_in`, `conv_out`, `GroupNorm`, etc.)
    # before casting `unet_stu` to `bfloat16` for stable PRIMAL training.
    q_pfxs = tuple(f"{m}." for m in q_specs_gptq)
    orig_fp16_unquant = {
        pname: p.detach().cpu().clone()
        for pname, p in pipe.unet.named_parameters()
        if not pname.startswith(q_pfxs)
    }

    unet_stu = pipe.unet.to(dtype=torch.bfloat16)
    for p in unet_stu.parameters():
        p.requires_grad_(False)

    p_mods: Dict[str, FastKroneckerP4Module] = {}
    for mname, (fmt, tap_perm, q_c, d_c) in q_specs_gptq.items():
        orig = get_submod(unet_stu, mname)
        pm = FastKroneckerP4Module(orig, q_c.to(device), d_c.to(device), tap_perm=tap_perm, compute_dtype=torch.bfloat16, fmt=fmt).to(device)
        pm.tau_dead = 1.35
        set_submod(unet_stu, mname, pm)
        p_mods[mname] = pm

    unet_stu.enable_gradient_checkpointing()
    lm_params = [m.log_mul for m in p_mods.values()]
    opt = torch.optim.AdamW([{"params": lm_params, "lr": 1.5e-3, "weight_decay": 0.0}])

    snap_rng = torch.Generator().manual_seed(9100)
    snap_perm = torch.randperm(len(snaps_sdxl), generator=snap_rng).tolist()
    snap_cur = 0
    warmup = 6
    tot_flips = 0
    for step in range(1, primal_steps + 1):
        lr_m = (step / float(warmup)) if step <= warmup else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, primal_steps - warmup))))
        opt.param_groups[0]["lr"] = 1.5e-3 * lr_m
        cos_v = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, primal_steps - 1)))
        vg = (0.45 + 0.45 * cos_v) if step > warmup else 0.0
        thresh = int(round(22 - 3 * cos_v))
        max_flips = int(round(4 + 8 * cos_v))
        for m in p_mods.values():
            m.vote_gain = vg

        opt.zero_grad(set_to_none=True)
        if snap_cur >= len(snap_perm):
            snap_perm = torch.randperm(len(snaps_sdxl), generator=snap_rng).tolist()
            snap_cur = 0
        args_c, kw_c, eps_t_c = snaps_sdxl[snap_perm[snap_cur]]
        snap_cur += 1
        args_d = list(_to_dev_rec(args_c, device, torch.bfloat16))
        kw_d = _to_dev_rec(kw_c, device, torch.bfloat16)
        if args_d and isinstance(args_d[0], torch.Tensor):
            args_d[0] = args_d[0].detach().requires_grad_(True)
        elif "sample" in kw_d and isinstance(kw_d["sample"], torch.Tensor):
            kw_d["sample"] = kw_d["sample"].detach().requires_grad_(True)
        eps_t = eps_t_c.to(device, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_s = unet_stu(*args_d, **kw_d)
            eps_s = (out_s[0] if isinstance(out_s, tuple) else out_s.sample).float()
        eu_s, ec_s = eps_s.chunk(2, dim=0)
        eu_t, ec_t = eps_t.chunk(2, dim=0)
        loss = F.l1_loss(eu_s + 5.0 * (ec_s - eu_s), eu_t + 5.0 * (ec_t - eu_t)) + 0.5 * F.mse_loss(eps_s, eps_t)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(lm_params, 1.0)
        if torch.isfinite(gn):
            opt.step()
            if step > warmup:
                tot_flips += sum(m.apply_flips(thresh, max_flips) for m in p_mods.values())

    unet_stu.disable_gradient_checkpointing()
    for mname, pm in p_mods.items():
        _, _, lm = pm.to_live_module(device="cpu")
        set_submod(unet_stu, mname, lm)
    unet_stu.to("cpu")
    with torch.no_grad():
        for pname, orig_t in orig_fp16_unquant.items():
            parts = pname.split(".")
            parent = get_submod(unet_stu, ".".join(parts[:-1])) if len(parts) > 1 else unet_stu
            parent._parameters[parts[-1]] = nn.Parameter(orig_t, requires_grad=False)
    unet_cfg = dict(unet_stu.config)
    f_bytes = save_prime_safetensors(unet_stu, out_safetensors, extra_meta={"model": f"SDXL-UNet-{bits}Bit-PRIMAL"})
    del unet_stu, pipe, p_mods
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        fresh_unet = UNet2DConditionModel.from_config(unet_cfg)
    st = load_prime_safetensors(fresh_unet, out_safetensors, device=device, compute_dtype=torch.float16)
    print(f"[SUCCESS] Saved {out_safetensors} ({round(f_bytes/1e6, 2)} MB, VRAM={st['resident_vram_mb']} MB, flips={tot_flips}) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return {**st, "total_flips": tot_flips}


def main() -> None:
    ap = argparse.ArgumentParser(description="SDXL UNet 2-Bit (Q2_G32) / 4-Bit (P4_G32) Cholesky-GPTQ + PRIMAL Builder")
    ap.add_argument("--model-path", required=True, help="Path to local SDXL diffusers checkpoint")
    ap.add_argument("--out-safetensors", required=True, help="Output .safetensors path")
    ap.add_argument("--bits", type=int, choices=[2, 4], default=2, help="Target quantization tier (2 or 4)")
    ap.add_argument("--primal-steps", type=int, default=40, help="Number of trajectory PRIMAL steps")
    ap.add_argument("--device", default="cuda", help="Target compute device (default: cuda)")
    args = ap.parse_args()
    build_sdxl_unet_prime(args.model_path, args.out_safetensors, bits=args.bits, primal_steps=args.primal_steps, device=args.device)


if __name__ == "__main__":
    main()
