#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Thorough BF16 Teacher vs. 100% Full-Prime (`V3_P4_0`) Verification & Visual Proof Suite
for `FLUX.1-schnell` (12B MMDiT + 4.8B T5-XXL, Apache-2.0) on a single 16 GB RX 9060 XT.

Tests 6 diverse 1024x1024 prompts with identical fixed seeds:
  1. Photorealistic portrait (skin pores, eye speculars, fine hair)
  2. Crisp typography ("PRIME-QUANT" glowing neon sign — notorious failure mode for bad quants!)
  3. Architectural detail (Gothic cathedral stained glass & stone carvings)
  4. Macro wildlife (hummingbird feathers & water droplets)
  5. Complex hands & craft (watchmaker assembling gears)
  6. Cinematic sci-fi landscape (Martian rover & atmospheric dust)

Compares BF16 Teacher (requires CPU offload since 33.3 GB > 16 GB VRAM) vs.
100% Full-Prime (`V3_P4_0`, 100% GPU-resident with ZERO CPU offload in ~10 GB VRAM!).
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import load_prime_safetensors  # noqa: E402

TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "01_portrait_skin",
        "seed": 42,
        "prompt": (
            "Photorealistic close-up portrait of a weathered sailor in golden hour sunlight, "
            "natural skin pores, fine silver beard hairs, sharp eye catchlights, 85mm f/1.8 lens."
        ),
    },
    {
        "id": "02_neon_typography",
        "seed": 1337,
        "prompt": (
            "A bright glowing neon sign reading 'PRIME-QUANT' mounted on a dark wet brick wall "
            "in a rainy cyberpunk alley at night, razor-sharp letters, cyan and magenta reflections."
        ),
    },
    {
        "id": "03_cathedral_arch",
        "seed": 2026,
        "prompt": (
            "Grand Gothic stone cathedral interior, towering ribbed vaults, golden sunbeams "
            "streaming through intricate rose stained glass windows, ultra-detailed architectural photo."
        ),
    },
    {
        "id": "04_macro_wildlife",
        "seed": 777,
        "prompt": (
            "National Geographic macro photograph of an iridescent emerald hummingbird hovering "
            "beside a crimson hibiscus flower, crisp wing feathers and glistening morning dew drops."
        ),
    },
    {
        "id": "05_hands_watchmaker",
        "seed": 9001,
        "prompt": (
            "Close-up photograph of a master watchmaker's hands using brass tweezers to place a "
            "tiny golden gear inside a mechanical pocket watch on a dark oak workbench, warm lamp."
        ),
    },
    {
        "id": "06_mars_rover",
        "seed": 31415,
        "prompt": (
            "Cinematic wide-angle photograph of a rugged six-wheeled Mars exploration rover "
            "climbing a crimson rocky ridge under a dusty amber sky with dramatic sunset shadows."
        ),
    },
]


def read_sysfs_vram_mb() -> float:
    best_used, best_tot = 0.0, 0.0
    for tp in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        up = tp.replace("mem_info_vram_total", "mem_info_vram_used")
        try:
            tot = int(open(tp).read().strip())
            used = int(open(up).read().strip())
            if tot > best_tot:
                best_tot = tot
                best_used = used / (1024.0 * 1024.0)
        except OSError:
            pass
    return round(best_used, 1)


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse < 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def compute_ssim(a: np.ndarray, b: np.ndarray) -> float:
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    h = (ya.shape[0] // 8) * 8
    w = (ya.shape[1] // 8) * 8
    ya = ya[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb = yb[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a, mu_b = ya.mean(axis=1), yb.mean(axis=1)
    var_a, var_b = ya.var(axis=1), yb.var(axis=1)
    cov = ((ya - mu_a[:, None]) * (yb - mu_b[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    return float(np.mean(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))))


def save_side_by_side(ref_im: Image.Image, pq_im: Image.Image, out_png: Path, title: str, psnr: float, ssim: float) -> None:
    w, h = ref_im.size
    header_h = 38
    pad = 10
    canvas = Image.new("RGB", (w * 2 + pad * 3, h + header_h + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"{title}  |  LEFT: BF16 Teacher (33.3 GB)  vs  RIGHT: PRIME-Quant 100% P4_0 (~9.2 GB)  |  PSNR: {psnr:.2f} dB  |  SSIM: {ssim:.4f}", fill=(235, 242, 255))
    canvas.paste(ref_im, (pad, header_h))
    canvas.paste(pq_im, (w + pad * 2, header_h))
    canvas.save(out_png)


def save_overview_grid(pairs: List[Tuple[str, Image.Image, Image.Image, float, float]], out_png: Path) -> None:
    tw = 420
    pad = 10
    hdr = 34
    rows = len(pairs)
    canvas = Image.new("RGB", (tw * 2 + pad * 3, rows * (tw + hdr) + pad), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    for r, (cid, im_r, im_p, psnr, ssim) in enumerate(pairs):
        y = pad + r * (tw + hdr)
        draw.text((pad, y + 6), f"{cid}  |  BF16 (left) vs PRIME-Quant P4_0 (right)  |  PSNR={psnr:.2f} dB  SSIM={ssim:.4f}", fill=(230, 240, 255))
        canvas.paste(im_r.resize((tw, tw), Image.Resampling.LANCZOS), (pad, y + hdr))
        canvas.paste(im_p.resize((tw, tw), Image.Resampling.LANCZOS), (tw + pad * 2, y + hdr))
    canvas.save(out_png)


def run_bf16_reference(
    model_path: str, cases: List[Dict[str, Any]], size: int, steps: int, out_dir: Path
) -> Tuple[Dict[str, Image.Image], Dict[str, Any]]:
    from diffusers import FluxPipeline

    print("\n=== [1/2] Running BF16 Teacher Reference (FLUX.1-schnell, sequential CPU offload) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    pipe = FluxPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.vae.enable_tiling()
    pipe.vae.tile_sample_min_size = 512
    pipe.vae.tile_latent_min_size = 64
    pipe.vae.tile_overlap_factor = 0.25
    # 23.8 GB BF16 DiT + 9.5 GB T5-XXL cannot fit on 16 GB GPU without sequential offload!
    pipe.enable_sequential_cpu_offload()
    load_s = round(time.perf_counter() - t_load0, 2)

    images: Dict[str, Image.Image] = {}
    timings: Dict[str, float] = {}
    peak_alloc, peak_sysfs = 0.0, 0.0

    for tc in cases:
        torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cpu").manual_seed(tc["seed"])
        t0 = time.perf_counter()
        with torch.inference_mode():
            im = pipe(
                prompt=tc["prompt"],
                height=size,
                width=size,
                num_inference_steps=steps,
                guidance_scale=0.0,
                max_sequence_length=256,
                generator=gen,
            ).images[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        ps = read_sysfs_vram_mb()
        peak_alloc = max(peak_alloc, pa)
        peak_sysfs = max(peak_sysfs, ps)
        images[tc["id"]] = im
        timings[tc["id"]] = dt
        im.save(out_dir / f"{tc['id']}_bf16.png")
        print(f"  [BF16] {tc['id']}: {dt:.2f}s | peak_alloc={pa} MB | sysfs={ps} MB", flush=True)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return images, {
        "mode": "bf16_sequential_cpu_offload_baseline",
        "load_sec": load_s,
        "timings_sec": timings,
        "mean_sec_per_image": round(float(np.mean(list(timings.values()))), 2),
        "peak_torch_alloc_mb": peak_alloc,
        "peak_sysfs_vram_mb": peak_sysfs,
    }


def run_prime_quant(
    model_path: str, t5_ckpt: str, dit_ckpt: str, cases: List[Dict[str, Any]], size: int, steps: int, out_dir: Path
) -> Tuple[Dict[str, Image.Image], Dict[str, Any]]:
    from diffusers import AutoencoderKL, FluxPipeline, FluxTransformer2DModel
    from diffusers.models.embeddings import FluxPosEmbed
    from transformers import CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

    print("\n=== [2/2] Running 100% Full-Prime (`V3_P4_0`) Zero-CPU-Offload on RX 9060 XT ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    tok1 = CLIPTokenizer.from_pretrained(model_path, subfolder="tokenizer", local_files_only=True)
    tok2 = T5TokenizerFast.from_pretrained(model_path, subfolder="tokenizer_2", local_files_only=True)
    te1 = CLIPTextModel.from_pretrained(
        model_path, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()

    t5_cfg = T5Config.from_pretrained(model_path, subfolder="text_encoder_2", local_files_only=True)
    with torch.device("meta"):
        te2 = T5EncoderModel(t5_cfg)
    st_t5 = load_prime_safetensors(te2, t5_ckpt, device="cuda", compute_dtype=torch.bfloat16)
    te2.eval()

    dit_cfg = FluxTransformer2DModel.load_config(model_path, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dit = FluxTransformer2DModel.from_config(dit_cfg)
    dit.pos_embed = FluxPosEmbed(theta=10000, axes_dim=tuple(dit_cfg.get("axes_dims_rope", (16, 56, 56))))
    st_dit = load_prime_safetensors(dit, dit_ckpt, device="cuda", compute_dtype=torch.bfloat16)
    dit.pos_embed = dit.pos_embed.to("cuda")
    dit.eval()

    vae = AutoencoderKL.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    vae.enable_tiling()
    vae.tile_sample_min_size = 512
    vae.tile_latent_min_size = 64
    vae.tile_overlap_factor = 0.25

    pipe = FluxPipeline.from_pretrained(
        model_path,
        tokenizer=tok1,
        tokenizer_2=tok2,
        text_encoder=te1,
        text_encoder_2=te2,
        transformer=dit,
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    # 100% GPU-RESIDENT — ZERO CPU OFFLOAD!
    load_s = round(time.perf_counter() - t_load0, 2)
    resident_alloc = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    print(
        f"  [PRIME Loaded in {load_s}s] T5-XXL={st_t5['resident_vram_mb']} MB + 12B DiT={st_dit['resident_vram_mb']} MB "
        f"| Total GPU-resident alloc={resident_alloc} MB (ZERO CPU offload!)",
        flush=True,
    )

    images: Dict[str, Image.Image] = {}
    timings: Dict[str, float] = {}
    peak_alloc, peak_sysfs = 0.0, 0.0

    for tc in cases:
        torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cpu").manual_seed(tc["seed"])
        t0 = time.perf_counter()
        with torch.inference_mode():
            im = pipe(
                prompt=tc["prompt"],
                height=size,
                width=size,
                num_inference_steps=steps,
                guidance_scale=0.0,
                max_sequence_length=256,
                generator=gen,
            ).images[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        ps = read_sysfs_vram_mb()
        peak_alloc = max(peak_alloc, pa)
        peak_sysfs = max(peak_sysfs, ps)
        images[tc["id"]] = im
        timings[tc["id"]] = dt
        im.save(out_dir / f"{tc['id']}_prime_p4.png")
        print(f"  [PRIME P4] {tc['id']}: {dt:.2f}s | peak_alloc={pa} MB | sysfs={ps} MB", flush=True)

    del pipe, dit, te2, te1, vae
    gc.collect()
    torch.cuda.empty_cache()
    return images, {
        "mode": "prime_quant_100pct_v3_p4_0_zero_cpu_offload",
        "load_sec": load_s,
        "t5_resident_vram_mb": st_t5["resident_vram_mb"],
        "dit_resident_vram_mb": st_dit["resident_vram_mb"],
        "total_resident_alloc_mb": resident_alloc,
        "t5_file_mb": round(os.path.getsize(t5_ckpt) / 1e6, 2),
        "dit_file_mb": round(os.path.getsize(dit_ckpt) / 1e6, 2),
        "timings_sec": timings,
        "mean_sec_per_image": round(float(np.mean(list(timings.values()))), 2),
        "peak_torch_alloc_mb": peak_alloc,
        "peak_sysfs_vram_mb": peak_sysfs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BF16 vs PRIME-Quant FLUX.1-schnell Parity & Visual Proof Suite")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.ckpt_dir) / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    t5_ckpt = str(Path(args.ckpt_dir) / "flux_schnell_t5_xxl_full_p4.safetensors")
    dit_ckpt = str(Path(args.ckpt_dir) / "flux_schnell_dit_full_p4.safetensors")

    ref_ims, ref_stats = run_bf16_reference(args.model_path, TEST_CASES, args.size, args.steps, out_dir)
    pq_ims, pq_stats = run_prime_quant(args.model_path, t5_ckpt, dit_ckpt, TEST_CASES, args.size, args.steps, out_dir)

    parity: Dict[str, Any] = {}
    all_psnr, all_ssim = [], []
    pairs = []
    for tc in TEST_CASES:
        cid = tc["id"]
        ar = np.asarray(ref_ims[cid].convert("RGB"), dtype=np.uint8)
        ap_arr = np.asarray(pq_ims[cid].convert("RGB"), dtype=np.uint8)
        psnr = round(compute_psnr(ar, ap_arr), 2)
        ssim = round(compute_ssim(ar, ap_arr), 4)
        all_psnr.append(psnr)
        all_ssim.append(ssim)
        cmp_png = out_dir / f"{cid}_compare.png"
        save_side_by_side(ref_ims[cid], pq_ims[cid], cmp_png, cid, psnr, ssim)
        pairs.append((cid, ref_ims[cid], pq_ims[cid], psnr, ssim))
        parity[cid] = {"seed": tc["seed"], "psnr_db": psnr, "ssim": ssim, "compare_png": str(cmp_png)}
        print(f"  [PARITY] {cid}: PSNR={psnr:.2f} dB | SSIM={ssim:.4f}", flush=True)

    grid_png = out_dir / "flux_schnell_6prompt_overview.png"
    save_overview_grid(pairs, grid_png)

    git_hash = subprocess.check_output(["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()
    report = {
        "git_commit": git_hash,
        "model": "FLUX.1-schnell (black-forest-labs / unsloth Diffusers)",
        "license": "Apache-2.0",
        "resolution": f"{args.size}x{args.size}",
        "steps": args.steps,
        "bf16": ref_stats,
        "prime_quant": pq_stats,
        "parity": parity,
        "overview_grid_png": str(grid_png),
        "overall_mean_psnr_db": round(float(np.mean(all_psnr)), 2),
        "overall_mean_ssim": round(float(np.mean(all_ssim)), 4),
    }
    rep_path = out_dir / "flux_schnell_bf16_vs_prime_benchmark.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Report -> {rep_path} ===", flush=True)
    print(json.dumps({
        "overall_mean_psnr_db": report["overall_mean_psnr_db"],
        "overall_mean_ssim": report["overall_mean_ssim"],
        "bf16_mean_s": ref_stats["mean_sec_per_image"],
        "prime_mean_s": pq_stats["mean_sec_per_image"],
        "prime_peak_alloc_mb": pq_stats["peak_torch_alloc_mb"],
    }, indent=2))


if __name__ == "__main__":
    main()
