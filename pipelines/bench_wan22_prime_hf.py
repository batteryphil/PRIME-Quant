#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Thorough BF16 Teacher vs. 100% Full-Prime (`V3_P4_0`) Verification & Visual Proof Suite
for `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Apache-2.0) on a single 16 GB AMD RX 9060 XT.

Generates identical-seed videos across diverse public test prompts under:
  1. BF16 Teacher Reference (staged cleanly on 16 GB GPU so BF16 never OOMs)
  2. 100% Full-Prime (`V3_P4_0`) Zero-CPU-Offload GPU-Resident Runtime

Outputs:
  - Per-prompt `.mp4` videos (BF16 & PRIME-Quant)
  - Side-by-side 5-keyframe comparison PNG sheets (top row = BF16, bottom row = PRIME-Quant)
  - Real measured metrics JSON: PSNR (dB), SSIM, peak PyTorch VRAM, AMDGPU sysfs VRAM,
    wall latency, checkpoint sizes, and exact git commit / command.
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
        "id": "01_alpine_lake",
        "seed": 42,
        "prompt": (
            "Cinematic aerial glide over a crystal-clear alpine lake at sunrise, "
            "golden sunlight breaking over snow-capped mountain peaks, gentle ripples "
            "reflecting pine trees on mirror-still water, photorealistic 4K film."
        ),
        "negative": "blurry, distorted, jitter, flicker, low quality, artifacts, watermark, text",
    },
    {
        "id": "02_neon_tokyo_rain",
        "seed": 1337,
        "prompt": (
            "Atmospheric tracking shot down a rainy Tokyo alleyway at night, glowing cyan "
            "and amber neon signs reflecting across wet asphalt, raindrops falling cleanly "
            "past warm paper lanterns, shallow depth of field, cinematic 35mm."
        ),
        "negative": "blurry, morphing, low quality, flicker, artifacts, deformed, text, watermark",
    },
    {
        "id": "03_watch_macro",
        "seed": 2026,
        "prompt": (
            "Slow steady studio macro camera orbit around an intricate mechanical gold and "
            "steel wristwatch resting on dark walnut wood, exposed ticking gears spinning "
            "smoothly under warm key lighting with crisp specular reflections."
        ),
        "negative": "blurry, melting, warped gears, jitter, flicker, low quality, watermark",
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
    """Fast windowed SSIM on luminance (Y) channel without extra dependencies."""
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    # 8x8 block pooling for fast, accurate structural similarity
    h = (ya.shape[0] // 8) * 8
    w = (ya.shape[1] // 8) * 8
    ya = ya[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb = yb[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = ya.mean(axis=1)
    mu_b = yb.mean(axis=1)
    var_a = ya.var(axis=1)
    var_b = yb.var(axis=1)
    cov = ((ya - mu_a[:, None]) * (yb - mu_b[:, None])).mean(axis=1)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def frames_to_np(frames: List[Any]) -> List[np.ndarray]:
    out = []
    for fr in frames:
        if isinstance(fr, Image.Image):
            arr = np.asarray(fr.convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(fr)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        out.append(arr)
    return out


def save_mp4(frames: List[np.ndarray], out_mp4: Path, fps: int = 16) -> None:
    import shutil
    import subprocess

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and frames:
        h, w = frames[0].shape[:2]
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(out_mp4),
        ]
        raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
        subprocess.run(cmd, input=raw, check=True)
        return
    from diffusers.utils import export_to_video
    pil_frames = [Image.fromarray(f) for f in frames]
    export_to_video(pil_frames, str(out_mp4), fps=fps)


def save_comparison_sheet(
    ref_frames: List[np.ndarray],
    pq_frames: List[np.ndarray],
    out_png: Path,
    title: str,
    psnr: float,
    ssim: float,
) -> None:
    n = min(len(ref_frames), len(pq_frames))
    idxs = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    thumb_w = 320
    h0, w0 = ref_frames[0].shape[:2]
    thumb_h = int(round(thumb_w * (h0 / w0)))
    pad = 8
    header_h = 34
    label_w = 110
    canvas_w = label_w + len(idxs) * (thumb_w + pad) + pad
    canvas_h = header_h + 2 * (thumb_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (12, 10),
        f"{title}  |  Mean PSNR: {psnr:.2f} dB  |  SSIM: {ssim:.4f}  |  Frames: {idxs}",
        fill=(230, 240, 255),
    )
    draw.text((12, header_h + thumb_h // 2 - 8), "BF16 Teacher", fill=(160, 220, 255))
    draw.text((12, header_h + thumb_h + pad + thumb_h // 2 - 8), "PRIME-Quant\n(100% P4_0)", fill=(130, 255, 170))
    for col, fi in enumerate(idxs):
        x = label_w + col * (thumb_w + pad)
        im_r = Image.fromarray(ref_frames[fi]).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        im_p = Image.fromarray(pq_frames[fi]).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas.paste(im_r, (x, header_h))
        canvas.paste(im_p, (x, header_h + thumb_h + pad))
    canvas.save(out_png)


def run_bf16_reference(
    model_path: str,
    cases: List[Dict[str, Any]],
    height: int,
    width: int,
    num_frames: int,
    steps: int,
    guidance: float,
    out_dir: Path,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, Any]]:
    from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
    from transformers import AutoTokenizer, UMT5EncoderModel

    print("\n=== [1/2] Running BF16 Teacher Reference (Wan 2.2 TI2V-5B) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer", local_files_only=True)
    text_encoder = UMT5EncoderModel.from_pretrained(
        model_path, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    )
    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    )
    vae.enable_tiling()
    transformer = WanTransformer3DModel.from_pretrained(
        model_path, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe = WanPipeline.from_pretrained(
        model_path,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    # BF16 UMT5 (11.4 GB) + DiT (10.0 GB) = 21.4 GB cannot fit GPU-resident on 16 GB; use clean component offload for BF16 baseline
    pipe.enable_model_cpu_offload()
    load_s = round(time.perf_counter() - t_load0, 2)

    results_frames: Dict[str, List[np.ndarray]] = {}
    timings: Dict[str, float] = {}
    peak_alloc = 0.0
    peak_sysfs = 0.0

    for tc in cases:
        torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cuda").manual_seed(tc["seed"])
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = pipe(
                prompt=tc["prompt"],
                negative_prompt=tc["negative"],
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=gen,
            ).frames[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        ps = read_sysfs_vram_mb()
        peak_alloc = max(peak_alloc, pa)
        peak_sysfs = max(peak_sysfs, ps)
        frames = frames_to_np(out)
        results_frames[tc["id"]] = frames
        timings[tc["id"]] = dt
        save_mp4(frames, out_dir / f"{tc['id']}_bf16.mp4", fps=16)
        print(f"  [BF16] {tc['id']}: {dt:.2f}s | peak_alloc={pa} MB | sysfs={ps} MB", flush=True)

    del pipe, transformer, text_encoder, vae
    gc.collect()
    torch.cuda.empty_cache()
    return results_frames, {
        "mode": "bf16_cpu_offload_baseline",
        "load_sec": load_s,
        "timings_sec": timings,
        "mean_sec_per_video": round(float(np.mean(list(timings.values()))), 2),
        "peak_torch_alloc_mb": peak_alloc,
        "peak_sysfs_vram_mb": peak_sysfs,
    }


def run_prime_quant(
    model_path: str,
    umt5_ckpt: str,
    dit_ckpt: str,
    cases: List[Dict[str, Any]],
    height: int,
    width: int,
    num_frames: int,
    steps: int,
    guidance: float,
    out_dir: Path,
) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, Any]]:
    from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
    from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel

    print("\n=== [2/2] Running 100% Full-Prime (`V3_P4_0`) Zero-CPU-Offload on RX 9060 XT ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer", local_files_only=True)

    te_cfg = AutoConfig.from_pretrained(model_path, subfolder="text_encoder", local_files_only=True)
    with torch.device("meta"):
        text_encoder = UMT5EncoderModel(te_cfg)
    st_u = load_prime_safetensors(text_encoder, umt5_ckpt, device="cuda", compute_dtype=torch.bfloat16)
    text_encoder.eval()

    dit_cfg = WanTransformer3DModel.load_config(model_path, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        transformer = WanTransformer3DModel.from_config(dit_cfg)
    transformer.rope = WanRotaryPosEmbed(
        dit_cfg["attention_head_dim"], tuple(dit_cfg["patch_size"]), dit_cfg["rope_max_seq_len"]
    )
    st_d = load_prime_safetensors(transformer, dit_ckpt, device="cuda", compute_dtype=torch.bfloat16)
    transformer.rope = transformer.rope.to("cuda")
    transformer.eval()

    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    vae.enable_tiling()

    pipe = WanPipeline.from_pretrained(
        model_path,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        transformer=transformer,
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    # 100% GPU-RESIDENT — ZERO CPU OFFLOAD!
    load_s = round(time.perf_counter() - t_load0, 2)
    resident_alloc = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    print(
        f"  [PRIME Loaded in {load_s}s] UMT5={st_u['resident_vram_mb']} MB + DiT={st_d['resident_vram_mb']} MB "
        f"| Total GPU-resident alloc={resident_alloc} MB (ZERO CPU offload!)",
        flush=True,
    )

    results_frames: Dict[str, List[np.ndarray]] = {}
    timings: Dict[str, float] = {}
    peak_alloc = 0.0
    peak_sysfs = 0.0

    for tc in cases:
        torch.cuda.reset_peak_memory_stats()
        gen = torch.Generator(device="cuda").manual_seed(tc["seed"])
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = pipe(
                prompt=tc["prompt"],
                negative_prompt=tc["negative"],
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=gen,
            ).frames[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        ps = read_sysfs_vram_mb()
        peak_alloc = max(peak_alloc, pa)
        peak_sysfs = max(peak_sysfs, ps)
        frames = frames_to_np(out)
        results_frames[tc["id"]] = frames
        timings[tc["id"]] = dt
        save_mp4(frames, out_dir / f"{tc['id']}_prime_p4.mp4", fps=16)
        print(f"  [PRIME P4] {tc['id']}: {dt:.2f}s | peak_alloc={pa} MB | sysfs={ps} MB", flush=True)

    del pipe, transformer, text_encoder, vae
    gc.collect()
    torch.cuda.empty_cache()
    return results_frames, {
        "mode": "prime_quant_100pct_v3_p4_0_zero_cpu_offload",
        "load_sec": load_s,
        "umt5_resident_vram_mb": st_u["resident_vram_mb"],
        "dit_resident_vram_mb": st_d["resident_vram_mb"],
        "total_resident_alloc_mb": resident_alloc,
        "umt5_file_mb": round(os.path.getsize(umt5_ckpt) / 1e6, 2),
        "dit_file_mb": round(os.path.getsize(dit_ckpt) / 1e6, 2),
        "timings_sec": timings,
        "mean_sec_per_video": round(float(np.mean(list(timings.values()))), 2),
        "peak_torch_alloc_mb": peak_alloc,
        "peak_sysfs_vram_mb": peak_sysfs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BF16 vs PRIME-Quant Wan 2.2 TI2V-5B Parity & Visual Proof Suite")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--num-frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--guidance", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.ckpt_dir) / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    umt5_ckpt = str(Path(args.ckpt_dir) / "wan22_umt5_xxl_full_p4.safetensors")
    dit_ckpt = str(Path(args.ckpt_dir) / "wan22_ti2v_5b_dit_full_p4.safetensors")

    ref_frames, ref_stats = run_bf16_reference(
        args.model_path, TEST_CASES, args.height, args.width, args.num_frames, args.steps, args.guidance, out_dir
    )
    pq_frames, pq_stats = run_prime_quant(
        args.model_path, umt5_ckpt, dit_ckpt, TEST_CASES, args.height, args.width, args.num_frames, args.steps, args.guidance, out_dir
    )

    parity: Dict[str, Any] = {}
    all_psnr, all_ssim = [], []
    for tc in TEST_CASES:
        cid = tc["id"]
        rf = ref_frames[cid]
        pf = pq_frames[cid]
        f_psnrs = [compute_psnr(a, b) for a, b in zip(rf, pf)]
        f_ssims = [compute_ssim(a, b) for a, b in zip(rf, pf)]
        m_psnr = round(float(np.mean(f_psnrs)), 2)
        min_psnr = round(float(np.min(f_psnrs)), 2)
        m_ssim = round(float(np.mean(f_ssims)), 4)
        all_psnr.append(m_psnr)
        all_ssim.append(m_ssim)
        sheet_path = out_dir / f"{cid}_compare.png"
        save_comparison_sheet(rf, pf, sheet_path, cid, m_psnr, m_ssim)
        parity[cid] = {
            "seed": tc["seed"],
            "mean_psnr_db": m_psnr,
            "min_frame_psnr_db": min_psnr,
            "mean_ssim": m_ssim,
            "compare_png": str(sheet_path),
        }
        print(f"  [PARITY] {cid}: Mean PSNR={m_psnr:.2f} dB (min={min_psnr:.2f} dB) | SSIM={m_ssim:.4f}", flush=True)

    git_hash = subprocess.check_output(["git", "-C", REPO_ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()
    report = {
        "git_commit": git_hash,
        "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "license": "Apache-2.0",
        "resolution": f"{args.width}x{args.height}",
        "num_frames": args.num_frames,
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "bf16": ref_stats,
        "prime_quant": pq_stats,
        "parity": parity,
        "overall_mean_psnr_db": round(float(np.mean(all_psnr)), 2),
        "overall_mean_ssim": round(float(np.mean(all_ssim)), 4),
    }
    rep_path = out_dir / "wan22_bf16_vs_prime_benchmark.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Report saved to {rep_path} ===", flush=True)
    print(json.dumps({"overall_mean_psnr_db": report["overall_mean_psnr_db"], "overall_mean_ssim": report["overall_mean_ssim"], "bf16_mean_s": ref_stats["mean_sec_per_video"], "prime_mean_s": pq_stats["mean_sec_per_video"], "prime_peak_alloc_mb": pq_stats["peak_torch_alloc_mb"]}, indent=2))


if __name__ == "__main__":
    main()
