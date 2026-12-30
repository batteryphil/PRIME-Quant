#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
BF16 vs. 100% Full-Prime (V3_P4_0) Audio Parity & Spectrogram Suite for ACE-Step v1.5 XL Turbo
===============================================================================================
Generates 3 diverse 30-second 48 kHz stereo songs (synthwave vocal rock, acoustic vocal ballad,
orchestral cinematic score) with identical seeds in BF16 (model CPU offload baseline) and
100% GPU-resident Full-Prime V3_P4_0 (zero CPU offload), saves .wav pairs, computes exact audio
parity metrics (Log-Mel PSNR/SSIM, Multi-Res STFT Cosine, Pitch-Chroma Cosine, RMS Loudness Δ),
and saves side-by-side stereo Log-Mel spectrogram PNGs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import load_prime_safetensors  # noqa: E402

SONG_CASES = [
    {
        "id": "01_synthwave_rock_vocal",
        "seed": 42,
        "bpm": 120,
        "keyscale": "A minor",
        "prompt": "Upbeat synthwave rock track with punchy analog drums, driving electric bass, shimmering neon arpeggios, crisp studio mix, energetic male lead vocal",
        "lyrics": "[verse]\nDriving through the neon rain tonight\nCity glowing bright in electric light\n[chorus]\nTurning up the sound until the dawn\nChasing every star until the night is gone",
    },
    {
        "id": "02_acoustic_ballad_vocal",
        "seed": 1337,
        "bpm": 88,
        "keyscale": "G major",
        "prompt": "Intimate acoustic folk ballad with warm fingerpicked steel-string guitar, gentle cello harmony, natural studio reverb, expressive clear female vocal",
        "lyrics": "[verse]\nMorning sunlight through the cedar trees\nSoft guitar is floating on the breeze\n[chorus]\nStay a while and listen to the song\nEvery gentle note where we belong",
    },
    {
        "id": "03_orchestral_cinematic",
        "seed": 2026,
        "bpm": 100,
        "keyscale": "D minor",
        "prompt": "Epic orchestral cinematic film score with soaring French horns, sweeping string section, deep taiko drums, crisp hybrid synth pulse, instrumental",
        "lyrics": "[instrumental]",
    },
]


def _log_mel(wav: torch.Tensor, sr: int = 48000) -> np.ndarray:
    mono = wav.float().mean(dim=0, keepdim=True).cpu()
    mel_tf = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_fft=2048, hop_length=512, n_mels=128)
    mel = mel_tf(mono).squeeze(0).numpy()
    return 10.0 * np.log10(np.maximum(mel, 1e-8))


def _ssim_2d(a: np.ndarray, b: np.ndarray, data_range: float = 80.0) -> float:
    mx, my = a.mean(), b.mean()
    vx, vy = ((a - mx) ** 2).mean(), ((b - my) ** 2).mean()
    cov = ((a - mx) * (b - my)).mean()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    return float(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))


def audio_metrics(ref: torch.Tensor, est: torch.Tensor, sr: int = 48000) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    n = min(ref.shape[-1], est.shape[-1])
    a, b = ref[:, :n].float().cpu(), est[:, :n].float().cpu()

    mel_a, mel_b = _log_mel(a, sr), _log_mel(b, sr)
    # Clip dynamic range to [-80, 0] dB relative to peak for clean PSNR/SSIM
    peak = max(float(mel_a.max()), float(mel_b.max()))
    ma = np.clip(mel_a - peak, -80.0, 0.0)
    mb = np.clip(mel_b - peak, -80.0, 0.0)
    mse = float(np.mean((ma - mb) ** 2))
    mel_psnr = 99.9 if mse < 1e-12 else 10.0 * math.log10((80.0 ** 2) / mse)
    mel_ssim = _ssim_2d(ma, mb, data_range=80.0)

    # Multi-resolution STFT magnitude cosine similarity & spectral convergence
    mr_cos, mr_sc = [], []
    am, bm = a.mean(dim=0), b.mean(dim=0)
    for nfft in (512, 1024, 2048):
        win = torch.hann_window(nfft)
        sa = torch.stft(am, n_fft=nfft, hop_length=nfft // 4, window=win, return_complex=True).abs()
        sb = torch.stft(bm, n_fft=nfft, hop_length=nfft // 4, window=win, return_complex=True).abs()
        cos = float(torch.nn.functional.cosine_similarity(sa.flatten(), sb.flatten(), dim=0).item())
        sc = float((sa - sb).norm() / max(float(sa.norm()), 1e-8))
        mr_cos.append(cos)
        mr_sc.append(sc)

    # 12-bin pitch-class chroma cosine similarity
    spec_a = torch.stft(am, n_fft=4096, hop_length=1024, window=torch.hann_window(4096), return_complex=True).abs().pow(2)
    spec_b = torch.stft(bm, n_fft=4096, hop_length=1024, window=torch.hann_window(4096), return_complex=True).abs().pow(2)
    freqs = torch.linspace(0, sr / 2.0, spec_a.shape[0])
    valid = (freqs >= 65.0) & (freqs <= 4200.0)
    midi = torch.round(69.0 + 12.0 * torch.log2(freqs[valid] / 440.0)).long() % 12
    ch_a = torch.zeros((12, spec_a.shape[1]))
    ch_b = torch.zeros((12, spec_b.shape[1]))
    for c in range(12):
        idx = midi == c
        if idx.any():
            ch_a[c] = spec_a[valid][idx].sum(dim=0)
            ch_b[c] = spec_b[valid][idx].sum(dim=0)
    chroma_cos = float(torch.nn.functional.cosine_similarity(ch_a, ch_b, dim=0).mean().item())

    rms_a = float(a.pow(2).mean().sqrt().item())
    rms_b = float(b.pow(2).mean().sqrt().item())
    rms_db_diff = round(20.0 * math.log10(max(rms_b, 1e-8) / max(rms_a, 1e-8)), 2)

    return {
        "mel_psnr_db": round(mel_psnr, 2),
        "mel_ssim": round(mel_ssim, 4),
        "stft_mag_cosine": round(float(np.mean(mr_cos)), 4),
        "spectral_convergence": round(float(np.mean(mr_sc)), 4),
        "chroma_pitch_cosine": round(chroma_cos, 4),
        "ref_rms": round(rms_a, 4),
        "prime_rms": round(rms_b, 4),
        "rms_delta_db": rms_db_diff,
    }, ma, mb


def _magma_rgb(norm_01: np.ndarray) -> np.ndarray:
    """Crisp perceptual magma-like LUT in pure NumPy."""
    x = np.clip(norm_01, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r = np.interp(x, stops, [10, 81, 182, 248, 252])
    g = np.interp(x, stops, [8, 18, 54, 148, 253])
    b = np.interp(x, stops, [20, 124, 121, 70, 191])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def save_spectrogram_compare(ma: np.ndarray, mb: np.ndarray, out_png: Path, title: str, m: Dict[str, Any]) -> None:
    img_a = Image.fromarray(_magma_rgb((ma[::-1] + 80.0) / 80.0)).resize((1100, 220), Image.Resampling.BILINEAR)
    img_b = Image.fromarray(_magma_rgb((mb[::-1] + 80.0) / 80.0)).resize((1100, 220), Image.Resampling.BILINEAR)
    diff = np.abs(ma - mb)[::-1]
    img_d = Image.fromarray(_magma_rgb(np.clip(diff / 20.0, 0.0, 1.0))).resize((1100, 110), Image.Resampling.BILINEAR)

    can = Image.new("RGB", (1230, 610), (16, 18, 23))
    dr = ImageDraw.Draw(can)
    dr.text(
        (12, 10),
        f"{title} | Mel PSNR={m['mel_psnr_db']} dB | Mel SSIM={m['mel_ssim']} | STFT Cos={m['stft_mag_cosine']} | Pitch Chroma={m['chroma_pitch_cosine']} | RMS Δ={m['rms_delta_db']:+.2f} dB",
        fill=(235, 240, 248),
    )
    can.paste(img_a, (118, 38))
    can.paste(img_b, (118, 266))
    can.paste(img_d, (118, 494))
    dr.text((12, 138), "BF16 Teacher\n(11.11 GB)", fill=(120, 200, 255))
    dr.text((12, 366), "PRIME-Quant\n(3.4 GB P4_0)", fill=(120, 255, 165))
    dr.text((12, 536), "|Δ| Error\n(0-20 dB)", fill=(255, 190, 110))
    can.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description="BF16 vs PRIME-Quant ACE-Step v1.5 XL Turbo Music Benchmark")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=8)
    args = ap.parse_args()

    from diffusers import AceStepConditionEncoder, AceStepPipeline, AceStepTransformer1DModel, AutoencoderOobleck
    from transformers import AutoConfig, AutoTokenizer, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = ckpt_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. BF16 Teacher (model CPU offload so Oobleck gets full workspace on 16 GB GPU!)
    print("\n=== [1/2] Running BF16 Teacher Reference (ACE-Step v1.5 XL Turbo, CPU offload) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_l0 = time.perf_counter()
    pipe_b = AceStepPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe_b.enable_model_cpu_offload()
    bf16_load_s = round(time.perf_counter() - t_l0, 2)
    ref_wavs: Dict[str, torch.Tensor] = {}
    bf16_times: Dict[str, float] = {}
    bf16_peak = 0.0
    for sc in SONG_CASES:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            wav = pipe_b(
                prompt=sc["prompt"],
                lyrics=sc["lyrics"],
                audio_duration=args.duration,
                bpm=sc["bpm"],
                keyscale=sc["keyscale"],
                num_inference_steps=args.steps,
                guidance_scale=1.0,
                generator=torch.Generator("cuda").manual_seed(sc["seed"]),
            ).audios[0].detach().cpu()
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        bf16_peak = max(bf16_peak, pa)
        bf16_times[sc["id"]] = dt
        ref_wavs[sc["id"]] = wav
        sf.write(str(out_dir / f"{sc['id']}_bf16.wav"), wav.float().numpy().T, 48000)
        print(f"  [BF16] {sc['id']}: {dt:.2f}s | shape={tuple(wav.shape)} | peak={pa} MB", flush=True)
    del pipe_b
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 100% Full-Prime (V3_P4_0) Zero-CPU-Offload
    print("\n=== [2/2] Running 100% Full-Prime (V3_P4_0) Zero-CPU-Offload on RX 9060 XT ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_l0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(args.model_path, subfolder="tokenizer", local_files_only=True)
    te_cfg = AutoConfig.from_pretrained(args.model_path, subfolder="text_encoder", local_files_only=True)
    with torch.device("meta"):
        te_p = Qwen3Model(te_cfg)
    te_p.rotary_emb = Qwen3RotaryEmbedding(config=te_cfg)
    st_te = load_prime_safetensors(te_p, str(ckpt_dir / "acestep_qwen3_text_enc_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    te_p.rotary_emb = te_p.rotary_emb.to("cuda")
    te_p.eval()

    ce_cfg = AceStepConditionEncoder.load_config(args.model_path, subfolder="condition_encoder", local_files_only=True)
    with torch.device("meta"):
        ce_p = AceStepConditionEncoder.from_config(ce_cfg)
    st_ce = load_prime_safetensors(ce_p, str(ckpt_dir / "acestep_cond_enc_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    ce_p.eval()

    dit_cfg = AceStepTransformer1DModel.load_config(args.model_path, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dit_p = AceStepTransformer1DModel.from_config(dit_cfg)
    st_dit = load_prime_safetensors(dit_p, str(ckpt_dir / "acestep_xl_turbo_dit_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    dit_p.eval()

    vae_p = AutoencoderOobleck.from_pretrained(args.model_path, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    pipe_p = AceStepPipeline.from_pretrained(
        args.model_path,
        tokenizer=tok,
        text_encoder=te_p,
        condition_encoder=ce_p,
        transformer=dit_p,
        vae=vae_p,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pq_load_s = round(time.perf_counter() - t_l0, 2)
    pq_res_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    print(
        f"  [PRIME Loaded in {pq_load_s}s] Qwen3={st_te['resident_vram_mb']} MB + CondEnc={st_ce['resident_vram_mb']} MB + "
        f"DiT={st_dit['resident_vram_mb']} MB | Total GPU-resident={pq_res_mb} MB (ZERO CPU offload!)",
        flush=True,
    )

    pq_wavs: Dict[str, torch.Tensor] = {}
    pq_times: Dict[str, float] = {}
    pq_peak = 0.0
    for sc in SONG_CASES:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            wav = pipe_p(
                prompt=sc["prompt"],
                lyrics=sc["lyrics"],
                audio_duration=args.duration,
                bpm=sc["bpm"],
                keyscale=sc["keyscale"],
                num_inference_steps=args.steps,
                guidance_scale=1.0,
                generator=torch.Generator("cuda").manual_seed(sc["seed"]),
            ).audios[0].detach().cpu()
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        pq_peak = max(pq_peak, pa)
        pq_times[sc["id"]] = dt
        pq_wavs[sc["id"]] = wav
        sf.write(str(out_dir / f"{sc['id']}_prime_p4.wav"), wav.float().numpy().T, 48000)
        print(f"  [PRIME P4] {sc['id']}: {dt:.2f}s | shape={tuple(wav.shape)} | peak={pa} MB", flush=True)

    parity: Dict[str, Any] = {}
    for sc in SONG_CASES:
        cid = sc["id"]
        met, ma, mb = audio_metrics(ref_wavs[cid], pq_wavs[cid], sr=48000)
        parity[cid] = met
        save_spectrogram_compare(ma, mb, out_dir / f"{cid}_spectrogram_compare.png", cid, met)
        print(f"  [AUDIO PARITY] {cid}: {met}", flush=True)

    report = {
        "model": "ACE-Step/acestep-v15-xl-turbo-diffusers",
        "license": "MIT",
        "duration_sec": args.duration,
        "sample_rate": 48000,
        "steps": args.steps,
        "bf16": {
            "mode": "bf16_model_cpu_offload_baseline",
            "load_sec": bf16_load_s,
            "peak_alloc_mb": bf16_peak,
            "timings_sec": bf16_times,
            "mean_sec_per_song": round(float(np.mean(list(bf16_times.values()))), 2),
        },
        "prime_quant": {
            "mode": "prime_quant_100pct_v3_p4_0_zero_cpu_offload",
            "load_sec": pq_load_s,
            "text_encoder_vram_mb": st_te["resident_vram_mb"],
            "cond_encoder_vram_mb": st_ce["resident_vram_mb"],
            "dit_vram_mb": st_dit["resident_vram_mb"],
            "total_resident_alloc_mb": pq_res_mb,
            "peak_alloc_mb": pq_peak,
            "timings_sec": pq_times,
            "mean_sec_per_song": round(float(np.mean(list(pq_times.values()))), 2),
        },
        "parity": parity,
        "mean_mel_psnr_db": round(float(np.mean([v["mel_psnr_db"] for v in parity.values()])), 2),
        "mean_mel_ssim": round(float(np.mean([v["mel_ssim"] for v in parity.values()])), 4),
        "mean_stft_mag_cosine": round(float(np.mean([v["stft_mag_cosine"] for v in parity.values()])), 4),
        "mean_chroma_pitch_cosine": round(float(np.mean([v["chroma_pitch_cosine"] for v in parity.values()])), 4),
    }
    rep_p = out_dir / "acestep_xl_bf16_vs_prime_benchmark.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== DONE! Report -> {rep_p} ===", flush=True)
    print(json.dumps({k: report[k] for k in ["mean_mel_psnr_db", "mean_mel_ssim", "mean_stft_mag_cosine", "mean_chroma_pitch_cosine"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
