#!/usr/bin/env python3
"""Stress-test FLUX.1-schnell (typography, multi-aspect, flat-lay) & Wan 2.2 I2V Frame-0 parity."""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import load_prime_safetensors  # noqa: E402

FLUX_PATH = "/data/huggingface_cache/hub/models--unsloth--FLUX.1-schnell/snapshots/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c"
FLUX_CKPT_DIR = Path("/data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant")
WAN_PATH = "/data/huggingface_cache/hub/models--Wan-AI--Wan2.2-TI2V-5B-Diffusers/snapshots/b8fff7315c768468a5333511427288870b2e9635"
WAN_CKPT_DIR = Path("/data/prime_quant_models/hf_Wan2.2-TI2V-5B-PRIME-Quant")


def psnr_np(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.9 if mse < 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def ssim_np(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).mean(axis=2)
    y = b.astype(np.float64).mean(axis=2)
    mx, my = x.mean(), y.mean()
    vx, vy = ((x - mx) ** 2).mean(), ((y - my) ** 2).mean()
    cov = ((x - mx) * (y - my)).mean()
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    return float(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))


def save_mp4(frames: List[np.ndarray], out_mp4: Path, fps: int = 16) -> None:
    h, w = frames[0].shape[:2]
    cmd = [
        shutil.which("ffmpeg"), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        str(out_mp4),
    ]
    raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
    subprocess.run(cmd, input=raw, check=True)


def run_flux_stress() -> Dict[str, Any]:
    from diffusers import AutoencoderKL, FluxPipeline, FluxTransformer2DModel
    from diffusers.models.transformers.transformer_flux import FluxPosEmbed
    from transformers import CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

    out_dir = FLUX_CKPT_DIR / "benchmarks" / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        {
            "id": "s1_brass_plaque_text",
            "w": 1024, "h": 1024, "seed": 101, "compare_bf16": True,
            "prompt": "Macro studio photograph of a polished brass plaque cleanly engraved with the bold words 'PRIME QUANT 2026' mounted on dark walnut wood, warm museum spotlight.",
        },
        {
            "id": "s2_blueprint_flatlay",
            "w": 1024, "h": 1024, "seed": 202, "compare_bf16": True,
            "prompt": "Top-down architectural flat-lay photograph of a vintage drafting desk with crisp cyan blueprint labeled 'STAGE 4', brass compass, fountain pen, and steel ruler.",
        },
        {
            "id": "s3_portrait_9x16",
            "w": 768, "h": 1344, "seed": 303, "compare_bf16": False,
            "prompt": "Full-length editorial photograph of an astronaut walking along a black sand beach in Iceland at twilight, low mist, dramatic basalt cliffs, 50mm film grain.",
        },
        {
            "id": "s4_landscape_16x9",
            "w": 1344, "h": 768, "seed": 404, "compare_bf16": False,
            "prompt": "Panoramic cinematic photograph of a vintage steam locomotive crossing a tall stone viaduct over misty Scottish Highlands at golden sunrise.",
        },
    ]

    bf16_ims: Dict[str, Image.Image] = {}
    pipe_b = FluxPipeline.from_pretrained(FLUX_PATH, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe_b.vae.enable_tiling()
    pipe_b.vae.tile_sample_min_size = 512
    pipe_b.vae.tile_latent_min_size = 64
    pipe_b.vae.tile_overlap_factor = 0.25
    pipe_b.enable_sequential_cpu_offload()
    for tc in cases:
        if not tc["compare_bf16"]:
            continue
        gen = torch.Generator(device="cpu").manual_seed(tc["seed"])
        with torch.inference_mode():
            im = pipe_b(prompt=tc["prompt"], width=tc["w"], height=tc["h"], num_inference_steps=4, guidance_scale=0.0, max_sequence_length=256, generator=gen).images[0]
        im.save(out_dir / f"{tc['id']}_bf16.png")
        bf16_ims[tc["id"]] = im
    del pipe_b
    gc.collect()
    torch.cuda.empty_cache()

    tok1 = CLIPTokenizer.from_pretrained(FLUX_PATH, subfolder="tokenizer", local_files_only=True)
    tok2 = T5TokenizerFast.from_pretrained(FLUX_PATH, subfolder="tokenizer_2", local_files_only=True)
    te1 = CLIPTextModel.from_pretrained(FLUX_PATH, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    t5_cfg = T5Config.from_pretrained(FLUX_PATH, subfolder="text_encoder_2", local_files_only=True)
    with torch.device("meta"):
        te2 = T5EncoderModel(t5_cfg)
    load_prime_safetensors(te2, str(FLUX_CKPT_DIR / "flux_schnell_t5_xxl_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    te2.eval()
    dit_cfg = FluxTransformer2DModel.load_config(FLUX_PATH, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dit = FluxTransformer2DModel.from_config(dit_cfg)
    dit.pos_embed = FluxPosEmbed(theta=10000, axes_dim=tuple(dit_cfg.get("axes_dims_rope", (16, 56, 56))))
    load_prime_safetensors(dit, str(FLUX_CKPT_DIR / "flux_schnell_dit_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    dit.pos_embed = dit.pos_embed.to("cuda")
    dit.eval()
    vae = AutoencoderKL.from_pretrained(FLUX_PATH, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    vae.enable_tiling()
    vae.tile_sample_min_size = 512
    vae.tile_latent_min_size = 64
    vae.tile_overlap_factor = 0.25
    pipe_p = FluxPipeline.from_pretrained(
        FLUX_PATH, tokenizer=tok1, tokenizer_2=tok2, text_encoder=te1, text_encoder_2=te2, transformer=dit, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    )

    rep: Dict[str, Any] = {}
    for tc in cases:
        gen = torch.Generator(device="cpu").manual_seed(tc["seed"])
        t0 = time.perf_counter()
        with torch.inference_mode():
            im = pipe_p(prompt=tc["prompt"], width=tc["w"], height=tc["h"], num_inference_steps=4, guidance_scale=0.0, max_sequence_length=256, generator=gen).images[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        im.save(out_dir / f"{tc['id']}_prime_p4.png")
        entry: Dict[str, Any] = {"size": f"{tc['w']}x{tc['h']}", "sec": dt}
        if tc["id"] in bf16_ims:
            a, b = np.asarray(bf16_ims[tc["id"]]), np.asarray(im)
            ps, ss = round(psnr_np(a, b), 2), round(ssim_np(a, b), 4)
            entry.update({"psnr_db": ps, "ssim": ss})
            can = Image.new("RGB", (tc["w"] * 2 + 12, tc["h"] + 34), (18, 20, 24))
            can.paste(bf16_ims[tc["id"]], (4, 30))
            can.paste(im, (tc["w"] + 8, 30))
            ImageDraw.Draw(can).text((10, 8), f"{tc['id']} | BF16 (left) vs PRIME-Quant P4_0 (right) | PSNR={ps} dB | SSIM={ss}", fill=(235, 240, 245))
            can.save(out_dir / f"{tc['id']}_compare.png")
        rep[tc["id"]] = entry
        print(f"  [FLUX Stress] {tc['id']}: {entry}", flush=True)

    del pipe_p, dit, te2, te1, vae
    gc.collect()
    torch.cuda.empty_cache()
    return rep


def run_wan_i2v_parity() -> Dict[str, Any]:
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
    from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel

    out_dir = WAN_CKPT_DIR / "benchmarks"
    # Crop FLUX PRIME-Quant sailor portrait cleanly to 832x480 for true end-to-end FLUX->Wan2.2 I2V proof!
    src_im = Image.open(FLUX_CKPT_DIR / "benchmarks" / "01_portrait_skin_prime_p4.png").convert("RGB")
    crop_h = int(round(src_im.width * (480 / 832)))
    top = max(0, (src_im.height - crop_h) // 2 - 40)
    cond_im = src_im.crop((0, top, src_im.width, top + crop_h)).resize((832, 480), Image.Resampling.LANCZOS)
    cond_im.save(out_dir / "04_i2v_sailor_frame0.png")

    prompt = "The weathered sailor slowly turns his head slightly toward the golden ocean breeze, subtle natural eye blink, wind gently rustling his gray beard hair, cinematic 85mm lens."
    neg = "blurry, jittery, distorted face, flickering, static frozen frame, low quality"

    def _to_np(fr_list) -> List[np.ndarray]:
        out = []
        for fr in fr_list:
            arr = np.asarray(fr.convert("RGB"), dtype=np.uint8) if isinstance(fr, Image.Image) else np.asarray(fr)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            out.append(arr)
        return out

    # 1. BF16 Teacher I2V
    tok = AutoTokenizer.from_pretrained(WAN_PATH, subfolder="tokenizer", local_files_only=True)
    te_b = UMT5EncoderModel.from_pretrained(WAN_PATH, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True)
    vae_b = AutoencoderKLWan.from_pretrained(WAN_PATH, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
    vae_b.enable_tiling()
    dit_b = WanTransformer3DModel.from_pretrained(WAN_PATH, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True)
    pipe_b = WanImageToVideoPipeline.from_pretrained(WAN_PATH, tokenizer=tok, text_encoder=te_b, transformer=dit_b, vae=vae_b, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe_b.enable_model_cpu_offload()
    t0 = time.perf_counter()
    with torch.inference_mode():
        ref_fr = _to_np(pipe_b(image=cond_im, prompt=prompt, negative_prompt=neg, height=480, width=832, num_frames=33, num_inference_steps=24, guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(77)).frames[0])
    torch.cuda.synchronize()
    bf16_s = round(time.perf_counter() - t0, 2)
    save_mp4(ref_fr, out_dir / "04_i2v_sailor_bf16.mp4", fps=16)
    del pipe_b, dit_b, te_b, vae_b
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 100% Full-Prime I2V (Zero CPU Offload!)
    te_cfg = AutoConfig.from_pretrained(WAN_PATH, subfolder="text_encoder", local_files_only=True)
    with torch.device("meta"):
        te_p = UMT5EncoderModel(te_cfg)
    load_prime_safetensors(te_p, str(WAN_CKPT_DIR / "wan22_umt5_xxl_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    te_p.eval()
    dit_cfg = WanTransformer3DModel.load_config(WAN_PATH, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dit_p = WanTransformer3DModel.from_config(dit_cfg)
    dit_p.rope = WanRotaryPosEmbed(dit_cfg["attention_head_dim"], tuple(dit_cfg["patch_size"]), dit_cfg["rope_max_seq_len"])
    load_prime_safetensors(dit_p, str(WAN_CKPT_DIR / "wan22_ti2v_5b_dit_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    dit_p.rope = dit_p.rope.to("cuda")
    dit_p.eval()
    vae_p = AutoencoderKLWan.from_pretrained(WAN_PATH, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    vae_p.enable_tiling()
    pipe_p = WanImageToVideoPipeline.from_pretrained(WAN_PATH, tokenizer=tok, text_encoder=te_p, transformer=dit_p, vae=vae_p, torch_dtype=torch.bfloat16, local_files_only=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pq_fr = _to_np(pipe_p(image=cond_im, prompt=prompt, negative_prompt=neg, height=480, width=832, num_frames=33, num_inference_steps=24, guidance_scale=5.0, generator=torch.Generator("cuda").manual_seed(77)).frames[0])
    torch.cuda.synchronize()
    pq_s = round(time.perf_counter() - t0, 2)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    save_mp4(pq_fr, out_dir / "04_i2v_sailor_prime_p4.mp4", fps=16)

    psnrs = [psnr_np(a, b) for a, b in zip(ref_fr, pq_fr)]
    ssims = [ssim_np(a, b) for a, b in zip(ref_fr, pq_fr)]
    f0_psnr, f0_ssim = round(psnrs[0], 2), round(ssims[0], 4)
    mean_psnr, mean_ssim = round(float(np.mean(psnrs)), 2), round(float(np.mean(ssims)), 4)

    # Save 5-frame comparison sheet
    idxs = [0, 8, 16, 24, 32]
    tw, th = 320, int(round(320 * (480 / 832)))
    can = Image.new("RGB", (110 + 5 * (tw + 8) + 8, 38 + 2 * (th + 8) + 8), (18, 20, 24))
    dr = ImageDraw.Draw(can)
    dr.text((12, 10), f"04_i2v_sailor (FLUX->Wan2.2 I2V) | Frame-0 PSNR={f0_psnr} dB | Mean PSNR={mean_psnr} dB | SSIM={mean_ssim}", fill=(235, 240, 245))
    dr.text((12, 38 + th // 2 - 8), "BF16 Teacher", fill=(120, 200, 255))
    dr.text((12, 38 + th + 8 + th // 2 - 8), "PRIME-Quant\n(100% P4_0)", fill=(120, 255, 160))
    for ci, fi in enumerate(idxs):
        x = 110 + ci * (tw + 8)
        can.paste(Image.fromarray(ref_fr[fi]).resize((tw, th), Image.Resampling.LANCZOS), (x, 38))
        can.paste(Image.fromarray(pq_fr[fi]).resize((tw, th), Image.Resampling.LANCZOS), (x, 38 + th + 8))
    can.save(out_dir / "04_i2v_sailor_compare.png")

    del pipe_p, dit_p, te_p, vae_p
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "bf16_sec": bf16_s,
        "prime_sec": pq_s,
        "prime_peak_alloc_mb": peak_mb,
        "frame0_psnr_db": f0_psnr,
        "frame0_ssim": f0_ssim,
        "mean_psnr_db": mean_psnr,
        "min_psnr_db": round(float(np.min(psnrs)), 2),
        "mean_ssim": mean_ssim,
    }
    print(f"  [Wan 2.2 I2V Parity] {res}", flush=True)
    return res


def main() -> None:
    print("=== [Part 1/2] FLUX.1-schnell Typography + Multi-Aspect Stress Test ===", flush=True)
    flux_res = run_flux_stress()
    print("\n=== [Part 2/2] Wan 2.2 TI2V-5B I2V Frame-0 Anchoring Parity (FLUX -> Wan2.2) ===", flush=True)
    wan_res = run_wan_i2v_parity()
    out = {"flux_stress": flux_res, "wan22_i2v_parity": wan_res}
    with open(FLUX_CKPT_DIR / "benchmarks" / "stress" / "stress_and_i2v_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n=== ALL STRESS TESTS COMPLETE ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
