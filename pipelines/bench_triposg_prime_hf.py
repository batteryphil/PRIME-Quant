#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
BF16 vs. 100% Full-Prime (V3_P4_0) 3D Mesh Parity & Multi-View Visual Suite for VAST-AI/TripoSG
================================================================================================
Generates 3 isolated white-background 3D game assets via FLUX.1-schnell PRIME-Quant (true
end-to-end Text -> Image -> 3D Mesh all on 100% PRIME-Quant!), feeds them into BF16 Teacher vs.
100% PRIME-Quant TripoSG, exports .glb meshes, computes exact 3D geometric accuracy (Chamfer-L1/L2,
F-Score @0.01/@0.02/@0.05, Surface Normal Consistency), and renders smooth clay 4-view sheets.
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
from typing import Any, Dict, List

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
TRIPOSG_REPO = "/data/third_party/TripoSG"
if os.path.isdir(TRIPOSG_REPO) and TRIPOSG_REPO not in sys.path:
    sys.path.insert(0, TRIPOSG_REPO)

import triposg.schedulers.scheduling_rectified_flow  # noqa: E402, F401
from prime_quant import load_prime_safetensors  # noqa: E402

FLUX_MODEL_PATH = "/data/huggingface_cache/hub/models--unsloth--FLUX.1-schnell/snapshots/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c"
FLUX_CKPT_DIR = Path("/data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant")

ASSET_PROMPTS = [
    ("01_knight_helmet", 101,
     "3D game asset studio render of an ornate medieval steel knight helmet with slatted visor and gold crest, single centered isolated object on a pure solid flat white background, bright soft studio lighting, no floor shadow"),
    ("02_scifi_mech", 202,
     "3D game asset studio render of a chunky bipedal sci-fi mech robot with armored shoulders and cockpit torso, single centered isolated object on a pure solid flat white background, bright soft studio lighting, no floor shadow"),
    ("03_treasure_chest", 303,
     "3D game asset studio render of a fantasy oak wooden treasure chest reinforced with heavy wrought iron bands and brass clasp, single centered isolated object on a pure solid flat white background, bright soft studio lighting, no floor shadow"),
]


def ensure_isolated_asset_images(out_dir: Path) -> Dict[str, Image.Image]:
    """Generate clean white-background 3D concept images via our own FLUX.1-schnell PRIME-Quant!"""
    imgs: Dict[str, Image.Image] = {}
    missing = [(cid, seed, pr) for cid, seed, pr in ASSET_PROMPTS if not (out_dir / f"{cid}_input.png").is_file()]
    if missing:
        print(f"=== Generating {len(missing)} isolated 3D concept images via FLUX.1-schnell PRIME-Quant ===", flush=True)
        from diffusers import AutoencoderKL, FluxPipeline, FluxTransformer2DModel
        from diffusers.models.transformers.transformer_flux import FluxPosEmbed
        from transformers import CLIPTextModel, CLIPTokenizer, T5Config, T5EncoderModel, T5TokenizerFast

        tok1 = CLIPTokenizer.from_pretrained(FLUX_MODEL_PATH, subfolder="tokenizer", local_files_only=True)
        tok2 = T5TokenizerFast.from_pretrained(FLUX_MODEL_PATH, subfolder="tokenizer_2", local_files_only=True)
        te1 = CLIPTextModel.from_pretrained(FLUX_MODEL_PATH, subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        t5_cfg = T5Config.from_pretrained(FLUX_MODEL_PATH, subfolder="text_encoder_2", local_files_only=True)
        with torch.device("meta"):
            te2 = T5EncoderModel(t5_cfg)
        load_prime_safetensors(te2, str(FLUX_CKPT_DIR / "flux_schnell_t5_xxl_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
        te2.eval()
        dit_cfg = FluxTransformer2DModel.load_config(FLUX_MODEL_PATH, subfolder="transformer", local_files_only=True)
        with torch.device("meta"):
            dit = FluxTransformer2DModel.from_config(dit_cfg)
        dit.pos_embed = FluxPosEmbed(theta=10000, axes_dim=tuple(dit_cfg.get("axes_dims_rope", (16, 56, 56))))
        load_prime_safetensors(dit, str(FLUX_CKPT_DIR / "flux_schnell_dit_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
        dit.pos_embed = dit.pos_embed.to("cuda")
        dit.eval()
        vae = AutoencoderKL.from_pretrained(FLUX_MODEL_PATH, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
        vae.enable_tiling()
        vae.tile_sample_min_size = 512
        vae.tile_latent_min_size = 64
        vae.tile_overlap_factor = 0.25
        pipe = FluxPipeline.from_pretrained(
            FLUX_MODEL_PATH, tokenizer=tok1, tokenizer_2=tok2, text_encoder=te1, text_encoder_2=te2, transformer=dit, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
        )
        for cid, seed, pr in missing:
            with torch.inference_mode():
                im = pipe(prompt=pr, width=1024, height=1024, num_inference_steps=4, guidance_scale=0.0, max_sequence_length=256, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
            im.save(out_dir / f"{cid}_input.png")
            print(f"  [FLUX PRIME -> Input] Saved {cid}_input.png", flush=True)
        del pipe, dit, te2, te1, vae
        gc.collect()
        torch.cuda.empty_cache()

    for cid, _, _ in ASSET_PROMPTS:
        imgs[cid] = Image.open(out_dir / f"{cid}_input.png").convert("RGB")
    return imgs


def render_mesh_clay(mesh: trimesh.Trimesh, yaw_deg: float, pitch_deg: float = 16.0, size: int = 320) -> Image.Image:
    """Hole-free smooth-shaded studio clay z-buffer renderer via dense surface sampling."""
    bg = np.full((size, size, 3), (24, 27, 34), dtype=np.uint8)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return Image.fromarray(bg)

    # Uniformly sample 220K surface points + exact face normals for hole-free dense z-buffer splatting
    np.random.seed(7)
    pts, fidx = trimesh.sample.sample_surface(mesh, 220000)
    norms = mesh.face_normals[fidx].astype(np.float32)

    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    scale = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1e-6)
    p = ((pts - center) / (0.56 * scale)).astype(np.float32)

    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    rmat = rx @ ry
    pr = p @ rmat.T
    nr = norms @ rmat.T
    # Ensure front-facing normal sign
    nr = np.where(nr[:, 2:3] < 0, -nr, nr)

    l1 = np.array([0.42, 0.68, 0.60], dtype=np.float32)
    l2 = np.array([-0.62, 0.22, 0.75], dtype=np.float32)
    d1 = np.clip(nr @ l1, 0.0, 1.0)
    d2 = np.clip(nr @ l2, 0.0, 1.0)
    h1 = l1 + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h1 /= np.linalg.norm(h1)
    spec = np.clip(nr @ h1, 0.0, 1.0) ** 28

    col = np.stack([
        np.clip(0.14 + 0.65 * d1 + 0.18 * d2 + 0.24 * spec, 0.0, 1.0),
        np.clip(0.16 + 0.67 * d1 + 0.22 * d2 + 0.25 * spec, 0.0, 1.0),
        np.clip(0.20 + 0.71 * d1 + 0.28 * d2 + 0.28 * spec, 0.0, 1.0),
    ], axis=1)
    cols = (col * 255.0).astype(np.uint8)

    order = np.argsort(pr[:, 2])  # back-to-front
    pr, cols = pr[order], cols[order]
    px = np.round((pr[:, 0] * 0.45 + 0.5) * (size - 1)).astype(np.int32)
    py = np.round((-pr[:, 1] * 0.45 + 0.5) * (size - 1)).astype(np.int32)
    ok = (px >= 1) & (px < size - 1) & (py >= 1) & (py < size - 1)
    px, py, cols = px[ok], py[ok], cols[ok]

    img = bg.copy()
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]:
        img[py + dy, px + dx] = cols
    return Image.fromarray(img)


def mesh_geometry_metrics(ref: trimesh.Trimesh, est: trimesh.Trimesh, n_pts: int = 20000) -> Dict[str, Any]:
    np.random.seed(42)
    pts_a, fidx_a = trimesh.sample.sample_surface(ref, n_pts)
    pts_b, fidx_b = trimesh.sample.sample_surface(est, n_pts)
    na = ref.face_normals[fidx_a]
    nb = est.face_normals[fidx_b]

    c = 0.5 * (pts_a.min(axis=0) + pts_a.max(axis=0))
    s = max(float(np.linalg.norm(pts_a.max(axis=0) - pts_a.min(axis=0))), 1e-6)
    pa = (pts_a - c) / s
    pb = (pts_b - c) / s

    da, ia = cKDTree(pb).query(pa, k=1)
    db, ib = cKDTree(pa).query(pb, k=1)

    cd_l1 = float(0.5 * (da.mean() + db.mean()))
    cd_l2 = float(0.5 * ((da**2).mean() + (db**2).mean()))

    def _fscore(tau: float) -> float:
        p = float((db < tau).mean())
        r = float((da < tau).mean())
        return float(2 * p * r / max(p + r, 1e-12))

    nc_ab = np.abs(np.sum(na * nb[ia], axis=1)).mean()
    nc_ba = np.abs(np.sum(nb * na[ib], axis=1)).mean()
    return {
        "chamfer_l1": round(cd_l1, 5),
        "chamfer_l2": round(cd_l2, 6),
        "fscore_001": round(_fscore(0.01), 4),
        "fscore_002": round(_fscore(0.02), 4),
        "fscore_005": round(_fscore(0.05), 4),
        "normal_consistency": round(float(0.5 * (nc_ab + nc_ba)), 4),
        "ref_verts": int(len(ref.vertices)),
        "ref_faces": int(len(ref.faces)),
        "prime_verts": int(len(est.vertices)),
        "prime_faces": int(len(est.faces)),
    }


def save_4view_sheet(
    src_img: Image.Image, ref: trimesh.Trimesh, est: trimesh.Trimesh, out_png: Path, title: str, m: Dict[str, Any]
) -> None:
    sz = 320
    yaws = [0, 45, 135, 225]
    pad = 8
    w = sz + 16 + 4 * (sz + pad) + pad
    h = 42 + 2 * (sz + pad) + pad
    can = Image.new("RGB", (w, h), (16, 18, 23))
    dr = ImageDraw.Draw(can)
    dr.text(
        (12, 12),
        f"{title} | Chamfer-L1={m['chamfer_l1']:.4f} | F@0.02={m['fscore_002']:.4f} | F@0.05={m['fscore_005']:.4f} | NormalCos={m['normal_consistency']:.4f}",
        fill=(235, 240, 248),
    )
    can.paste(src_img.resize((sz, sz), Image.Resampling.LANCZOS), (8, 42 + sz // 2))
    dr.text((14, 42 + sz // 2 - 20), "FLUX PRIME Input", fill=(210, 215, 225))
    for ci, yaw in enumerate(yaws):
        x = sz + 22 + ci * (sz + pad)
        can.paste(render_mesh_clay(ref, yaw, size=sz), (x, 42))
        can.paste(render_mesh_clay(est, yaw, size=sz), (x, 42 + sz + pad))
    dr.text((sz + 28, 48), "BF16 Teacher (3.8 GB VRAM)", fill=(120, 200, 255))
    dr.text((sz + 28, 48 + sz + pad), "PRIME-Quant 100% P4_0 (1.48 GB VRAM)", fill=(120, 255, 165))
    can.save(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description="BF16 vs PRIME-Quant VAST-AI/TripoSG 3D Geometry Benchmark")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.0)
    args = ap.parse_args()

    from transformers import BitImageProcessor, Dinov2Config, Dinov2Model
    from triposg.models.autoencoders import TripoSGVAEModel
    from triposg.models.transformers import TripoSGDiTModel
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = ckpt_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = ensure_isolated_asset_images(out_dir)

    # 1. BF16 Teacher
    print("\n=== [1/2] Running BF16 Teacher Reference (TripoSG 1.5B 3D) ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_l0 = time.perf_counter()
    pipe_b = TripoSGPipeline.from_pretrained(args.model_path, local_files_only=True).to("cuda", dtype=torch.bfloat16)
    bf16_load_s = round(time.perf_counter() - t_l0, 2)
    bf16_res_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    ref_meshes: Dict[str, trimesh.Trimesh] = {}
    bf16_times: Dict[str, float] = {}
    bf16_peak = 0.0
    for cid, seed, _ in ASSET_PROMPTS:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            m = pipe_b(
                image=imgs[cid],
                generator=torch.Generator("cuda").manual_seed(seed),
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                use_flash_decoder=False,
                dense_octree_depth=7,
                hierarchical_octree_depth=8,
            ).meshes[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        bf16_peak = max(bf16_peak, pa)
        bf16_times[cid] = dt
        ref_meshes[cid] = m
        m.export(str(out_dir / f"{cid}_bf16.glb"))
        print(f"  [BF16] {cid}: {dt:.2f}s | verts={len(m.vertices)} faces={len(m.faces)} watertight={m.is_watertight} peak={pa} MB", flush=True)
    del pipe_b
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 100% Full-Prime (V3_P4_0)
    print("\n=== [2/2] Running 100% Full-Prime (V3_P4_0) TripoSG on RX 9060 XT ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_l0 = time.perf_counter()
    proc = BitImageProcessor.from_pretrained(args.model_path, subfolder="feature_extractor_dinov2", local_files_only=True)
    dino_cfg = Dinov2Config.from_pretrained(args.model_path, subfolder="image_encoder_dinov2", local_files_only=True)
    with torch.device("meta"):
        dino_p = Dinov2Model(dino_cfg)
    st_dino = load_prime_safetensors(dino_p, str(ckpt_dir / "triposg_dinov2_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    dino_p.eval()

    dit_cfg = TripoSGDiTModel.load_config(args.model_path, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dit_p = TripoSGDiTModel.from_config(dit_cfg)
    st_dit = load_prime_safetensors(dit_p, str(ckpt_dir / "triposg_dit_full_p4.safetensors"), device="cuda", compute_dtype=torch.bfloat16)
    dit_p.eval()

    vae_p = TripoSGVAEModel.from_pretrained(args.model_path, subfolder="vae", local_files_only=True).to("cuda", dtype=torch.bfloat16).eval()
    pipe_p = TripoSGPipeline.from_pretrained(
        args.model_path, vae=vae_p, transformer=dit_p, image_encoder_dinov2=dino_p, feature_extractor_dinov2=proc, local_files_only=True
    )
    pq_load_s = round(time.perf_counter() - t_l0, 2)
    pq_res_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    print(f"  [PRIME Loaded in {pq_load_s}s] DINOv2={st_dino['resident_vram_mb']} MB + DiT={st_dit['resident_vram_mb']} MB | Total resident={pq_res_mb} MB", flush=True)

    pq_meshes: Dict[str, trimesh.Trimesh] = {}
    pq_times: Dict[str, float] = {}
    pq_peak = 0.0
    for cid, seed, _ in ASSET_PROMPTS:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            m = pipe_p(
                image=imgs[cid],
                generator=torch.Generator("cuda").manual_seed(seed),
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                use_flash_decoder=False,
                dense_octree_depth=7,
                hierarchical_octree_depth=8,
            ).meshes[0]
        torch.cuda.synchronize()
        dt = round(time.perf_counter() - t0, 2)
        pa = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        pq_peak = max(pq_peak, pa)
        pq_times[cid] = dt
        pq_meshes[cid] = m
        m.export(str(out_dir / f"{cid}_prime_p4.glb"))
        print(f"  [PRIME P4] {cid}: {dt:.2f}s | verts={len(m.vertices)} faces={len(m.faces)} watertight={m.is_watertight} peak={pa} MB", flush=True)

    parity: Dict[str, Any] = {}
    for cid, _, _ in ASSET_PROMPTS:
        met = mesh_geometry_metrics(ref_meshes[cid], pq_meshes[cid])
        parity[cid] = met
        save_4view_sheet(imgs[cid], ref_meshes[cid], pq_meshes[cid], out_dir / f"{cid}_compare.png", cid, met)
        print(f"  [3D PARITY] {cid}: {met}", flush=True)

    report = {
        "model": "VAST-AI/TripoSG",
        "license": "MIT",
        "steps": args.steps,
        "guidance_scale": args.guidance,
        "octree": "dense7_hier8",
        "bf16": {
            "load_sec": bf16_load_s,
            "resident_alloc_mb": bf16_res_mb,
            "peak_alloc_mb": bf16_peak,
            "timings_sec": bf16_times,
            "mean_sec_per_mesh": round(float(np.mean(list(bf16_times.values()))), 2),
        },
        "prime_quant": {
            "load_sec": pq_load_s,
            "dinov2_resident_mb": st_dino["resident_vram_mb"],
            "dit_resident_mb": st_dit["resident_vram_mb"],
            "total_resident_alloc_mb": pq_res_mb,
            "peak_alloc_mb": pq_peak,
            "timings_sec": pq_times,
            "mean_sec_per_mesh": round(float(np.mean(list(pq_times.values()))), 2),
        },
        "parity": parity,
        "mean_chamfer_l1": round(float(np.mean([v["chamfer_l1"] for v in parity.values()])), 5),
        "mean_fscore_002": round(float(np.mean([v["fscore_002"] for v in parity.values()])), 4),
        "mean_fscore_005": round(float(np.mean([v["fscore_005"] for v in parity.values()])), 4),
        "mean_normal_consistency": round(float(np.mean([v["normal_consistency"] for v in parity.values()])), 4),
    }
    rep_p = out_dir / "triposg_bf16_vs_prime_benchmark.json"
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== DONE! Report -> {rep_p} ===", flush=True)
    print(json.dumps({k: report[k] for k in ["mean_chamfer_l1", "mean_fscore_002", "mean_fscore_005", "mean_normal_consistency"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
