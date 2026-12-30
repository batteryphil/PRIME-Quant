#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
100% Full-Prime-Quant (V3_P4_0) Builder for VAST-AI/TripoSG (1.5B 3D Flow DiT + DINOv2-Large)
=============================================================================================
Compresses all 368/368 linear weight matrices across DINOv2-Large (144/144) and
TripoSGDiTModel (224/224) into 4-bit Prime-Harmonic V3_P4_0 (~0.99 GB total vs 6.98 GB FP32 / 3.49 GB BF16):
  - Stage A (DINOv2-Large): Exact H_64 (v_proj <-> o_proj) + 144/144 V3_P4_0.
  - Stage B (TripoSG 1.5B 3D DiT): Exact H_128 (attn1/attn2 to_v <-> to_out.0)
    + 4,096-timestep Kronecker PRIMAL on time_proj + 224/224 V3_P4_0.
"""
from __future__ import annotations

import argparse
import copy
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
TRIPOSG_REPO = "/data/third_party/TripoSG"
if os.path.isdir(TRIPOSG_REPO) and TRIPOSG_REPO not in sys.path:
    sys.path.insert(0, TRIPOSG_REPO)

from prime_quant import (  # noqa: E402
    FastKroneckerP4Module,
    PrimeLiveModule,
    apply_mha_vo_hadamard,
    get_submod,
    gptq_quantize_prime,
    load_prime_safetensors,
    pack_p4_u8,
    quantize_pack_prime_fast,
    save_prime_safetensors,
    set_submod,
)


def snr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    a, b = ref.detach().float(), est.detach().float()
    sig = float(a.pow(2).mean().item())
    err = float((a - b).pow(2).mean().item())
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


def _pack_linear_p4(m: nn.Linear, device: str, use_gptq: bool = False, H_in: torch.Tensor | None = None) -> tuple[PrimeLiveModule, float]:
    if use_gptq:
        q_i8, dc, w_hat = gptq_quantize_prime(
            m.weight.data.float(), m.weight.shape[1], fmt="p4_0", group_size=32, H_in=H_in, device=device
        )
        qp = pack_p4_u8(q_i8)
        snr = snr_db(m.weight.data.float().cpu(), w_hat.float().cpu())
    else:
        qp, dc, sig_sq, err_sq = quantize_pack_prime_fast(
            m.weight.data, m.weight.shape[1], fmt="p4_0", group_size=32, device=device
        )
        snr = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
    bt = m.bias.detach().to(torch.bfloat16) if m.bias is not None else None
    lm = PrimeLiveModule(
        op_kind="linear",
        fmt="p4_0",
        orig_shape=tuple(m.weight.shape),
        cols=m.weight.shape[1],
        tap_perm=False,
        q_pack=qp,
        d_f16=dc,
        bias=bt,
        compute_dtype=torch.bfloat16,
    )
    return lm, snr


def build_dinov2_full_p4(model_path: str, out_dino: str, device: str = "cuda") -> Dict[str, Any]:
    from transformers import Dinov2Config, Dinov2Model

    t0 = time.perf_counter()
    print("[Stage A] Quantizing TripoSG DINOv2-Large (144/144 V3_P4_0 + exact H_64)...", flush=True)
    cfg = Dinov2Config.from_pretrained(model_path, subfolder="image_encoder_dinov2", local_files_only=True)
    dino = Dinov2Model.from_pretrained(
        model_path, subfolder="image_encoder_dinov2", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device).eval()

    n_heads = int(cfg.num_attention_heads)
    head_dim = int(cfg.hidden_size) // n_heads  # 1024 // 16 = 64

    w_snrs: List[float] = []
    for bi, blk in enumerate(dino.encoder.layer):
        attn = blk.attention
        if bi == 0:
            with torch.no_grad():
                x = torch.randn(1, 32, cfg.hidden_size, device=device, dtype=torch.bfloat16)
                y0 = blk(x)[0]
                apply_mha_vo_hadamard(attn.v_proj, attn.o_proj, num_heads=n_heads, head_dim=head_dim)
                y1 = blk(x)[0]
                rsnr = snr_db(y0, y1)
                print(f"  [Verify H_64 DINOv2 Block 0] Exact rotation invariance SNR={rsnr:.1f} dB", flush=True)
                assert rsnr > 35.0, f"DINOv2 H_64 mismatch: {rsnr}"
        else:
            apply_mha_vo_hadamard(attn.v_proj, attn.o_proj, num_heads=n_heads, head_dim=head_dim)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                lm, snr = _pack_linear_p4(m, device)
                w_snrs.append(snr)
                set_submod(blk, mn, lm)

    dino_cpu = dino.to("cpu")
    f_bytes = save_prime_safetensors(
        dino_cpu,
        out_dino,
        extra_meta={"model": "TripoSG-DINOv2-Large-Full-P4-H64", "quant_tier": "100pct_144_of_144_V3_P4_0", "license": "mit"},
    )
    del dino, dino_cpu
    gc.collect()
    torch.cuda.empty_cache()

    with torch.device("meta"):
        v = Dinov2Model(cfg)
    st = load_prime_safetensors(v, out_dino, device="cpu", compute_dtype=torch.bfloat16)
    print(
        f"[Stage A Done] {out_dino} ({round(f_bytes / 1e6, 2)} MB, VRAM={st['resident_vram_mb']} MB, "
        f"{st['modules_4bit']}/144 P4_0, mean SNR={np.mean(w_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )
    return {**st, "file_mb": round(f_bytes / 1e6, 2), "mean_weight_snr_db": round(float(np.mean(w_snrs)), 2), "min_weight_snr_db": round(float(np.min(w_snrs)), 2)}


def build_triposg_dit_full_p4(model_path: str, out_dino: str, out_dit: str, device: str = "cuda") -> Dict[str, Any]:
    from transformers import BitImageProcessor, Dinov2Config, Dinov2Model
    from triposg.models.transformers import TripoSGDiTModel

    t0 = time.perf_counter()
    print("\n[Stage B] Verifying DINOv2 P4 embeddings & quantizing TripoSG 1.5B 3D DiT (224/224 V3_P4_0)...", flush=True)

    # 1. Measure DINOv2 BF16 vs Full-P4 embedding parity on real images
    proc = BitImageProcessor.from_pretrained(model_path, subfolder="feature_extractor_dinov2", local_files_only=True)
    sample_paths = [
        "/data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant/benchmarks/01_portrait_skin_prime_p4.png",
        "/data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant/benchmarks/04_macro_wildlife_prime_p4.png",
        "/data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant/benchmarks/05_hands_watchmaker_prime_p4.png",
        "/data/prime_quant_models/hf_FLUX.1-schnell-PRIME-Quant/benchmarks/06_mars_rover_prime_p4.png",
    ]
    imgs = [Image.open(p).convert("RGB") for p in sample_paths if os.path.isfile(p)]
    if not imgs:
        imgs = [Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))]
    pix = proc(images=imgs, return_tensors="pt").pixel_values.to(device, dtype=torch.bfloat16)

    dino_t = Dinov2Model.from_pretrained(model_path, subfolder="image_encoder_dinov2", torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    with torch.no_grad():
        emb_t = dino_t(pix).last_hidden_state.float().cpu()
    del dino_t
    torch.cuda.empty_cache()

    dino_cfg = Dinov2Config.from_pretrained(model_path, subfolder="image_encoder_dinov2", local_files_only=True)
    with torch.device("meta"):
        dino_s = Dinov2Model(dino_cfg)
    load_prime_safetensors(dino_s, out_dino, device=device, compute_dtype=torch.bfloat16)
    dino_s.eval()
    with torch.no_grad():
        emb_s = dino_s(pix).last_hidden_state.float().cpu()
    del dino_s, pix
    torch.cuda.empty_cache()

    dino_snr = round(snr_db(emb_t, emb_s), 2)
    dino_cos = round(float(F.cosine_similarity(emb_t, emb_s, dim=-1).mean().item()), 5)
    print(f"  [DINOv2 Full-P4 End-to-End Parity] SNR={dino_snr} dB | Cosine={dino_cos}", flush=True)

    # 2. Load TripoSGDiTModel (only 2.88 GB in BF16!)
    dit = TripoSGDiTModel.from_pretrained(model_path, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    cfg = dit.config
    n_heads = int(cfg.num_attention_heads)  # 16
    head_dim = int(cfg.width) // n_heads    # 2048 // 16 = 128

    # 3. 4,096-Timestep PRIMAL Calibration on `time_proj`
    print("  [Cond PRIMAL] Calibrating `time_proj` (4,096 rectified-flow timesteps)...", flush=True)
    tp_t = copy.deepcopy(dit.time_proj).to(device, dtype=torch.float32).eval()
    tp_s = copy.deepcopy(tp_t)
    t_tr = torch.linspace(0.0, 1000.0, 4096, device=device)
    t_vl = torch.linspace(0.5, 999.5, 512, device=device)
    with torch.no_grad():
        in_tr = dit.time_embed(t_tr).float()
        in_vl = dit.time_embed(t_vl).float()
        h1_tr = F.silu(tp_t.linear_1(in_tr))
        ref_tr = tp_t(in_tr)
        ref_vl = tp_t(in_vl)

    for mpath, hx in [("linear_1", in_tr), ("linear_2", h1_tr)]:
        ms = get_submod(tp_s, mpath)
        hm = (hx.T @ hx) / float(hx.shape[0])
        qc, dc, _ = gptq_quantize_prime(ms.weight.data.float(), ms.weight.shape[1], fmt="p4_0", group_size=32, H_in=hm, device=device)
        set_submod(tp_s, mpath, FastKroneckerP4Module(ms, qc.to(device), dc.to(device), compute_dtype=torch.bfloat16).to(device))

    pmods = [tp_s.linear_1, tp_s.linear_2]
    opt = torch.optim.AdamW([{"params": [m.log_mul for m in pmods], "lr": 5e-3, "weight_decay": 5e-3}])
    with torch.no_grad():
        best_v = float(((tp_s(in_vl).float() - ref_vl).pow(2).mean() / ref_vl.pow(2).mean()).item())
    best_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in pmods]
    for stp in range(1, 61):
        vg = 0.25 if stp > 6 else 0.0
        for m in pmods:
            m.vote_gain = vg
        opt.zero_grad(set_to_none=True)
        yo = tp_s(in_tr).float()
        loss = (yo - ref_tr).pow(2).mean() / ref_tr.pow(2).mean()
        loss.backward()
        opt.step()
        if stp > 6:
            for m in pmods:
                m.apply_flips(22, 16)
        if stp in (20, 40, 60):
            with torch.no_grad():
                vl = float(((tp_s(in_vl).float() - ref_vl).pow(2).mean() / ref_vl.pow(2).mean()).item())
            if vl < best_v:
                best_v = vl
                best_st = [(m.q.detach().cpu().clone(), m.log_mul.detach().cpu().clone()) for m in pmods]
    with torch.no_grad():
        for m, (qc, lmc) in zip(pmods, best_st):
            m.q.copy_(qc.to(device))
            m.log_mul.copy_(lmc.to(device))
    for mpath in ("linear_1", "linear_2"):
        _, _, lm = get_submod(tp_s, mpath).to_live_module(device)
        set_submod(tp_s, mpath, lm)
    with torch.no_grad():
        tproj_snr = round(snr_db(ref_vl, tp_s(in_vl.to(torch.bfloat16)).float()), 2)
    dit.time_proj = tp_s
    print(f"  [Cond PRIMAL] `time_proj` SNR={tproj_snr} dB", flush=True)
    del tp_t
    torch.cuda.empty_cache()

    # 4. `proj_in` & `proj_out` with GPTQ-Prime
    dit.proj_in, pin_snr = _pack_linear_p4(dit.proj_in, device, use_gptq=True)
    dit.proj_out, pout_snr = _pack_linear_p4(dit.proj_out, device, use_gptq=True)
    print(f"  [IO Heads] proj_in={pin_snr:.2f} dB | proj_out={pout_snr:.2f} dB", flush=True)

    # 5. All 21 DiT Blocks: Exact Interleaved-QKV/KV H_128 on attn1 & attn2 + Isotropic 28-ratio V3_P4_0
    from prime_quant import build_hadamard_f64

    hd128 = build_hadamard_f64(head_dim, device=device)

    @torch.no_grad()
    def _apply_triposg_vo_hadamard(attn: nn.Module, is_cross: bool) -> None:
        if not is_cross:
            w_all = torch.cat([attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0)
            w_v = w_all.double().view(n_heads, 3, head_dim, -1)
            w_v[:, 2] = torch.einsum("ij,hjk->hik", hd128, w_v[:, 2])
            wq, wk, wv = w_v.reshape(-1, w_all.shape[1]).chunk(3, dim=0)
            attn.to_q.weight.data.copy_(wq.to(attn.to_q.weight.dtype))
            attn.to_k.weight.data.copy_(wk.to(attn.to_k.weight.dtype))
            attn.to_v.weight.data.copy_(wv.to(attn.to_v.weight.dtype))
        else:
            w_all = torch.cat([attn.to_k.weight.data, attn.to_v.weight.data], dim=0)
            w_v = w_all.double().view(n_heads, 2, head_dim, -1)
            w_v[:, 1] = torch.einsum("ij,hjk->hik", hd128, w_v[:, 1])
            wk, wv = w_v.reshape(-1, w_all.shape[1]).chunk(2, dim=0)
            attn.to_k.weight.data.copy_(wk.to(attn.to_k.weight.dtype))
            attn.to_v.weight.data.copy_(wv.to(attn.to_v.weight.dtype))
        wo = attn.to_out[0].weight.data.double().view(-1, n_heads, head_dim)
        attn.to_out[0].weight.data.copy_(
            torch.einsum("ohj,ij->ohi", wo, hd128).reshape(-1, n_heads * head_dim).to(attn.to_out[0].weight.dtype)
        )

    blk_snrs: List[float] = []
    for bi, blk in enumerate(dit.blocks):
        if bi == 0:
            with torch.no_grad():
                xh = torch.randn(1, 32, cfg.width, device=device, dtype=torch.bfloat16)
                xe = torch.randn(1, 16, cfg.cross_attention_dim, device=device, dtype=torch.bfloat16)
                y0 = blk(xh, encoder_hidden_states=xe)
                _apply_triposg_vo_hadamard(blk.attn1, is_cross=False)
                _apply_triposg_vo_hadamard(blk.attn2, is_cross=True)
                y1 = blk(xh, encoder_hidden_states=xe)
                rsnr = snr_db(y0, y1)
                print(f"  [Verify H_128 TripoSG Block 0] Exact rotation invariance SNR={rsnr:.1f} dB", flush=True)
                assert rsnr > 35.0, f"TripoSG H_128 mismatch: {rsnr}"
        else:
            _apply_triposg_vo_hadamard(blk.attn1, is_cross=False)
            _apply_triposg_vo_hadamard(blk.attn2, is_cross=True)

        for mn, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear):
                lm, snr = _pack_linear_p4(m, device)
                blk_snrs.append(snr)
                set_submod(blk, mn, lm)
        if (bi + 1) % 7 == 0 or bi == len(dit.blocks) - 1:
            print(f"  [DiT Blocks 0..{bi:2d}] Mean SNR={np.mean(blk_snrs):.2f} dB (min={np.min(blk_snrs):.2f} dB)", flush=True)

    dit_cpu = dit.to("cpu")
    f_bytes = save_prime_safetensors(
        dit_cpu,
        out_dit,
        extra_meta={"model": "TripoSG-1.5B-3D-DiT-Full-P4-H128-TimePRIMAL", "quant_tier": "100pct_224_of_224_V3_P4_0", "license": "mit"},
    )
    del dit, dit_cpu
    gc.collect()
    torch.cuda.empty_cache()

    dit_cfg = TripoSGDiTModel.load_config(model_path, subfolder="transformer", local_files_only=True)
    with torch.device("meta"):
        dv = TripoSGDiTModel.from_config(dit_cfg)
    st = load_prime_safetensors(dv, out_dit, device="cpu", compute_dtype=torch.bfloat16)
    print(
        f"[Stage B Done] {out_dit} ({round(f_bytes / 1e6, 2)} MB, VRAM={st['resident_vram_mb']} MB, "
        f"{st['modules_4bit']}/224 P4_0, mean block SNR={np.mean(blk_snrs):.2f} dB) in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )
    return {
        **st,
        "file_mb": round(f_bytes / 1e6, 2),
        "dinov2_end2end_snr_db": dino_snr,
        "dinov2_end2end_cosine": dino_cos,
        "time_proj_snr_db": tproj_snr,
        "mean_block_snr_db": round(float(np.mean(blk_snrs)), 2),
        "min_block_snr_db": round(float(np.min(blk_snrs)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="100% Full-Prime-Quant (V3_P4_0) Builder for VAST-AI/TripoSG")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-dino", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dino_out = os.path.join(args.out_dir, "triposg_dinov2_full_p4.safetensors")
    dit_out = os.path.join(args.out_dir, "triposg_dit_full_p4.safetensors")

    if args.skip_dino and os.path.isfile(dino_out):
        rep_a = {"reused": True, "file_mb": round(os.path.getsize(dino_out) / 1e6, 2)}
    else:
        rep_a = build_dinov2_full_p4(args.model_path, dino_out, device=args.device)
    rep_b = build_triposg_dit_full_p4(args.model_path, dino_out, dit_out, device=args.device)

    rep_p = os.path.join(args.out_dir, "prime_quant_triposg_report.json")
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump({"dinov2_full_p4": rep_a, "triposg_dit_full_p4": rep_b}, f, indent=2)
    print(f"Saved report -> {rep_p}", flush=True)


if __name__ == "__main__":
    main()
