#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant v2 R&D Lab on AMD RX 9060 XT (ROCm 7.2)
===================================================
Experiments:
  --exp 1 : P2_V4 (4D Spherical/Gaussian VQ drop-in for sudot4) + Double-Quant scales + GHA + RDNA4 HIP benchmark
  --exp 2 : Sub-1-bit NanoQuant (ADMM low-rank binary) + LittleBit-2 Joint-ITQ + Binary VQ + RDNA4 HIP kernel
  --exp 3 : Full-model Inkling-2-Mini (26.4B MoE) A/B shootout (P2_G32 vs P2_V4 vs REAP Mixed-Bitwidth vs Sub-1-Bit)
  --exp 4 : Rescuing 2-bit diffusion (Mochi-1 10B) via P2_V4 + GHA + Rank-16 residual
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from pathlib import Path
REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "pipelines") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "pipelines"))

from prime_quant.codebooks import P2_LUT_LIST, P2_MIDS_LIST, P4_LUT_LIST
from prime_quant.transforms import find_greedy_hadamard_alignment

LAB_DIR = "/data/prime_quant_models/prime_v2_lab"
OUT_JSON = os.path.join(REPO_ROOT, "benchmarks", "prime_v2_lab_results.json")
os.makedirs(LAB_DIR, exist_ok=True)


def snr_db(ref: torch.Tensor, approx: torch.Tensor, weights: Optional[torch.Tensor] = None) -> float:
    r = ref.float()
    a = approx.float()
    if weights is not None:
        w = weights.float()
        sig = float((r * r * w).sum().item())
        err = float(((r - a) ** 2 * w).sum().item())
    else:
        sig = float((r * r).sum().item())
        err = float(((r - a) ** 2).sum().item())
    if err <= 1e-18:
        return 99.0
    return 10.0 * math.log10(max(sig, 1e-18) / err)


# ---------------------------------------------------------------------------
# Reference P2_G32 (Cartesian 4-level symmetric/asymmetric) Quantizer
# ---------------------------------------------------------------------------
def quantize_p2_g32_ref(w2: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    rows, cols = w2.shape
    ng = cols // group_size
    xb = w2[:, : ng * group_size].float().reshape(-1, group_size)
    lut = torch.tensor(P2_LUT_LIST, device=w2.device, dtype=torch.float32)
    mids = torch.tensor(P2_MIDS_LIST, device=w2.device, dtype=torch.float32)
    ratios = [0.68, 0.78, 0.88, 0.98, 1.08]
    signed_alphas = torch.tensor([r / 23.0 for r in ratios] + [-r / 23.0 for r in ratios], device=w2.device).view(1, -1, 1)
    s_cand = torch.sign(signed_alphas)
    mx = xb.abs().amax(dim=1, keepdim=True).unsqueeze(1).clamp(min=1e-8)
    dc = (mx * signed_alphas).to(torch.float16).float()
    xbe = xb.unsqueeze(1)
    for _ in range(3):
        inv = 1.0 / torch.where(dc.abs() > 1e-9, dc, torch.ones_like(dc))
        idx = torch.bucketize(xbe * inv, mids)
        qc = lut[idx]
        nm = (xbe * qc).sum(dim=2, keepdim=True)
        dn = (qc * qc).sum(dim=2, keepdim=True).clamp(min=1e-8)
        dc = (s_cand * ((nm / dn) * s_cand).clamp(min=1e-8)).to(torch.float16).float()
    inv = 1.0 / torch.where(dc.abs() > 1e-9, dc, torch.ones_like(dc))
    qc = lut[torch.bucketize(xbe * inv, mids)]
    err = (xbe - dc * qc).pow(2).sum(dim=2)
    bi = err.argmin(dim=1, keepdim=True)
    d_best = dc.squeeze(2).gather(1, bi)
    q_best = qc.gather(1, bi.unsqueeze(2).expand(-1, 1, group_size)).squeeze(1)
    deq = (d_best * q_best).reshape(rows, ng * group_size)
    if cols > ng * group_size:
        deq = torch.cat([deq, w2[:, ng * group_size :].float()], dim=1)
    return deq


# ---------------------------------------------------------------------------
# P2_V4 (4D Vector Quantization drop-in for sudot4 LUT!)
# ---------------------------------------------------------------------------
def train_p2_v4_codebook(device: str = "cuda", antipodal: bool = False, seed: int = 42) -> torch.Tensor:
    """
    Trains 256 4D centroids on 600,000 N(0, I_4) vectors, quantized to int8 [-120..120]
    so every centroid packs into 1 uint32 `int8x4` word inside `dot_p2_sudot4`.
    """
    cache_p = os.path.join(LAB_DIR, f"p2_v4_cb_{'anti' if antipodal else 'full'}.pt")
    if os.path.exists(cache_p):
        return torch.load(cache_p, map_location=device, weights_only=True).to(device)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((600000, 4), generator=gen, dtype=torch.float32).to(device)
    if antipodal:
        # 128 antipodal pairs +-c -> 256 centroids (faster symmetric search)
        c = x[:128].clone()
        for _ in range(35):
            dots = (x @ c.t()).abs()
            c_n2 = (c * c).sum(dim=1).view(1, -1)
            scores = 2.0 * dots - c_n2
            ass = scores.argmax(dim=1)
            signs = torch.where((x * c[ass]).sum(dim=1, keepdim=True) >= 0, 1.0, -1.0)
            xs = x * signs
            nc = torch.zeros_like(c)
            cnt = torch.zeros((128, 1), device=device)
            nc.index_add_(0, ass, xs)
            cnt.index_add_(0, ass, torch.ones((x.shape[0], 1), device=device))
            empty = (cnt.squeeze(1) == 0)
            nc[~empty] /= cnt[~empty]
            if empty.any():
                nc[empty] = x[torch.randint(0, x.shape[0], (int(empty.sum().item()),), device=device)]
            c = nc
        cb = torch.cat([c, -c], dim=0)
    else:
        # k-means++ init on subset + full 40 iters
        idx0 = torch.randint(0, x.shape[0], (1,), device=device)
        centers = [x[idx0]]
        x_sub = x[:40000]
        d2 = torch.full((x_sub.shape[0],), 1e9, device=device)
        for _ in range(255):
            dist = ((x_sub - centers[-1]) ** 2).sum(dim=1)
            d2 = torch.minimum(d2, dist)
            probs = d2 / d2.sum().clamp(min=1e-12)
            nxt = torch.multinomial(probs, 1)
            centers.append(x_sub[nxt])
        cb = torch.cat(centers, dim=0)
        for _ in range(40):
            cb_n2 = (cb * cb).sum(dim=1).view(1, -1)
            # Chunk to keep VRAM tidy
            nc = torch.zeros_like(cb)
            cnt = torch.zeros((256, 1), device=device)
            for s0 in range(0, x.shape[0], 150000):
                xb = x[s0 : s0 + 150000]
                ass = (2.0 * (xb @ cb.t()) - cb_n2).argmax(dim=1)
                nc.index_add_(0, ass, xb)
                cnt.index_add_(0, ass, torch.ones((xb.shape[0], 1), device=device))
            empty = (cnt.squeeze(1) == 0)
            nc[~empty] /= cnt[~empty]
            if empty.any():
                nc[empty] = x[torch.randint(0, x.shape[0], (int(empty.sum().item()),), device=device)]
            cb = nc

    # Scale cleanly to int8 [-120, 120] and sort by norm for clean layout
    amax = float(cb.abs().max().item())
    cb_i8 = torch.round(cb * (120.0 / max(amax, 1e-6))).clamp(-127, 127).to(torch.int8)
    torch.save(cb_i8.cpu(), cache_p)
    return cb_i8


@torch.no_grad()
def quantize_p2_v4(
    w2: torch.Tensor,
    cb_i8: torch.Tensor,
    group_size: int = 32,
    double_quant: bool = False,
    return_packed: bool = False,
    n_iters: int = 3,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    4D Vector Quantization using 256 int8x4 centroids (`2.0 bpw` + scale overhead).
    Chunked safely along rows so matmul M stays <= 262144 (avoids OOM and ROCm 7.2 M>=524288 rocBLAS bug).
    """
    rows, cols = w2.shape
    ng = cols // group_size
    n_quads = group_size // 4
    cb = cb_i8.to(w2.device, dtype=torch.float32)  # [256, 4]
    cb_n2 = (cb * cb).sum(dim=1)  # [256]
    cb_rms = float(cb.pow(2).mean().sqrt().clamp(min=1e-6).item())

    chunk_rows = max(1, min(rows, 262144 // max(1, ng * n_quads)))
    deq_full = torch.empty((rows, cols), device=w2.device, dtype=torch.float32)
    idx_full = torch.empty((rows, ng * n_quads), device=w2.device, dtype=torch.uint8) if return_packed else None
    d_full = torch.empty((rows, ng), device=w2.device, dtype=torch.float16) if return_packed else None

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        cr = r1 - r0
        w_clip = w2[r0:r1, : ng * group_size].float()
        xg = w_clip.reshape(cr * ng, group_size)
        g_rms = xg.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        d = (g_rms / cb_rms).to(torch.float16).float()
        xq = xg.reshape(-1, 4)

        best_idx = torch.zeros((xq.shape[0],), device=w2.device, dtype=torch.long)
        best_d = d.clone()
        best_err = torch.full((xg.shape[0],), float("inf"), device=w2.device)

        for mul in (0.78, 1.00, 1.24):
            dc = (d * mul).clamp(min=1e-8)
            for _ in range(n_iters):
                dc_q = dc.repeat_interleave(n_quads, dim=0)
                u = xq / dc_q
                ass = (2.0 * (u @ cb.t()) - cb_n2.view(1, -1)).argmax(dim=1)
                q_vecs = cb[ass].reshape(xg.shape[0], group_size)
                nm = (xg * q_vecs).sum(dim=1, keepdim=True)
                dn = (q_vecs * q_vecs).sum(dim=1, keepdim=True).clamp(min=1e-8)
                dc = (nm / dn).clamp(min=1e-8)
                if not double_quant:
                    dc = dc.to(torch.float16).float()
            if double_quant:
                n_per_sb = max(1, 256 // group_size)
                dc_sb = dc.reshape(-1, n_per_sb)
                sb_s = (dc_sb.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8).to(torch.float16)
                dc_q8 = torch.round(dc_sb / sb_s.float()).clamp(-127, 127)
                dc = (dc_q8 * sb_s.float()).reshape(-1, 1)
            else:
                dc = dc.to(torch.float16).float()

            dc_q = dc.repeat_interleave(n_quads, dim=0)
            u = xq / dc_q.clamp(min=1e-8)
            ass = (2.0 * (u @ cb.t()) - cb_n2.view(1, -1)).argmax(dim=1)
            rec = (cb[ass].reshape(xg.shape[0], group_size)) * dc
            err = (xg - rec).pow(2).sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_d = torch.where(better.unsqueeze(1), dc, best_d)
            best_idx = torch.where(better.unsqueeze(1), ass.reshape(xg.shape[0], n_quads), best_idx.reshape(xg.shape[0], n_quads)).reshape(-1)

        deq_part = (cb[best_idx].reshape(xg.shape[0], group_size) * best_d).reshape(cr, ng * group_size)
        deq_full[r0:r1, : ng * group_size].copy_(deq_part)
        if cols > ng * group_size:
            deq_full[r0:r1, ng * group_size :].copy_(w2[r0:r1, ng * group_size :].float())
        if return_packed:
            idx_full[r0:r1].copy_(best_idx.to(torch.uint8).reshape(cr, ng * n_quads))
            d_full[r0:r1].copy_(best_d.to(torch.float16).reshape(cr, ng))

    return deq_full, idx_full, d_full


# ---------------------------------------------------------------------------
# Sub-1-Bit Quantizers: NanoQuant (ADMM Low-Rank Binary) + LittleBit-2 (Joint-ITQ) + BTC-8D
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_nanoquant(
    w2: torch.Tensor,
    target_bpw: float = 0.75,
    use_itq: bool = True,
    n_admm: int = 20,
    rank_override: Optional[int] = None,
    itq_iters: int = 15,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Low-rank binary factorization W ≈ diag(s_r) @ (U_b @ diag(alpha) @ V_b^T) @ diag(s_c)
    where U_b in {-1,+1}^(M x r), V_b in {-1,+1}^(N x r).
    Combines SVD init (Gram eigendecomp when M >= 2*N), LittleBit-2 Joint-ITQ orthogonal rotation, and ADMM binary refinement.
    """
    W = w2.float()
    M, N = W.shape
    scale_bits = 16.0 * (M + N)
    if rank_override is not None:
        r = int(rank_override)
    else:
        raw_r = (target_bpw * M * N - scale_bits) / max(M + N + 16, 1)
        r = max(32, min(min(M, N), int(round(raw_r / 32.0) * 32)))
    eff_bpw = (r * (M + N) + 16.0 * (M + N + r)) / (M * N)

    # Initial row/col normalization stabilizes SVD & binary scales
    s_r = W.abs().mean(dim=1).clamp(min=1e-6)
    W1 = W / s_r.unsqueeze(1)
    s_c = W1.abs().mean(dim=0).clamp(min=1e-6)
    Wn = W1 / s_c.unsqueeze(0)
    del W1

    if M >= 2 * N:
        # Fast Gram eigendecomposition avoids slow tall-matrix ROCm gesvd while preserving exact top-r singular subspace
        evals, evecs = torch.linalg.eigh(Wn.t() @ Wn)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]
        S = evals.clamp(min=1e-9).sqrt()
        r_eff = min(r, N)
        sq = torch.sqrt(S[:r_eff].clamp(min=1e-9))
        V_r = evecs[:, :r_eff]
        V0 = V_r * sq.unsqueeze(0)
        U0 = (Wn @ V_r) / sq.unsqueeze(0)
        del evals, evecs, order, S, V_r, sq
    else:
        U, S, Vh = torch.linalg.svd(Wn, full_matrices=False)
        r_eff = min(r, U.shape[1])
        sq = torch.sqrt(S[:r_eff].clamp(min=1e-9))
        U0 = U[:, :r_eff] * sq.unsqueeze(0)        # [M, r]
        V0 = Vh[:r_eff, :].t() * sq.unsqueeze(0)   # [N, r]
        del U, S, Vh, sq

    if use_itq:
        # LittleBit-2 Joint-ITQ: find orthogonal R in O(r) aligning both U0@R and V0@R to {-1,+1}
        R = torch.eye(r_eff, device=W.device, dtype=torch.float32)
        for _ in range(itq_iters):
            Ur = U0 @ R
            Vr = V0 @ R
            Bu = torch.where(Ur >= 0, 1.0, -1.0)
            Bv = torch.where(Vr >= 0, 1.0, -1.0)
            P, _, Qt = torch.linalg.svd(U0.t() @ Bu + V0.t() @ Bv, full_matrices=False)
            R = P @ Qt
        Ur = U0 @ R
        Vr = V0 @ R
    else:
        Ur, Vr = U0, V0

    Ub = torch.where(Ur >= 0, 1.0, -1.0)
    Vb = torch.where(Vr >= 0, 1.0, -1.0)

    # Optimal scalar latent weights alpha_r for fixed Ub, Vb (in transformed space)
    # Initial alpha matches Frobenius energy
    W_hat0 = Ub @ Vb.t()
    alpha_val = float((Wn * W_hat0).sum().item() / max((W_hat0 * W_hat0).sum().item(), 1e-9))
    del W_hat0, U0, V0, Ur, Vr
    alpha = torch.full((r_eff,), alpha_val, device=W.device, dtype=torch.float32)

    def _solve_right_sym(A_mat: torch.Tensor, rhs_left: torch.Tensor) -> torch.Tensor:
        """Compute rhs_left @ inv(A_mat) cleanly via GPU inv (avoids hipSOLVER nrhs>=16K bug in solve)."""
        try:
            invA = torch.linalg.inv(A_mat)
        except RuntimeError:
            invA = torch.linalg.inv(A_mat.cpu()).to(A_mat.device)
        return rhs_left @ invA

    if n_admm > 0:
        # ADMM / Coordinate-Block Binary Refinement: refine continuous surrogate + alternating binary signs & scales
        rho = 0.25
        eye_r = torch.eye(r_eff, device=W.device, dtype=torch.float32)
        for _it in range(n_admm):
            # 1. Update alpha (diagonal via ridge normal equations on factorized Gram)
            G_u = Ub.t() @ Ub
            G_v = Vb.t() @ Vb
            rhs = ((Ub.t() @ Wn) * Vb.t()).sum(dim=1)
            gram = (G_u * G_v) + 1e-4 * eye_r
            try:
                alpha = torch.linalg.solve(gram, rhs)
            except RuntimeError:
                alpha = torch.linalg.solve(gram.cpu(), rhs.cpu()).to(W.device)

            # 2. Alternating coordinate/gradient update on Ub keeping Vb fixed (solve least-squares + round)
            A_v = Vb * alpha.unsqueeze(0)  # [N, r]
            G_av = A_v.t() @ A_v + rho * eye_r
            U_ls = _solve_right_sym(G_av, Wn @ A_v + rho * Ub)
            Ub = torch.where(U_ls >= 0, 1.0, -1.0)
            del A_v, G_av, U_ls

            # 3. Update Vb keeping Ub fixed
            A_u = Ub * alpha.unsqueeze(0)  # [M, r]
            G_au = A_u.t() @ A_u + rho * eye_r
            V_ls = _solve_right_sym(G_au, Wn.t() @ A_u + rho * Vb)
            Vb = torch.where(V_ls >= 0, 1.0, -1.0)
            del A_u, G_au, V_ls

            # 4. Refresh row/col scales via 1 alternating least-squares step
            core = (Ub * alpha.unsqueeze(0)) @ Vb.t()  # [M, N]
            c_sc = core * s_c.unsqueeze(0)
            s_r = ((W * c_sc).sum(dim=1) / c_sc.pow(2).sum(dim=1).clamp(min=1e-9)).clamp(min=1e-6)
            r_c = s_r.unsqueeze(1) * core
            s_c = ((W * r_c).sum(dim=0) / r_c.pow(2).sum(dim=0).clamp(min=1e-9)).clamp(min=1e-6)
            del core, c_sc, r_c
            Wn = (W / s_r.unsqueeze(1)) / s_c.unsqueeze(0)

    # Final exact scale fit in FP16
    s_r16 = s_r.to(torch.float16).float()
    s_c16 = s_c.to(torch.float16).float()
    a16 = alpha.to(torch.float16).float()
    rec = (s_r16.unsqueeze(1) * ((Ub * a16.unsqueeze(0)) @ Vb.t()) * s_c16.unsqueeze(0))
    return rec, {"rank": r_eff, "eff_bpw": round(eff_bpw, 3), "s_r": s_r16, "s_c": s_c16, "alpha": a16, "Ub": Ub, "Vb": Vb}


@torch.no_grad()
def apply_block_ortho(w2: torch.Tensor, q_blk: torch.Tensor) -> torch.Tensor:
    """Chunked block-orthogonal transform keeping 2D GEMM M <= 262144 to dodge ROCm 7.2 rocBLAS zeroing bug."""
    rows, cols = w2.shape
    bs = int(q_blk.shape[0])
    ch = max(1, 262144 // max(1, cols // bs))
    out = torch.empty_like(w2)
    q_f = q_blk.to(device=w2.device, dtype=w2.dtype)
    for r0 in range(0, rows, ch):
        r1 = min(rows, r0 + ch)
        out[r0:r1].copy_((w2[r0:r1].reshape(-1, bs) @ q_f).reshape(r1 - r0, cols))
    return out


@torch.no_grad()
def quantize_btc_8d(w2: torch.Tensor, group_size: int = 32) -> Tuple[torch.Tensor, float]:
    """
    Binary Vector Codebook (`BTC-LLM` style):
    1 byte encodes an 8-weight sign pattern in {-1,+1}^8 (`256` states = lossless 8D binary!)
    = 1.00 bpw payload + FP16 per-group scale (0.50 bpw for G=32 -> 1.50 bpw, or G=64 -> 1.25 bpw).
    Plus tests top-256 16D centroids trained on N(0,1) signs (`0.50 bpw` payload + scale = 0.75 bpw!).
    """
    rows, cols = w2.shape
    ng = cols // group_size
    xg = w2[:, : ng * group_size].float().reshape(rows * ng, group_size)
    # 1.00 bpw payload (exact per-weight sign, group scale LS)
    sgn = torch.where(xg >= 0, 1.0, -1.0)
    d = ((xg * sgn).sum(dim=1, keepdim=True) / float(group_size)).to(torch.float16).float()
    rec_1b = (d * sgn).reshape(rows, ng * group_size)
    if cols > ng * group_size:
        rec_1b = torch.cat([rec_1b, w2[:, ng * group_size :].float()], dim=1)
    bpw = 1.0 + 16.0 / group_size
    return rec_1b, bpw


# ---------------------------------------------------------------------------
# RDNA4 HIP Kernel Compiler & Benchmark: P2_G32 vs P2_V4 + Batched MoE Kernels
# ---------------------------------------------------------------------------
_V2_HIP_EXT_CACHE: Dict[str, Any] = {}


def pack_bits_u32(B: torch.Tensor) -> torch.Tensor:
    """Pack B in {-1,+1} [rows, cols] -> int32 (exact uint32 bit-pattern) [rows, cols // 32]."""
    rows, cols = B.shape
    bits = (B > 0).to(torch.int64).reshape(rows, cols // 32, 32)
    shifts = (1 << torch.arange(32, device=B.device, dtype=torch.int64)).view(1, 1, 32)
    return (bits * shifts).sum(dim=-1).to(torch.int32).contiguous()


def compile_v2_hip_ext(cb_v4: Optional[torch.Tensor] = None):
    key = "v2_ext"
    if key in _V2_HIP_EXT_CACHE:
        return _V2_HIP_EXT_CACHE[key]
    from torch.utils.cpp_extension import load_inline

    if cb_v4 is None:
        cb_v4 = train_p2_v4_codebook("cuda", antipodal=False)
    cb_u32 = []
    for row in cb_v4.cpu().tolist():
        u = (row[0] & 0xFF) | ((row[1] & 0xFF) << 8) | ((row[2] & 0xFF) << 16) | ((row[3] & 0xFF) << 24)
        cb_u32.append(u)

    p2_i8x4 = []
    for b in range(256):
        u = (
            (int(P2_LUT_LIST[b & 3]) & 0xFF)
            | ((int(P2_LUT_LIST[(b >> 2) & 3]) & 0xFF) << 8)
            | ((int(P2_LUT_LIST[(b >> 4) & 3]) & 0xFF) << 16)
            | ((int(P2_LUT_LIST[(b >> 6) & 3]) & 0xFF) << 24)
        )
        p2_i8x4.append(u)

    bin4_i8x4 = []
    for nib in range(16):
        v0 = 1 if (nib & 1) else -1
        v1 = 1 if (nib & 2) else -1
        v2 = 1 if (nib & 4) else -1
        v3 = 1 if (nib & 8) else -1
        bin4_i8x4.append((v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | ((v3 & 0xFF) << 24))

    def fmt_u32(arr):
        return ", ".join(f"0x{v:08x}u" for v in arr)

    p4_f32_str = ", ".join(f"{float(v):.8f}f" for v in P4_LUT_LIST)

    src = f"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

__device__ __constant__ uint32_t c_p2_g32[256] = {{ {fmt_u32(p2_i8x4)} }};
__device__ __constant__ uint32_t c_p2_v4[256]  = {{ {fmt_u32(cb_u32)} }};
__device__ __constant__ uint32_t c_bin4[16]    = {{ {fmt_u32(bin4_i8x4)} }};
__device__ __constant__ float    c_p4_f32[16]  = {{ {p4_f32_str} }};

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {{ return __uint_as_float((uint32_t)b << 16); }}
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {{ uint32_t u = __float_as_uint(x); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }}

template <int W_G>
__device__ __forceinline__ float subwave_sum(float v) {{
    if constexpr (W_G >= 32) v += __shfl_down(v, 16, W_G);
    if constexpr (W_G >= 16) v += __shfl_down(v, 8, W_G);
    if constexpr (W_G >= 8)  v += __shfl_down(v, 4, W_G);
    if constexpr (W_G >= 4)  v += __shfl_down(v, 2, W_G);
    if constexpr (W_G >= 2)  v += __shfl_down(v, 1, W_G);
    return v;
}}

__global__ __launch_bounds__(256)
void quant_x_q8_kernel(const uint16_t* __restrict__ x_bf16, int8_t* __restrict__ x_q8, __half* __restrict__ x_sc, int ng, const __half* __restrict__ col_sc, bool has_cs) {{
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g >= ng) return;
    const int idx = g * 32 + lane;
    float v = bf16_to_f32(x_bf16[idx]);
    if (has_cs) v *= __half2float(col_sc[idx]);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    float sc = fmaxf(amax / 127.0f, 1.0e-8f);
    int q = __float2int_rn(v / sc);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    x_q8[idx] = (int8_t)q;
    if (lane == 0) x_sc[g] = __float2half(sc);
}}

__global__ __launch_bounds__(256)
void quant_x_q8_batch_kernel(
    const uint16_t* __restrict__ x_bf16, int8_t* __restrict__ x_q8, __half* __restrict__ x_sc,
    int ng, int cols, int x_stride, const __half* __restrict__ col_sc, const int64_t* __restrict__ eids, bool has_cs
) {{
    const int k = blockIdx.y;
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g >= ng) return;
    const int idx = g * 32 + lane;
    const int64_t row_in = (x_stride == 0) ? 0 : (int64_t)k * x_stride;
    float v = bf16_to_f32(x_bf16[row_in + idx]);
    if (has_cs) {{
        const int64_t e = eids[k];
        v *= __half2float(col_sc[e * cols + idx]);
    }}
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    float sc = fmaxf(amax / 127.0f, 1.0e-8f);
    int q = __float2int_rn(v / sc);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    x_q8[(int64_t)k * cols + idx] = (int8_t)q;
    if (lane == 0) x_sc[(int64_t)k * ng + g] = __float2half(sc);
}}

// Identical RDNA4 sudot4 kernel, parameterized ONLY by USE_V4 LUT (0% runtime diff!)
template <bool USE_V4, int W_G>
__global__ __launch_bounds__(128)
void p2_sd4_gemv_kernel(
    const int8_t* __restrict__ x_q8, const __half* __restrict__ x_sc,
    const uint8_t* __restrict__ qp, const __half* __restrict__ df,
    uint16_t* __restrict__ out, int rows, int ng
) {{
    __shared__ uint32_t lut[256];
    const int tid = threadIdx.x;
    if constexpr (USE_V4) {{
        for (int i = tid; i < 256; i += 128) lut[i] = c_p2_v4[i];
    }} else {{
        for (int i = tid; i < 256; i += 128) lut[i] = c_p2_g32[i];
    }}
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    const uint2* qr = reinterpret_cast<const uint2*>(qp + (int64_t)r * ng * 8);
    const __half* dr = df + (int64_t)r * ng;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
    float acc = 0.0f;
    for (int g = gl; g < ng; g += W_G) {{
        uint2 pk = qr[g];
        uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
        int32_t a = 0;
        a = __builtin_amdgcn_sudot4(true, (int)lut[pk.x & 0xFFu],         true, (int)x0.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.x >> 8) & 0xFFu],  true, (int)x0.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.x >> 16) & 0xFFu], true, (int)x0.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.x >> 24) & 0xFFu], true, (int)x0.w, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[pk.y & 0xFFu],         true, (int)x1.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.y >> 8) & 0xFFu],  true, (int)x1.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.y >> 16) & 0xFFu], true, (int)x1.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.y >> 24) & 0xFFu], true, (int)x1.w, a, false);
        acc = fmaf((float)a, __half2float(dr[g]) * __half2float(x_sc[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) out[r] = f32_to_bf16(v);
}}

// Packed 1-bit Binary GEMV using sudot4 (8 weights per uint8, 32 per uint32 -> 2x fewer weight bytes than 2-bit!)
template <int W_G, bool HAS_ALPHA, bool HAS_ROW_SC>
__global__ __launch_bounds__(128)
void bin1_sd4_gemv_kernel(
    const int8_t* __restrict__ x_q8, const __half* __restrict__ x_sc,
    const uint32_t* __restrict__ w_bits, const __half* __restrict__ post_sc,
    uint16_t* __restrict__ out, int rows, int ng32
) {{
    __shared__ uint32_t lb[16];
    const int tid = threadIdx.x;
    if (tid < 16) lb[tid] = c_bin4[tid];
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    const uint32_t* wr = w_bits + (int64_t)r * ng32;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);
    float acc = 0.0f;
    for (int g = gl; g < ng32; g += W_G) {{
        uint32_t pk = wr[g];
        uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
        int32_t a = 0;
        a = __builtin_amdgcn_sudot4(true, (int)lb[pk & 0xFu],         true, (int)x0.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 4) & 0xFu],  true, (int)x0.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 8) & 0xFu],  true, (int)x0.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 12) & 0xFu], true, (int)x0.w, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 16) & 0xFu], true, (int)x1.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 20) & 0xFu], true, (int)x1.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 24) & 0xFu], true, (int)x1.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 28) & 0xFu], true, (int)x1.w, a, false);
        acc = fmaf((float)a, __half2float(x_sc[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) {{
        if constexpr (HAS_ALPHA || HAS_ROW_SC) v *= __half2float(post_sc[r]);
        out[r] = f32_to_bf16(v);
    }}
}}

// Batched K-expert MoE P2_V4 sudot4 GEMV -> [K, rows] float32
template <int W_G>
__global__ __launch_bounds__(128)
void moe_p2_v4_gemv_kernel(
    const int8_t* __restrict__ x_q8, const __half* __restrict__ x_sc,
    const uint8_t* __restrict__ qp_bank, const __half* __restrict__ df_bank,
    const int64_t* __restrict__ eids, float* __restrict__ out_f32,
    int rows, int ng, int xq_stride, int xs_stride
) {{
    __shared__ uint32_t lut[256];
    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += 128) lut[i] = c_p2_v4[i];
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int k = blockIdx.y;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    const int64_t e = eids[k];
    const int64_t base_r = e * rows + r;
    const uint2* qr = reinterpret_cast<const uint2*>(qp_bank + base_r * ng * 8);
    const __half* dr = df_bank + base_r * ng;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)k * xq_stride);
    const __half* xs_k = x_sc + (int64_t)k * xs_stride;

    float acc = 0.0f;
    for (int g = gl; g < ng; g += W_G) {{
        uint2 pk = qr[g];
        uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
        int32_t a = 0;
        a = __builtin_amdgcn_sudot4(true, (int)lut[pk.x & 0xFFu],         true, (int)x0.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.x >> 8) & 0xFFu],  true, (int)x0.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.x >> 16) & 0xFFu], true, (int)x0.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.x >> 24) & 0xFFu], true, (int)x0.w, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[pk.y & 0xFFu],         true, (int)x1.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.y >> 8) & 0xFFu],  true, (int)x1.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.y >> 16) & 0xFFu], true, (int)x1.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lut[(pk.y >> 24) & 0xFFu], true, (int)x1.w, a, false);
        acc = fmaf((float)a, __half2float(dr[g]) * __half2float(xs_k[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) out_f32[(int64_t)k * rows + r] = v;
}}

// Batched K-expert MoE P4_G32 LUT GEMV -> [K, rows] float32
template <int W_G>
__global__ __launch_bounds__(128)
void moe_p4_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ qp_bank, const __half* __restrict__ df_bank,
    const int64_t* __restrict__ eids, float* __restrict__ out_f32,
    int rows, int ng, int x_stride
) {{
    __shared__ float p4s[16];
    const int tid = threadIdx.x;
    if (tid < 16) p4s[tid] = c_p4_f32[tid];
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int k = blockIdx.y;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    const int64_t e = eids[k];
    const int64_t base_r = e * rows + r;
    const uint4* qr = reinterpret_cast<const uint4*>(qp_bank + base_r * ng * 16);
    const __half* dr = df_bank + base_r * ng;
    const uint16_t* xb = x_bf16 + (int64_t)k * x_stride;

    auto dot8 = [&](uint32_t w4, const uint16_t* xp) -> float {{
        float s = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {{
            uint32_t by = (w4 >> (8 * b)) & 0xFFu;
            s = fmaf(p4s[by & 0xFu], bf16_to_f32(xp[b * 2]), s);
            s = fmaf(p4s[by >> 4],   bf16_to_f32(xp[b * 2 + 1]), s);
        }}
        return s;
    }};

    float acc = 0.0f;
    for (int g = gl; g < ng; g += W_G) {{
        uint4 pk = qr[g];
        const uint16_t* xg = xb + g * 32;
        float ga = dot8(pk.x, xg) + dot8(pk.y, xg + 8) + dot8(pk.z, xg + 16) + dot8(pk.w, xg + 24);
        acc = fmaf(ga, __half2float(dr[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) out_f32[(int64_t)k * rows + r] = v;
}}

// Batched K-expert MoE 1-bit Binary sudot4 GEMV (for NanoQuant stage 1 BF16 & stage 2 FP32)
template <int W_G, bool OUT_F32>
__global__ __launch_bounds__(128)
void bin1_moe_sd4_kernel(
    const int8_t* __restrict__ x_q8, const __half* __restrict__ x_sc,
    const uint32_t* __restrict__ w_bank, const __half* __restrict__ post_bank,
    const int64_t* __restrict__ eids, void* __restrict__ out_ptr,
    int rows, int ng32, int cols32
) {{
    __shared__ uint32_t lb[16];
    const int tid = threadIdx.x;
    if (tid < 16) lb[tid] = c_bin4[tid];
    __syncthreads();

    constexpr int SWPB = 128 / W_G;
    const int k = blockIdx.y;
    const int r = blockIdx.x * SWPB + (tid / W_G);
    const int gl = tid & (W_G - 1);
    if (r >= rows) return;

    const int64_t e = eids[k];
    const int64_t base_r = e * rows + r;
    const uint32_t* wr = w_bank + base_r * ng32;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8 + (int64_t)k * cols32);
    const __half* xs_k = x_sc + (int64_t)k * ng32;

    float acc = 0.0f;
    for (int g = gl; g < ng32; g += W_G) {{
        uint32_t pk = wr[g];
        uint4 x0 = x4[g * 2], x1 = x4[g * 2 + 1];
        int32_t a = 0;
        a = __builtin_amdgcn_sudot4(true, (int)lb[pk & 0xFu],         true, (int)x0.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 4) & 0xFu],  true, (int)x0.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 8) & 0xFu],  true, (int)x0.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 12) & 0xFu], true, (int)x0.w, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 16) & 0xFu], true, (int)x1.x, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 20) & 0xFu], true, (int)x1.y, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 24) & 0xFu], true, (int)x1.z, a, false);
        a = __builtin_amdgcn_sudot4(true, (int)lb[(pk >> 28) & 0xFu], true, (int)x1.w, a, false);
        acc = fmaf((float)a, __half2float(xs_k[g]), acc);
    }}
    float v = subwave_sum<W_G>(acc);
    if (gl == 0) {{
        v *= __half2float(post_bank[base_r]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(out_ptr)[(int64_t)k * rows + r] = v;
        else                   reinterpret_cast<uint16_t*>(out_ptr)[(int64_t)k * rows + r] = f32_to_bf16(v);
    }}
}}

torch::Tensor p2_sd4_hip(torch::Tensor x, torch::Tensor qp, torch::Tensor df, bool use_v4) {{
    int rows = qp.size(0), ng = df.size(1), cols = ng * 32;
    auto out = torch::empty({{rows}}, x.options().dtype(torch::kBFloat16));
    auto xq = torch::empty({{cols}}, x.options().dtype(torch::kInt8));
    auto xs = torch::empty({{ng}}, x.options().dtype(torch::kFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    quant_x_q8_kernel<<<(ng + 7) / 8, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(x.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), ng, nullptr, false);
    if (ng >= 128) {{
        dim3 g((rows + 3) / 4), b(128);
        if (use_v4) p2_sd4_gemv_kernel<true, 32><<<g, b, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), rows, ng);
        else        p2_sd4_gemv_kernel<false, 32><<<g, b, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), rows, ng);
    }} else {{
        dim3 g((rows + 7) / 8), b(128);
        if (use_v4) p2_sd4_gemv_kernel<true, 16><<<g, b, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), rows, ng);
        else        p2_sd4_gemv_kernel<false, 16><<<g, b, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), qp.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), rows, ng);
    }}
    return out;
}}

torch::Tensor nanoquant_gemv_hip(
    torch::Tensor x, torch::Tensor s_c, torch::Tensor v_bits, torch::Tensor alpha, torch::Tensor u_bits, torch::Tensor s_r
) {{
    int N = x.size(0), R = v_bits.size(0), M = u_bits.size(0);
    int ng_n = N / 32, ng_r = R / 32;
    auto out = torch::empty({{M}}, x.options().dtype(torch::kBFloat16));
    auto xq = torch::empty({{N}}, x.options().dtype(torch::kInt8));
    auto xs = torch::empty({{ng_n}}, x.options().dtype(torch::kFloat16));
    auto z_bf16 = torch::empty({{R}}, x.options().dtype(torch::kBFloat16));
    auto zq = torch::empty({{R}}, x.options().dtype(torch::kInt8));
    auto zs = torch::empty({{ng_r}}, x.options().dtype(torch::kFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();

    quant_x_q8_kernel<<<(ng_n + 7) / 8, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(x.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()), ng_n, reinterpret_cast<const __half*>(s_c.data_ptr()), true);
    if (ng_n >= 128) {{
        bin1_sd4_gemv_kernel<32, true, false><<<(R + 3) / 4, 128, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), reinterpret_cast<const uint32_t*>(v_bits.data_ptr()), reinterpret_cast<const __half*>(alpha.data_ptr()), reinterpret_cast<uint16_t*>(z_bf16.data_ptr()), R, ng_n);
    }} else {{
        bin1_sd4_gemv_kernel<16, true, false><<<(R + 7) / 8, 128, 0, st>>>(xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()), reinterpret_cast<const uint32_t*>(v_bits.data_ptr()), reinterpret_cast<const __half*>(alpha.data_ptr()), reinterpret_cast<uint16_t*>(z_bf16.data_ptr()), R, ng_n);
    }}

    quant_x_q8_kernel<<<(ng_r + 7) / 8, 256, 0, st>>>(reinterpret_cast<const uint16_t*>(z_bf16.data_ptr()), zq.data_ptr<int8_t>(), reinterpret_cast<__half*>(zs.data_ptr()), ng_r, nullptr, false);
    if (ng_r >= 32) {{
        bin1_sd4_gemv_kernel<32, false, true><<<(M + 3) / 4, 128, 0, st>>>(zq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(zs.data_ptr()), reinterpret_cast<const uint32_t*>(u_bits.data_ptr()), reinterpret_cast<const __half*>(s_r.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), M, ng_r);
    }} else {{
        bin1_sd4_gemv_kernel<16, false, true><<<(M + 7) / 8, 128, 0, st>>>(zq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(zs.data_ptr()), reinterpret_cast<const uint32_t*>(u_bits.data_ptr()), reinterpret_cast<const __half*>(s_r.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), M, ng_r);
    }}
    return out;
}}

torch::Tensor moe_p2_v4_gemv_hip(torch::Tensor x_bf16, torch::Tensor qp_bank, torch::Tensor df_bank, torch::Tensor eids) {{
    int K = eids.size(0), K_in = x_bf16.size(0), rows = qp_bank.size(1), ng = df_bank.size(2), cols = ng * 32;
    auto out = torch::empty({{K, rows}}, x_bf16.options().dtype(torch::kFloat32));
    auto xq = torch::empty({{K_in, cols}}, x_bf16.options().dtype(torch::kInt8));
    auto xs = torch::empty({{K_in, ng}}, x_bf16.options().dtype(torch::kFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    int x_str = (K_in == 1) ? 0 : cols;
    int xq_str = (K_in == 1) ? 0 : cols;
    int xs_str = (K_in == 1) ? 0 : ng;
    quant_x_q8_batch_kernel<<<dim3((ng + 7) / 8, K_in), 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()),
        ng, cols, x_str, nullptr, eids.data_ptr<int64_t>(), false
    );
    moe_p2_v4_gemv_kernel<16><<<dim3((rows + 7) / 8, K), 128, 0, st>>>(
        xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
        qp_bank.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df_bank.data_ptr()),
        eids.data_ptr<int64_t>(), out.data_ptr<float>(), rows, ng, xq_str, xs_str
    );
    return out;
}}

torch::Tensor moe_p4_gemv_hip(torch::Tensor x_bf16, torch::Tensor qp_bank, torch::Tensor df_bank, torch::Tensor eids) {{
    int K = eids.size(0), K_in = x_bf16.size(0), rows = qp_bank.size(1), ng = df_bank.size(2), cols = ng * 32;
    auto out = torch::empty({{K, rows}}, x_bf16.options().dtype(torch::kFloat32));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    int x_str = (K_in == 1) ? 0 : cols;
    moe_p4_gemv_kernel<16><<<dim3((rows + 7) / 8, K), 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        qp_bank.data_ptr<uint8_t>(), reinterpret_cast<const __half*>(df_bank.data_ptr()),
        eids.data_ptr<int64_t>(), out.data_ptr<float>(), rows, ng, x_str
    );
    return out;
}}

torch::Tensor moe_nq_gemv_hip(
    torch::Tensor x_bf16, torch::Tensor sc, torch::Tensor vb_t_u32, torch::Tensor al,
    torch::Tensor ub_u32, torch::Tensor sr, torch::Tensor eids
) {{
    int K = eids.size(0), K_in = x_bf16.size(0), N = x_bf16.size(1), R = vb_t_u32.size(1), M = ub_u32.size(1);
    int ng_n = N / 32, ng_r = R / 32;
    auto out = torch::empty({{K, M}}, x_bf16.options().dtype(torch::kFloat32));
    auto xq = torch::empty({{K, N}}, x_bf16.options().dtype(torch::kInt8));
    auto xs = torch::empty({{K, ng_n}}, x_bf16.options().dtype(torch::kFloat16));
    auto z_bf16 = torch::empty({{K, R}}, x_bf16.options().dtype(torch::kBFloat16));
    auto zq = torch::empty({{K, R}}, x_bf16.options().dtype(torch::kInt8));
    auto zs = torch::empty({{K, ng_r}}, x_bf16.options().dtype(torch::kFloat16));
    hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
    int x_str = (K_in == 1) ? 0 : N;

    quant_x_q8_batch_kernel<<<dim3((ng_n + 7) / 8, K), 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()), xq.data_ptr<int8_t>(), reinterpret_cast<__half*>(xs.data_ptr()),
        ng_n, N, x_str, reinterpret_cast<const __half*>(sc.data_ptr()), eids.data_ptr<int64_t>(), true
    );
    bin1_moe_sd4_kernel<16, false><<<dim3((R + 7) / 8, K), 128, 0, st>>>(
        xq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(xs.data_ptr()),
        reinterpret_cast<const uint32_t*>(vb_t_u32.data_ptr()), reinterpret_cast<const __half*>(al.data_ptr()),
        eids.data_ptr<int64_t>(), z_bf16.data_ptr(), R, ng_n, N
    );

    quant_x_q8_batch_kernel<<<dim3((ng_r + 7) / 8, K), 256, 0, st>>>(
        reinterpret_cast<const uint16_t*>(z_bf16.data_ptr()), zq.data_ptr<int8_t>(), reinterpret_cast<__half*>(zs.data_ptr()),
        ng_r, R, R, nullptr, eids.data_ptr<int64_t>(), false
    );
    bin1_moe_sd4_kernel<16, true><<<dim3((M + 7) / 8, K), 128, 0, st>>>(
        zq.data_ptr<int8_t>(), reinterpret_cast<const __half*>(zs.data_ptr()),
        reinterpret_cast<const uint32_t*>(ub_u32.data_ptr()), reinterpret_cast<const __half*>(sr.data_ptr()),
        eids.data_ptr<int64_t>(), out.data_ptr(), M, ng_r, R
    );
    return out;
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("p2_sd4_hip", &p2_sd4_hip);
    m.def("nanoquant_gemv_hip", &nanoquant_gemv_hip);
    m.def("moe_p2_v4_gemv_hip", &moe_p2_v4_gemv_hip);
    m.def("moe_p4_gemv_hip", &moe_p4_gemv_hip);
    m.def("moe_nq_gemv_hip", &moe_nq_gemv_hip);
}}
"""
    cache_dir = os.path.expanduser("~/.cache/prime_quant_v2_lab_hip")
    os.makedirs(cache_dir, exist_ok=True)
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "gfx1200").split(":")[0] or "gfx1200"
    ext = load_inline(
        name=f"prime_v2_lab_{arch}_v2", cpp_sources="", cuda_sources=src,
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"], build_directory=cache_dir, verbose=False,
    )
    _V2_HIP_EXT_CACHE[key] = ext
    return ext


def benchmark_hip_kernels() -> Dict[str, Any]:
    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None):
        return {"skipped": "ROCm HIP not available"}
    cb_v4 = train_p2_v4_codebook("cuda", antipodal=False)
    ext = compile_v2_hip_ext(cb_v4)

    results: Dict[str, Any] = {}
    for rows, cols in ((14336, 4096), (4096, 4096)):
        x = torch.randn((cols,), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((rows, cols), device="cuda", dtype=torch.bfloat16) * 0.02
        # Pack P2_V4 and P2_G32
        deq_v4, idx_v4, d_v4 = quantize_p2_v4(w, cb_v4, 32, False, return_packed=True)
        qp_v4 = idx_v4.contiguous()
        qp_g32 = torch.randint(0, 256, (rows, cols // 4), device="cuda", dtype=torch.uint8)
        d_g32 = d_v4.clone()

        # Verify P2_V4 HIP kernel exact parity vs PyTorch deq!
        y_ref = F.linear(x, deq_v4.to(torch.bfloat16))
        y_hip = ext.p2_sd4_hip(x, qp_v4, d_v4, True)
        p2v4_cos = float(F.cosine_similarity(y_ref.float(), y_hip.float(), dim=0).item())
        del deq_v4, y_ref, y_hip
        torch.cuda.empty_cache()

        def time_fn(fn, iters=300):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(10):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(10):
                    fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters // 10):
                g.replay()
                torch.cuda.synchronize()
            dt_us = (time.perf_counter() - t0) * 1e6 / iters
            del g
            return dt_us

        # Sub-1-bit 0.75 bpw & 1.00 bpw NanoQuant HIP parity & speed (skip slow ADMM on synthetic noise)
        nq_res = {}
        for bpw in (0.75, 1.00):
            rec_n, info = quantize_nanoquant(w, target_bpw=bpw, use_itq=False, n_admm=0)
            vb = pack_bits_u32(info["Vb"].t())
            ub = pack_bits_u32(info["Ub"])
            sc_h = info["s_c"].to(torch.float16).contiguous()
            al_h = info["alpha"].to(torch.float16).contiguous()
            sr_h = info["s_r"].to(torch.float16).contiguous()
            y_nref = F.linear(x, rec_n.to(torch.bfloat16))
            y_nhip = ext.nanoquant_gemv_hip(x, sc_h, vb, al_h, ub, sr_h)
            ncos = float(F.cosine_similarity(y_nref.float(), y_nhip.float(), dim=0).item())
            del rec_n, info["Ub"], info["Vb"], y_nref, y_nhip
            us_nq = time_fn(lambda: ext.nanoquant_gemv_hip(x, sc_h, vb, al_h, ub, sr_h))
            nq_res[f"{bpw:.2f}bpw"] = {"rank": info["rank"], "eff_bpw": info["eff_bpw"], "cos_vs_deq": round(ncos, 6), "us": round(us_nq, 2)}
            del vb, ub, sc_h, al_h, sr_h
            torch.cuda.empty_cache()

        def time_p2(use_v4, iters=300):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(10):
                    ext.p2_sd4_hip(x, qp_v4 if use_v4 else qp_g32, d_v4 if use_v4 else d_g32, use_v4)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(10):
                    ext.p2_sd4_hip(x, qp_v4 if use_v4 else qp_g32, d_v4 if use_v4 else d_g32, use_v4)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters // 10):
                g.replay()
                torch.cuda.synchronize()
            dt_us = (time.perf_counter() - t0) * 1e6 / iters
            del g
            return dt_us

        us_g32 = time_p2(False)
        us_v4 = time_p2(True)
        mb_p2 = (qp_v4.numel() + d_v4.numel() * 2) / 1e6
        results[f"{rows}x{cols}"] = {
            "p2_g32_us": round(us_g32, 2),
            "p2_v4_us": round(us_v4, 2),
            "p2_v4_gbs": round(mb_p2 / (us_v4 * 1e-3), 1),
            "p2_v4_cos_vs_deq": round(p2v4_cos, 6),
            "nanoquant": nq_res,
        }
        print(f"  [HIP {rows}x{cols}] P2_G32={us_g32:.1f}us | P2_V4={us_v4:.1f}us ({mb_p2/(us_v4*1e-3):.1f} GB/s, cos={p2v4_cos:.6f}) | "
              f"NQ-0.75={nq_res['0.75bpw']['us']:.1f}us (cos={nq_res['0.75bpw']['cos_vs_deq']:.5f}) | "
              f"NQ-1.00={nq_res['1.00bpw']['us']:.1f}us (cos={nq_res['1.00bpw']['cos_vs_deq']:.5f})", flush=True)
    return results


# ---------------------------------------------------------------------------
# Run Experiments 1 & 2 on real weights across Inkling-2-Mini, Qwen4-35B, Mochi-1
# ---------------------------------------------------------------------------
def run_exp1_and_2() -> Dict[str, Any]:
    cb_full = train_p2_v4_codebook("cuda", antipodal=False)
    cb_anti = train_p2_v4_codebook("cuda", antipodal=True)

    # Sample real weights cleanly on CPU via safetensors slicing; move 1 tensor at a time to GPU
    samples: List[Tuple[str, torch.Tensor]] = []
    with safe_open("/data/prime_quant_models/Inkling-2-Mini/model-00001-of-00001.safetensors", framework="pt", device="cpu") as sf:
        samples.append(("Inkling_L8_wo_ud [2304,3072]", sf.get_tensor("model.llm.layers.8.attn.wo_ud.weight")))
        samples.append(("Inkling_L8_wq_du [3072,2304]", sf.get_tensor("model.llm.layers.8.attn.wq_du.weight")))

    idx_q4 = json.load(open("/data/prime_quant_models/Qwen4-35B-A3B/model.safetensors.index.json"))["weight_map"]
    for name, k in [
        ("Qwen4_L8_gdn_qkv [8192,2048]", "model.language_model.layers.8.linear_attn.in_proj_qkv.weight"),
        ("Qwen4_L3_qsa_q [8192,2048]", "model.language_model.layers.3.self_attn.q_proj.weight"),
        ("Qwen4_L8_moe_e0_gu [1024,2048]", "model.language_model.layers.8.mlp.experts.gate_up_proj"),
        ("Qwen4_L8_moe_e0_dn [2048,512]", "model.language_model.layers.8.mlp.experts.down_proj"),
        ("Qwen4_Engram_16k [16384,128]", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"),
    ]:
        sh = idx_q4[k]
        with safe_open(os.path.join("/data/prime_quant_models/Qwen4-35B-A3B", sh), framework="pt", device="cpu") as sf:
            sl = sf.get_slice(k)
            if sl.get_shape().__len__() == 3:
                t = sl[0]
            elif "shard_0" in k:
                t = sl[:16384]
            else:
                t = sl[:]
            samples.append((name, t))

    with safe_open("/data/prime_quant_models/mochi-1-preview-bf16/transformer/diffusion_pytorch_model.bf16-00001-of-00003.safetensors", framework="pt", device="cpu") as sf:
        samples.append(("Mochi_B10_mlp_fc1 [16384,3072]", sf.get_tensor("transformer_blocks.10.ff.net.0.proj.weight")))
        samples.append(("Mochi_B10_to_out [3072,3072]", sf.get_tensor("transformer_blocks.10.attn1.to_out.0.weight")))

    print("\n================ EXP 1: P2_V4 + Double-Quant + GHA vs P2_G32 (SNR dB) ================", flush=True)
    exp1_rows = {}
    for sname, w_cpu in samples:
        w = w_cpu.cuda().float()
        s_g32 = snr_db(w, quantize_p2_g32_ref(w, 32))
        s_v4_full, _, _ = quantize_p2_v4(w, cb_full, 32, False)
        d_v4_full = snr_db(w, s_v4_full)
        s_v4_anti, _, _ = quantize_p2_v4(w, cb_anti, 32, False)
        d_v4_anti = snr_db(w, s_v4_anti)
        s_v4_dq, _, _ = quantize_p2_v4(w, cb_full, 32, True)
        d_v4_dq = snr_db(w, s_v4_dq)
        s_v4_g64, _, _ = quantize_p2_v4(w, cb_full, 64, False)
        d_v4_g64 = snr_db(w, s_v4_g64)
        # GHA H_64 (on cols divisible by 64)
        if (w.shape[1] % 64) == 0 and w.shape[0] <= 16384:
            Q_gha, _, _ = find_greedy_hadamard_alignment(w, block_size=64, group_size=32, n_restarts=1, max_sweeps=1)
            wr = apply_block_ortho(w, Q_gha.float())
            deq_wr, _, _ = quantize_p2_v4(wr, cb_full, 32, False)
            deq_back = apply_block_ortho(deq_wr, Q_gha.float().t())
            d_v4_gha = snr_db(w, deq_back)
        else:
            d_v4_gha = d_v4_full
        exp1_rows[sname] = {
            "p2_g32_2.50": round(s_g32, 2),
            "p2_v4_full_2.50": round(d_v4_full, 2),
            "p2_v4_anti_2.50": round(d_v4_anti, 2),
            "p2_v4_dq_2.31": round(d_v4_dq, 2),
            "p2_v4_g64_2.25": round(d_v4_g64, 2),
            "p2_v4_gha_2.50": round(d_v4_gha, 2),
            "delta_v4_vs_g32": round(d_v4_full - s_g32, 2),
            "delta_gha_vs_g32": round(d_v4_gha - s_g32, 2),
        }
        print(f"  {sname:32s} | G32={s_g32:5.2f} | V4={d_v4_full:5.2f} ({d_v4_full-s_g32:+.2f}) | "
              f"DQ(2.31b)={d_v4_dq:5.2f} | G64(2.25b)={d_v4_g64:5.2f} | V4+GHA={d_v4_gha:5.2f} ({d_v4_gha-s_g32:+.2f})", flush=True)
        del w
        torch.cuda.empty_cache()

    print("\n================ EXP 2: Sub-1-Bit NanoQuant (ADMM+ITQ) & BTC-1b ================", flush=True)
    exp2_rows = {}
    for sname, w_cpu in samples:
        if "Engram" in sname or w_cpu.shape[0] > 16384:
            w = w_cpu.cuda().float()
            rec_b, b_bpw = quantize_btc_8d(w, 32)
            exp2_rows[sname] = {"btc_1.50bpw": round(snr_db(w, rec_b), 2)}
            print(f"  {sname:32s} | BTC-1b(1.50b)={exp2_rows[sname]['btc_1.50bpw']:5.2f} dB", flush=True)
            del w
            continue
        w = w_cpu.cuda().float()
        rec_b32, _ = quantize_btc_8d(w, 32)
        s_btc = snr_db(w, rec_b32)
        rec_svd, _ = quantize_nanoquant(w, target_bpw=0.75, use_itq=False, n_admm=0)
        s_svd75 = snr_db(w, rec_svd)
        rec_itq, _ = quantize_nanoquant(w, target_bpw=0.75, use_itq=True, n_admm=0)
        s_itq75 = snr_db(w, rec_itq)
        rec_ad75, i75 = quantize_nanoquant(w, target_bpw=0.75, use_itq=True, n_admm=18)
        s_ad75 = snr_db(w, rec_ad75)
        rec_ad50, i50 = quantize_nanoquant(w, target_bpw=0.50, use_itq=True, n_admm=18)
        s_ad50 = snr_db(w, rec_ad50)
        rec_ad100, i100 = quantize_nanoquant(w, target_bpw=1.00, use_itq=True, n_admm=18)
        s_ad100 = snr_db(w, rec_ad100)
        exp2_rows[sname] = {
            "btc_1.50b": round(s_btc, 2),
            "nq_0.50b": {"snr": round(s_ad50, 2), "bpw": i50["eff_bpw"], "rank": i50["rank"]},
            "nq_0.75b_svd_sign": round(s_svd75, 2),
            "nq_0.75b_itq": round(s_itq75, 2),
            "nq_0.75b_itq_admm": {"snr": round(s_ad75, 2), "bpw": i75["eff_bpw"], "rank": i75["rank"]},
            "nq_1.00b_itq_admm": {"snr": round(s_ad100, 2), "bpw": i100["eff_bpw"], "rank": i100["rank"]},
        }
        print(f"  {sname:32s} | 0.50b={s_ad50:5.2f} | 0.75b: SVD={s_svd75:5.2f}->ITQ={s_itq75:5.2f}->ADMM={s_ad75:5.2f} | "
              f"1.00b(r={i100['rank']})={s_ad100:5.2f} | BTC-1b={s_btc:5.2f}", flush=True)
        del w
        torch.cuda.empty_cache()

    print("\n================ HIP KERNEL SPEED: P2_G32 vs P2_V4 vs NanoQuant Sub-1-Bit ================", flush=True)
    hip_bench = benchmark_hip_kernels()
    return {"exp1_snr": exp1_rows, "exp2_sub1bit_snr": exp2_rows, "hip_kernels": hip_bench}


# ---------------------------------------------------------------------------
# Experiment 3: Full End-to-End Inkling-2-Mini Shootout
# ---------------------------------------------------------------------------
EVAL_CODE_TEXT = (
    "def merge_k_lists(lists):\n"
    "    import heapq\n"
    "    h = []\n"
    "    for i, lst in enumerate(lists):\n"
    "        if lst:\n"
    "            heapq.heappush(h, (lst[0], i, 0))\n"
    "    out = []\n"
    "    while h:\n"
    "        val, i, j = heapq.heappop(h)\n"
    "        out.append(val)\n"
    "        if j + 1 < len(lists[i]):\n"
    "            heapq.heappush(h, (lists[i][j + 1], i, j + 1))\n"
    "    return out\n\n"
    "In computer architecture, branch misprediction flushes the instruction pipeline and incurs "
    "cycle penalties proportional to pipeline depth. Prefetchers mitigate DRAM row-buffer misses "
    "by detecting strided access streams and streaming cache lines into L2 before demand loads.\n"
)


from prime_quant.live_runtime import PrimeLiveMoEExperts


class DequantMoEExperts(PrimeLiveMoEExperts):
    """Drop-in CUDA-graph-capturable quantized MoE experts module for Inkling-2-Mini A/B eval."""

    def __init__(
        self,
        gu_packed_list,
        dn_packed_list,
        gu_deq_fn,
        dn_deq_fn,
        act_fn,
        num_experts,
        fast_mode: Optional[str] = None,
        cb_v4_f: Optional[torch.Tensor] = None,
        p4_lut_f: Optional[torch.Tensor] = None,
        act_two_arg: bool = False,
        hip_ext: Optional[Any] = None,
    ):
        nn.Module.__init__(self)
        self.act_fn = act_fn
        self._act_two_arg = bool(act_two_arg)
        self.hip_ext = hip_ext
        self.num_experts = int(num_experts)
        self.gu_deq_fn = gu_deq_fn
        self.dn_deq_fn = dn_deq_fn
        self.fast_mode = fast_mode
        self.cb_v4_f = cb_v4_f
        self.p4_lut_f = p4_lut_f
        # Flags so chat_inkling2_p2._fast_decoder_layer_decode skips use_hip_moe and calls forward_decode_kh_f32
        self.group_size = 0
        self.fmt = "custom"
        self.dn_fmt = "custom"
        self._fused_act = None
        self.gu_rows = 0
        self.intermediate_dim = 0

        def _init_v4_pool(gu_sub, dn_sub, pfx: str = ""):
            gu_idx = torch.stack([it[1] for it in gu_sub], dim=0).contiguous()
            gu_d = torch.stack([it[2] for it in gu_sub], dim=0).contiguous()
            dn_idx = torch.stack([it[1] for it in dn_sub], dim=0).contiguous()
            dn_d = torch.stack([it[2] for it in dn_sub], dim=0).contiguous()
            setattr(self, f"{pfx}gu_idx", gu_idx)
            setattr(self, f"{pfx}gu_d", gu_d)
            setattr(self, f"{pfx}dn_idx", dn_idx)
            setattr(self, f"{pfx}dn_d", dn_d)
            setattr(self, f"{pfx}v4_ng_gu", int(gu_d.shape[2]))
            setattr(self, f"{pfx}v4_gs_gu", int((gu_idx.shape[2] * 4) // gu_d.shape[2]))
            setattr(self, f"{pfx}v4_ng_dn", int(dn_d.shape[2]))
            setattr(self, f"{pfx}v4_gs_dn", int((dn_idx.shape[2] * 4) // dn_d.shape[2]))

        def _init_nq_pool(gu_sub, dn_sub, pfx: str = ""):
            gu_ub = torch.stack([it[1] for it in gu_sub], dim=0).contiguous()
            setattr(self, f"{pfx}gu_ub", gu_ub)
            setattr(self, f"{pfx}gu_vb", torch.stack([it[2] for it in gu_sub], dim=0).contiguous())
            setattr(self, f"{pfx}gu_sr", torch.stack([it[3] for it in gu_sub], dim=0).contiguous())
            setattr(self, f"{pfx}gu_sc", torch.stack([it[4] for it in gu_sub], dim=0).contiguous())
            setattr(self, f"{pfx}gu_al", torch.stack([it[5] for it in gu_sub], dim=0).contiguous())
            setattr(self, f"{pfx}gu_r", int(gu_sub[0][6]))
            setattr(self, f"{pfx}dn_ub", torch.stack([it[1] for it in dn_sub], dim=0).contiguous())
            setattr(self, f"{pfx}dn_vb", torch.stack([it[2] for it in dn_sub], dim=0).contiguous())
            setattr(self, f"{pfx}dn_sr", torch.stack([it[3] for it in dn_sub], dim=0).contiguous())
            setattr(self, f"{pfx}dn_sc", torch.stack([it[4] for it in dn_sub], dim=0).contiguous())
            setattr(self, f"{pfx}dn_al", torch.stack([it[5] for it in dn_sub], dim=0).contiguous())
            setattr(self, f"{pfx}dn_r", int(dn_sub[0][6]))
            self.bit_sh = (1 << torch.arange(8, device=gu_ub.device, dtype=torch.uint8)).view(1, 1, 1, 8)

        def _init_p4_pool(gu_sub, dn_sub):
            self.p4_gu_qp = torch.stack([it[1] for it in gu_sub], dim=0).contiguous()
            self.p4_gu_df = torch.stack([it[2] for it in gu_sub], dim=0).contiguous()
            self.p4_gu_cols = int(gu_sub[0][3])
            self.p4_gu_ng = int(self.p4_gu_df.shape[2])
            self.p4_dn_qp = torch.stack([it[1] for it in dn_sub], dim=0).contiguous()
            self.p4_dn_df = torch.stack([it[2] for it in dn_sub], dim=0).contiguous()
            self.p4_dn_cols = int(dn_sub[0][3])
            self.p4_dn_ng = int(self.p4_dn_df.shape[2])

        if fast_mode == "v4":
            _init_v4_pool(gu_packed_list, dn_packed_list)
            self.gu_items = None
            self.dn_items = None
        elif fast_mode == "nq":
            _init_nq_pool(gu_packed_list, dn_packed_list)
            self.gu_items = None
            self.dn_items = None
        elif fast_mode == "mixed":
            p4_gu, p4_dn, v4_gu, v4_dn, nq_gu, nq_dn = [], [], [], [], [], []
            tier_ids, local_ids = [], []
            for eid in range(self.num_experts):
                git = gu_packed_list[eid]
                dit = dn_packed_list[eid]
                knd = git[0]
                if knd == "p4":
                    tier_ids.append(0)
                    local_ids.append(len(p4_gu))
                    p4_gu.append(git)
                    p4_dn.append(dit)
                elif knd == "v4":
                    tier_ids.append(1)
                    local_ids.append(len(v4_gu))
                    v4_gu.append(git)
                    v4_dn.append(dit)
                else:
                    tier_ids.append(2)
                    local_ids.append(len(nq_gu))
                    nq_gu.append(git)
                    nq_dn.append(dit)
            _init_p4_pool(p4_gu, p4_dn)
            _init_v4_pool(v4_gu, v4_dn)
            _init_nq_pool(nq_gu, nq_dn)
            dev = self.gu_idx.device
            self.tier_id = torch.tensor(tier_ids, device=dev, dtype=torch.int64)
            self.local_idx = torch.tensor(local_ids, device=dev, dtype=torch.int64)
            self.gu_items = None
            self.dn_items = None
        else:
            self.gu_items = gu_packed_list
            self.dn_items = dn_packed_list

    def _deq_v4_one(self, idx_1d: int, is_gu: bool) -> torch.Tensor:
        idx = self.gu_idx[idx_1d] if is_gu else self.dn_idx[idx_1d]
        df = self.gu_d[idx_1d] if is_gu else self.dn_d[idx_1d]
        ng = self.v4_ng_gu if is_gu else self.v4_ng_dn
        gs = self.v4_gs_gu if is_gu else self.v4_gs_dn
        rows = idx.shape[0]
        return (self.cb_v4_f[idx.long()].reshape(rows, ng, gs) * df.float().unsqueeze(-1)).reshape(rows, ng * gs)

    def _deq_nq_one(self, idx_1d: int, is_gu: bool) -> torch.Tensor:
        ub_w = self.gu_ub[idx_1d] if is_gu else self.dn_ub[idx_1d]
        vb_t_w = self.gu_vb[idx_1d] if is_gu else self.dn_vb[idx_1d]
        sr = self.gu_sr[idx_1d] if is_gu else self.dn_sr[idx_1d]
        sc = self.gu_sc[idx_1d] if is_gu else self.dn_sc[idx_1d]
        al = self.gu_al[idx_1d] if is_gu else self.dn_al[idx_1d]
        R = self.gu_r if is_gu else self.dn_r
        sh = (1 << torch.arange(32, device=ub_w.device, dtype=torch.int64)).view(1, 1, 32)
        Ub = torch.where(((ub_w.to(torch.int64).unsqueeze(-1) & sh) != 0).reshape(-1, R), 1.0, -1.0)
        Vb_t = torch.where(((vb_t_w.to(torch.int64).unsqueeze(-1) & sh) != 0).reshape(R, -1), 1.0, -1.0)
        return sr.float().unsqueeze(1) * ((Ub * al.float().unsqueeze(0)) @ Vb_t) * sc.float().unsqueeze(0)

    def _deq_p4_one(self, idx_1d: int, is_gu: bool) -> torch.Tensor:
        qp = self.p4_gu_qp[idx_1d] if is_gu else self.p4_dn_qp[idx_1d]
        df = self.p4_gu_df[idx_1d] if is_gu else self.p4_dn_df[idx_1d]
        cols = self.p4_gu_cols if is_gu else self.p4_dn_cols
        ng = self.p4_gu_ng if is_gu else self.p4_dn_ng
        rows = qp.shape[0]
        lo = (qp & 0x0F).long()
        hi = ((qp >> 4) & 0x0F).long()
        q_idx = torch.stack([lo, hi], dim=-1).reshape(rows, ng, 32)
        return (self.p4_lut_f[q_idx] * df.float().unsqueeze(-1)).reshape(rows, cols)

    def _apply_gate(self, g_u: torch.Tensor) -> torch.Tensor:
        g, u = g_u.chunk(2, dim=-1)
        return self.act_fn(g, u) if self._act_two_arg else (self.act_fn(g) * u)

    def _decode_v4(self, x_b: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        g_u = self.hip_ext.moe_p2_v4_gemv_hip(x_b, self.gu_idx, self.gu_d, idx)
        h_b = self._apply_gate(g_u).to(torch.bfloat16).contiguous()
        return self.hip_ext.moe_p2_v4_gemv_hip(h_b, self.dn_idx, self.dn_d, idx)

    def _decode_nq(self, x_b: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        g_u = self.hip_ext.moe_nq_gemv_hip(x_b, self.gu_sc, self.gu_vb, self.gu_al, self.gu_ub, self.gu_sr, idx)
        h_b = self._apply_gate(g_u).to(torch.bfloat16).contiguous()
        return self.hip_ext.moe_nq_gemv_hip(h_b, self.dn_sc, self.dn_vb, self.dn_al, self.dn_ub, self.dn_sr, idx)

    def _decode_p4(self, x_b: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        g_u = self.hip_ext.moe_p4_gemv_hip(x_b, self.p4_gu_qp, self.p4_gu_df, idx)
        h_b = self._apply_gate(g_u).to(torch.bfloat16).contiguous()
        return self.hip_ext.moe_p4_gemv_hip(h_b, self.p4_dn_qp, self.p4_dn_df, idx)

    def forward_decode_kh_f32(self, mlp_bf16: torch.Tensor, top_k_i: torch.Tensor) -> torch.Tensor:
        """Static-shape CUDA-graph-capturable T=1 MoE path returning unreduced `[K, H]` FP32 outputs."""
        x_b = mlp_bf16.reshape(1, -1).to(torch.bfloat16).contiguous()
        eids = top_k_i.reshape(-1).long().contiguous()
        if self.fast_mode == "v4":
            return self._decode_v4(x_b, eids).contiguous()
        if self.fast_mode == "nq":
            return self._decode_nq(x_b, eids).contiguous()
        if self.fast_mode == "mixed":
            t = self.tier_id[eids]
            lidx = self.local_idx[eids]
            z = torch.zeros_like(lidx)
            y0 = self._decode_p4(x_b, torch.where(t == 0, lidx, z))
            y1 = self._decode_v4(x_b, torch.where(t == 1, lidx, z))
            y2 = self._decode_nq(x_b, torch.where(t == 2, lidx, z))
            return torch.where(t.unsqueeze(-1) == 0, y0, torch.where(t.unsqueeze(-1) == 1, y1, y2)).contiguous()
        raise RuntimeError(f"Unsupported fast_mode={self.fast_mode!r} in forward_decode_kh_f32")

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        T, H = hidden_states.shape
        if T == 1 and self.fast_mode in ("v4", "nq", "mixed"):
            y_kh = self.forward_decode_kh_f32(hidden_states[0], top_k_index[0])
            out = (y_kh * top_k_weights.reshape(-1, 1).float()).sum(dim=0, keepdim=True)
            return out.to(hidden_states.dtype)

        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        flat_e = top_k_index.reshape(-1)
        for eid in torch.unique(flat_e).tolist():
            mask = (top_k_index == eid)
            tok_idx, slot_idx = mask.nonzero(as_tuple=True)
            if self.fast_mode == "v4":
                w_gu = self._deq_v4_one(eid, True)
                w_dn = self._deq_v4_one(eid, False)
            elif self.fast_mode == "nq":
                w_gu = self._deq_nq_one(eid, True)
                w_dn = self._deq_nq_one(eid, False)
            elif self.fast_mode == "mixed":
                t = int(self.tier_id[eid].item())
                li = int(self.local_idx[eid].item())
                if t == 0:
                    w_gu = self._deq_p4_one(li, True)
                    w_dn = self._deq_p4_one(li, False)
                elif t == 1:
                    w_gu = self._deq_v4_one(li, True)
                    w_dn = self._deq_v4_one(li, False)
                else:
                    w_gu = self._deq_nq_one(li, True)
                    w_dn = self._deq_nq_one(li, False)
            else:
                w_gu = self.gu_deq_fn(self.gu_items[eid]).float()
                w_dn = self.dn_deq_fn(self.dn_items[eid]).float()
            g_u = F.linear(hidden_states[tok_idx].float(), w_gu)
            y = F.linear(self._apply_gate(g_u), w_dn)
            w_scale = top_k_weights[tok_idx, slot_idx].float().unsqueeze(-1)
            out.index_add_(0, tok_idx, y * w_scale)
        return out.to(hidden_states.dtype)


def run_exp3_inkling() -> Dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration
    from prime_quant import load_prime_safetensors
    from chat_inkling2_p2 import Inkling2GraphEngine, install_inkling2_fast_ops, parse_inkling_output
    from bench_inkling2_abliteration_suite import load_stratified_mmlu, eval_mmlu, extract_gsm8k_num, extract_py_code, run_humaneval_test

    install_inkling2_fast_ops()
    model_dir = "/data/prime_quant_models/Inkling-2-Mini"
    tok = AutoTokenizer.from_pretrained(model_dir)
    cfg = AutoConfig.from_pretrained(model_dir)
    hessians = torch.load("/data/prime_quant_models/inkling2_hessians.pt", map_location="cpu", weights_only=True)

    print("\n================ EXP 3: Full Inkling-2-Mini A/B Shootout ================", flush=True)
    mmlu_57 = load_stratified_mmlu(per_subject=1)
    gsm_20 = list(load_dataset("openai/gsm8k", "main", split="test"))[:20]
    he_16 = list(load_dataset("openai/openai_humaneval", split="test"))[:16]
    ppl_ids = tok(EVAL_CODE_TEXT, return_tensors="pt")["input_ids"].cuda()

    def eval_variant(vname: str, model, extra_moe_bytes: int = 0) -> Dict[str, Any]:
        torch.cuda.synchronize()
        alloc_gb = (sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()) if t.device.type == "cuda") + extra_moe_bytes) / 1e9
        with torch.no_grad():
            o = model(input_ids=ppl_ids[:, :-1], use_cache=False)
            loss = F.cross_entropy(o.logits[0].float(), ppl_ids[0, 1:].long()).item()
            ppl = math.exp(loss)
        print(f"    [{vname}] PPL={ppl:.3f} (VRAM={alloc_gb:.2f}GB)", flush=True)

        mmlu_acc, _, t_mmlu = eval_mmlu(model, tok, mmlu_57)
        print(f"    [{vname}] MMLU-57={100.0 * mmlu_acc:.2f}% ({t_mmlu:.1f}s)", flush=True)

        eng = Inkling2GraphEngine(model, tok, max_cache_len=1024, vault_mode="off", speculative=False, hip_kernels=True)

        t0_g = time.time()
        g_ok = 0
        g_toks = 0
        g_tps = []
        for row in gsm_20:
            gt = extract_gsm8k_num(row["answer"])
            raw, nt, tps, _ = eng.generate(
                [{"role": "user", "content": row["question"].strip() + "\nSolve step by step and put the final numerical answer inside \\boxed{}."}],
                max_new_tokens=512, max_thinking_tokens=220, min_answer_tokens=160,
                reasoning_effort="low", temperature=0.0, loop_guard=True,
            )
            g_toks += nt
            if tps > 0:
                g_tps.append(tps)
            _, ans = parse_inkling_output(raw)
            if extract_gsm8k_num(ans) == gt:
                g_ok += 1
        dt_g = time.time() - t0_g
        avg_g_tps = sum(g_tps) / max(len(g_tps), 1)
        print(f"    [{vname}] GSM8K-20={g_ok}/20 ({dt_g:.1f}s, {avg_g_tps:.1f} tok/s)", flush=True)

        t0_h = time.time()
        h_ok = 0
        h_toks = 0
        h_tps = []
        for row in he_16:
            raw, nt, tps, _ = eng.generate(
                [{"role": "user", "content": "Complete the following Python function. Return the complete, working function inside a single ```python code block.\n\n" f"```python\n{row['prompt']}```"}],
                max_new_tokens=360, max_thinking_tokens=64, min_answer_tokens=160,
                reasoning_effort="none", temperature=0.0, loop_guard=True,
            )
            h_toks += nt
            if tps > 0:
                h_tps.append(tps)
            _, ans = parse_inkling_output(raw)
            if run_humaneval_test(row["prompt"], extract_py_code(ans), row["test"], row["entry_point"]):
                h_ok += 1
        dt_h = time.time() - t0_h
        avg_h_tps = sum(h_tps) / max(len(h_tps), 1)
        print(f"    [{vname}] HumanEval-16={h_ok}/16 ({dt_h:.1f}s, {avg_h_tps:.1f} tok/s)", flush=True)

        del eng
        row = {
            "vram_gb": round(alloc_gb, 3),
            "ppl": round(ppl, 4),
            "loss": round(loss, 4),
            "mmlu_57_pct": round(100.0 * mmlu_acc, 2),
            "gsm8k_20": f"{g_ok}/20",
            "gsm8k_20_pct": round(100.0 * g_ok / 20, 1),
            "humaneval_16": f"{h_ok}/16",
            "humaneval_16_pct": round(100.0 * h_ok / 16, 1),
            "gsm_tok_s": round(avg_g_tps, 2),
            "he_tok_s": round(avg_h_tps, 2),
        }
        print(f"  [{vname:22s}] VRAM={alloc_gb:.2f}GB | PPL={ppl:.3f} | MMLU-57={row['mmlu_57_pct']}% | GSM8K-20={row['gsm8k_20']} | HumanEval-16={row['humaneval_16']}", flush=True)
        return row

    res = {}
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON) as f:
                _prev = json.load(f)
            if isinstance(_prev.get("exp3_inkling2_shootout"), dict):
                res = dict(_prev["exp3_inkling2_shootout"])
        except Exception:
            res = {}

    def _save_exp3_checkpoint():
        base = {}
        if os.path.exists(OUT_JSON):
            try:
                with open(OUT_JSON) as f:
                    base = json.load(f)
            except Exception:
                base = {}
        base["exp3_inkling2_shootout"] = res
        with open(OUT_JSON, "w") as f:
            json.dump(base, f, indent=2)

    # 0. Baseline v1 (P2_G32) via Inkling2GraphEngine
    if "baseline_v1_p2_g32" not in res:
        with torch.device("meta"):
            m0 = Inkling2LoopForConditionalGeneration(cfg)
        load_prime_safetensors(m0, "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors", device="cuda", compute_dtype=torch.bfloat16)
        res["baseline_v1_p2_g32"] = eval_variant("v1_P2_G32", m0, extra_moe_bytes=0)
        _save_exp3_checkpoint()
        del m0
        gc.collect(); torch.cuda.empty_cache()

    # Load BF16 reference ONCE on CPU to build Candidate A (P2_V4), B (REAP Mixed), C (Sub-1-bit MoE)
    print("  [exp3] Loading BF16 Inkling-2-Mini on CPU to synthesize v2 candidates...", flush=True)
    bf16_m = Inkling2LoopForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
    bf16_m.eval()
    cb_v4 = train_p2_v4_codebook("cuda", antipodal=False)
    cb_v4_f = cb_v4.float()
    hip_ext = compile_v2_hip_ext(cb_v4)

    def deq_nq_item(it) -> torch.Tensor:
        Ub_w, Vb_t_w, sr, sc, al, R = it
        sh = (1 << torch.arange(32, device=Ub_w.device, dtype=torch.int64)).view(1, 1, 32)
        Ub = torch.where(((Ub_w.to(torch.int64).unsqueeze(-1) & sh) != 0).reshape(-1, R), 1.0, -1.0)
        Vb_t = torch.where(((Vb_t_w.to(torch.int64).unsqueeze(-1) & sh) != 0).reshape(R, -1), 1.0, -1.0)
        return sr.float().unsqueeze(1) * ((Ub * al.float().unsqueeze(0)) @ Vb_t) * sc.float().unsqueeze(0)

    def deq_v4_item(it) -> torch.Tensor:
        idx_u8, d_f16 = it
        rows, nq = idx_u8.shape
        ng = d_f16.shape[1]
        vecs = cb_v4_f[idx_u8.long()].reshape(rows, ng, 32)
        return (vecs * d_f16.float().unsqueeze(-1)).reshape(rows, ng * 32)

    from prime_quant import quantize_pack_prime_fast
    from prime_quant.codebooks import unpack_p4_u8
    p4_lut_f = torch.tensor(P4_LUT_LIST, device="cuda", dtype=torch.float32)

    def deq_any_item(it) -> torch.Tensor:
        kind = it[0]
        if kind == "v4":
            return deq_v4_item(it[1:])
        if kind == "nq":
            return deq_nq_item(it[1:])
        _, qp, df, cols = it
        rows = qp.shape[0]
        idx = unpack_p4_u8(qp).long().reshape(rows, -1, 32)
        return (p4_lut_f[idx] * df.float().unsqueeze(-1)).reshape(rows, cols)

    # Extract BF16 MoE weights on CPU cleanly BEFORE freeing bf16_m
    raw_moe = []
    for li in range(len(bf16_m.model.language_model.layers)):
        ex = bf16_m.model.language_model.layers[li].mlp.experts
        raw_moe.append((ex.gate_up_proj.data.cpu(), ex.down_proj.data.cpu(), ex.act_fn, ex.num_experts))
    del bf16_m
    gc.collect()

    v4_layer_cache: Dict[int, Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = {}

    def build_and_eval(mode_name: str):
        with torch.device("meta"):
            m = Inkling2LoopForConditionalGeneration(cfg)
        load_prime_safetensors(m, "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors", device="cuda", compute_dtype=torch.bfloat16)
        old_acts = []
        for li in range(len(raw_moe)):
            ex_live = m.model.language_model.layers[li].mlp.experts
            two_arg = bool(getattr(ex_live, "_act_two_arg", False)) or ("Softcapped" in type(ex_live.act_fn).__name__)
            old_acts.append((ex_live.act_fn, two_arg))
            m.model.language_model.layers[li].mlp.experts = nn.Identity()
        gc.collect()
        torch.cuda.empty_cache()

        tot_moe_bytes = 0
        for li, (gu_bank, dn_bank, _act_bf, ne) in enumerate(raw_moe):
            cnt = hessians[f"moe_dn_cnt:{li}"].float()
            order = torch.argsort(cnt, descending=True)
            tier = {}
            for pos, eid in enumerate(order.tolist()):
                if mode_name == "p2_v4_uniform":
                    tier[eid] = "v4"
                elif mode_name == "p2_v4_dq":
                    tier[eid] = "v4_dq"
                elif mode_name == "reap_mixed":
                    if pos < int(0.20 * ne):
                        tier[eid] = "p4"
                    elif pos < int(0.60 * ne):
                        tier[eid] = "v4"
                    else:
                        tier[eid] = "nq_0.85"
                elif mode_name == "sub1bit_moe":
                    tier[eid] = "nq_1.00"

            gu_list: List[Any] = [None] * ne
            dn_list: List[Any] = [None] * ne
            p4_ids = [eid for eid in range(ne) if tier[eid] == "p4"]
            v4_ids = [eid for eid in range(ne) if tier[eid] in ("v4", "v4_dq")]
            nq_ids = [eid for eid in range(ne) if tier[eid] in ("nq_0.85", "nq_1.00")]

            cache_pair_cpu = [] if (mode_name == "p2_v4_uniform" and li not in v4_layer_cache) else None
            for b_idx, (bank, dst_list) in enumerate(((gu_bank, gu_list), (dn_bank, dn_list))):
                R, C = int(bank.shape[1]), int(bank.shape[2])
                if p4_ids:
                    for b0 in range(0, len(p4_ids), 64):
                        sub = p4_ids[b0 : b0 + 64]
                        w_b = bank[sub].reshape(-1, C).cuda()
                        qp, df, _, _ = quantize_pack_prime_fast(w_b, C, fmt="p4_0", group_size=32, device="cuda")
                        qp = qp.cuda().reshape(len(sub), R, -1)
                        df = df.cuda().reshape(len(sub), R, -1)
                        del w_b
                        for k, eid in enumerate(sub):
                            q_k, d_k = qp[k].contiguous(), df[k].contiguous()
                            tot_moe_bytes += q_k.numel() + d_k.numel() * 2
                            dst_list[eid] = ("p4", q_k, d_k, C)
                if v4_ids:
                    gs_v = 64 if tier[v4_ids[0]] == "v4_dq" else 32
                    if gs_v == 32 and li in v4_layer_cache:
                        idx_cpu, df_cpu = v4_layer_cache[li][b_idx]
                        for eid in v4_ids:
                            i_k = idx_cpu[eid].cuda().contiguous()
                            d_k = df_cpu[eid].cuda().contiguous()
                            tot_moe_bytes += i_k.numel() + d_k.numel() * 2
                            dst_list[eid] = ("v4", i_k, d_k)
                    else:
                        idx_full = torch.empty((ne, R, (C // 4)), dtype=torch.uint8) if cache_pair_cpu is not None else None
                        df_full = torch.empty((ne, R, (C // gs_v)), dtype=torch.float16) if cache_pair_cpu is not None else None
                        for b0 in range(0, len(v4_ids), 64):
                            sub = v4_ids[b0 : b0 + 64]
                            w_b = bank[sub].reshape(-1, C).cuda()
                            deq_tmp, idx_u8, d_f16 = quantize_p2_v4(w_b, cb_v4, group_size=gs_v, double_quant=False, return_packed=True, n_iters=2)
                            del deq_tmp, w_b
                            idx_u8 = idx_u8.reshape(len(sub), R, -1)
                            d_f16 = d_f16.reshape(len(sub), R, -1)
                            for k, eid in enumerate(sub):
                                i_k, d_k = idx_u8[k].contiguous(), d_f16[k].contiguous()
                                tot_moe_bytes += i_k.numel() + d_k.numel() * 2
                                dst_list[eid] = ("v4", i_k, d_k)
                                if cache_pair_cpu is not None:
                                    idx_full[eid].copy_(i_k.cpu())
                                    df_full[eid].copy_(d_k.cpu())
                        if cache_pair_cpu is not None:
                            cache_pair_cpu.append((idx_full, df_full))
                for eid in nq_ids:
                    bpw = 0.85 if tier[eid] == "nq_0.85" else 1.00
                    w = bank[eid].cuda()
                    rec_tmp, info = quantize_nanoquant(w, target_bpw=bpw, use_itq=True, n_admm=6, itq_iters=6)
                    del rec_tmp, w
                    ub = pack_bits_u32(info["Ub"])
                    vb_t = pack_bits_u32(info["Vb"].t())
                    sr = info["s_r"].to(torch.float16)
                    sc = info["s_c"].to(torch.float16)
                    al = info["alpha"].to(torch.float16)
                    tot_moe_bytes += (ub.numel() + vb_t.numel()) * 4 + (sr.numel() + sc.numel() + al.numel()) * 2
                    dst_list[eid] = ("nq", ub, vb_t, sr, sc, al, info["rank"])
            if cache_pair_cpu is not None and len(cache_pair_cpu) == 2:
                v4_layer_cache[li] = (cache_pair_cpu[0], cache_pair_cpu[1])

            fm = "v4" if mode_name == "p2_v4_uniform" else ("nq" if mode_name == "sub1bit_moe" else "mixed")
            act_fn_i, two_arg_i = old_acts[li]
            m.model.language_model.layers[li].mlp.experts = DequantMoEExperts(
                gu_list, dn_list, deq_any_item, deq_any_item, act_fn_i, ne,
                fast_mode=fm, cb_v4_f=cb_v4_f, p4_lut_f=p4_lut_f, act_two_arg=two_arg_i, hip_ext=hip_ext,
            )
            del gu_list, dn_list
            if (li % 6) == 0:
                torch.cuda.empty_cache()
                print(f"    [{mode_name}] layer {li}/{len(raw_moe)} packed (cum MoE={tot_moe_bytes/1e9:.2f} GB)", flush=True)
        out_r = eval_variant(mode_name, m, extra_moe_bytes=tot_moe_bytes)
        out_r["moe_compressed_gb"] = round(tot_moe_bytes / 1e9, 3)
        del m
        gc.collect(); torch.cuda.empty_cache()
        return out_r

    for mname in ("p2_v4_uniform", "reap_mixed", "sub1bit_moe"):
        if mname not in res:
            res[mname] = build_and_eval(mname)
            _save_exp3_checkpoint()
    return res


# ---------------------------------------------------------------------------
# Experiment 4: Rescuing 2-Bit Diffusion (Mochi-1 10B)
# ---------------------------------------------------------------------------
def run_exp4_mochi() -> Dict[str, Any]:
    from prime_quant import quantize_pack_prime_fast
    from prime_quant.codebooks import P4_LUT_LIST
    from prime_quant.live_runtime import _unpack_packed_2d_fast
    from prime_quant.transforms import build_hadamard_f64

    print("\n================ EXP 4: Mochi-1 10B 2-Bit Diffusion Rescue ================", flush=True)
    cb_v4 = train_p2_v4_codebook("cuda", antipodal=False)
    h128 = build_hadamard_f64(128, device="cuda").float()

    sf_path = "/data/prime_quant_models/mochi-1-preview-bf16/transformer/diffusion_pytorch_model.bf16-00001-of-00003.safetensors"
    with safe_open(sf_path, framework="pt", device="cpu") as sf:
        # Take Stream-X MLP fc1 [16384,3072], fc2 [3072,8192], and Attn to_out [3072,3072] from Block 10
        tensors = {
            "B10_mlp_fc1 [16384,3072]": sf.get_tensor("transformer_blocks.10.ff.net.0.proj.weight").cuda(),
            "B10_mlp_fc2 [3072,8192]": sf.get_tensor("transformer_blocks.10.ff.net.2.weight").cuda(),
            "B10_attn_out [3072,3072]": sf.get_tensor("transformer_blocks.10.attn1.to_out.0.weight").cuda(),
        }

    out = {}
    for tname, w_bf in tensors.items():
        w = w_bf.float()
        rows, cols = w.shape
        x_probe = torch.randn((32, cols), device="cuda", dtype=torch.float32)
        y_gt = x_probe @ w.t()

        def eval_mat(w_approx):
            return snr_db(w, w_approx), snr_db(y_gt, x_probe @ w_approx.t())

        # 1. P4_G32 + H_128 (gold standard 4.50 bpw)
        w_h = apply_block_ortho(w, h128)
        qp4, df4, _, _ = quantize_pack_prime_fast(w_h, cols, fmt="p4_0", group_size=32, device="cuda")
        w_deq4 = apply_block_ortho(_unpack_packed_2d_fast(qp4.cuda(), df4.cuda(), "p4_0", rows, cols, 32, torch.float32), h128.t())
        del qp4, df4, w_h
        w4_s, y4_s = eval_mat(w_deq4)

        # 2. P2_G32 raw (which collapsed on Mochi-1!)
        w_p2g32 = quantize_p2_g32_ref(w, 32)
        w2r_s, y2r_s = eval_mat(w_p2g32)

        # 3. P2_V4 raw
        w_v4, _, _ = quantize_p2_v4(w, cb_v4, 32, False)
        wv4_s, yv4_s = eval_mat(w_v4)

        # 4. P2_V4 + H_128 / GHA_64
        Q_gha, _, _ = find_greedy_hadamard_alignment(w, block_size=64, group_size=32, n_restarts=2, max_sweeps=2)
        w_g = apply_block_ortho(w, Q_gha.float())
        w_gv4, _, _ = quantize_p2_v4(w_g, cb_v4, 32, False)
        w_gha_back = apply_block_ortho(w_gv4, Q_gha.float().t())
        wgha_s, ygha_s = eval_mat(w_gha_back)

        # 5. P2_V4 + GHA + Rank-16 FP16 Residual (~2.50 + 0.08 bpw = 2.58 bpw; or G64 -> 2.33 bpw!)
        res = w - w_gha_back
        U, S, Vh = torch.linalg.svd(res, full_matrices=False)
        lr16 = (U[:, :16] * S[:16].unsqueeze(0)) @ Vh[:16, :]
        w_r16 = w_gha_back + lr16
        wr16_s, yr16_s = eval_mat(w_r16)
        bpw_r16_g64 = 2.25 + (16.0 * (rows + cols) * 16) / (rows * cols)

        # 6. P2_V4_G64 + GHA + Rank-32 FP16 Residual (~2.25 + 0.16 bpw)
        w_gv4_64, _, _ = quantize_p2_v4(w_g, cb_v4, 64, False)
        w_gha64 = apply_block_ortho(w_gv4_64, Q_gha.float().t())
        U2, S2, Vh2 = torch.linalg.svd(w - w_gha64, full_matrices=False)
        w_r32_dq = w_gha64 + (U2[:, :32] * S2[:32].unsqueeze(0)) @ Vh2[:32, :]
        wr32_s, yr32_s = eval_mat(w_r32_dq)

        # 7. NanoQuant 1.00 bpw check
        w_nq, nq_i = quantize_nanoquant(w, target_bpw=1.00, use_itq=True, n_admm=15)
        wnq_s, ynq_s = eval_mat(w_nq)

        out[tname] = {
            "p4_h128_4.50b": {"w_db": round(w4_s, 2), "act_db": round(y4_s, 2)},
            "p2_g32_raw_2.50b": {"w_db": round(w2r_s, 2), "act_db": round(y2r_s, 2)},
            "p2_v4_2.50b": {"w_db": round(wv4_s, 2), "act_db": round(yv4_s, 2)},
            "p2_v4_gha_2.50b": {"w_db": round(wgha_s, 2), "act_db": round(ygha_s, 2)},
            "p2_v4_gha_r16_2.58b": {"w_db": round(wr16_s, 2), "act_db": round(yr16_s, 2)},
            "p2_v4g64_gha_r32_2.41b": {"w_db": round(wr32_s, 2), "act_db": round(yr32_s, 2), "bpw": round(bpw_r16_g64 + (bpw_r16_g64 - 2.25), 3)},
            "nanoquant_1.00b": {"w_db": round(wnq_s, 2), "act_db": round(ynq_s, 2)},
        }
        print(
            f"  {tname:26s} | P4+H={w4_s:5.2f}dB | P2_raw={w2r_s:5.2f} | V4={wv4_s:5.2f} | "
            f"V4+GHA={wgha_s:5.2f} | V4+GHA+R16={wr16_s:5.2f} | V4_G64+GHA+R32={wr32_s:5.2f} (act={yr32_s:5.2f}) | NQ1b={wnq_s:5.2f}",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=str, default="all", choices=["12", "3", "4", "all"])
    args = ap.parse_args()

    res = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            res = json.load(f)

    if args.exp in ("12", "all"):
        r12 = run_exp1_and_2()
        res.update(r12)
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
    if args.exp in ("3", "all"):
        res["exp3_inkling2_shootout"] = run_exp3_inkling()
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
    if args.exp in ("4", "all"):
        res["exp4_mochi_2bit_rescue"] = run_exp4_mochi()
        with open(OUT_JSON, "w") as f:
            json.dump(res, f, indent=2)
    print(f"\n[saved] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
