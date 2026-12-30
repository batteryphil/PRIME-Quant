# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant `P2_V4` — 4D Gaussian Vector Quantization (`2.50 bpw`, Optional `2.31 bpw` DQ)
==========================================================================================
Packs every 4 weights into one `uint8` centroid index `q in 0..255` over a fixed `256 x 4`
int8 4D Gaussian vector codebook (`[-120, 117]`), sharing 1 signed/positive FP16 scale `d`
per `G = 32` weights (`8` quads/group):

  - `w[4k : 4k+4] ~= d_g * P2_V4_CB_I8[q_k]`
  - Bitrate: `(8 * 8 + 16) / 32 = 2.50 bpw` (identical byte layout & footprint to `P2_G32`!)
    or `(8 * 8 + 8 + 16/8) / 32 = 2.3125 bpw` when `--double-quant` (`INT8` scales/super-block) is used.
  - Native RDNA4 decode: zero bit-unpacking ALU — `l_p2[q_k]` loads all 4 `int8` weights in
    one `uint32` LDS read and feeds directly into `__builtin_amdgcn_sudot4`.
  - Quantization methods:
      * Unweighted 4D alternating VQ (`quantize_p2_v4_weighted(..., h_diag=None)`)
      * Diagonal-Hessian weighted 4D VQ (`quantize_p2_v4_weighted(..., h_diag=...)`)
      * 32-col Block-Schur-GPTQ 4D VQ (`prepare_p2_v4_block_gptq` + `block_gptq_p2_v4`)
      * Monotonic per-row Frobenius safety gate (`max_frob_ratio=1.35`)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import torch

# Canonical 256 x 4 int8 4D Gaussian vector codebook (`[-120, 117]`)
P2_V4_CB_I8: List[Tuple[int, int, int, int]] = [
    (36, -53, 39, 2), (-45, 75, -59, 37), (-10, 42, 14, -20), (-49, -76, 21, 30),
    (2, 18, -13, 33), (-106, 26, -28, 31), (23, 11, -82, -4), (10, -60, 61, -33),
    (-32, 59, -58, -72), (-21, 58, 90, -56), (10, -27, -3, -25), (-4, -48, -29, 88),
    (24, 9, 29, 10), (-32, 4, -41, -66), (-15, -102, -12, 60), (-45, -8, -50, 27),
    (76, -59, 3, 3), (-94, 23, 37, 62), (17, 57, -23, 27), (80, -43, 10, 57),
    (15, 95, 70, -6), (-34, 8, 69, 93), (-39, -48, -48, -1), (114, 31, 9, -33),
    (74, 3, -69, -68), (-79, -40, 61, 57), (70, 0, 80, 32), (-13, 70, 32, 6),
    (38, 17, -12, 19), (16, 25, -97, -59), (-40, -18, -43, 83), (36, -20, -54, 20),
    (-84, -32, -62, -16), (-34, -83, -10, -82), (-60, -17, -10, -45), (-30, -44, -28, -40),
    (79, 1, -85, -1), (-22, 6, -21, -3), (16, 37, 18, 43), (-1, -8, 20, 38),
    (-82, -64, -14, 63), (34, 40, 8, -49), (-34, -57, 3, -5), (-45, 58, 47, 41),
    (3, -81, 42, -79), (96, 71, 21, 21), (-49, -52, 66, -59), (26, 9, 30, -33),
    (-51, 3, -88, -61), (-76, 52, 65, -3), (-77, 75, -12, -49), (-53, 34, -32, 20),
    (-19, -56, 95, 0), (16, 70, -9, -35), (-61, 31, -7, -81), (-42, -19, 27, 53),
    (13, -42, -17, 12), (-10, 70, 45, 75), (53, -24, 72, -42), (31, 0, 6, 68),
    (-17, 18, 20, -53), (-55, -35, 29, -20), (53, 39, 47, 10), (40, -42, 101, -2),
    (69, -9, 35, 1), (0, -63, 16, -12), (4, -23, 41, -58), (-15, 20, -51, 9),
    (-11, 26, 29, 19), (18, -4, -52, -78), (48, 45, 23, -100), (-48, 48, 32, -38),
    (48, -32, 21, -37), (-12, -3, -7, 69), (32, -35, -108, 20), (99, -31, -40, -24),
    (70, 81, -11, -51), (92, 19, 71, -18), (21, 42, 8, 0), (46, -35, -21, -14),
    (37, 6, -7, -16), (38, -10, -13, -51), (10, -39, -7, -67), (3, -21, 102, -59),
    (-6, -88, -30, -41), (-11, 9, 36, -15), (-66, 28, 13, 27), (0, -41, -84, 66),
    (36, 14, 44, 50), (-23, -27, 84, 54), (42, -60, -88, -52), (5, 115, 3, -18),
    (-4, 14, 43, 65), (-9, -7, 57, -105), (6, -2, 74, -21), (98, 54, -43, -3),
    (15, -56, -47, 37), (-71, 7, -18, 0), (34, -55, -11, -108), (-17, 59, 96, 38),
    (-103, 42, 17, -16), (2, 6, -69, 38), (-41, -10, -41, -22), (-45, 7, 55, -11),
    (50, 53, -76, -27), (-67, 36, -48, 81), (-42, -28, 12, -95), (-1, -35, 38, 68),
    (-32, 55, -61, -14), (-43, -10, 37, -54), (46, 102, -27, 18), (-29, 27, 12, 52),
    (-10, 62, 3, 36), (-71, 27, 54, -74), (26, 32, -34, 58), (-5, -8, 59, 19),
    (-62, 1, -13, 56), (27, 60, -43, -80), (12, -23, 34, -19), (-41, 28, 18, 0),
    (-31, 21, -12, -31), (-32, 1, -7, 26), (-17, -44, -2, 46), (22, 0, 95, 56),
    (-21, 48, 28, -94), (-50, 65, -7, 63), (-56, 28, -83, 28), (-59, 11, 97, 31),
    (-22, 41, 69, -5), (10, 15, -47, 102), (-43, 10, 52, 35), (20, 24, -41, 8),
    (-62, -29, -8, -1), (-86, -22, 12, 34), (61, -104, -23, -28), (-111, -36, -12, -6),
    (-9, 19, -57, -33), (49, -29, 55, 87), (49, -89, 30, 43), (48, -93, -32, 49),
    (-91, -3, 44, 1), (-21, 30, -38, 51), (35, 37, 41, 97), (-8, 81, -23, 6),
    (24, -53, 74, 41), (-19, -28, -18, 3), (46, 12, -18, -92), (5, 61, -69, 15),
    (-18, 40, -13, 8), (12, -102, 55, 5), (-36, -64, -58, 46), (28, -6, -32, 52),
    (8, 96, 19, -73), (58, 7, -73, 62), (-21, -29, 53, -19), (42, 78, 19, -7),
    (84, -52, 59, 23), (12, 93, -64, -33), (-16, 18, 62, -50), (55, -60, -60, 1),
    (20, 38, 51, -15), (-27, 67, -7, -45), (-87, -26, -59, 43), (54, 54, 79, 47),
    (-70, -72, -3, -43), (64, 32, 12, -7), (33, 83, 33, 42), (89, 15, 33, 57),
    (58, -26, -18, 28), (-66, -89, -32, 3), (-7, -120, 2, -13), (-21, 16, -94, 72),
    (33, 22, 68, -68), (-44, -66, -78, -39), (117, -8, 3, 18), (-37, -89, 46, -19),
    (-2, 34, -17, -66), (3, 59, 38, -45), (-86, 46, -69, -13), (-21, -50, 16, -45),
    (36, 38, 101, -16), (-36, -32, -105, 19), (-16, 112, 12, 43), (11, -53, -40, -23),
    (-14, -75, -23, 13), (-14, -46, 45, 19), (31, 42, -101, 40), (5, 82, -49, 67),
    (-22, -83, 58, 62), (-96, -22, 28, -56), (-63, 12, 15, -29), (29, -61, 11, 94),
    (-15, 32, -114, -7), (97, -39, 35, -34), (69, 58, -24, 83), (-2, -27, -89, -36),
    (56, 5, 12, 33), (11, 35, 64, 27), (-38, -14, 23, 12), (-1, -16, -37, -38),
    (-8, 3, 113, 5), (27, -43, -2, 49), (-93, -70, 40, -3), (62, -86, 47, -34),
    (67, 12, 28, -52), (-42, 1, -77, -8), (45, 53, -25, -10), (67, -4, -13, 93),
    (-44, 108, -43, -16), (52, -55, -32, -57), (2, -93, -73, 1), (-4, -29, -64, 4),
    (-61, -3, 98, -32), (75, -7, -5, -14), (-71, -29, -42, -82), (44, -41, -49, 78),
    (-25, -13, 8, -23), (-53, -37, 65, 11), (-46, 98, 43, -27), (17, 3, 17, -81),
    (-105, 11, -30, -43), (2, 7, 5, -1), (-47, 22, 8, 101), (62, 66, 52, -43),
    (83, 18, -24, 38), (53, 49, -54, 30), (-16, -10, -5, -60), (16, -11, -9, 23),
    (72, 26, -26, -45), (-50, 65, -4, -1), (94, -39, -52, 40), (-49, -40, -16, 33),
    (1, 46, -33, -20), (-13, 14, -21, -117), (-10, -19, -36, 39), (32, -76, -11, 7),
    (28, -70, 8, -41), (7, 14, -8, -33), (60, 10, -42, -1), (37, -25, 11, 4),
    (12, -7, -35, -6), (-84, 87, 6, 26), (50, -34, 43, -87), (52, 51, 1, 40),
    (-3, -28, 17, 10), (40, -17, -58, -29), (-8, -44, -53, -84), (30, 23, -42, -40),
    (3, 51, -4, 87), (36, -6, 62, 1), (-56, 32, -36, -33), (5, -69, 18, 31),
    (87, -24, -6, -74), (4, -5, 15, 116), (36, -26, 36, 37), (-45, -45, 14, 94),
]

P2_V4_CB_U32: List[int] = [
    (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24)
    for (a, b, c, d) in P2_V4_CB_I8
]

# ROCm 7.2 rocBLAS silently zeroes outputs when M >= 524,288 (`2^19`); stay well under that limit.
_ROCM_GEMM_MAX_M = 131072
_CB_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = {}


def _get_cb_tensors(device: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Returns `(cb_f32 [256,4], cb_T [4,256], cb_norm2 [1,256], cb2_T [4,256], cb_std)` cached per device."""
    dev_key = str(torch.device(device))
    hit = _CB_CACHE.get(dev_key)
    if hit is not None:
        return hit
    cb = torch.tensor(P2_V4_CB_I8, device=device, dtype=torch.float32)
    cb_t = cb.t().contiguous()
    cb_norm2 = cb.pow(2).sum(dim=1, keepdim=True).t().contiguous()  # [1, 256]
    cb2_t = cb.pow(2).t().contiguous()  # [4, 256]
    cb_std = float(cb.std().item())
    entry = (cb, cb_t, cb_norm2, cb2_t, cb_std)
    _CB_CACHE[dev_key] = entry
    return entry


def double_quant_scales_i8(d_f16: torch.Tensor, super_block: int = 8) -> torch.Tensor:
    """
    Quantizes group scales `d_f16 [R, ng]` into symmetric `int8` per `super_block` with FP16 super-scale
    (`2.31 bpw` effective storage) and returns the reconstructed `float16` effective scales.
    """
    if d_f16.numel() == 0:
        return d_f16
    rows, ng = d_f16.shape
    pad = (super_block - (ng % super_block)) % super_block
    df = d_f16.float()
    if pad:
        df = torch.cat([df, torch.zeros((rows, pad), device=df.device, dtype=df.dtype)], dim=1)
    blk = df.view(rows, -1, super_block)
    amax = blk.abs().amax(dim=-1, keepdim=True)
    sc = (amax / 127.0).clamp(min=1e-8).to(torch.float16).float()
    qi = torch.where(amax > 0.0, torch.clamp(torch.round(blk / sc), -127.0, 127.0), torch.zeros_like(blk))
    dq = (qi * sc).view(rows, -1)[:, :ng]
    return dq.to(torch.float16)


def _nearest_4d_unweighted(u_flat: torch.Tensor, cb_t: torch.Tensor, cb_norm2: torch.Tensor) -> torch.Tensor:
    """Chunked nearest-4D-centroid lookup (safe under ROCm rocBLAS M < 524,288 constraint)."""
    m = u_flat.shape[0]
    if m <= _ROCM_GEMM_MAX_M:
        return (2.0 * (u_flat @ cb_t) - cb_norm2).argmax(dim=1)
    idx_out = torch.empty((m,), device=u_flat.device, dtype=torch.int64)
    for s0 in range(0, m, _ROCM_GEMM_MAX_M):
        s1 = min(s0 + _ROCM_GEMM_MAX_M, m)
        idx_out[s0:s1] = (2.0 * (u_flat[s0:s1] @ cb_t) - cb_norm2).argmax(dim=1)
    return idx_out


def _nearest_4d_weighted(
    hw_flat: torch.Tensor,
    hq_flat: torch.Tensor,
    dq_flat: torch.Tensor,
    cb_t: torch.Tensor,
    cb2_t: torch.Tensor,
) -> torch.Tensor:
    """Chunked Hessian-weighted nearest-4D-centroid maximizing `2*(h*w @ cb^T) - d*(h @ cb^2^T)`."""
    m = hw_flat.shape[0]
    if m <= _ROCM_GEMM_MAX_M:
        return (2.0 * (hw_flat @ cb_t) - dq_flat * (hq_flat @ cb2_t)).argmax(dim=1)
    idx_out = torch.empty((m,), device=hw_flat.device, dtype=torch.int64)
    for s0 in range(0, m, _ROCM_GEMM_MAX_M):
        s1 = min(s0 + _ROCM_GEMM_MAX_M, m)
        idx_out[s0:s1] = (2.0 * (hw_flat[s0:s1] @ cb_t) - dq_flat[s0:s1] * (hq_flat[s0:s1] @ cb2_t)).argmax(dim=1)
    return idx_out


def _round_scale(d_f32: torch.Tensor, nz_mask: torch.Tensor, double_quant: bool) -> torch.Tensor:
    d_zeroed = torch.where(nz_mask, d_f32, torch.zeros_like(d_f32))
    d16 = d_zeroed.to(torch.float16)
    if double_quant:
        d16 = double_quant_scales_i8(d16.squeeze(-1), super_block=8).unsqueeze(-1)
    return d16


def _quantize_p2_v4_core(
    w2_f32: torch.Tensor,
    h_2d: Optional[torch.Tensor],
    group_size: int,
    n_iters: int,
    double_quant: bool,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w2_f32.shape
    ng = cols // group_size
    n_quads_per_g = group_size // 4
    cb, cb_t, cb_norm2, cb2_t, cb_std = _get_cb_tensors(device)

    w = w2_f32.view(rows, ng, group_size)
    nz = w.abs().amax(dim=-1, keepdim=True) > 0.0

    if h_2d is None:
        d = (w.std(dim=-1, keepdim=True).clamp(min=1e-7) / cb_std)
        d = torch.where(nz, d, torch.zeros_like(d))
        for _ in range(max(1, n_iters)):
            inv_d = torch.where(d > 0.0, 1.0 / d.clamp(min=1e-8), torch.zeros_like(d))
            u = (w * inv_d).reshape(-1, 4)
            idx = _nearest_4d_unweighted(u, cb_t, cb_norm2)
            c_sel = cb[idx].view(rows, ng, group_size)
            num = (w * c_sel).sum(dim=-1, keepdim=True)
            den = c_sel.pow(2).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            d_raw = (num / den).clamp(min=1e-8)
            d = _round_scale(d_raw, nz, double_quant).float()

        inv_d = torch.where(d > 0.0, 1.0 / d.clamp(min=1e-8), torch.zeros_like(d))
        idx = _nearest_4d_unweighted((w * inv_d).reshape(-1, 4), cb_t, cb_norm2)
    else:
        h = h_2d.view(rows, ng, group_size)
        r_tile = max(1, _ROCM_GEMM_MAX_M // max(1, ng * n_quads_per_g))
        idx_parts: List[torch.Tensor] = []
        d16_parts: List[torch.Tensor] = []
        for r0 in range(0, rows, r_tile):
            r1 = min(r0 + r_tile, rows)
            rt = r1 - r0
            wt = w[r0:r1]
            ht = h[r0:r1]
            nzt = nz[r0:r1]
            dt = ((ht * wt.pow(2)).sum(dim=-1, keepdim=True) / ht.sum(dim=-1, keepdim=True).clamp(min=1e-8)).sqrt().clamp(min=1e-7) / cb_std
            dt = torch.where(nzt, dt, torch.zeros_like(dt))

            # Precompute constant weighted inner products ONCE per tile (`M <= 131,072`)
            hw_proj = 2.0 * ((ht * wt).reshape(-1, 4) @ cb_t)
            hq_proj = ht.reshape(-1, 4) @ cb2_t

            for _ in range(max(1, n_iters)):
                dq = dt.expand(rt, ng, n_quads_per_g).reshape(-1, 1)
                idx_t = (hw_proj - dq * hq_proj).argmax(dim=1)
                c_sel = cb[idx_t].view(rt, ng, group_size)
                num = (ht * wt * c_sel).sum(dim=-1, keepdim=True)
                den = (ht * c_sel.pow(2)).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                d_raw = (num / den).clamp(min=1e-8)
                dt = _round_scale(d_raw, nzt, double_quant).float()

            dq = dt.expand(rt, ng, n_quads_per_g).reshape(-1, 1)
            idx_t = (hw_proj - dq * hq_proj).argmax(dim=1)
            idx_parts.append(idx_t)
            d16_parts.append(_round_scale(dt, nzt, double_quant).squeeze(-1))

        idx = idx_parts[0] if len(idx_parts) == 1 else torch.cat(idx_parts, dim=0)
        d16 = d16_parts[0] if len(d16_parts) == 1 else torch.cat(d16_parts, dim=0)
        c_final = cb[idx].view(rows, ng, group_size)
        w_deq = (c_final * d16.float().unsqueeze(-1)).view(rows, cols)
        qp = idx.to(torch.uint8).view(rows, cols // 4)
        return qp, d16, w_deq

    d16 = _round_scale(d, nz, double_quant).squeeze(-1)  # [rows, ng] fp16
    c_final = cb[idx].view(rows, ng, group_size)
    w_deq = (c_final * d16.float().unsqueeze(-1)).view(rows, cols)
    qp = idx.to(torch.uint8).view(rows, cols // 4)
    return qp, d16, w_deq


@torch.no_grad()
def quantize_p2_v4_weighted(
    w2: torch.Tensor,
    h_diag: Optional[torch.Tensor] = None,
    group_size: int = 32,
    n_iters: int = 3,
    max_frob_ratio: Optional[float] = 1.35,
    double_quant: bool = False,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantizes `[rows, cols]` float/bf16 weights into packed `P2_V4` (`uint8 [rows, cols//4]`,
    `float16 [rows, cols//group_size]`, `float32 w_deq [rows, cols]`).
    Supports unweighted (`h_diag=None`) and exact diagonal-Hessian weighted quantization
    with a per-row monotonic Frobenius safety gate against unweighted `P2_V4`.
    """
    assert w2.ndim == 2
    rows, cols = w2.shape
    assert cols % group_size == 0 and group_size % 4 == 0
    w_f32 = w2 if (str(w2.device) == str(torch.device(device)) and w2.dtype == torch.float32) else w2.to(device=device, dtype=torch.float32)

    if h_diag is None:
        return _quantize_p2_v4_core(w_f32, None, group_size, n_iters, double_quant, device)

    h = h_diag.to(device=device, dtype=torch.float32)
    if h.ndim == 1:
        assert h.numel() == cols
        h = (h / h.mean().clamp(min=1e-8)).clamp(min=1e-6).unsqueeze(0).expand(rows, cols)
    else:
        assert h.shape == (rows, cols)
        h = (h / h.mean(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(min=1e-6)

    qp_w, d_w, wdeq_w = _quantize_p2_v4_core(w_f32, h, group_size, n_iters, double_quant, device)
    if max_frob_ratio is None or max_frob_ratio <= 0.0:
        return qp_w, d_w, wdeq_w

    qp_u, d_u, wdeq_u = _quantize_p2_v4_core(w_f32, None, group_size, n_iters, double_quant, device)
    err_w = (w_f32 - wdeq_w).pow(2).sum(dim=1)
    err_u = (w_f32 - wdeq_u).pow(2).sum(dim=1)
    bad = err_w > ((float(max_frob_ratio) ** 2) * err_u)
    if bad.any():
        bad_q = bad.unsqueeze(1)
        qp_w = torch.where(bad_q, qp_u, qp_w)
        d_w = torch.where(bad_q, d_u, d_w)
        wdeq_w = torch.where(bad_q, wdeq_u, wdeq_w)
    return qp_w, d_w, wdeq_w


@torch.no_grad()
def prepare_p2_v4_block_gptq(
    H_shared: torch.Tensor,
    group_size: int = 32,
    damp_frac: float = 0.02,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Precomputes exact Cholesky inverse Schur-metric block weights and `32`-col block error-propagation
    matrices `P[g] = (H_inv[c0:c1, c0:c1])^{-1} H_inv[c0:c1, c1:]` for `block_gptq_p2_v4`.
    """
    assert H_shared.ndim == 2 and H_shared.shape[0] == H_shared.shape[1]
    cols = H_shared.shape[0]
    assert cols % group_size == 0
    ng = cols // group_size

    h_f64 = H_shared.to(device=device, dtype=torch.float64)
    h_sym = 0.5 * (h_f64 + h_f64.t())
    diag_mean = h_sym.diag().mean().clamp(min=1e-8)
    eye = torch.eye(cols, device=device, dtype=torch.float64)

    h_inv = None
    for mul in (1.0, 2.0, 5.0, 10.0, 50.0):
        try:
            l_chol = torch.linalg.cholesky(h_sym + (damp_frac * mul * diag_mean) * eye)
            h_inv = torch.cholesky_inverse(l_chol)
            break
        except RuntimeError:
            continue
    if h_inv is None:
        diag_fallback = h_sym.diag().clamp(min=1e-8).to(torch.float32)
        h_norm = (diag_fallback / diag_fallback.mean().clamp(min=1e-8)).clamp(0.15, 20.0)
        return {
            "cols": cols,
            "group_size": group_size,
            "h_blk_diag": [h_norm[g * group_size : (g + 1) * group_size].contiguous() for g in range(ng)],
            "P": [None] * ng,
        }

    h_blk_diag: List[torch.Tensor] = []
    prop_mats: List[Optional[torch.Tensor]] = []
    for g in range(ng):
        c0 = g * group_size
        c1 = c0 + group_size
        sub = h_inv[c0:c1, c0:c1]
        s_diag = (1.0 / sub.diag().clamp(min=1e-12)).to(torch.float32)
        s_diag = (s_diag / s_diag.mean().clamp(min=1e-8)).clamp(0.15, 20.0).contiguous()
        h_blk_diag.append(s_diag)
        if c1 < cols:
            off = h_inv[c0:c1, c1:].clone()
            p_g = torch.linalg.solve(sub, off)
            h_inv[c1:, c1:].sub_(off.t() @ p_g)
            prop_mats.append(p_g.to(torch.float32).contiguous())
        else:
            prop_mats.append(None)

    del h_f64, h_sym, h_inv
    return {"cols": cols, "group_size": group_size, "h_blk_diag": h_blk_diag, "P": prop_mats}


@torch.no_grad()
def block_gptq_p2_v4(
    w2: torch.Tensor,
    precomp: Dict[str, Any],
    group_size: int = 32,
    max_frob_ratio: Optional[float] = 1.35,
    double_quant: bool = False,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs 32-col Block-Schur-GPTQ across `[rows, cols]` using `precomp` from `prepare_p2_v4_block_gptq`,
    propagating exact multi-column quantization residual onto unquantized columns and enforcing a
    per-row Frobenius gate against unweighted `P2_V4`.
    """
    rows, cols = w2.shape
    ng = cols // group_size
    assert cols == precomp["cols"] and group_size == precomp["group_size"]

    # Chunk row batches safely under ROCm GEMM M limits
    r_chunk = 65536
    if rows > r_chunk:
        qp_all = torch.empty((rows, cols // 4), device=device, dtype=torch.uint8)
        d_all = torch.empty((rows, ng), device=device, dtype=torch.float16)
        wdeq_all = torch.empty((rows, cols), device=device, dtype=torch.float32)
        for r0 in range(0, rows, r_chunk):
            r1 = min(r0 + r_chunk, rows)
            qp_s, d_s, wd_s = block_gptq_p2_v4(
                w2[r0:r1], precomp, group_size=group_size, max_frob_ratio=max_frob_ratio, double_quant=double_quant, device=device
            )
            qp_all[r0:r1] = qp_s
            d_all[r0:r1] = d_s
            wdeq_all[r0:r1] = wd_s
        return qp_all, d_all, wdeq_all

    w_orig = w2.to(device=device, dtype=torch.float32)
    w_work = w_orig.clone()
    qp_out = torch.empty((rows, cols // 4), device=device, dtype=torch.uint8)
    d_out = torch.empty((rows, ng), device=device, dtype=torch.float16)
    wdeq_out = torch.empty((rows, cols), device=device, dtype=torch.float32)

    q_per_g = group_size // 4
    h_blks = precomp["h_blk_diag"]
    p_mats = precomp["P"]

    for g in range(ng):
        c0 = g * group_size
        c1 = c0 + group_size
        w_blk = w_work[:, c0:c1]
        qp_g, d_g, wq_g = quantize_p2_v4_weighted(
            w_blk,
            h_diag=h_blks[g],
            group_size=group_size,
            n_iters=2,
            max_frob_ratio=None,
            double_quant=double_quant,
            device=device,
        )
        qp_out[:, g * q_per_g : (g + 1) * q_per_g] = qp_g
        d_out[:, g : g + 1] = d_g
        wdeq_out[:, c0:c1] = wq_g
        p_g = p_mats[g]
        if p_g is not None:
            w_work[:, c1:] -= (w_blk - wq_g) @ p_g

    if max_frob_ratio is not None and max_frob_ratio > 0.0:
        qp_u, d_u, wdeq_u = quantize_p2_v4_weighted(
            w_orig, h_diag=None, group_size=group_size, n_iters=3, max_frob_ratio=None, double_quant=double_quant, device=device
        )
        err_g = (w_orig - wdeq_out).pow(2).sum(dim=1)
        err_u = (w_orig - wdeq_u).pow(2).sum(dim=1)
        bad = err_g > ((float(max_frob_ratio) ** 2) * err_u)
        if bad.any():
            bad_q = bad.unsqueeze(1)
            qp_out = torch.where(bad_q, qp_u, qp_out)
            d_out = torch.where(bad_q, d_u, d_out)
            wdeq_out = torch.where(bad_q, wdeq_u, wdeq_out)

    return qp_out, d_out, wdeq_out
