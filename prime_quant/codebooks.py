# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant Core Codebooks & Bit-Packing Primitives
===================================================
Defines the three non-uniform signed-scale Prime Quantization grids (`±d` FP16 scale per block):

1. `P2_G32` (`2.50 bpw`, Pure-Prime Asymmetric 2-Bit, `G = 32`):
   - Codebook: `[-23, -7, +5, +17]` (`4` crumbs `0..3` per byte, signed FP16 scale `±d`).
   - Because `d` carries a sign bit, each 32-weight block selects the lower-MSE skewness orientation:
     `+d * [-23, -7, +5, +17]` (left-skewed) or `-d * [-23, -7, +5, +17] = [+23, +7, -5, -17]` (right-skewed).
   - Decoded in 1 ALU cycle on AMDGPU Wave32 via `amd_bfe((int)0x1105F9E9u, crumb << 3u, 8u)`.

2. `Q2_G32` (`2.50 bpw`, Asymmetric Zero-Exact 2-Bit Visual, `G = 32`):
   - Codebook: `[-2, -1, 0, +1]` (`4` crumbs `0..3` per byte, signed FP16 scale `±d`).
   - Preserves exact `0.0` (`crumb = 2`) for sparse 2D/3D convolutional taps while adapting polarity per block.

3. `P4_G32` / `P4_G64` (`4.50 bpw` / `4.25 bpw`, Prime-Harmonic 16-Level 4-Bit):
   - Codebook: `[-127, -101, -80, -62, -46, -33, -21, -10, 0, +10, +21, +33, +46, +62, +80, +101]`.
   - Adjacent step deltas `[26, 21, 18, 16, 13, 12, 11, 10, 10, 11, 12, 13, 16, 18, 21]` place dense resolution
     near zero (`±10, ±21, ±33`) and logarithmically expanding prime-harmonic steps in the tails (`-127, +101`),
     improving raw Gaussian/Laplace neural weight SNR by `+1.85 dB` over uniform symmetric INT4.
   - Decoded on AMDGPU Wave32 via 4 immediate constants `P4_C0..P4_C3` (`0xC2B09B81u`, `0xF6EBDFD2u`,
     `0x21150A00u`, `0x65503E2Eu`) + `amd_bfe`.
"""

from __future__ import annotations

from typing import List, Tuple
import torch

# Integer dtype identifiers matching binary container headers (`STH3` v2 / OpenCL)
DT_F32 = 0
DT_Q8_G128 = 1
DT_Q4_G128 = 2
DT_P4_G64 = 3
DT_P2_G32 = 4
DT_P4_G32 = 5
DT_Q2_G32 = 6
DT_P2_V4 = 7

from .p2_v4 import (  # noqa: E402
    P2_V4_CB_I8,
    P2_V4_CB_U32,
    block_gptq_p2_v4,
    double_quant_scales_i8,
    prepare_p2_v4_block_gptq,
    quantize_p2_v4_weighted,
)

# 1. Pure-Prime Asymmetric 2-Bit (`P2_G32`)
P2_LUT_LIST: List[float] = [-23.0, -7.0, 5.0, 17.0]
P2_STEP_LIST: List[float] = [16.0, 14.0, 12.0, 12.0]
P2_MIDS_LIST: List[float] = [-15.0, -1.0, 11.0]
P2_OPENCL_BFE_HEX: int = 0x1105F9E9

# 2. Asymmetric Zero-Exact 2-Bit (`Q2_G32`)
Q2_LUT_LIST: List[float] = [-2.0, -1.0, 0.0, 1.0]
Q2_STEP_LIST: List[float] = [1.0, 1.0, 1.0, 1.0]

# 3. Prime-Harmonic 16-Level 4-Bit (`P4_G32` / `P4_G64`)
P4_LUT_LIST: List[float] = [
    -127.0, -101.0, -80.0, -62.0, -46.0, -33.0, -21.0, -10.0,
    0.0, 10.0, 21.0, 33.0, 46.0, 62.0, 80.0, 101.0,
]
P4_STEP_LIST: List[float] = [
    26.0, 23.5, 19.5, 17.0, 14.5, 12.5, 11.5, 10.5,
    10.0, 10.5, 11.5, 12.5, 14.5, 17.0, 19.5, 21.0,
]
P4_OPENCL_BFE_HEX: Tuple[int, int, int, int] = (
    0xC2B09B81,
    0xF6EBDFD2,
    0x21150A00,
    0x65503E2E,
)


def pack_p2_u8(q_idx_u8: torch.Tensor) -> torch.Tensor:
    """Packs `[rows, cols]` 2-bit indices `0..3` into `[rows, cols // 4]` `uint8` (`c0 | c1<<2 | c2<<4 | c3<<6`)."""
    assert q_idx_u8.ndim == 2 and (q_idx_u8.shape[1] % 4 == 0)
    u = q_idx_u8.to(torch.uint8).contiguous()
    if u.is_cuda:
        from .hip_quant import get_hip_quant_ext

        ext = get_hip_quant_ext()
        if ext is not None:
            return ext.prime_pack_u8_hip(u, 0, False)
    return (u[:, 0::4] | (u[:, 1::4] << 2) | (u[:, 2::4] << 4) | (u[:, 3::4] << 6)).contiguous()


def unpack_p2_u8(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpacks `[rows, cols // 4]` `uint8` into `[rows, cols]` `uint8` indices `0..3`."""
    rows, p4 = packed_u8.shape
    out = torch.empty((rows, p4 * 4), dtype=torch.uint8, device=packed_u8.device)
    out[:, 0::4] = packed_u8 & 0x03
    out[:, 1::4] = (packed_u8 >> 2) & 0x03
    out[:, 2::4] = (packed_u8 >> 4) & 0x03
    out[:, 3::4] = (packed_u8 >> 6) & 0x03
    return out


def pack_q2_g32(q_int8: torch.Tensor) -> torch.Tensor:
    """Packs `q in {-2, -1, 0, +1}` `[rows, pcols]` into `[rows, pcols // 4]` `uint8`."""
    if q_int8.is_cuda and q_int8.dtype == torch.int8:
        from .hip_quant import get_hip_quant_ext

        ext = get_hip_quant_ext()
        if ext is not None:
            return ext.prime_pack_u8_hip(q_int8.contiguous(), 2, True)
    u = (q_int8.to(torch.int16) + 2).clamp(0, 3).to(torch.uint8)
    return pack_p2_u8(u)


def unpack_q2_g32(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpacks `[rows, pcols // 4]` `uint8` back into `int8` `{-2, -1, 0, +1}` `[rows, pcols]`."""
    return (unpack_p2_u8(packed_u8).to(torch.int8) - 2).contiguous()


def pack_p4_u8(q_idx: torch.Tensor) -> torch.Tensor:
    """Packs `[rows, pcols]` 4-bit indices `0..15` into `[rows, pcols // 2]` `uint8` (`lo | hi<<4`)."""
    assert q_idx.ndim == 2 and (q_idx.shape[1] % 2 == 0)
    u = q_idx.clamp(0, 15).to(torch.uint8).contiguous()
    if u.is_cuda:
        from .hip_quant import get_hip_quant_ext

        ext = get_hip_quant_ext()
        if ext is not None:
            return ext.prime_pack_u8_hip(u, 1, False)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()


def unpack_p4_u8(packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpacks `[rows, pcols // 2]` `uint8` into `[rows, pcols]` `int8` indices `0..15`."""
    rows, p2 = packed_u8.shape
    out = torch.empty((rows, p2 * 2), dtype=torch.int8, device=packed_u8.device)
    out[:, 0::2] = (packed_u8 & 0x0F).to(torch.int8)
    out[:, 1::2] = ((packed_u8 >> 4) & 0x0F).to(torch.int8)
    return out


@torch.no_grad()
def encode_q2_g32_fast(w2_pad: torch.Tensor, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Optimal asymmetric 2-bit `Q2_G32` (`{-2, -1, 0, +1} * ±d`, `G=32`) multi-ratio Lloyd-Max encoder.
    Returns `(q_int8 [rows, pcols], d_fp16 [rows, pcols // 32])`.
    """
    rows, pcols = w2_pad.shape
    assert pcols % 32 == 0
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        from .hip_quant import get_hip_quant_ext

        ext = get_hip_quant_ext()
        if ext is not None:
            src_dt = w2_pad.dtype if w2_pad.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
            w_dev = w2_pad if (w2_pad.is_cuda and w2_pad.dtype == src_dt) else w2_pad.to(device=device, dtype=src_dt)
            q_out, d_out, _ = ext.prime_rtn_quant_unpacked_hip(w_dev, int(pcols), 2, 32, False, True, None, 1)
            return q_out, d_out

    xb_all = w2_pad.reshape(-1, 32)
    n_blk = xb_all.shape[0]
    ratios = [0.68, 0.76, 0.84, 0.92, 1.00, 1.08]
    signed_alphas = torch.tensor(
        [r / 2.0 for r in ratios] + [-r for r in ratios], device=device, dtype=torch.float32
    ).view(1, 2 * len(ratios), 1)
    s_cand = torch.sign(signed_alphas)

    d_out = torch.empty((n_blk,), dtype=torch.float16, device=device)
    q_out = torch.empty((n_blk, 32), dtype=torch.int8, device=device)

    for s0 in range(0, n_blk, 65536):
        s1 = min(s0 + 65536, n_blk)
        xb = xb_all[s0:s1].to(device, dtype=torch.float32)
        mx = xb.abs().amax(dim=1, keepdim=True).unsqueeze(1)
        nz = mx.squeeze(-1).squeeze(-1) > 0.0
        dc = (mx.clamp(min=1e-8) * signed_alphas).to(torch.float16).float()
        xbe = xb.unsqueeze(1)
        for _ in range(3):
            inv = torch.where(dc.abs() > 1e-8, 1.0 / torch.where(dc.abs() > 1e-8, dc, torch.ones_like(dc)), torch.zeros_like(dc))
            qc = torch.clamp(torch.round(xbe * inv), -2.0, 1.0)
            nm = (xbe * qc).sum(dim=2, keepdim=True)
            dn = (qc * qc).sum(dim=2, keepdim=True).clamp(min=1e-8)
            dc = (s_cand * ((nm / dn) * s_cand).clamp(min=1e-7)).to(torch.float16).float()
        inv = torch.where(dc.abs() > 1e-8, 1.0 / torch.where(dc.abs() > 1e-8, dc, torch.ones_like(dc)), torch.zeros_like(dc))
        qc = torch.clamp(torch.round(xbe * inv), -2.0, 1.0)
        err = (xbe - dc * qc).pow(2).sum(dim=2)
        bi = err.argmin(dim=1, keepdim=True)
        d_out[s0:s1] = torch.where(nz, dc.squeeze(2).gather(1, bi).squeeze(1), torch.zeros_like(xb[:, 0])).to(torch.float16)
        q_out[s0:s1] = torch.where(nz.unsqueeze(1), qc.gather(1, bi.unsqueeze(2).expand(-1, 1, 32)).squeeze(1), torch.zeros_like(xb)).to(torch.int8)

    return q_out.view(rows, pcols), d_out.view(rows, pcols // 32)
