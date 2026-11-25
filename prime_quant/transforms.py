# Copyright (c) 2026 Philip Bartsch (batteryphil). All Rights Reserved.
r"""
Zero-Runtime-Overhead Offline Similarity Pre-Transformations (`FP64 -> target_dtype`)
=====================================================================================
Applies exact function-preserving algebraic gauge transformations BEFORE quantization:

1. **MHA / GQA Value-Output Walsh-Hadamard Head Rotation (`H_d`, `d = head_dim`)**:
   - Standard MHA (`n_kv_heads == n_heads`, e.g., `UMT5-XXL` `H_64`, `Wan 2.2 DiT` `H_128`):
     `W_V' = (I_{n_h} \otimes H_d) W_V`,  `b_V' = b_V (I_{n_h} \otimes H_d^T)`,
     `W_O' = W_O (I_{n_h} \otimes H_d^T)`.
   - Grouped-Query Attention (`n_heads = g * n_kv_heads`, e.g., `Llama-3` 8 KV heads <-> 32 Q/O heads):
     Since each KV head `h_kv` is broadcast identically to `g` query heads `(g*h_kv .. g*h_kv + g - 1)`,
     rotating each KV head by symmetric orthogonal `H_d` rotates every repeated head output `att_h @ V_h`
     by `H_d^T = H_d`, which cancels identically against `W_O (I_{n_h} \otimes H_d)`!
   - Crucial property for `G = 32` group quantization: `H_d` is **strictly orthogonal** (`||H_d x||_2 = ||x||_2`),
     suppressing channel outliers *without* inflating intra-group dynamic range.

2. **SwiGLU `up_proj <-> down_proj` Outlier Equilibration (Per-Row / `G >= 64` LLM MLPs Only)**:
   - Balances `up_proj` row spikes against `down_proj` column spikes (`F.silu(gate) * (up * s) @ (down / s)`),
     simultaneously protecting dynamic Group-128 INT8 activation scales (`k_quant_g128`).
   - NOTE: Never apply non-orthogonal per-column diagonal scaling (`SmoothQuant`) before small-group (`G = 32`)
     weight-only quantization on iterative ODE/DiT blocks, as multiplying adjacent columns within a 32-weight
     block by varying scalars `[0.35, 2.85]` artificially inflates intra-group crest factors.
"""

from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn


def build_hadamard_f64(n: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Constructs exact normalized Sylvester-Hadamard matrix `H_n` (`H_n^T = H_n`, `H_n^2 = I_n`) in `float64`."""
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard dimension must be a power of 2, got {n}"
    h = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


@torch.no_grad()
def apply_mha_vo_hadamard(
    v_proj: nn.Linear,
    o_proj: nn.Linear,
    num_heads: int,
    head_dim: int,
    num_kv_heads: Optional[int] = None,
) -> None:
    """
    In-place exact `FP64` Walsh-Hadamard head rotation across `v_proj` and `o_proj`
    (supports both standard MHA and Grouped-Query Attention `num_kv_heads <= num_heads`).
    """
    n_kv = num_heads if num_kv_heads is None else num_kv_heads
    assert num_heads % n_kv == 0
    dev = v_proj.weight.device
    hd = build_hadamard_f64(head_dim, device=dev)

    wv = v_proj.weight.data.double().view(n_kv, head_dim, -1)
    v_proj.weight.data.copy_(
        torch.einsum("ij,hjk->hik", hd, wv).reshape(n_kv * head_dim, -1).to(v_proj.weight.dtype)
    )
    if v_proj.bias is not None:
        bv = v_proj.bias.data.double().view(n_kv, head_dim)
        v_proj.bias.data.copy_((bv @ hd.t()).reshape(-1).to(v_proj.bias.dtype))

    wo = o_proj.weight.data.double().view(-1, num_heads, head_dim)
    o_proj.weight.data.copy_(
        torch.einsum("ohj,ij->ohi", wo, hd).reshape(-1, num_heads * head_dim).to(o_proj.weight.dtype)
    )


@torch.no_grad()
def apply_swiglu_up_down_balance(
    up_proj: nn.Linear,
    down_proj: nn.Linear,
    clamp_min: float = 0.35,
    clamp_max: float = 2.0,
    mode: str = "l2_col",
) -> torch.Tensor:
    """
    In-place exact `FP64` SwiGLU intermediate-channel equilibration between `up_proj` (`[ffn, dim]`)
    and `down_proj` (`[dim, ffn]`) for `P2_G32`/`P4_G64` LLMs with dynamic INT8 activations.
    Returns the applied per-channel scale vector `s` where `up_proj' = up_proj / s` and `down_proj' = down_proj * s`
    (for `mode="l2_col"`, matching the production Llama-3 pipeline) or `up_proj' = up_proj * s`, `down_proj' = down_proj / s`
    (for `mode="amax_geom"`).
    """
    w_up = up_proj.weight.data.double()
    w_dn = down_proj.weight.data.double()
    if mode == "l2_col":
        col_n = w_dn.norm(dim=0).clamp(min=1e-12)
        s = (col_n.median() / col_n).clamp(clamp_min, clamp_max)
        up_proj.weight.data.copy_((w_up / s.unsqueeze(1)).to(up_proj.weight.dtype))
        if up_proj.bias is not None:
            up_proj.bias.data.copy_((up_proj.bias.data.double() / s).to(up_proj.bias.dtype))
        down_proj.weight.data.copy_((w_dn * s.unsqueeze(0)).to(down_proj.weight.dtype))
    elif mode == "amax_geom":
        r_up = w_up.abs().amax(dim=1).clamp(min=1e-6)
        c_dn = w_dn.abs().amax(dim=0).clamp(min=1e-6)
        s = torch.sqrt(c_dn / r_up).clamp(clamp_min, clamp_max)
        up_proj.weight.data.copy_((w_up * s.unsqueeze(1)).to(up_proj.weight.dtype))
        if up_proj.bias is not None:
            up_proj.bias.data.copy_((up_proj.bias.data.double() * s).to(up_proj.bias.dtype))
        down_proj.weight.data.copy_((w_dn / s.unsqueeze(0)).to(down_proj.weight.dtype))
    else:
        raise ValueError(f"Unknown SwiGLU balance mode={mode!r}; expected 'l2_col' or 'amax_geom'")
    return s.float()
