#!/usr/bin/env python3
"""
FastKAN Inter-Loop Recurrence Bridge for Nanbeige/Nanbeige4.3-3B (H=3072, 2-pass loop).
Adapted from PRIME-Quant/pipelines/inkling_kan_bridge.py with:
  - Zero-init `up_proj` guaranteeing bit-exact identity at init (`Bridge(h) == 0.0`).
  - Non-persistent `live_scale_buf` for thought-channel gating (`alpha` inside `<think>`, `0.0` in answer/XML).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class RadialBasisFunction(nn.Module):
    def __init__(self, num_features: int, grid_size: int = 8, grid_range: Tuple[float, float] = (-1.0, 1.0)):
        super().__init__()
        self.num_features = num_features
        self.grid_size = grid_size
        grid = torch.linspace(grid_range[0], grid_range[1], grid_size).unsqueeze(0).repeat(num_features, 1)
        self.register_buffer("grid", grid)
        h = (grid_range[1] - grid_range[0]) / max(grid_size - 1, 1)
        self.inv_denominator = 1.0 / (h ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.grid.device != x.device or self.grid.dtype != x.dtype:
            self.grid = self.grid.to(device=x.device, dtype=x.dtype)
        diff = x.unsqueeze(-1) - self.grid
        return torch.exp(-(diff ** 2) * self.inv_denominator)


class FastKANLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, grid_size: int = 8, use_base_act: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.use_base_act = use_base_act
        if use_base_act:
            self.base_weight = nn.Parameter(torch.randn(out_features, in_features) / math.sqrt(in_features))
        self.rbf = RadialBasisFunction(in_features, grid_size=grid_size)
        self.spline_weight = nn.Parameter(
            torch.randn(out_features, in_features * grid_size) / math.sqrt(in_features * grid_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = torch.tanh(x)
        rbf_acts = self.rbf(x_norm)
        orig_shape = rbf_acts.shape[:-2]
        rbf_flat = rbf_acts.view(*orig_shape, self.in_features * self.grid_size).to(self.spline_weight.dtype)
        out_spline = F.linear(rbf_flat, self.spline_weight)
        if self.use_base_act:
            out_base = F.linear(F.silu(x), self.base_weight.to(x.dtype))
            return out_base + out_spline
        return out_spline


class NanbeigeKANRecurrenceBridge(nn.Module):
    """
    Inter-loop FastKAN bridge between Loop 0 (post-norm) and Loop 1 (layers[0] entry).
    Total footprint at H=3072, R=256, G=8: ~2.17M params (~4.3 MB in BF16).
    """

    def __init__(
        self,
        hidden_size: int = 3072,
        bottleneck_rank: int = 256,
        grid_size: int = 8,
        num_loop_passes: int = 2,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck_rank = bottleneck_rank
        self.num_loop_passes = num_loop_passes

        self.norm = RMSNorm(hidden_size)
        self.down_proj = nn.Linear(hidden_size, bottleneck_rank, bias=False)
        self.pass_embedding = nn.Embedding(max(num_loop_passes, 3), bottleneck_rank)
        self.kan = FastKANLayer(bottleneck_rank, bottleneck_rank, grid_size=grid_size, use_base_act=True)
        self.up_proj = nn.Linear(bottleneck_rank, hidden_size, bias=False)
        nn.init.zeros_(self.up_proj.weight)
        self.alpha = nn.Parameter(torch.ones(1))

        self._base_runtime_scale: float = 1.0
        self.register_buffer("live_scale_buf", torch.ones(1, dtype=dtype), persistent=False)
        self.to(dtype=dtype)

    def set_live_scale(self, value: float) -> None:
        self._base_runtime_scale = float(value)
        self.live_scale_buf.fill_(float(value))

    def forward(self, hidden_states: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        target_dtype = self.down_proj.weight.dtype
        x = hidden_states.to(target_dtype)
        z = self.down_proj(self.norm(x))
        p_idx = min(int(pass_idx), self.pass_embedding.num_embeddings - 1)
        z = z + self.pass_embedding.weight[p_idx].to(target_dtype)
        z_kan = self.kan(z)
        delta = self.up_proj(z_kan) * self.alpha
        return delta.to(orig_dtype)

    def step(self, hidden_states: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        delta = self.forward(hidden_states, pass_idx=pass_idx)
        scale = self.live_scale_buf.to(dtype=hidden_states.dtype)
        return hidden_states + delta * scale
