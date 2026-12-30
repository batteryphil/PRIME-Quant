#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
External Inter-Loop RLF (`ExternalLoopRLF`) for Inkling-2-Mini (Loops 1 → 2 → 3 → Coda)
========================================================================================
Attaches a compact (~8.3M param, ~16.6 MB BF16) persistent-state Recursive Latent Feedback
controller across EVERY transition of Inkling-2-Mini's 3-pass looped core (`L6..L17`):
  - `step 0` (`Pass 1 → Pass 2`): injects inter-loop steering into `prev_h` before `L6..L17` Pass 2
  - `step 1` (`Pass 2 → Pass 3`): injects inter-loop steering into `prev_h` before `L6..L17` Pass 3
  - `step 2` (`Pass 3 → Coda`)  : refines Pass 3 output before `L18..L23` coda

Key properties:
  1. Persistent latent state `z` (`[..., d_rlf]`) initialized from `pre_loop_h` and updated
     at every loop transition via LoopRoPE + difference-aware encoder `(h_curr, h_curr - h_prev)`
     + FastKAN RBF spline + gated recurrent update.
  2. Strict bit-exact zero-init identity (`up_projs[*].weight = 0`) WITHOUT any zero-alpha
     saddle point (`live_scale_buf = 1.0`, `tok_gates` zero-bias -> `0.5` at step 0).
  3. Zero `Inkling2LoopRMSNorm` instances / zero `@torch.compile` calls / zero host syncs:
     uses `F.rms_norm` directly so native HIP graph capture stays intact (`~85+ tok/s`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExternalLoopRLF(nn.Module):
    """Persistent Inter-Loop RLF bridge operating between Passes 1→2, 2→3, and 3→Coda."""

    def __init__(
        self,
        hidden_size: int = 2304,
        d_rlf: int = 256,
        grid_size: int = 8,
        num_passes: int = 3,
        loop_stride: float = 41.0,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_rlf = int(d_rlf)
        self.grid_size = int(grid_size)
        self.num_passes = int(num_passes)
        self.loop_stride = float(loop_stride)

        # Persistent latent state initializer (`pre_loop_h -> z_0`)
        self.init_norm_w = nn.Parameter(torch.ones(self.hidden_size))
        self.init_proj = nn.Linear(self.hidden_size, self.d_rlf, bias=False)

        # Per-transition parameters (step 0: 1->2, step 1: 2->3, step 2: 3->Coda)
        self.pass_emb = nn.Embedding(self.num_passes, self.d_rlf)
        self.h_norm_ws = nn.ParameterList([nn.Parameter(torch.ones(self.hidden_size)) for _ in range(self.num_passes)])
        self.dh_norm_ws = nn.ParameterList([nn.Parameter(torch.ones(self.hidden_size)) for _ in range(self.num_passes)])
        self.h_downs = nn.ModuleList([nn.Linear(self.hidden_size, self.d_rlf, bias=False) for _ in range(self.num_passes)])
        self.dh_downs = nn.ModuleList([nn.Linear(self.hidden_size, self.d_rlf, bias=False) for _ in range(self.num_passes)])

        self.base_projs = nn.ModuleList([nn.Linear(self.d_rlf, self.d_rlf, bias=False) for _ in range(self.num_passes)])
        self.spline_weights = nn.ParameterList(
            [nn.Parameter(torch.empty(self.d_rlf, self.d_rlf * self.grid_size)) for _ in range(self.num_passes)]
        )
        self.rec_projs = nn.ModuleList([nn.Linear(self.d_rlf, self.d_rlf, bias=False) for _ in range(self.num_passes)])
        self.update_gates = nn.ModuleList([nn.Linear(2 * self.d_rlf, self.d_rlf, bias=True) for _ in range(self.num_passes)])
        self.up_projs = nn.ModuleList([nn.Linear(self.d_rlf, self.hidden_size, bias=False) for _ in range(self.num_passes)])
        self.tok_gates = nn.ModuleList([nn.Linear(self.hidden_size, 1, bias=True) for _ in range(self.num_passes)])

        # Precomputed LoopRoPE tables & RBF grid centers
        half = self.d_rlf // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / float(self.d_rlf)))
        phases = (torch.arange(1, self.num_passes + 1, dtype=torch.float32).unsqueeze(-1) * self.loop_stride) * inv_freq.unsqueeze(0)
        self.register_buffer("cos_buf", torch.cos(phases), persistent=False)
        self.register_buffer("sin_buf", torch.sin(phases), persistent=False)
        self.register_buffer("rbf_grid", torch.linspace(-1.0, 1.0, self.grid_size, dtype=torch.float32), persistent=False)
        self.register_buffer("live_scale_buf", torch.ones((), dtype=torch.float32), persistent=False)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.init_norm_w)
        nn.init.normal_(self.init_proj.weight, std=0.02)
        nn.init.normal_(self.pass_emb.weight, std=0.02)
        for k in range(self.num_passes):
            nn.init.ones_(self.h_norm_ws[k])
            nn.init.ones_(self.dh_norm_ws[k])
            nn.init.normal_(self.h_downs[k].weight, std=0.02)
            nn.init.normal_(self.dh_downs[k].weight, std=0.02)
            nn.init.normal_(self.base_projs[k].weight, std=0.02)
            nn.init.normal_(self.spline_weights[k], std=0.02)
            nn.init.normal_(self.rec_projs[k].weight, std=0.02)
            nn.init.normal_(self.update_gates[k].weight, std=0.02)
            nn.init.zeros_(self.update_gates[k].bias)
            nn.init.zeros_(self.up_projs[k].weight)
            nn.init.normal_(self.tok_gates[k].weight, std=0.01)
            nn.init.zeros_(self.tok_gates[k].bias)

    def set_live_scale(self, scale: float) -> None:
        self.live_scale_buf.fill_(float(scale))

    def _rms(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.hidden_size,), w.to(x.dtype), 1e-6)

    def _loop_rope(self, u: torch.Tensor, step_idx: int) -> torch.Tensor:
        half = self.d_rlf // 2
        c = self.cos_buf[step_idx].to(u.dtype)
        s = self.sin_buf[step_idx].to(u.dtype)
        u1 = u[..., :half]
        u2 = u[..., half:]
        return torch.cat([u1 * c - u2 * s, u2 * c + u1 * s], dim=-1)

    def init_state(self, pre_loop_h: torch.Tensor) -> torch.Tensor:
        """Initializes persistent latent state `z_0` (`[..., d_rlf]`) from `pre_loop_h`."""
        w_dt = self.init_proj.weight.dtype
        hn = self._rms(self.init_norm_w, pre_loop_h.to(w_dt))
        return torch.tanh(self.init_proj(hn)).to(pre_loop_h.dtype)

    def step(
        self,
        step_idx: int,
        h_curr: torch.Tensor,
        h_prev: torch.Tensor,
        z_curr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inter-loop RLF transition at `step_idx` (`0`: 1->2, `1`: 2->3, `2`: 3->Coda).
        Supports both `2D` (`[1, H]`, HIP graph decode) and `3D` (`[B, T, H]`, prefill/training).
        """
        k = int(step_idx)
        w_dt = self.h_downs[k].weight.dtype
        h_in = h_curr.to(w_dt)
        dh_in = (h_curr - h_prev).to(w_dt)
        z_in = z_curr.to(w_dt)

        h_norm = self._rms(self.h_norm_ws[k], h_in)
        u = (
            self.h_downs[k](h_norm)
            + self.dh_downs[k](self._rms(self.dh_norm_ws[k], dh_in))
            + self.pass_emb.weight[k].to(w_dt)
        )
        u_rot = self._loop_rope(u, k)

        # Gated FastKAN RBF + recurrent cell update
        grid = self.rbf_grid.to(w_dt)
        inv_den = float(self.grid_size - 1) * 0.5
        diff = (torch.tanh(u_rot).unsqueeze(-1) - grid) * inv_den
        rbf = torch.exp(-(diff * diff)).reshape(*u_rot.shape[:-1], self.d_rlf * self.grid_size)
        spline_out = F.linear(rbf, self.spline_weights[k].to(w_dt))

        cand = F.silu(self.base_projs[k](u_rot) + spline_out + self.rec_projs[k](z_in))
        gate = torch.sigmoid(self.update_gates[k](torch.cat([u_rot, z_in], dim=-1)))
        z_next = (1.0 - gate) * z_in + gate * cand

        raw_delta = self.up_projs[k](z_next)
        tok_g = torch.sigmoid(self.tok_gates[k](h_norm))
        scale = self.live_scale_buf.to(dtype=h_curr.dtype)
        delta = 4.0 * torch.tanh((raw_delta * tok_g).to(h_curr.dtype) / 4.0) * scale
        return h_curr + delta, z_next.to(h_curr.dtype)


def save_loop_rlf(path: str, rlf: ExternalLoopRLF, meta: Optional[dict] = None) -> None:
    torch.save(
        {
            "config": {
                "hidden_size": rlf.hidden_size,
                "d_rlf": rlf.d_rlf,
                "grid_size": rlf.grid_size,
                "num_passes": rlf.num_passes,
                "loop_stride": rlf.loop_stride,
            },
            "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in rlf.state_dict().items()},
            "meta": dict(meta or {}),
        },
        path,
    )


def load_loop_rlf(path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> Tuple[ExternalLoopRLF, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    rlf = ExternalLoopRLF(**ckpt["config"])
    rlf.load_state_dict(ckpt["state_dict"], strict=True)
    rlf.to(device=device, dtype=dtype)
    return rlf, dict(ckpt.get("meta") or {})
