# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
From-Scratch `P4` & `P2` Discrete Training Modules (`PrimeScratchLinear` & `PrimeQATLinear`)
============================================================================================
Supports training neural networks from random initialization directly on Prime-Harmonic grids
(`P4_G32`, `P4_G64`, `P2_G32`, `Q2_G32`):

  1. `PrimeScratchLinear` (Shadowless `PRIMAL` From-Scratch, **0 FP32 Master Weights**):
     - Stores only discrete indices `q_idx` (`int8`), vote accumulators `vote_buf` (`int8`),
       and scale-invariant signed group multipliers `d_eff = d_scale_unit * d_mul` (`FP16` STE).
     - Unlike PTQ-only `d_base * exp(log_mul.clamp(-1.5, 1.5))`, `d_mul` is `O(1)` for AdamW across
       both `P4` and `P2`, unclamped in dynamic range, and can smoothly cross `0` to flip `±d` polarity!
     - Uses Kronecker-preconditioned stochastic voting (`sqrt(E[g_out^2]) * sqrt(E[x_in^2])`)
       with local non-uniform codebook step scaling, annealed `vote_gain` / flip budget, and
       periodic `rebalance_rails()` re-centering.
     - Exports bit-identically to compressed `PrimeLiveModule` via `.to_live_module()`.

  2. `PrimeQATLinear` (Master-Weight Quantization-Aware Training with Signed `±d` STE):
     - Maintains continuous master weights while quantizing forward weights onto `P4`/`P2`/`Q2`
       with fast multi-polarity (`±d`) iterative scale matching and Straight-Through Estimation.
     - Exports cleanly to `PrimeLiveModule` via `.to_live_module()`.
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codebooks import (
    P2_LUT_LIST,
    P2_MIDS_LIST,
    P2_STEP_LIST,
    P4_LUT_LIST,
    P4_STEP_LIST,
    Q2_LUT_LIST,
    Q2_STEP_LIST,
    pack_p2_u8,
    pack_p4_u8,
    pack_q2_g32,
)
from .gptq import gptq_quantize_prime
from .live_runtime import PrimeLiveModule, dequant_p4_i8_fast

try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _dequant_lut_g32_triton(
        q_ptr,
        d_ptr,
        lut_ptr,
        out_ptr,
        n_blocks,
        BLOCK_B: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        b = pid * BLOCK_B + _tl.arange(0, BLOCK_B)
        b_mask = b < n_blocks
        scale = _tl.load(d_ptr + b, mask=b_mask, other=0.0).to(_tl.float32)
        offs32 = _tl.arange(0, 32)
        idx = b[:, None] * 32 + offs32[None, :]
        qi = _tl.load(q_ptr + idx, mask=b_mask[:, None], other=0).to(_tl.int32)
        v_full = (_tl.load(lut_ptr + qi) * scale[:, None]).to(out_ptr.dtype.element_ty)
        _tl.store(out_ptr + idx, v_full, mask=b_mask[:, None])

    _HAS_TRITON_SCRATCH = True
except Exception:
    _HAS_TRITON_SCRATCH = False


def _dequant_scratch_fast(
    q_i8: torch.Tensor,
    d_f32: torch.Tensor,
    lut: torch.Tensor,
    fmt: str,
    group_size: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    rows, cols = q_i8.shape
    if fmt == "p4_0" and group_size == 32:
        return dequant_p4_i8_fast(q_i8, d_f32, target_dtype)
    if (
        _HAS_TRITON_SCRATCH
        and q_i8.is_cuda
        and group_size == 32
        and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (cols & 31) == 0
    ):
        out = torch.empty((rows, cols), device=q_i8.device, dtype=target_dtype)
        nb = rows * (cols // 32)
        grid = (_triton.cdiv(nb, 32),)
        _dequant_lut_g32_triton[grid](q_i8, d_f32.contiguous(), lut, out, nb, BLOCK_B=32)
        return out
    return (
        lut[q_i8.long()].view(rows, cols // group_size, group_size) * d_f32.float().unsqueeze(-1)
    ).view(rows, cols).to(target_dtype)


class _PrimeScratchSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, q_idx: torch.Tensor, d_eff: torch.Tensor, mod: "PrimeScratchLinear") -> torch.Tensor:
        w = _dequant_scratch_fast(q_idx, d_eff, mod.lut, mod.fmt, mod.group_size, x.dtype)
        ctx.save_for_backward(x, q_idx, d_eff)
        ctx.mod = mod
        return F.linear(x, w, None)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, q_idx, d_eff = ctx.saved_tensors
        mod: PrimeScratchLinear = ctx.mod
        out_f, in_f = q_idx.shape
        G = mod.group_size
        n_grp = in_f // G

        go_2d = grad_out.reshape(-1, out_f)
        x_2d = x.reshape(-1, in_f)

        w = _dequant_scratch_fast(q_idx, d_eff, mod.lut, mod.fmt, G, grad_out.dtype)
        grad_x = (go_2d @ w).reshape_as(x)
        del w

        if go_2d.dtype == torch.float16:
            grad_w = torch.matmul(go_2d.float().t(), x_2d.float())
        else:
            grad_w = torch.matmul(go_2d.t(), x_2d).float()

        qi32 = q_idx.to(torch.int32)
        qv_f = mod.lut[qi32]
        grad_d = (grad_w.view(out_f, n_grp, G) * qv_f.view(out_f, n_grp, G)).sum(dim=-1)
        del qv_f

        with torch.no_grad():
            finite_ok = torch.isfinite(grad_w).all()
            grad_d = torch.where(finite_ok, grad_d, torch.zeros_like(grad_d))
            grad_w_safe = torch.where(finite_ok, grad_w, torch.zeros_like(grad_w))

            if go_2d.dtype == torch.float16:
                h_cur = x_2d.float().pow(2).mean(dim=0)
                g_cur = go_2d.float().pow(2).mean(dim=0)
            else:
                h_cur = x_2d.pow(2).mean(dim=0, dtype=torch.float32)
                g_cur = go_2d.pow(2).mean(dim=0, dtype=torch.float32)

            if not mod.ema_initialized:
                mod.h_in_ema.copy_(torch.where(finite_ok, h_cur, mod.h_in_ema))
                mod.g_out_ema.copy_(torch.where(finite_ok, g_cur, mod.g_out_ema))
                mod.ema_initialized = True
            else:
                mod.h_in_ema.copy_(torch.where(finite_ok, mod.h_in_ema * 0.95 + h_cur * 0.05, mod.h_in_ema))
                mod.g_out_ema.copy_(torch.where(finite_ok, mod.g_out_ema * 0.95 + g_cur * 0.05, mod.g_out_ema))

            if mod.vote_gain > 0.0:
                gw_rms = grad_w_safe.pow(2).mean().sqrt().clamp(min=1e-30)
                new_gw = torch.where(mod.gw_rms_ema <= 0.0, gw_rms, 0.95 * mod.gw_rms_ema + 0.05 * gw_rms)
                mod.gw_rms_ema.copy_(torch.where(finite_ok, new_gw, mod.gw_rms_ema))
                gw_norm = grad_w_safe / mod.gw_rms_ema.clamp(min=1e-30)

                h_tilde = (mod.h_in_ema / mod.h_in_ema.mean().clamp(min=1e-20)).sqrt() + 0.05
                g_tilde = (mod.g_out_ema / mod.g_out_ema.mean().clamp(min=1e-30)).sqrt() + 0.05

                d_det = d_eff.detach().float()
                step_v = mod.step_lut[qi32].view(out_f, n_grp, G)
                step_abs = d_det.abs().unsqueeze(-1) * step_v
                d_sign = torch.where(d_det < 0.0, -1.0, torch.where(d_det > 0.0, 1.0, 0.0)).unsqueeze(-1)
                sw_tilde = (step_abs / step_abs.mean().clamp(min=1e-8)) + 0.05
                del step_v, step_abs

                u_step = -(d_sign * gw_norm.view(out_f, n_grp, G)) / (
                    sw_tilde * g_tilde.view(out_f, 1, 1) * h_tilde.view(1, n_grp, G)
                )
                u_step = u_step.view(out_f, in_f)
                u_rms = u_step.pow(2).mean().sqrt().clamp(min=1e-12)
                new_u = torch.where(mod.u_rms_ema <= 0.0, u_rms, 0.95 * mod.u_rms_ema + 0.05 * u_rms)
                mod.u_rms_ema.copy_(torch.where(finite_ok, new_u, mod.u_rms_ema))
                u_hat = u_step / mod.u_rms_ema.clamp(min=1e-12)
                if mod.tau_dead > 0.0:
                    u_hat = torch.sign(u_hat) * F.relu(u_hat.abs() - mod.tau_dead)
                raw_v = (mod.vote_gain * u_hat).clamp(-mod.vote_clip, mod.vote_clip)
                vi = torch.floor(raw_v + torch.rand_like(raw_v)).to(torch.int16)
                vi = torch.where(finite_ok, vi, torch.zeros_like(vi))
                mod.vote_buf.copy_((mod.vote_buf.to(torch.int16) + vi).clamp(-127, 127).to(torch.int8))

        del grad_w, qi32
        return grad_x, None, grad_d, None


class PrimeScratchLinear(nn.Module):
    """
    Shadowless from-scratch `P4_G32` / `P4_G64` / `P2_G32` / `Q2_G32` linear layer (0 FP32 master weights).
    Maintains `q_idx` (`int8`), `vote_buf` (`int8`), and scale-invariant polarity-flippable `d_scale_unit * d_mul`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        fmt: str = "p4_0",
        group_size: int = 32,
        bias: bool = False,
        init_std: float = 0.02,
        tau_dead: float = 0.0,
        vote_gain: Optional[float] = None,
        vote_clip: Optional[float] = None,
        vote_decay: Optional[float] = None,
    ):
        super().__init__()
        assert fmt in ("p4_0", "p2_0", "q2_0")
        assert in_features % group_size == 0, f"in_features={in_features} must be divisible by group_size={group_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.fmt = fmt
        self.group_size = group_size
        self.max_idx = 15 if fmt == "p4_0" else 3

        if fmt == "p4_0":
            lut_vals, step_vals = P4_LUT_LIST, P4_STEP_LIST
            default_vg, default_vc, default_vd = 3.5, 8.0, 0.90
        elif fmt == "p2_0":
            lut_vals, step_vals = P2_LUT_LIST, P2_STEP_LIST
            default_vg, default_vc, default_vd = 3.0, 6.0, 0.94
        else:
            lut_vals, step_vals = Q2_LUT_LIST, Q2_STEP_LIST
            default_vg, default_vc, default_vd = 3.0, 6.0, 0.94

        self.tau_dead = tau_dead
        self.base_vote_gain = default_vg if vote_gain is None else float(vote_gain)
        self.vote_gain = self.base_vote_gain
        self.vote_clip = default_vc if vote_clip is None else float(vote_clip)
        self.vote_decay = default_vd if vote_decay is None else float(vote_decay)

        with torch.no_grad():
            w_init = torch.empty((out_features, in_features), dtype=torch.float32)
            nn.init.normal_(w_init, mean=0.0, std=init_std)
            q_init, d_f16, _ = gptq_quantize_prime(w_init, in_features, fmt=fmt, group_size=group_size, H_in=None, device="cpu")
            if fmt == "q2_0":
                q_init = (q_init.to(torch.int16) + 2).clamp(0, 3)

        self.register_buffer("q_idx", q_init.to(torch.int8).contiguous())
        self.register_buffer("vote_buf", torch.zeros_like(self.q_idx, dtype=torch.int8))
        self.register_buffer("lut", torch.tensor(lut_vals, dtype=torch.float32))
        self.register_buffer("step_lut", torch.tensor(step_vals, dtype=torch.float32))
        self.register_buffer("h_in_ema", torch.zeros(in_features, dtype=torch.float32))
        self.register_buffer("g_out_ema", torch.zeros(out_features, dtype=torch.float32))
        self.register_buffer("gw_rms_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("u_rms_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("flips_total", torch.zeros((), dtype=torch.int64))

        d_f = d_f16.float().contiguous()
        d_abs = d_f.abs().clamp(min=1e-6)
        d_sgn = torch.where(d_f < 0.0, -1.0, 1.0)
        self.register_buffer("d_scale_unit", d_abs)
        self.d_mul = nn.Parameter(d_sgn.clone())
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.ema_initialized = False

    def cur_d(self) -> torch.Tensor:
        d_cont = self.d_scale_unit * self.d_mul
        d_f16 = d_cont.detach().to(torch.float16).to(d_cont.dtype)
        return d_cont + (d_f16 - d_cont).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _PrimeScratchSTE.apply(x, self.q_idx, self.cur_d(), self)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    @torch.no_grad()
    def commit_votes(
        self,
        threshold: Optional[int] = None,
        max_frac: Optional[float] = None,
        return_count: bool = True,
    ) -> int:
        """
        Commits discrete index flips from `vote_buf` with rail damping and unbiased stochastic decay.
        Uses zero-sync O(N) priority-weighted thinning to enforce `max_frac` without GPU sorting.
        Set `return_count=False` in hot training loops to avoid per-layer `.item()` syncs and read
        accumulated flips from `self.flips_total` at logging intervals.
        """
        th = (10 if self.fmt == "p4_0" else 14) if threshold is None else int(threshold)
        mf = (0.04 if self.fmt == "p4_0" else 0.025) if max_frac is None else float(max_frac)
        v = self.vote_buf.to(torch.int16)
        idx_old = self.q_idx.to(torch.int16)
        cand = ((v >= th) & (idx_old < self.max_idx)) | ((v <= -th) & (idx_old > 0))
        max_flips = float(max(1, int(self.q_idx.numel() * mf)))

        nc = cand.sum().float()
        abs_v = v.abs().float()
        cand_w = torch.where(cand, abs_v, torch.zeros_like(abs_v))
        prob = (cand_w * (max_flips / cand_w.sum().clamp(min=1.0))).clamp(max=1.0)
        keep_thinned = cand & (torch.rand_like(abs_v) < prob)
        flip_mask = torch.where(nc <= max_flips, cand, keep_thinned)

        delta = torch.where(flip_mask, torch.sign(v), torch.zeros_like(v))
        idx_new = (idx_old + delta).clamp(0, self.max_idx)
        self.q_idx.copy_(idx_new.to(torch.int8))
        v = torch.where(flip_mask, torch.zeros_like(v), v)

        at_rail = ((idx_new == self.max_idx) & (v > 0)) | ((idx_new == 0) & (v < 0))
        v = torch.where(at_rail, torch.div(v, 2, rounding_mode="trunc"), v)
        vf = v.float() * self.vote_decay
        self.vote_buf.copy_(torch.floor(vf + torch.rand_like(vf)).clamp(-127.0, 127.0).to(torch.int8))

        n_flips = flip_mask.sum(dtype=torch.int64)
        self.flips_total.add_(n_flips)
        return int(n_flips.item()) if return_count else 0

    @torch.no_grad()
    def rebalance_rails(self, rail_frac_thresh: float = 0.25) -> int:
        """
        Re-normalizes `d_scale_unit * d_mul` when `|d_mul|` drifts outside `[0.25, 4.0]` and gently
        re-projects rail-saturated `P4` groups inward (`1.15x` scale expansion) without master weights.
        Returns number of rebalanced groups.
        """
        rebal = 0
        # 1. Keep `d_mul` well-conditioned around `±1.0` for AdamW
        dm = self.d_mul.data
        drifted = (dm.abs() > 4.0) | ((dm.abs() < 0.25) & (dm.abs() > 1e-4))
        if drifted.any():
            factor = dm.abs().clamp(min=1e-4)
            new_unit = (self.d_scale_unit * factor).clamp(min=1e-6)
            self.d_scale_unit.copy_(torch.where(drifted, new_unit, self.d_scale_unit))
            self.d_mul.data.copy_(torch.where(drifted, torch.where(dm < 0, -1.0, 1.0), dm))
            rebal += int(drifted.sum().item())

        # 2. For P4 (16 levels), pull rail-saturated groups inward via exact nearest-grid re-projection
        if self.fmt == "p4_0":
            qg = self.q_idx.view(self.out_features, self.in_features // self.group_size, self.group_size)
            at_ext = (qg == 0) | (qg == self.max_idx)
            sat = at_ext.float().mean(dim=-1) > rail_frac_thresh
            if sat.any():
                d_cur = (self.d_scale_unit * self.d_mul.data).float()
                w_cur = self.lut[qg.long()] * d_cur.unsqueeze(-1)
                d_new = (d_cur * 1.15).to(torch.float16).float()
                mids = 0.5 * (self.lut[:-1] + self.lut[1:])
                inv_new = torch.where(d_new.abs() > 1e-8, 1.0 / torch.where(d_new.abs() > 1e-8, d_new, torch.ones_like(d_new)), torch.zeros_like(d_new))
                q_new = torch.searchsorted(mids, w_cur * inv_new.unsqueeze(-1)).to(torch.int8)
                qg_upd = torch.where(sat.unsqueeze(-1), q_new, qg)
                self.q_idx.copy_(qg_upd.view_as(self.q_idx))
                vb_g = self.vote_buf.view_as(qg)
                self.vote_buf.copy_(torch.where(sat.unsqueeze(-1), torch.zeros_like(vb_g), vb_g).view_as(self.vote_buf))
                self.d_scale_unit.copy_(torch.where(sat, self.d_scale_unit * 1.15, self.d_scale_unit))
                rebal += int(sat.sum().item())
        return rebal

    @torch.no_grad()
    def to_live_module(self, device: str = "cuda", compute_dtype: torch.dtype = torch.bfloat16) -> PrimeLiveModule:
        """Exports the trained shadowless weights directly into an in-VRAM compressed `PrimeLiveModule`."""
        qc = self.q_idx.detach().cpu().clone()
        dc = (self.d_scale_unit * self.d_mul.detach()).to(torch.float16).cpu().clone()
        if self.fmt == "p4_0":
            qp = pack_p4_u8(qc)
        elif self.fmt == "p2_0":
            qp = pack_p2_u8(qc.to(torch.uint8))
        else:
            qp = pack_q2_g32((qc.to(torch.int16) - 2).to(torch.int8))
        bt = self.bias.detach().to(compute_dtype).cpu().clone() if self.bias is not None else None
        return PrimeLiveModule(
            op_kind="linear",
            fmt=self.fmt,
            orig_shape=(self.out_features, self.in_features),
            cols=self.in_features,
            tap_perm=False,
            q_pack=qp.to(device),
            d_f16=dc.to(device),
            bias=bt.to(device) if bt is not None else None,
            compute_dtype=compute_dtype,
        ).to(device)


class PrimeQATLinear(nn.Module):
    """
    Master-weight Quantization-Aware Training (`QAT-STE`) linear layer for `P4_G32`/`P4_G64`/`P2_G32`/`Q2_G32`
    with live signed-polarity (`±d`) iterative scale matching and Straight-Through Estimation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        fmt: str = "p4_0",
        group_size: int = 32,
        bias: bool = False,
        init_std: float = 0.02,
    ):
        super().__init__()
        assert fmt in ("p4_0", "p2_0", "q2_0")
        assert in_features % group_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.fmt = fmt
        self.group_size = group_size
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=init_std)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        if fmt == "p4_0":
            lut = P4_LUT_LIST
            mids = [0.5 * (lut[i] + lut[i + 1]) for i in range(len(lut) - 1)]
        elif fmt == "p2_0":
            lut = P2_LUT_LIST
            mids = P2_MIDS_LIST
        else:
            lut = Q2_LUT_LIST
            mids = [-1.5, -0.5, 0.5]
        self.register_buffer("lut", torch.tensor(lut, dtype=torch.float32))
        self.register_buffer("mids", torch.tensor(mids, dtype=torch.float32))
        self.max_neg = abs(lut[0])

    def _quant_ste(self, w: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), torch.amp.autocast(device_type=w.device.type, enabled=False):
            G = self.group_size
            ext = None
            if w.is_cuda and (G == 32 or (G == 64 and self.fmt == "p4_0")):
                from .hip_quant import FMT_TO_ID, get_hip_quant_ext

                ext = get_hip_quant_ext()
            if ext is not None:
                wq = ext.prime_qat_ste_hip(w, int(FMT_TO_ID[self.fmt]), int(G)).to(w.dtype)
            else:
                wb = w.float().view(self.out_features, self.in_features // G, G)
                mx = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                cands = torch.cat(
                    [
                        mx / self.max_neg,
                        -mx / self.max_neg,
                        (0.88 * mx) / self.max_neg,
                        -(0.88 * mx) / self.max_neg,
                    ],
                    dim=-1,
                )
                wbe = wb.unsqueeze(2)
                dc = cands.unsqueeze(-1).to(torch.float16).float()
                s_c = torch.sign(dc)
                for _ in range(2):
                    inv = torch.where(dc.abs() > 1e-8, 1.0 / torch.where(dc.abs() > 1e-8, dc, torch.ones_like(dc)), torch.zeros_like(dc))
                    qc = self.lut[torch.searchsorted(self.mids, wbe * inv)]
                    nm = (wbe * qc).sum(dim=-1, keepdim=True)
                    dn = (qc * qc).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    dc = (s_c * ((nm / dn) * s_c).clamp(min=1e-7)).to(torch.float16).float()
                inv = torch.where(dc.abs() > 1e-8, 1.0 / torch.where(dc.abs() > 1e-8, dc, torch.ones_like(dc)), torch.zeros_like(dc))
                qc = self.lut[torch.searchsorted(self.mids, wbe * inv)]
                err = (wbe - dc * qc).pow(2).sum(dim=-1)
                bi = err.argmin(dim=-1, keepdim=True)
                d_best = dc.squeeze(-1).gather(-1, bi)
                q_best = qc.gather(2, bi.unsqueeze(-1).expand(-1, -1, 1, G)).squeeze(2)
                wq = (q_best * d_best).view_as(w).to(w.dtype)
        return w + (wq - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self._quant_ste(self.weight).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_q, b)

    @torch.no_grad()
    def to_live_module(self, device: str = "cuda", compute_dtype: torch.dtype = torch.bfloat16) -> PrimeLiveModule:
        """Quantizes final trained master weights with full multi-ratio search and exports `PrimeLiveModule`."""
        qc, dc, _ = gptq_quantize_prime(
            self.weight.detach().float(), self.in_features, fmt=self.fmt, group_size=self.group_size, H_in=None, device=device
        )
        if self.fmt == "p4_0":
            qp = pack_p4_u8(qc)
        elif self.fmt == "p2_0":
            qp = pack_p2_u8(qc)
        else:
            qp = pack_q2_g32(qc)
        bt = self.bias.detach().to(compute_dtype).cpu().clone() if self.bias is not None else None
        return PrimeLiveModule(
            op_kind="linear",
            fmt=self.fmt,
            orig_shape=(self.out_features, self.in_features),
            cols=self.in_features,
            tap_perm=False,
            q_pack=qp.to(device),
            d_f16=dc.to(device),
            bias=bt.to(device) if bt is not None else None,
            compute_dtype=compute_dtype,
        ).to(device)
