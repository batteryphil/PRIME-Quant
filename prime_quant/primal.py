# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Shadowless Proximal Gauss-Newton & Kronecker FP16-STE `PRIMAL` Healing
======================================================================
Trains discrete Prime-Grid indices (`P2_G32`, `P4_G32`, `P4_G64`) + continuous log-scales (`log_mul`)
directly in compressed integer memory (**0 FP32 master shadow weights!**):

  1. `PrimalLUTLinear`:
     - Designed for `P2_G32` (`2.50 bpw`) and `P4_G64` (`4.25 bpw`) LLMs with exact runtime
       Group-128 dynamic INT8 activation Straight-Through Estimation (`sim_x_int8_ste`).
     - Preconditions discrete index updates via Kronecker Fisher curvature `E[g_out^2] * E[x_in^2]`
       and local codebook step delta `|d| * delta_c(q)`, with dead-zone proximal thresholding,
       stochastic rounding into `int8` vote buffers, rail damping, and Top-K + Tail-Bucket KL loss.

  2. `FastKroneckerP4Module`:
     - Designed for `Linear`, `Conv2d`, and `Conv3d` layers in Diffusion UNets, Text Encoders (`UMT5`),
       and 3D Diffusion Transformers (`Wan 2.2 DiT`), using Triton-accelerated `dequant_p4_i8_fast`
       and `FP16` scale Straight-Through Estimation (`d_cont + (d_f16 - d_cont).detach()`).
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codebooks import (
    DT_P2_G32,
    P2_LUT_LIST,
    P2_STEP_LIST,
    P4_LUT_LIST,
    P4_STEP_LIST,
    pack_p4_u8,
    pack_q2_g32,
)
from .live_runtime import PrimeLiveModule, dequant_p4_i8_fast, reconstruct_from_2d


def sim_x_int8_group128(x_f32: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Exact runtime dynamic Group-128 INT8 activation quantization matching Wave32 OpenCL `k_quant_g128`."""
    if x_f32.is_cuda and group_size == 128 and (x_f32.numel() % 128 == 0):
        from .hip_quant import get_hip_quant_ext

        ext = get_hip_quant_ext()
        if ext is not None:
            return ext.sim_x_int8_g128_hip(x_f32)
    orig_shape = x_f32.shape
    xg = x_f32.reshape(-1, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 1e-12, amax * (1.0 / 127.0), torch.zeros_like(amax))
    inv = torch.where(amax > 1e-12, 127.0 / torch.where(amax > 1e-12, amax, torch.ones_like(amax)), torch.zeros_like(amax))
    xq = torch.clamp(torch.round(xg * inv), -127.0, 127.0)
    return (xq * scale).view(orig_shape)


def sim_x_int8_ste(x: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Straight-Through Estimator wrapper around dynamic Group-128 INT8 activation quantization."""
    with torch.no_grad():
        xq = sim_x_int8_group128(x.float(), group_size=group_size).to(x.dtype)
    return x + (xq - x).detach()


def topk_tail_kl_loss(
    student_logits: torch.Tensor,
    teacher_topk_vals: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    Exact memory-efficient Top-K + Tail-Bucket KL divergence (`KL(P_teacher || P_student)`):
    avoids materializing `[B, L, 128256]` full teacher probability tensors while accounting
    for 100% of probability mass outside Top-K via a single exact complement tail bucket!
    """
    inv_t = 1.0 / temperature
    s_all = student_logits.float() * inv_t
    s_lse = torch.logsumexp(s_all, dim=-1, keepdim=True)
    s_top_logp = s_all.gather(-1, teacher_topk_idx.long()) - s_lse
    s_top_prob = s_top_logp.exp().sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
    s_tail_logp = torch.log((1.0 - s_top_prob).clamp(min=1e-7))

    # `teacher_topk_vals` holds exact teacher log-probs on Top-K indices (at temperature=1.0 or T)
    t_top_prob = teacher_topk_vals.float().exp()
    t_tail_prob = (1.0 - t_top_prob.sum(dim=-1, keepdim=True)).clamp(min=1e-7)
    t_tail_logp = torch.log(t_tail_prob)

    kl_top = (t_top_prob * (teacher_topk_vals.float() - s_top_logp)).sum(dim=-1)
    kl_tail = (t_tail_prob * (t_tail_logp - s_tail_logp)).squeeze(-1)
    return (kl_top + kl_tail).mean() * (temperature * temperature)


class _ProximalGaussNewtonLUTSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_q: torch.Tensor, q_idx: torch.Tensor, d_eff: torch.Tensor, mod_ref: "PrimalLUTLinear") -> torch.Tensor:
        out_f, in_f = q_idx.shape
        G = mod_ref.group_size
        q_val = mod_ref.lut[q_idx.long()].to(x_q.dtype).view(out_f, in_f // G, G)
        w = (q_val * d_eff.to(x_q.dtype).unsqueeze(-1)).reshape(out_f, in_f)
        ctx.save_for_backward(x_q, q_idx, d_eff)
        ctx.mod_ref = mod_ref
        return F.linear(x_q, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_q, q_idx, d_eff = ctx.saved_tensors
        mod: PrimalLUTLinear = ctx.mod_ref
        out_f, in_f = q_idx.shape
        G = mod.group_size
        go_2d = grad_out.reshape(-1, out_f)
        x_2d = x_q.reshape(-1, in_f)

        idx_long = q_idx.long()
        q_val_f = mod.lut[idx_long]
        w = (q_val_f.to(grad_out.dtype).view(out_f, in_f // G, G) * d_eff.to(grad_out.dtype).unsqueeze(-1)).reshape(out_f, in_f)
        grad_x = (go_2d @ w).reshape_as(x_q)
        del w

        grad_w = torch.matmul(go_2d.float().t(), x_2d.float())
        grad_d = (grad_w.view(out_f, in_f // G, G) * q_val_f.view(out_f, in_f // G, G)).sum(dim=-1)
        del q_val_f

        with torch.no_grad():
            n_tok = float(max(1, x_2d.shape[0]))
            scale_un = n_tok * float(mod.grad_accum)
            h_in_cur = x_2d.float().pow(2).mean(dim=0)
            g_out_cur = (go_2d.float() * scale_un).pow(2).mean(dim=0)
            if not mod.ema_initialized:
                mod.h_in_ema.copy_(h_in_cur)
                mod.g_out_ema.copy_(g_out_cur)
                mod.ema_initialized = True
            else:
                mod.h_in_ema.mul_(0.95).add_(h_in_cur, alpha=0.05)
                mod.g_out_ema.mul_(0.95).add_(g_out_cur, alpha=0.05)

            if mod.vote_gain > 0.0:
                gw_un = grad_w * float(mod.grad_accum)
                gw_rms_cur = float(gw_un.pow(2).mean().sqrt().clamp(min=1e-30).item())
                mod.gw_rms_ema = gw_rms_cur if mod.gw_rms_ema <= 0.0 else (0.95 * mod.gw_rms_ema + 0.05 * gw_rms_cur)
                gw_norm = gw_un / max(mod.gw_rms_ema, 1e-30)
                del gw_un

                h_tilde = (mod.h_in_ema / mod.h_in_ema.median().clamp(min=1e-20)) + 0.02
                g_tilde = (mod.g_out_ema / mod.g_out_ema.median().clamp(min=1e-30)) + 0.02

                step_w = d_eff.detach().float().repeat_interleave(G, dim=1) * mod.step_lut[idx_long]
                d_sign = torch.where(step_w < 0.0, -1.0, torch.where(step_w > 0.0, 1.0, 0.0))
                sw_tilde = (step_w.abs() / step_w.abs().median().clamp(min=1e-8)) + 0.02
                del step_w

                u_step = -(d_sign * gw_norm) / (sw_tilde * g_tilde.unsqueeze(1) * h_tilde.unsqueeze(0))
                cur_rms = float(u_step.pow(2).mean().sqrt().clamp(min=1e-12).item())
                mod.u_rms_ema = cur_rms if mod.u_rms_ema <= 0.0 else (0.95 * mod.u_rms_ema + 0.05 * cur_rms)
                u_hat = u_step / max(mod.u_rms_ema, 1e-12)
                u_prox = torch.sign(u_hat) * F.relu(u_hat.abs() - mod.tau_dead)
                raw_v = (mod.vote_gain * u_prox).clamp(-mod.vote_clip, mod.vote_clip)
                vi = torch.floor(raw_v + torch.rand_like(raw_v)).to(torch.int16)
                mod.vote_buf.copy_((mod.vote_buf.to(torch.int16) + vi).clamp(-127, 127).to(torch.int8))

        del grad_w, idx_long
        return grad_x, None, grad_d, None


class PrimalLUTLinear(nn.Module):
    """Shadowless Proximal Gauss-Newton `P2_G32` / `P4_G64` LLM Linear layer."""

    def __init__(self, q_idx_u8: torch.Tensor, d_fp16: torch.Tensor, dtype_code: int = DT_P2_G32, grad_accum: int = 2, simulate_int8_act: bool = True):
        super().__init__()
        self.out_features, self.in_features = q_idx_u8.shape
        self.dtype_code = dtype_code
        self.is_p2 = dtype_code == DT_P2_G32
        self.group_size = 32 if self.is_p2 else 64
        self.max_idx = 3 if self.is_p2 else 15
        self.grad_accum = grad_accum
        self.simulate_int8_act = simulate_int8_act

        self.register_buffer("q_idx", q_idx_u8.to(torch.uint8).contiguous())
        self.register_buffer("vote_buf", torch.zeros_like(self.q_idx, dtype=torch.int8))
        self.register_buffer("lut", torch.tensor(P2_LUT_LIST if self.is_p2 else P4_LUT_LIST, dtype=torch.float32))
        self.register_buffer("step_lut", torch.tensor(P2_STEP_LIST if self.is_p2 else P4_STEP_LIST, dtype=torch.float32))

        d_f = d_fp16.float().contiguous()
        d_safe = torch.where(d_f > 0.0, d_f.clamp(min=1e-7), torch.where(d_f < 0.0, d_f.clamp(max=-1e-7), torch.zeros_like(d_f)))
        self.register_buffer("d_base", d_safe)
        self.register_buffer("h_in_ema", torch.zeros(self.in_features, dtype=torch.float32))
        self.register_buffer("g_out_ema", torch.zeros(self.out_features, dtype=torch.float32))
        self.log_mul = nn.Parameter(torch.zeros_like(self.d_base))

        self.ema_initialized = False
        self.gw_rms_ema = 0.0
        self.u_rms_ema = 0.0
        self.vote_gain = 0.0
        self.vote_clip = 2.0
        self.tau_dead = 1.15
        self.vote_decay = 0.95

    def cur_d(self) -> torch.Tensor:
        d_cont = self.d_base * torch.exp(self.log_mul.clamp(-1.5, 1.5))
        d_f16 = d_cont.detach().to(torch.float16).to(d_cont.dtype)
        return d_cont + (d_f16 - d_cont).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = sim_x_int8_ste(x) if self.simulate_int8_act else x
        return _ProximalGaussNewtonLUTSTE.apply(x_q, self.q_idx, self.cur_d(), self)

    @torch.no_grad()
    def apply_lut_step_capped(self, threshold: int, max_flips: int) -> int:
        if max_flips <= 0:
            return 0
        v = self.vote_buf.to(torch.int16)
        idx_old = self.q_idx.to(torch.int16)
        cand = ((v >= threshold) & (idx_old < self.max_idx)) | ((v <= -threshold) & (idx_old > 0))
        n_cand = int(cand.sum().item())
        if n_cand > 0:
            if n_cand > max_flips:
                scores = torch.where(cand, v.abs(), torch.zeros_like(v)).reshape(-1)
                _, top_i = torch.topk(scores, k=max_flips)
                mask = torch.zeros_like(scores, dtype=torch.bool)
                mask[top_i] = True
                cand = mask.view_as(v)
            step = torch.where(cand, torch.sign(v), torch.zeros_like(v))
            idx_new = (idx_old + step).clamp(0, self.max_idx)
            self.q_idx.copy_(idx_new.to(torch.uint8))
            v = torch.where(cand, torch.zeros_like(v), v)
        else:
            idx_new = idx_old

        at_rail = ((idx_new == self.max_idx) & (v > 0)) | ((idx_new == 0) & (v < 0))
        v = torch.where(at_rail, v // 2, v)
        vf = v.float() * self.vote_decay
        self.vote_buf.copy_(torch.floor(vf + torch.rand_like(vf)).clamp(-127.0, 127.0).to(torch.int8))
        return int(cand.sum().item()) if n_cand > 0 else 0

    @torch.no_grad()
    def export_idx_and_d(self) -> Tuple[torch.Tensor, torch.Tensor]:
        d_f16 = (self.d_base * torch.exp(self.log_mul.clamp(-1.5, 1.5))).detach().to(torch.float16)
        return self.q_idx.detach().cpu().clone(), d_f16.cpu().clone()


class _FastKroneckerP4STE(torch.autograd.Function):
    @staticmethod
    def _dequant_2d(mod: "FastKroneckerP4Module", d_eff: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        if mod.fmt == "p4_0":
            return dequant_p4_i8_fast(mod.q, d_eff, target_dtype)
        return (
            mod.q.to(target_dtype).view(mod.rows, mod.pcols // 32, 32) * d_eff.to(target_dtype).unsqueeze(-1)
        ).view(mod.rows, mod.pcols)

    @staticmethod
    def forward(ctx, x: torch.Tensor, d_eff: torch.Tensor, mod: "FastKroneckerP4Module") -> torch.Tensor:
        w2 = _FastKroneckerP4STE._dequant_2d(mod, d_eff, x.dtype)
        if mod.pcols > mod.cols:
            w2 = w2[:, : mod.cols]
        w = reconstruct_from_2d(w2, mod.orig_shape, mod.tap_perm, x.dtype)
        b = mod.bias.to(x.dtype) if mod.bias is not None else None
        ctx.save_for_backward(x, d_eff)
        ctx.mod = mod
        if mod.op_kind == "linear":
            return F.linear(x, w, b)
        if mod.op_kind == "conv2d":
            return F.conv2d(x, w, b, mod.stride, mod.padding, mod.dilation, mod.groups)
        return F.conv3d(x, w, b, mod.stride, mod.padding, mod.dilation, mod.groups)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, d_eff = ctx.saved_tensors
        mod: FastKroneckerP4Module = ctx.mod
        rows, cols, pcols = mod.rows, mod.cols, mod.pcols
        w2 = _FastKroneckerP4STE._dequant_2d(mod, d_eff, grad_out.dtype)
        w = reconstruct_from_2d(w2[:, :cols] if pcols > cols else w2, mod.orig_shape, mod.tap_perm, grad_out.dtype)

        if mod.op_kind == "linear":
            go_2d = grad_out.reshape(-1, rows)
            x_2d = x.reshape(-1, cols)
            grad_x = (go_2d @ w).reshape_as(x)
            gw = torch.matmul(go_2d.float().t(), x_2d.float())
            h_cur = x_2d.float().pow(2).mean(dim=0)
            g_cur = (go_2d.float() * float(max(1, x_2d.shape[0]))).pow(2).mean(dim=0)
        elif mod.op_kind == "conv2d":
            grad_x = torch.nn.grad.conv2d_input(x.shape, w, grad_out, mod.stride, mod.padding, mod.dilation, mod.groups)
            gw_raw = torch.nn.grad.conv2d_weight(x.float(), mod.orig_shape, grad_out.float(), mod.stride, mod.padding, mod.dilation, mod.groups)
            gw = gw_raw.permute(0, 2, 3, 1).contiguous().view(rows, cols) if mod.tap_perm else gw_raw.reshape(rows, cols)
            h_cur = (
                x.float().permute(0, 2, 3, 1).reshape(-1, cols).pow(2).mean(dim=0)
                if mod.tap_perm
                else gw.pow(2).mean(dim=0)
            )
            g_cur = gw.pow(2).mean(dim=1)
        else:
            grad_x = torch.nn.grad.conv3d_input(x.shape, w, grad_out, mod.stride, mod.padding, mod.dilation, mod.groups)
            gw_raw = torch.nn.grad.conv3d_weight(x.float(), mod.orig_shape, grad_out.float(), mod.stride, mod.padding, mod.dilation, mod.groups)
            gw = gw_raw.permute(0, 2, 3, 4, 1).contiguous().view(rows, cols) if mod.tap_perm else gw_raw.reshape(rows, cols)
            h_cur = (
                x.float().permute(0, 2, 3, 4, 1).reshape(-1, cols).pow(2).mean(dim=0)
                if mod.tap_perm
                else gw.pow(2).mean(dim=0)
            )
            g_cur = gw.pow(2).mean(dim=1)
        del w, w2

        if not torch.isfinite(gw).all():
            return grad_x, torch.zeros_like(d_eff), None
        if pcols > cols:
            gw = F.pad(gw, (0, pcols - cols), value=0.0)
            h_cur = F.pad(h_cur, (0, pcols - cols), value=float(h_cur.median().item()))

        qv = (
            dequant_p4_i8_fast(mod.q, torch.ones_like(d_eff, dtype=torch.float32), torch.float32)
            if mod.fmt == "p4_0"
            else mod.q.float()
        )
        grad_d = (gw.view(rows, pcols // 32, 32) * qv.view(rows, pcols // 32, 32)).sum(dim=-1)
        del qv

        with torch.no_grad():
            if not mod.ema_init:
                mod.h_in_ema.copy_(h_cur)
                mod.g_out_ema.copy_(g_cur)
                mod.ema_init = True
            else:
                mod.h_in_ema.mul_(0.93).add_(h_cur, alpha=0.07)
                mod.g_out_ema.mul_(0.93).add_(g_cur, alpha=0.07)

            if mod.vote_gain > 0.0:
                gw_rms = float(gw.pow(2).mean().sqrt().clamp(min=1e-30).item())
                mod.gw_rms_ema = gw_rms if mod.gw_rms_ema <= 0.0 else (0.93 * mod.gw_rms_ema + 0.07 * gw_rms)
                gw_n = gw / max(mod.gw_rms_ema, 1e-30)
                h_t = (mod.h_in_ema / mod.h_in_ema.median().clamp(min=1e-20)) + 0.02
                g_t = (mod.g_out_ema / mod.g_out_ema.median().clamp(min=1e-30)) + 0.02
                if mod.fmt == "p4_0":
                    step_v = F.embedding(mod.q.to(torch.int32), mod.step_lut_col).squeeze(-1)
                    sw = d_eff.detach().float().repeat_interleave(32, dim=1) * step_v
                else:
                    sw = d_eff.detach().float().repeat_interleave(32, dim=1)
                ds = torch.where(sw < 0, -1.0, torch.where(sw > 0, 1.0, 0.0))
                sw_t = (sw.abs() / sw.abs().median().clamp(min=1e-8)) + 0.02
                u_step = -(ds * gw_n) / (sw_t * g_t.unsqueeze(1) * h_t.unsqueeze(0))
                if pcols > cols:
                    u_step[:, cols:] = 0.0
                ur = float(u_step.pow(2).mean().sqrt().clamp(min=1e-12).item())
                mod.u_rms_ema = ur if mod.u_rms_ema <= 0.0 else (0.93 * mod.u_rms_ema + 0.07 * ur)
                u_hat = u_step / max(mod.u_rms_ema, 1e-12)
                rv = (mod.vote_gain * torch.sign(u_hat) * F.relu(u_hat.abs() - mod.tau_dead)).clamp(-2.0, 2.0)
                vi = torch.floor(rv + torch.rand_like(rv)).to(torch.int16)
                mod.vote_buf.copy_((mod.vote_buf.to(torch.int16) + vi).clamp(-127, 127).to(torch.int8))

        del gw
        return grad_x, grad_d, None


class FastKroneckerP4Module(nn.Module):
    """Triton-accelerated Kronecker Fisher + FP16-STE `P4_G32` / `Q2_G32` PRIMAL module for `Linear`, `Conv2d`, and `Conv3d`."""

    def __init__(
        self,
        orig_mod: nn.Module,
        q_c: torch.Tensor,
        d_c: torch.Tensor,
        tap_perm: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        fmt: str = "p4_0",
    ):
        super().__init__()
        assert fmt in ("p4_0", "q2_0")
        self.fmt = fmt
        self.q_min = 0 if fmt == "p4_0" else -2
        self.q_max = 15 if fmt == "p4_0" else 1
        self.tap_perm = tap_perm
        self.compute_dtype = compute_dtype
        self.orig_shape = tuple(orig_mod.weight.shape)
        self.rows, self.pcols = q_c.shape
        self.cols = self.orig_shape[1] if tap_perm else int(orig_mod.weight.numel() // self.rows)
        if isinstance(orig_mod, nn.Linear):
            self.op_kind = "linear"
        elif isinstance(orig_mod, nn.Conv2d):
            self.op_kind = "conv2d"
            self.stride, self.padding, self.dilation, self.groups = orig_mod.stride, orig_mod.padding, orig_mod.dilation, orig_mod.groups
        else:
            self.op_kind = "conv3d"
            self.stride, self.padding, self.dilation, self.groups = orig_mod.stride, orig_mod.padding, orig_mod.dilation, orig_mod.groups

        self.register_buffer("q", q_c.to(torch.int8).contiguous())
        self.register_buffer("vote_buf", torch.zeros_like(self.q, dtype=torch.int8))
        self.register_buffer("step_lut_col", torch.tensor(P4_STEP_LIST, dtype=torch.float32).view(16, 1))
        self._dtype_anchor = nn.Parameter(torch.empty(0, dtype=compute_dtype), requires_grad=False)

        df = d_c.float().contiguous()
        d_safe = torch.where(df > 0, df.clamp(min=1e-7), torch.where(df < 0, df.clamp(max=-1e-7), torch.zeros_like(df)))
        self.register_buffer("d_base", d_safe)
        self.register_buffer("h_in_ema", torch.zeros(self.pcols, dtype=torch.float32))
        self.register_buffer("g_out_ema", torch.zeros(self.rows, dtype=torch.float32))
        self.log_mul = nn.Parameter(torch.zeros_like(self.d_base))
        if getattr(orig_mod, "bias", None) is not None and orig_mod.bias is not None:
            self.bias = nn.Parameter(orig_mod.bias.detach().float().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.ema_init = False
        self.gw_rms_ema = 0.0
        self.u_rms_ema = 0.0
        self.vote_gain = 0.0
        self.tau_dead = 1.25

    @property
    def weight(self) -> torch.Tensor:
        return self._dtype_anchor

    def cur_d(self) -> torch.Tensor:
        d_cont = self.d_base * torch.exp(self.log_mul.clamp(-0.65, 0.65))
        d_f16 = d_cont.detach().to(torch.float16).to(d_cont.dtype)
        return d_cont + (d_f16 - d_cont).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.compute_dtype:
            return _FastKroneckerP4STE.apply(x.to(self.compute_dtype), self.cur_d(), self)
        return _FastKroneckerP4STE.apply(x, self.cur_d(), self)

    @torch.no_grad()
    def apply_flips(self, threshold: int, max_flips: int) -> int:
        if max_flips <= 0:
            return 0
        v = self.vote_buf.to(torch.int16)
        if self.pcols > self.cols:
            v[:, self.cols :] = 0
        q_old = self.q.to(torch.int16)
        cand = ((v >= threshold) & (q_old < self.q_max)) | ((v <= -threshold) & (q_old > self.q_min))
        nc = int(cand.sum().item())
        if nc > 0:
            if nc > max_flips:
                sc = torch.where(cand, v.abs(), torch.zeros_like(v)).reshape(-1)
                _, ti = torch.topk(sc, k=max_flips)
                mk = torch.zeros_like(sc, dtype=torch.bool)
                mk[ti] = True
                cand = mk.view_as(v)
            self.q.copy_((q_old + torch.where(cand, torch.sign(v), torch.zeros_like(v))).clamp(self.q_min, self.q_max).to(torch.int8))
            v = torch.where(cand, torch.zeros_like(v), v)
        vf = v.float() * 0.94
        self.vote_buf.copy_(torch.floor(vf + torch.rand_like(vf)).clamp(-127.0, 127.0).to(torch.int8))
        return int(cand.sum().item()) if nc > 0 else 0

    @torch.no_grad()
    def to_live_module(self, device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor, PrimeLiveModule]:
        qc = self.q.detach().cpu().clone()
        dc = (self.d_base * torch.exp(self.log_mul.clamp(-0.65, 0.65))).detach().to(torch.float16).cpu().clone()
        conv_kw = (
            {"stride": self.stride, "padding": self.padding, "dilation": self.dilation, "groups": self.groups}
            if self.op_kind in ("conv2d", "conv3d")
            else {}
        )
        bt = self.bias.detach().to(self.compute_dtype).cpu() if self.bias is not None else None
        qp = pack_p4_u8(qc) if self.fmt == "p4_0" else pack_q2_g32(qc)
        lm = PrimeLiveModule(
            op_kind=self.op_kind,
            fmt=self.fmt,
            orig_shape=self.orig_shape,
            cols=self.cols,
            tap_perm=self.tap_perm,
            q_pack=qp.to(device),
            d_f16=dc.to(device),
            bias=bt.to(device) if bt is not None else None,
            compute_dtype=self.compute_dtype,
            conv_kwargs=conv_kw,
        ).to(device)
        return qc, dc, lm
