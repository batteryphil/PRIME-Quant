#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Zero-Overhead Native Weight Upgrade Utilities for Inkling-2-Mini (`p3_loop12`)
=============================================================================
Enables RFT & GRPO fine-tuning directly on Inkling-2-Mini's ALREADY-UNCOMPRESSED
(~33.6M BF16/FP32) native control parameters inside 16 GB RX 9060 XT VRAM:
  - `L6..L17` recurrent `message_gate` projections (`q, k, v, mlp`: 28.31M params)
  - `L6..L23` 128-expert MoE routers (`mlp.gate.weight` & `e_score_correction_bias`: 5.31M params)
  - `message_input.query` & `final_input.query` AttnRes weights

Because these are native weights inside the model, merging a trained delta via
`apply_native_delta(...)` + `sync_fused_native_weights(model)` adds:
  - `0.00 MB` extra inference VRAM
  - `0.00 tok/s` speed overhead (keeps full fused Triton/HIP speed & T=5 speculative decode!)
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt
import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

from inkling_grad_utils import _call_layer_maybe_ckpt, capture_original_inkling_ops, native_autograd_ops
from prime_quant.live_runtime import PrimeLiveModule, _unpack_packed_2d_fast


def select_native_trainable_params(model: nn.Module) -> Dict[str, nn.Parameter]:
    """
    Freezes all weights except the native uncompressed `L6..L17` recurrent message gates,
    `L6..L23` MoE routers, and loop AttnRes queries (`~33.6M` params).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    lm = model.model.language_model
    l_start = int(lm.config.loop_layer_index_start)  # 6
    l_end = int(lm.config.loop_layer_index_end)      # 18
    n_layers = int(lm.config.num_hidden_layers)      # 24

    selected: Dict[str, nn.Parameter] = {}
    for li in range(l_start, n_layers):
        layer = lm.layers[li]
        if li < l_end:
            for gname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                mg = getattr(layer, gname, None)
                if mg is not None:
                    for proj_name in ("down_proj", "forget_gate_proj", "message_gate_proj"):
                        mod = getattr(mg, proj_name, None)
                        if mod is not None and hasattr(mod, "weight"):
                            mod.weight.requires_grad_(True)
                            selected[f"layers.{li}.{gname}.{proj_name}.weight"] = mod.weight
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None:
            if hasattr(gate, "weight"):
                gate.weight.requires_grad_(True)
                selected[f"layers.{li}.mlp.gate.weight"] = gate.weight
            if hasattr(gate, "e_score_correction_bias"):
                gate.e_score_correction_bias.requires_grad_(True)
                selected[f"layers.{li}.mlp.gate.e_score_correction_bias"] = gate.e_score_correction_bias

    for qname in ("message_input", "final_input"):
        qm = getattr(lm, qname, None)
        if qm is not None and hasattr(qm, "query"):
            qm.query.requires_grad_(True)
            selected[f"{qname}.query"] = qm.query

    return selected


def sync_fused_native_weights(model: nn.Module) -> None:
    """
    Refreshes all packed copies created by `fuse_inkling2_model_weights(model)` so
    T=1 HIP/Triton decode and T=5 speculative verify reflect updated native weights immediately.
    """
    lm = model.model.language_model
    for layer in lm.layers:
        if hasattr(layer, "q_message_gate") and hasattr(layer, "_mg_wdn_3"):
            mgs = (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate)
            for idx, g in enumerate(mgs):
                if layer._mg_wdn_3[idx].data_ptr() != g.down_proj.weight.data.data_ptr():
                    layer._mg_wdn_3[idx].copy_(g.down_proj.weight.data)
                if layer._mg_wfg_3[idx].data_ptr() != g.forget_gate_proj.weight.data.data_ptr():
                    layer._mg_wfg_3[idx].copy_(g.forget_gate_proj.weight.data)
                if layer._mg_wmg_3[idx].data_ptr() != g.message_gate_proj.weight.data.data_ptr():
                    layer._mg_wmg_3[idx].copy_(g.message_gate_proj.weight.data)
            layer._mg_wfg_3_bf16.copy_(layer._mg_wfg_3.to(torch.bfloat16))
            layer._mg_wmg_3_bf16.copy_(layer._mg_wmg_3.to(torch.bfloat16))
        if hasattr(layer, "mlp_message_gate") and hasattr(layer, "_mlp_mg_wfg_bf16"):
            mg_m = layer.mlp_message_gate
            if layer._mlp_mg_wdn_1[0].data_ptr() != mg_m.down_proj.weight.data.data_ptr():
                layer._mlp_mg_wdn_1[0].copy_(mg_m.down_proj.weight.data)
            layer._mlp_mg_wfg_bf16.copy_(mg_m.forget_gate_proj.weight.data.to(torch.bfloat16))
            layer._mlp_mg_wmg_bf16.copy_(mg_m.message_gate_proj.weight.data.to(torch.bfloat16))
            layer._mlp_mg_wfg_1_bf16[0].copy_(layer._mlp_mg_wfg_bf16)
            layer._mlp_mg_wmg_1_bf16[0].copy_(layer._mlp_mg_wmg_bf16)
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and hasattr(gate, "_w_bf16"):
            gate._w_bf16.copy_(gate.weight.data.to(torch.bfloat16))


class BF16StateAdamW:
    """
    Memory-compact AdamW keeping first/second moments (`exp_avg`, `exp_avg_sq`) in BF16 on CPU
    RAM (~134 MB host RAM, 0 MB GPU VRAM for 33.6M parameters), freeing VRAM during p3_loop12 tuning.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1.5e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        self.params: List[nn.Parameter] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_num = 0
        self.m: Dict[int, torch.Tensor] = {
            id(p): torch.zeros_like(p.data, dtype=torch.bfloat16, device="cpu") for p in self.params
        }
        self.v: Dict[int, torch.Tensor] = {
            id(p): torch.zeros_like(p.data, dtype=torch.bfloat16, device="cpu") for p in self.params
        }

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def clip_grad_norm(self, max_norm: float = 1.0) -> float:
        sq_sum = torch.zeros((), device=self.params[0].device, dtype=torch.float32) if self.params else torch.zeros(())
        for p in self.params:
            if p.grad is not None:
                gf = p.grad.float()
                sq_sum.add_((gf * gf).sum())
        total_norm = float(torch.sqrt(sq_sum).item())
        if total_norm > max_norm and total_norm > 0.0:
            coef = float(max_norm) / (total_norm + 1e-6)
            for p in self.params:
                if p.grad is not None:
                    p.grad.mul_(coef)
        return total_norm

    @torch.no_grad()
    def step(self, lr_override: Optional[float] = None) -> None:
        lr = self.lr if lr_override is None else float(lr_override)
        self.step_num += 1
        bc1 = 1.0 - (self.beta1 ** self.step_num)
        bc2 = 1.0 - (self.beta2 ** self.step_num)
        step_size = lr / bc1

        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.detach().to(device="cpu", dtype=torch.float32)
            pid = id(p)
            m_f = self.m[pid].float().mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v_f = self.v[pid].float().mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            self.m[pid].copy_(m_f.to(torch.bfloat16))
            self.v[pid].copy_(v_f.to(torch.bfloat16))

            pf = p.data.detach().to(device="cpu", dtype=torch.float32)
            if self.weight_decay > 0.0:
                pf.mul_(1.0 - lr * self.weight_decay)
            denom = v_f.div(bc2).sqrt_().add_(self.eps)
            pf.addcdiv_(m_f, denom, value=-step_size)
            p.data.copy_(pf.to(device=p.device, dtype=p.dtype))


def snapshot_params_cpu(params: Dict[str, nn.Parameter]) -> Dict[str, torch.Tensor]:
    """Snapshots trainable parameter tensors onto CPU RAM (~134 MB) for clean delta extraction/reset."""
    return {name: p.detach().cpu().clone() for name, p in params.items()}


def save_native_delta(
    path: str,
    params: Dict[str, nn.Parameter],
    base_snapshot: Dict[str, torch.Tensor],
    meta: Optional[dict] = None,
) -> None:
    deltas: Dict[str, torch.Tensor] = {}
    max_abs = 0.0
    for name, p in params.items():
        d = (p.detach().cpu().float() - base_snapshot[name].float()).to(torch.bfloat16)
        cur_m = float(d.abs().max().item())
        if cur_m > max_abs:
            max_abs = cur_m
        deltas[name] = d
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"deltas": deltas, "max_abs_delta": max_abs, "meta": meta or {}}, path)


@torch.no_grad()
def restore_from_snapshot(
    model: nn.Module,
    params: Dict[str, nn.Parameter],
    base_snapshot: Dict[str, torch.Tensor],
) -> None:
    for name, p in params.items():
        if name in base_snapshot:
            p.data.copy_(base_snapshot[name].to(device=p.device, dtype=p.dtype))
    sync_fused_native_weights(model)


@torch.no_grad()
def apply_native_delta(
    path: str,
    model: nn.Module,
    base_snapshot: Optional[Dict[str, nn.Parameter | torch.Tensor]] = None,
    scale: float = 1.0,
) -> dict:
    """Applies a saved BF16 native delta directly in-place onto `model` and syncs fused buffers."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    deltas = ckpt["deltas"]
    params = select_native_trainable_params(model) if base_snapshot is None else {
        n: p for n, p in _map_named_params(model).items() if n in deltas
    }
    for name, d in deltas.items():
        p = params.get(name)
        if p is None:
            continue
        if base_snapshot is not None and name in base_snapshot:
            base_t = base_snapshot[name].to(device=p.device, dtype=torch.float32)
            p.data.copy_((base_t + float(scale) * d.to(device=p.device, dtype=torch.float32)).to(p.dtype))
        else:
            p.data.add_(d.to(device=p.device, dtype=p.dtype), alpha=float(scale))
    sync_fused_native_weights(model)
    return dict(ckpt.get("meta") or {})


def _map_named_params(model: nn.Module) -> Dict[str, nn.Parameter]:
    lm = model.model.language_model
    out: Dict[str, nn.Parameter] = {}
    for li, layer in enumerate(lm.layers):
        if 6 <= li < 18:
            for gname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                mg = getattr(layer, gname, None)
                if mg is not None:
                    for proj_name in ("down_proj", "forget_gate_proj", "message_gate_proj"):
                        mod = getattr(mg, proj_name, None)
                        if mod is not None and hasattr(mod, "weight"):
                            out[f"layers.{li}.{gname}.{proj_name}.weight"] = mod.weight
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
        if gate is not None and li >= 6:
            if hasattr(gate, "weight"):
                out[f"layers.{li}.mlp.gate.weight"] = gate.weight
            if hasattr(gate, "e_score_correction_bias"):
                out[f"layers.{li}.mlp.gate.e_score_correction_bias"] = gate.e_score_correction_bias
    for qname in ("message_input", "final_input"):
        qm = getattr(lm, qname, None)
        if qm is not None and hasattr(qm, "query"):
            out[f"{qname}.query"] = qm.query
    return out


def differentiable_native_logits(
    model: mik.Inkling2LoopForConditionalGeneration,
    input_ids: torch.LongTensor,
    checkpoint_layers: bool = True,
    logits_slice: Optional[slice] = None,
    detach_pass1: bool = True,
    detach_pass2: bool = False,
    return_hidden: bool = False,
) -> torch.Tensor:
    """
    Gradient-checkpointed forward pass for training native `L6..L23` params:
      - Runs `L0..L5` (and Pass 1 `L6..L17` when `detach_pass1=True`) under `torch.no_grad()`.
      - Marks loop-input hidden states `requires_grad=True` so `checkpoint()` computes exact
        gradients across Passes 2 & 3 (`message_gate` + shared `mlp.gate`) and `L18..L23`.
    """
    capture_original_inkling_ops()
    lm = model.model.language_model
    with native_autograd_ops():
        inputs_embeds = lm.embed_tokens(input_ids).detach()
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        mask_kwargs = {
            "config": lm.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": mik.create_causal_mask(**mask_kwargs),
            "sliding_attention": mik.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": mik.create_recurrent_attention_mask(**mask_kwargs),
        }
        relative_distance_mapping = {
            "full_attention": mik.get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": mik.get_relative_distance(inputs_embeds, None, is_sliding=True),
        }

        loop_start = int(lm.config.loop_layer_index_start)
        loop_end = int(lm.config.loop_layer_index_end)

        # Pre-loop layers L0..L5 run completely frozen with no autograd graph
        with torch.no_grad():
            h = inputs_embeds
            bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
            for dl in lm.layers[:loop_start]:
                nh = dl(
                    h, bs,
                    attention_mask=causal_mask_mapping[dl.attention_type],
                    relative_distance=relative_distance_mapping[dl.attention_type],
                    conv_mask=causal_mask_mapping["linear_attention"],
                    cache=None, position_ids=position_ids,
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

        pre_h, pre_bs = h.detach(), bs.detach()
        num_pre = pre_bs.shape[-2]

        # Pass 1 (L6..L17)
        if detach_pass1:
            with torch.no_grad():
                h, bs = pre_h, pre_bs
                for dl in lm.layers[loop_start:loop_end]:
                    nh = dl(
                        h, bs,
                        attention_mask=causal_mask_mapping[dl.attention_type],
                        relative_distance=relative_distance_mapping[dl.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=None, position_ids=position_ids,
                    )
                    if dl.is_block_boundary:
                        bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                    h = nh
            h = h.detach().requires_grad_(torch.is_grad_enabled())
            bs = bs.detach()
            pre_h = pre_h.requires_grad_(torch.is_grad_enabled())
        else:
            h = pre_h.requires_grad_(torch.is_grad_enabled())
            bs = pre_bs
            pre_h = h
            for dl in lm.layers[loop_start:loop_end]:
                nh = _call_layer_maybe_ckpt(
                    dl, h, bs, None,
                    causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                    checkpoint=checkpoint_layers, extra_kwargs={},
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

        # Passes 2 & 3 (L6..L17 with recurrent MessageGates)
        n_passes = int(lm.config.loop_num_passes)
        for loop_idx in range(1, n_passes):
            prev_bs = bs[..., num_pre + 1 :, :]
            prev_h = h
            if detach_pass2 and loop_idx < n_passes - 1:
                with torch.no_grad():
                    h, bs = pre_h.detach(), pre_bs.detach()
                    for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                        messages = lm.message_input(prev_bs.detach(), prev_h.detach(), loop_layer_idx)
                        nh = dl(
                            h, bs, messages,
                            attention_mask=causal_mask_mapping[dl.attention_type],
                            relative_distance=relative_distance_mapping[dl.attention_type],
                            conv_mask=causal_mask_mapping["linear_attention"],
                            cache=None, position_ids=position_ids,
                        )
                        if dl.is_block_boundary:
                            bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                        h = nh
                h = h.detach().requires_grad_(torch.is_grad_enabled())
                bs = bs.detach()
                pre_h = pre_h.detach().requires_grad_(torch.is_grad_enabled())
                continue
            h, bs = pre_h, pre_bs
            for loop_layer_idx, dl in enumerate(lm.layers[loop_start:loop_end]):
                messages = lm.message_input(prev_bs, prev_h, loop_layer_idx)
                nh = _call_layer_maybe_ckpt(
                    dl, h, bs, messages,
                    causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                    checkpoint=checkpoint_layers, extra_kwargs={},
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

        # Post-loop layers (L18..L23)
        for dl in lm.layers[loop_end:]:
            nh = _call_layer_maybe_ckpt(
                dl, h, bs, None,
                causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                checkpoint=checkpoint_layers, extra_kwargs={},
            )
            if dl.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = nh

        h_final = lm.final_input(bs, h)[0]
        h_final = lm.norm(h_final).to(inputs_embeds.dtype)
        if logits_slice is not None:
            h_final = h_final[:, logits_slice, :]
        if return_hidden:
            return h_final
        return model.logit_softcap(model.lm_head(h_final).float())


def compute_chunked_nll_kl(
    model: mik.Inkling2LoopForConditionalGeneration,
    h_final: torch.Tensor,
    targets: torch.LongTensor,
    ref_lp: Optional[torch.Tensor] = None,
    kl_beta: float = 0.05,
    chunk_tokens: int = 64,
) -> tuple[torch.Tensor, float, float]:
    """
    Computes exact mean NLL + Schulman KL over `[1, C, H]` hidden states without allocating
    a full `[1, C, 262144]` FP32 logit tensor at once (caps peak logit memory at ~67 MB).
    """
    C = int(targets.shape[1])
    total_ce = torch.zeros((), device=h_final.device, dtype=torch.float32)
    total_kl = torch.zeros((), device=h_final.device, dtype=torch.float32)
    for t0 in range(0, C, chunk_tokens):
        t1 = min(t0 + chunk_tokens, C)
        lg_c = model.logit_softcap(model.lm_head(h_final[:, t0:t1, :]).float())
        lp_c = F.log_softmax(lg_c, dim=-1).gather(-1, targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)
        total_ce = total_ce - lp_c.sum()
        if ref_lp is not None:
            diff = (ref_lp[:, t0:t1] - lp_c).clamp(-10.0, 10.0)
            total_kl = total_kl + (torch.exp(diff) - diff - 1.0).sum()
        del lg_c, lp_c
    ce_mean = total_ce / float(max(C, 1))
    kl_mean = total_kl / float(max(C, 1))
    loss = ce_mean + float(kl_beta) * kl_mean
    return loss, float(ce_mean.item()), float(kl_mean.item())


def chunked_lm_head_forward(
    lm_head: nn.Module,
    x: torch.Tensor,
    vocab_chunk: int = 32768,
) -> torch.Tensor:
    """
    Vocab-chunked `lm_head` forward capping transient BF16 unpack memory at ~144 MiB per slice
    (instead of unpacking all `[262144, 2304]` = ~1.2 GiB at once). Uses non-reentrant activation
    checkpointing per slice when `x.requires_grad` so backward recomputes one slice at a time.
    """
    if not (isinstance(lm_head, PrimeLiveModule) and not getattr(lm_head, "tap_perm", False)):
        return lm_head(x)

    rows = int(lm_head.rows)
    if vocab_chunk <= 0 or vocab_chunk >= rows:
        return lm_head(x)

    cols = int(lm_head.cols)
    pcols = int(lm_head.pcols)
    gs = int(lm_head.group_size)
    fmt = lm_head.fmt
    q_pack = lm_head.q_pack
    d_f16 = lm_head.d_f16
    bias = getattr(lm_head, "bias", None)
    w_dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    x_w = x.to(w_dt)

    def _slice_fn(x_in: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
        w_c = _unpack_packed_2d_fast(q_pack[r0:r1], d_f16[r0:r1], fmt, r1 - r0, pcols, gs, w_dt)
        if pcols > cols:
            w_c = w_c[:, :cols]
        b_c = bias[r0:r1].to(w_dt) if bias is not None else None
        out_c = F.linear(x_in, w_c, b_c)
        del w_c
        return out_c

    parts: List[torch.Tensor] = []
    use_ckpt = torch.is_grad_enabled() and x_w.requires_grad
    for r0 in range(0, rows, vocab_chunk):
        r1 = min(r0 + vocab_chunk, rows)
        if use_ckpt:
            parts.append(_ckpt(lambda t, _r0=r0, _r1=r1: _slice_fn(t, _r0, _r1), x_w, use_reentrant=False))
        else:
            parts.append(_slice_fn(x_w, r0, r1))
    return torch.cat(parts, dim=-1)


@torch.no_grad()
def chunked_ref_logprobs(
    model: mik.Inkling2LoopForConditionalGeneration,
    h_final: torch.Tensor,
    targets: torch.LongTensor,
    chunk_tokens: int = 64,
    vocab_chunk: int = 32768,
) -> torch.Tensor:
    """Computes exact target token log-probabilities `[1, C]` without unpacking the full `lm_head`."""
    C = int(targets.shape[1])
    out: List[torch.Tensor] = []
    for t0 in range(0, C, chunk_tokens):
        t1 = min(t0 + chunk_tokens, C)
        lg_c = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_final[:, t0:t1, :], vocab_chunk=vocab_chunk).float())
        lp_c = F.log_softmax(lg_c, dim=-1).gather(-1, targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)
        out.append(lp_c)
        del lg_c
    return torch.cat(out, dim=1)


def compute_chunked_nll_kl_and_backward(
    model: mik.Inkling2LoopForConditionalGeneration,
    h_final: torch.Tensor,
    targets: torch.LongTensor,
    ref_lp: Optional[torch.Tensor] = None,
    kl_beta: float = 0.05,
    loss_scale: float = 1.0,
    chunk_tokens: int = 32,
    vocab_chunk: int = 32768,
    adv: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Decouples the 262k-vocab `lm_head` backward from `L6..L23` via detached per-chunk leaf tensors
    `hc` and vocab-chunked BF16 unpacking, running `.backward()` immediately per token slice so the
    vocab graph is freed before `h_final.backward(grad_h)` backpropagates through `L23..L6`.
    Returns `(mean_ce, mean_kl)`.
    """
    C = int(targets.shape[1])
    if C <= 0:
        return 0.0, 0.0

    grad_h = torch.zeros_like(h_final)
    total_ce = 0.0
    total_kl = 0.0
    inv_c = 1.0 / float(C)
    need_grad = h_final.requires_grad and float(loss_scale) != 0.0

    for t0 in range(0, C, chunk_tokens):
        t1 = min(t0 + chunk_tokens, C)
        hc = h_final[:, t0:t1, :].detach()
        if need_grad:
            hc.requires_grad_(True)
        with torch.set_grad_enabled(need_grad):
            lg_c = model.logit_softcap(chunked_lm_head_forward(model.lm_head, hc, vocab_chunk=vocab_chunk).float())
            lp_c = F.log_softmax(lg_c, dim=-1).gather(-1, targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)
            ce_sum = -lp_c.sum()
            total_ce += float(ce_sum.item())
            ce_term = ce_sum * inv_c
            loss_c = (float(adv) * ce_term) if adv is not None else ce_term
            if ref_lp is not None:
                diff = (ref_lp[:, t0:t1] - lp_c).clamp(-10.0, 10.0)
                kl_sum = (torch.exp(diff) - diff - 1.0).sum()
                total_kl += float(kl_sum.item())
                loss_c = loss_c + float(kl_beta) * (kl_sum * inv_c)
            if need_grad:
                (loss_c * float(loss_scale)).backward()
                grad_h[:, t0:t1, :].copy_(hc.grad)
        del lg_c, lp_c, ce_sum, ce_term, loss_c, hc

    if need_grad:
        h_final.backward(grad_h)
    del grad_h
    return total_ce * inv_c, total_kl * inv_c
