#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Shared Differentiable & Graft-Aware Forward Utilities for Inkling-2-Mini
========================================================================
Allows clean gradient checkpointed forward/backward passes AND exact inference prefill
when `InklingKANRecurrenceBridge` (`_active_kan_bridge`) and/or `EngramInjectionModule`
(`_active_engram` + `_active_engram_table`) are grafted onto quantized `PRIME-Quant` models.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp_utils
import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

from prime_quant.live_runtime import PrimeLiveMoEExperts, _unpack_packed_2d_fast

_ORIG_PATCH_TARGETS: Dict[Tuple[object, str], object] = {}


def capture_original_inkling_ops() -> None:
    """Snapshot original HF PyTorch forward methods BEFORE `install_inkling2_fast_ops()` patches them."""
    if _ORIG_PATCH_TARGETS:
        return
    targets = [
        (mik.Inkling2LoopShortConvolution, "forward"),
        (mik.Inkling2LoopDynamicShortConvolution, "forward"),
        (mik.Inkling2LoopBlockAttentionResidual, "forward"),
        (mik.Inkling2LoopMessageAttentionResidual, "forward"),
        (mik.Inkling2LoopMessageGate, "forward"),
        (mik.Inkling2LoopTopKRouter, "forward"),
        (mik.Inkling2LoopSoftcappedSwiGLU, "forward"),
        (mik.Inkling2LoopRMSNorm, "forward"),
        (mik.Inkling2LoopUnweightedRMSNorm, "forward"),
        (mik.Inkling2LoopL2Clip, "forward"),
        (mik.Inkling2LoopScaledL2Clip, "forward"),
        (mik.Inkling2LoopLogScaledL2Clip, "forward"),
        (mik.Inkling2LoopGatedOutputProjection, "forward"),
        (mik.Inkling2LoopSlidingAttention, "forward"),
        (mik.Inkling2LoopFullAttention, "forward"),
        (mik.Inkling2LoopTextModel, "forward"),
        (mik.Inkling2LoopForConditionalGeneration, "forward"),
        (mik.Inkling2LoopSlidingDecoderLayer, "forward"),
        (mik.Inkling2LoopFullDecoderLayer, "forward"),
        (mik.Inkling2LoopSlidingLoopDecoderLayer, "forward"),
        (mik.Inkling2LoopFullLoopDecoderLayer, "forward"),
        (mik, "get_relative_distance"),
    ]
    for obj, attr in targets:
        _ORIG_PATCH_TARGETS[(obj, attr)] = getattr(obj, attr)


# Snapshot eagerly when imported before patching
capture_original_inkling_ops()


class _FrozenPackedExpertGroupFn(torch.autograd.Function):
    """Apply a batch of frozen packed PRIME-Quant expert matrices without retaining unpacked weights."""

    @staticmethod
    def forward(
        ctx,
        x_group: torch.Tensor,
        q_table: torch.Tensor,
        d_table: torch.Tensor,
        e_t: torch.Tensor,
        cnts: Tuple[int, ...],
        fmt: str,
        rows: int,
        pcols: int,
        group_size: int,
        in_dim: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(q_table, d_table, e_t)
        ctx.cnts = cnts
        ctx.fmt = fmt
        ctx.rows = int(rows)
        ctx.pcols = int(pcols)
        ctx.group_size = int(group_size)
        ctx.in_dim = int(in_dim)
        g_len = len(cnts)
        dt = x_group.dtype
        with torch.no_grad():
            q_b = q_table.index_select(0, e_t).reshape(g_len * ctx.rows, -1)
            d_b = d_table.index_select(0, e_t).reshape(g_len * ctx.rows, -1)
            w_b = _unpack_packed_2d_fast(q_b, d_b, fmt, g_len * ctx.rows, ctx.pcols, ctx.group_size, dt)
            if ctx.pcols > ctx.in_dim:
                w_b = w_b[:, : ctx.in_dim]
            w_b = w_b.view(g_len, ctx.rows, ctx.in_dim)
            chunks = []
            s0 = 0
            for gi, cnt in enumerate(cnts):
                chunks.append(F.linear(x_group[s0 : s0 + cnt], w_b[gi]))
                s0 += cnt
            out = torch.cat(chunks, dim=0)
            del w_b, q_b, d_b, chunks
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_table, d_table, e_t = ctx.saved_tensors
        cnts = ctx.cnts
        g_len = len(cnts)
        dt = grad_out.dtype
        with torch.no_grad():
            q_b = q_table.index_select(0, e_t).reshape(g_len * ctx.rows, -1)
            d_b = d_table.index_select(0, e_t).reshape(g_len * ctx.rows, -1)
            w_b = _unpack_packed_2d_fast(q_b, d_b, ctx.fmt, g_len * ctx.rows, ctx.pcols, ctx.group_size, dt)
            if ctx.pcols > ctx.in_dim:
                w_b = w_b[:, : ctx.in_dim]
            w_b = w_b.view(g_len, ctx.rows, ctx.in_dim)
            gx_chunks = []
            s0 = 0
            for gi, cnt in enumerate(cnts):
                gx_chunks.append(torch.matmul(grad_out[s0 : s0 + cnt], w_b[gi]))
                s0 += cnt
            gx = torch.cat(gx_chunks, dim=0)
            del w_b, q_b, d_b, gx_chunks
        return gx, None, None, None, None, None, None, None, None, None


def _autograd_moe_experts_forward(
    self: PrimeLiveMoEExperts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    T, H = hidden_states.shape
    dt = hidden_states.dtype
    if T == 1 or not (torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad)):
        return _ORIG_MOE_FWD[0](self, hidden_states, top_k_index, top_k_weights)

    t_chunk = int(os.environ.get("INKLING_MOE_TCHUNK", "1024"))
    if t_chunk > 0 and T > t_chunk:
        outs = [
            _autograd_moe_experts_forward(self, hidden_states[t0 : min(t0 + t_chunk, T)], top_k_index[t0 : min(t0 + t_chunk, T)], top_k_weights[t0 : min(t0 + t_chunk, T)])
            for t0 in range(0, T, t_chunk)
        ]
        return torch.cat(outs, dim=0)

    K = int(top_k_index.shape[1])
    flat_e = top_k_index.reshape(-1)
    flat_w = top_k_weights.reshape(-1)
    invalid = (flat_e < 0) | (flat_e >= self.num_experts)
    flat_e_safe = torch.where(invalid, torch.full_like(flat_e, self.num_experts), flat_e)

    perm = torch.argsort(flat_e_safe)
    tok_ids = torch.div(perm, K, rounding_mode="floor")
    counts = torch.bincount(flat_e_safe, minlength=self.num_experts + 1).cpu().tolist()
    n_valid = sum(counts[: self.num_experts])
    if n_valid == 0:
        return torch.zeros_like(hidden_states)

    perm_v = perm[:n_valid]
    tok_ids_v = tok_ids[:n_valid]
    x_sorted = hidden_states.index_select(0, tok_ids_v)
    w_sorted = flat_w.index_select(0, perm_v).to(torch.float32).unsqueeze(-1)

    active: List[Tuple[int, int, int]] = []
    off = 0
    for e_idx in range(self.num_experts):
        cnt = counts[e_idx]
        if cnt > 0:
            active.append((e_idx, off, cnt))
            off += cnt

    E_BATCH = max(1, int(os.environ.get("INKLING_MOE_EBATCH", "8")))
    gu_chunks: List[torch.Tensor] = []
    for b0 in range(0, len(active), E_BATCH):
        grp = active[b0 : b0 + E_BATCH]
        e_t = torch.tensor([g[0] for g in grp], device=hidden_states.device, dtype=torch.long)
        grp_start = grp[0][1]
        grp_end = grp[-1][1] + grp[-1][2]
        cnts = tuple(g[2] for g in grp)
        gu_chunks.append(
            _FrozenPackedExpertGroupFn.apply(
                x_sorted[grp_start:grp_end],
                self.gu_q,
                self.gu_d,
                e_t,
                cnts,
                self.fmt,
                self.gu_rows,
                self.gu_pcols,
                self.group_size,
                H,
            )
        )

    gu_sorted = torch.cat(gu_chunks, dim=0)
    del gu_chunks, x_sorted
    h_mid_sorted = self._apply_gate(gu_sorted)
    del gu_sorted

    dn_chunks: List[torch.Tensor] = []
    for b0 in range(0, len(active), E_BATCH):
        grp = active[b0 : b0 + E_BATCH]
        e_t = torch.tensor([g[0] for g in grp], device=hidden_states.device, dtype=torch.long)
        grp_start = grp[0][1]
        grp_end = grp[-1][1] + grp[-1][2]
        cnts = tuple(g[2] for g in grp)
        dn_chunks.append(
            _FrozenPackedExpertGroupFn.apply(
                h_mid_sorted[grp_start:grp_end],
                self.dn_q,
                self.dn_d,
                e_t,
                cnts,
                self.dn_fmt,
                self.dn_rows,
                self.dn_pcols,
                self.group_size,
                self.intermediate_dim,
            )
        )

    out_sorted = torch.cat(dn_chunks, dim=0)
    del dn_chunks, h_mid_sorted
    out_weighted = out_sorted.to(torch.float32) * w_sorted
    out_tk = torch.zeros((T * K, self.dn_rows), device=hidden_states.device, dtype=torch.float32).index_add(
        0, perm_v, out_weighted
    )
    return out_tk.view(T, K, self.dn_rows).sum(dim=1).to(dt)


_ORIG_MOE_FWD = [PrimeLiveMoEExperts.forward]
_NATIVE_DEPTH = [0]
_SAVED_EXIT_OPS: List[tuple] = []


@contextlib.contextmanager
def native_autograd_ops():
    """
    Re-entrant context manager restoring untouched HuggingFace PyTorch ops + autograd MoE
    during forward AND backward (gradient checkpointing recompute), restoring fast ops on outer exit.
    """
    capture_original_inkling_ops()
    _NATIVE_DEPTH[0] += 1
    if _NATIVE_DEPTH[0] == 1:
        saved = {k: getattr(k[0], k[1]) for k in _ORIG_PATCH_TARGETS}
        saved_moe = PrimeLiveMoEExperts.forward
        _ORIG_MOE_FWD[0] = saved_moe
        _SAVED_EXIT_OPS.append((saved, saved_moe))
        for (obj, attr), orig in _ORIG_PATCH_TARGETS.items():
            setattr(obj, attr, orig)
        PrimeLiveMoEExperts.forward = _autograd_moe_experts_forward
    try:
        yield
    finally:
        _NATIVE_DEPTH[0] -= 1
        if _NATIVE_DEPTH[0] == 0 and _SAVED_EXIT_OPS:
            saved, saved_moe = _SAVED_EXIT_OPS.pop()
            PrimeLiveMoEExperts.forward = saved_moe
            for (obj, attr), cur in saved.items():
                setattr(obj, attr, cur)


def _call_layer_maybe_ckpt(
    decoder_layer,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    messages: Optional[torch.Tensor],
    causal_mask_mapping: Dict[str, Optional[torch.Tensor]],
    relative_distance_mapping: Dict[str, Optional[torch.Tensor]],
    cache,
    position_ids: torch.Tensor,
    cache_offset: int,
    checkpoint: bool,
    extra_kwargs: Dict[str, object],
) -> torch.Tensor:
    am = causal_mask_mapping[decoder_layer.attention_type]
    rd = relative_distance_mapping[decoder_layer.attention_type]
    cm = causal_mask_mapping["linear_attention"]

    if not (checkpoint and torch.is_grad_enabled() and (hidden_states.requires_grad or block_states.requires_grad or (messages is not None and messages.requires_grad))):
        if messages is not None:
            return decoder_layer(
                hidden_states, block_states, messages,
                attention_mask=am, relative_distance=rd, conv_mask=cm,
                cache=cache, position_ids=position_ids, cache_offset=cache_offset, **extra_kwargs,
            )
        return decoder_layer(
            hidden_states, block_states,
            attention_mask=am, relative_distance=rd, conv_mask=cm,
            cache=cache, position_ids=position_ids, **extra_kwargs,
        )

    def _fn(h, bs, msg):
        if messages is not None:
            return decoder_layer(
                h, bs, msg,
                attention_mask=am, relative_distance=rd, conv_mask=cm,
                cache=None, position_ids=position_ids, cache_offset=cache_offset, **extra_kwargs,
            )
        return decoder_layer(
            h, bs,
            attention_mask=am, relative_distance=rd, conv_mask=cm,
            cache=None, position_ids=position_ids, **extra_kwargs,
        )

    dummy_msg = messages if messages is not None else hidden_states.new_empty(0)
    return cp_utils.checkpoint(_fn, hidden_states, block_states, dummy_msg, use_reentrant=False)


def run_text_model_with_grafts(
    text_model: mik.Inkling2LoopTextModel,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    cache=None,
    inputs_embeds: Optional[torch.Tensor] = None,
    use_cache: Optional[bool] = None,
    kan_bridge=None,
    engram_mod=None,
    engram_vec: Optional[torch.Tensor] = None,
    engram_layer_idx: int = 2,
    checkpoint_layers: bool = False,
    detach_before_loop: bool = False,
    track_engram_gate: bool = False,
    loop_rlf=None,
    als_vec: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[mik.MoeModelOutputWithPast, Optional[torch.Tensor]]:
    """
    Executes `Inkling2LoopTextModel` cleanly with optional `kan_bridge` (`loop_idx` 1 & 2) and
    `engram_mod` (residual hook after `engram_layer_idx`), compatible with both VAULT/StaticCache
    prefill AND gradient-checkpointed RL/Engram training.
    """
    if inputs_embeds is None:
        inputs_embeds = text_model.embed_tokens(input_ids)

    if position_ids is None:
        past_seen = cache.get_seq_length() if cache is not None else 0
        position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen).unsqueeze(0)

    if not isinstance(causal_mask_mapping := attention_mask, dict):
        mask_kwargs = {
            "config": text_model.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": cache,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": mik.create_causal_mask(**mask_kwargs),
            "sliding_attention": mik.create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": mik.create_recurrent_attention_mask(**mask_kwargs),
        }
    relative_distance_mapping = {
        "full_attention": mik.get_relative_distance(inputs_embeds, cache, is_sliding=False),
        "sliding_attention": mik.get_relative_distance(inputs_embeds, cache, is_sliding=True),
    }

    loop_start = int(text_model.config.loop_layer_index_start)
    loop_end = int(text_model.config.loop_layer_index_end)
    num_loop_layers = loop_end - loop_start

    if cache is not None and len(cache.layers) == text_model.config.num_hidden_layers:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (text_model.config.loop_num_passes - 1)]

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    gate_val: Optional[torch.Tensor] = None

    # Pre-loop layers (L0..L5)
    for l_idx, decoder_layer in enumerate(text_model.layers[:loop_start]):
        new_h = _call_layer_maybe_ckpt(
            decoder_layer, hidden_states, block_states, None,
            causal_mask_mapping, relative_distance_mapping, cache, position_ids, 0,
            checkpoint=(checkpoint_layers and not detach_before_loop and not (engram_mod is not None and l_idx <= engram_layer_idx)),
            extra_kwargs=kwargs,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h
        if l_idx == engram_layer_idx and engram_mod is not None and engram_vec is not None:
            if track_engram_gate:
                hidden_states, gate_val = engram_mod(hidden_states, engram_vec, return_gate=True)
            else:
                hidden_states = engram_mod(hidden_states, engram_vec, return_gate=False)

    pre_loop_h, pre_loop_bs = hidden_states, block_states
    num_pre_loop_blocks = pre_loop_bs.shape[-2]
    _rlf_prev_h = (pre_loop_h.detach() if detach_before_loop else pre_loop_h) if loop_rlf is not None else None
    _rlf_z = loop_rlf.init_state(_rlf_prev_h) if loop_rlf is not None else None

    # First pass over loop layers (L6..L17)
    for decoder_layer in text_model.layers[loop_start:loop_end]:
        new_h = _call_layer_maybe_ckpt(
            decoder_layer, hidden_states, block_states, None,
            causal_mask_mapping, relative_distance_mapping, cache, position_ids, 0,
            checkpoint=(checkpoint_layers and not detach_before_loop),
            extra_kwargs=kwargs,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    # Remaining loop passes (2 & 3)
    for loop_idx in range(1, int(text_model.config.loop_num_passes)):
        prev_bs = block_states[..., num_pre_loop_blocks + 1 :, :]
        prev_h = hidden_states
        if detach_before_loop and loop_idx == 1:
            prev_bs = prev_bs.detach()
            prev_h = prev_h.detach()
            pre_loop_h = pre_loop_h.detach()
            pre_loop_bs = pre_loop_bs.detach()
        if kan_bridge is not None:
            prev_h = kan_bridge.step(prev_h, loop_idx)
        if loop_rlf is not None:
            prev_h, _rlf_z = loop_rlf.step(loop_idx - 1, prev_h, _rlf_prev_h, _rlf_z)
            _rlf_prev_h = prev_h

        hidden_states, block_states = pre_loop_h, pre_loop_bs
        cache_offset = text_model.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
        for loop_layer_idx, decoder_layer in enumerate(text_model.layers[loop_start:loop_end]):
            messages = text_model.message_input(prev_bs, prev_h, loop_layer_idx)
            new_h = _call_layer_maybe_ckpt(
                decoder_layer, hidden_states, block_states, messages,
                causal_mask_mapping, relative_distance_mapping, cache, position_ids, cache_offset,
                checkpoint=checkpoint_layers,
                extra_kwargs=kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

    if loop_rlf is not None:
        hidden_states, _rlf_z = loop_rlf.step(int(text_model.config.loop_num_passes) - 1, hidden_states, _rlf_prev_h, _rlf_z)

    # Post-loop layers (L18..L23)
    for decoder_layer in text_model.layers[loop_end:]:
        new_h = _call_layer_maybe_ckpt(
            decoder_layer, hidden_states, block_states, None,
            causal_mask_mapping, relative_distance_mapping, cache, position_ids, 0,
            checkpoint=checkpoint_layers,
            extra_kwargs=kwargs,
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    hidden_states = text_model.final_input(block_states, hidden_states)[0]
    hidden_states = text_model.norm(hidden_states).to(inputs_embeds.dtype)
    if als_vec is not None:
        hidden_states = hidden_states + als_vec.view(1, 1, -1).to(hidden_states.dtype)
    return mik.MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache), gate_val


def differentiable_inkling_logits(
    model: mik.Inkling2LoopForConditionalGeneration,
    input_ids: torch.LongTensor,
    kan_bridge=None,
    engram_mod=None,
    engram_vec: Optional[torch.Tensor] = None,
    engram_layer_idx: int = 2,
    checkpoint_layers: bool = True,
    detach_before_loop: bool = False,
    logits_slice: Optional[slice] = None,
    track_engram_gate: bool = False,
    loop_rlf=None,
    als_vec: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Runs differentiable forward over `Inkling2LoopForConditionalGeneration` with gradients
    cleanly routed through `kan_bridge` and/or `(engram_mod, engram_vec)` under `native_autograd_ops()`.
    Slices `last_hidden_state` BEFORE `lm_head` to minimize logit VRAM.
    """
    text_model = model.model.language_model
    with native_autograd_ops():
        if detach_before_loop:
            # L0..L5 + Pass 1 require zero gradients when training only post-Pass1 KAN bridge!
            inputs_embeds = text_model.embed_tokens(input_ids).detach()
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            mask_kwargs = {
                "config": text_model.config,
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
            loop_start = int(text_model.config.loop_layer_index_start)
            loop_end = int(text_model.config.loop_layer_index_end)
            with torch.no_grad():
                h = inputs_embeds
                bs = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
                for l_idx, dl in enumerate(text_model.layers[:loop_start]):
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
                pre_h, pre_bs = h, bs
                num_pre = pre_bs.shape[-2]
                for dl in text_model.layers[loop_start:loop_end]:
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

            pre_h = pre_h.detach().requires_grad_(False)
            pre_bs = pre_bs.detach().requires_grad_(False)
            prev_bs = bs[..., num_pre + 1 :, :].detach()
            prev_h = h.detach()
            _rlf_prev_h = pre_h if loop_rlf is not None else None
            _rlf_z = loop_rlf.init_state(_rlf_prev_h) if loop_rlf is not None else None
            if kan_bridge is not None:
                prev_h = kan_bridge.step(prev_h, 1)
            if loop_rlf is not None:
                prev_h, _rlf_z = loop_rlf.step(0, prev_h, _rlf_prev_h, _rlf_z)
                _rlf_prev_h = prev_h

            for loop_idx in range(1, int(text_model.config.loop_num_passes)):
                if loop_idx > 1:
                    prev_bs = bs[..., num_pre + 1 :, :]
                    prev_h = h
                    if kan_bridge is not None:
                        prev_h = kan_bridge.step(prev_h, loop_idx)
                    if loop_rlf is not None:
                        prev_h, _rlf_z = loop_rlf.step(loop_idx - 1, prev_h, _rlf_prev_h, _rlf_z)
                        _rlf_prev_h = prev_h
                h, bs = pre_h, pre_bs
                for loop_layer_idx, dl in enumerate(text_model.layers[loop_start:loop_end]):
                    messages = text_model.message_input(prev_bs, prev_h, loop_layer_idx)
                    nh = _call_layer_maybe_ckpt(
                        dl, h, bs, messages,
                        causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                        checkpoint=checkpoint_layers, extra_kwargs={},
                    )
                    if dl.is_block_boundary:
                        bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                    h = nh

            if loop_rlf is not None:
                h, _rlf_z = loop_rlf.step(int(text_model.config.loop_num_passes) - 1, h, _rlf_prev_h, _rlf_z)

            for dl in text_model.layers[loop_end:]:
                nh = _call_layer_maybe_ckpt(
                    dl, h, bs, None,
                    causal_mask_mapping, relative_distance_mapping, None, position_ids, 0,
                    checkpoint=checkpoint_layers, extra_kwargs={},
                )
                if dl.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = nh

            h = text_model.final_input(bs, h)[0]
            h = text_model.norm(h).to(inputs_embeds.dtype)
            if als_vec is not None:
                h = h + als_vec.view(1, 1, -1).to(h.dtype)
            gate_val = None
        else:
            out, gate_val = run_text_model_with_grafts(
                text_model,
                input_ids=input_ids,
                kan_bridge=kan_bridge,
                engram_mod=engram_mod,
                engram_vec=engram_vec,
                engram_layer_idx=engram_layer_idx,
                checkpoint_layers=checkpoint_layers,
                detach_before_loop=False,
                track_engram_gate=track_engram_gate,
                loop_rlf=loop_rlf,
                als_vec=als_vec,
            )
            h = out.last_hidden_state

        if logits_slice is not None:
            h = h[:, logits_slice, :]
        logits = model.logit_softcap(model.lm_head(h).float())
        return logits, gate_val
