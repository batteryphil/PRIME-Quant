#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil). All Rights Reserved.
"""
PRIME-Quant Ultra-Fast HIP/CUDA-Graph Inference & Chat Runner for `Inkling-2-Mini`
==================================================================================
Hydrates `PRIME-Quant` `Inkling-2-Mini` SafeTensors v2 checkpoints (`~8.8–9.5 GB`) from
`torch.device("meta")` in `~5.5s` directly into 16 GB GPU VRAM and combines:

  1. 64B-cacheline fused-register Triton `P2_G32`/`P4_G32` GEMV + batched active-expert MoE kernels.
  2. Exact fused Triton decode kernels (`pipelines/inkling2_kernels.py`) for ALL 48-pass Inkling-2 ops:
       - Static & dynamic 4-tap short convolutions (`192` calls/tok)
       - Rank-64 looped message gates (`96` calls/tok, bypassing slow M=1 rocBLAS)
       - Block & Message Attention Residuals (`120` calls/tok, zero rocBLAS)
       - TopKRouter & sink projections (`96` calls/tok)
       - Ring-buffer GQA + RelativePositionBias + Per-Head Sink decode attention (`48` calls/tok)
  3. Single-graph HIP/CUDA-Graph replay supporting `4K..32K+` context (zero `1024`-token cap,
     zero per-token KV cache `roll(-1)` copies).
  4. Official Thinking Machines / Unsloth settings (`temperature=1.0, top_p=1.0, top_k=0, min_p=0.0`),
     `--reasoning-effort`, Inkling reasoning parser, and automatic thinking-loop guard (`--loop-guard`
     + `--max-thinking-tokens`) to prevent Inkling-2's documented CoT repetition loops.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration, StaticCache
import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
PIPELINES_DIR = os.path.dirname(os.path.abspath(__file__))
if PIPELINES_DIR not in sys.path:
    sys.path.insert(0, PIPELINES_DIR)

from prime_quant import load_prime_safetensors
from inkling2_kernels import (
    attn_res_step_triton,
    dense_gemv_triton,
    dyn_short_conv1d_step_res_triton,
    inkling2_decode_attn_triton,
    message_gate_triton,
    router_topk_triton,
    short_conv1d_step_res_triton,
    unweighted_rmsnorm_triton,
)

# Special token IDs from Inkling-2-Mini tokenizer_config.json
TOK_MESSAGE_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010

_GRAPH_POS: List[Optional[torch.Tensor]] = [None]
_PREFILL_KV_LEN: List[Optional[int]] = [None]
_PATCHED = False


def parse_inkling_output(raw_text: str) -> Tuple[str, str]:
    """Splits raw Inkling-2 output into `(thinking, answer)` strings."""
    thinks = re.findall(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", raw_text, flags=re.DOTALL)
    answers = re.findall(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", raw_text, flags=re.DOTALL)
    thinking = "\n".join(t.strip() for t in thinks if t.strip())
    answer = "\n".join(a.strip() for a in answers if a.strip())
    if not thinking and not answer:
        cleaned = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
        return "", cleaned
    return thinking, answer


def _detect_token_loop(tokens: List[int], min_period: int = 12, max_period: int = 48, min_repeats: int = 3) -> bool:
    """Detects exact repeating token cycles of length `p in [min_period, max_period]` repeated `>= min_repeats` times."""
    n = len(tokens)
    for p in range(min_period, min(max_period, n // min_repeats) + 1):
        seg = tokens[n - p :]
        ok = True
        for r in range(2, min_repeats + 1):
            if tokens[n - r * p : n - (r - 1) * p] != seg:
                ok = False
                break
        if ok:
            return True
    return False


def install_inkling2_fast_ops() -> None:
    """Installs exact fused Triton + torch.compile Inkling-2 decode ops (graph-safe, zero drift)."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    torch._dynamo.config.recompile_limit = 64

    # 1. Static ShortConvolution (176 calls/tok) -> single Triton kernel during B=1,T=1 decode
    orig_short_conv_fwd = mik.Inkling2LoopShortConvolution.forward

    def fast_short_conv_fwd(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            hidden_states.is_cuda
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] == 1
            and conv_mask is None
            and cache is not None
            and self.conv_kernel_size == 4
            and self.conv1d.bias is None
        ):
            cli = self.layer_idx + cache_offset
            conv_state = cache.get_conv_state(cli, state_idx=self.conv_idx)
            if conv_state is not None and not cache.is_recording_past(cli):
                return short_conv1d_step_res_triton(hidden_states, conv_state, self.conv1d.weight.squeeze(1))
        return orig_short_conv_fwd(self, hidden_states, dynamic_input=dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

    mik.Inkling2LoopShortConvolution.forward = fast_short_conv_fwd

    # 2. Dynamic ShortConvolution (16 calls/tok) -> Triton GEMV + fused 4-tap conv kernel during B=1,T=1 decode
    orig_dyn_conv_fwd = mik.Inkling2LoopDynamicShortConvolution.forward

    def fast_dyn_conv_fwd(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            hidden_states.is_cuda
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] == 1
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and cache is not None
            and self.conv_kernel_size == 4
        ):
            cli = self.layer_idx + cache_offset
            conv_state = cache.get_conv_state(cli, state_idx=self.conv_idx)
            if conv_state is not None and not cache.is_recording_past(cli):
                return dyn_short_conv1d_step_res_triton(
                    hidden_states, dynamic_input, conv_state, self.static_weight, self.weight_proj.weight, self.num_heads
                )
        return orig_dyn_conv_fwd(self, hidden_states, dynamic_input, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

    mik.Inkling2LoopDynamicShortConvolution.forward = fast_dyn_conv_fwd

    # 3. Block & Message Attention Residuals (120 calls/tok) -> 2-kernel Triton (zero rocBLAS!)
    @torch.compile(dynamic=True)
    def _fused_attn_res_prefill(block_states_f: torch.Tensor, partial_f: torch.Tensor, query_f: torch.Tensor) -> torch.Tensor:
        stacked = torch.cat([block_states_f, partial_f.unsqueeze(-2)], dim=-2)
        normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
        scores = torch.einsum("qh,btsh->btqs", query_f, normed) * (stacked.shape[-1] ** -0.5)
        weights = torch.softmax(scores, dim=-1)
        return torch.einsum("btqs,btsh->btqh", weights, normed)

    def _run_attn_res_prefill(block_states: torch.Tensor, partial: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        T = int(partial.shape[1])
        if T <= 512:
            return _fused_attn_res_prefill(block_states.float(), partial.float(), q)
        out = torch.empty((int(partial.shape[0]), T, int(q.shape[0]), int(partial.shape[-1])), device=partial.device, dtype=torch.float32)
        for t0 in range(0, T, 512):
            t1 = min(t0 + 512, T)
            out[:, t0:t1] = _fused_attn_res_prefill(block_states[:, t0:t1].float(), partial[:, t0:t1].float(), q)
        return out

    def fast_block_attn_res_fwd(self, block_states, partial_block_states):
        if partial_block_states.is_cuda and partial_block_states.shape[0] == 1 and partial_block_states.shape[1] == 1 and block_states.shape[-2] >= 1:
            return attn_res_step_triton(block_states, partial_block_states, self.query).unbind(-2)
        q = self.query.float().view(-1, block_states.shape[-1])
        return _run_attn_res_prefill(block_states, partial_block_states, q).unbind(-2)

    def fast_msg_attn_res_fwd(self, block_states, partial_block_states, loop_layer_idx):
        q = self.query[loop_layer_idx]
        if partial_block_states.is_cuda and partial_block_states.shape[0] == 1 and partial_block_states.shape[1] == 1 and block_states.shape[-2] >= 1:
            return attn_res_step_triton(block_states, partial_block_states, q)
        return _run_attn_res_prefill(block_states, partial_block_states, q.float())

    mik.Inkling2LoopBlockAttentionResidual.forward = fast_block_attn_res_fwd
    mik.Inkling2LoopMessageAttentionResidual.forward = fast_msg_attn_res_fwd

    # 4. Looped Message Gate (96 calls/tok) -> 2-kernel Triton (bypasses slow rocBLAS M=1 fp32 mm!)
    @torch.compile(dynamic=True)
    def _fused_msg_gate_prefill(
        h: torch.Tensor, m: torch.Tensor, w_dn: torch.Tensor, w_fg: torch.Tensor, w_mg: torch.Tensor, eps: float
    ) -> torch.Tensor:
        hf, mf = h.float(), m.float()
        hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
        mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
        g = F.linear(torch.cat([hn, mn], dim=-1).to(w_dn.dtype), w_dn).float()
        fg = torch.tanh(F.linear(g, w_fg))
        mg = torch.tanh(F.linear(g, w_mg))
        return (1.0 - fg) * hf + mg * mf

    def fast_msg_gate_fwd(self, h, m):
        if h.is_cuda and h.shape[0] == 1 and h.shape[1] == 1:
            return message_gate_triton(h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.norm.eps)
        return _fused_msg_gate_prefill(h.contiguous(), m.contiguous(), self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.norm.eps)

    mik.Inkling2LoopMessageGate.forward = fast_msg_gate_fwd

    # 5. TopKRouter (48 calls/tok) -> Triton M=1 FP32 GEMV + fused sigmoid/topk/normalize
    @torch.compile(dynamic=True)
    def _fused_router_select(logits: torch.Tensor, bias: torch.Tensor, top_k: int, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = torch.sigmoid(logits)
        indices = torch.topk(scores + bias, top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * scale, indices

    orig_router_fwd = mik.Inkling2LoopTopKRouter.forward

    def fast_router_fwd(self, hidden_states: torch.Tensor):
        if hidden_states.is_cuda and hidden_states.numel() == self.hidden_dim:
            logits = dense_gemv_triton(hidden_states.view(-1), self.weight, out_dtype=torch.float32).unsqueeze(0)
            E = int(self.e_score_correction_bias.shape[-1])
            if (E & (E - 1)) == 0:
                weights, indices = router_topk_triton(logits, self.e_score_correction_bias, self.top_k, self.routed_scaling_factor)
            else:
                weights, indices = _fused_router_select(logits, self.e_score_correction_bias, self.top_k, self.routed_scaling_factor)
            return logits, weights, indices
        return orig_router_fwd(self, hidden_states)

    mik.Inkling2LoopTopKRouter.forward = fast_router_fwd

    # 6. Fused SoftcappedSwiGLU, RMSNorm, UnweightedRMSNorm, L2Clip, ScaledL2Clip, LogScaledL2Clip, GatedOutputProjection
    @torch.compile(dynamic=True)
    def _fused_softcap_swiglu(gate: torch.Tensor, up: torch.Tensor, g_cap: float, u_cap: float) -> torch.Tensor:
        dt = gate.dtype
        g, u = gate.float(), up.float()
        return (torch.tanh(g / g_cap) * g_cap * torch.sigmoid(g) * torch.tanh(u / u_cap) * u_cap).to(dt)

    mik.Inkling2LoopSoftcappedSwiGLU.forward = lambda self, gate, up: _fused_softcap_swiglu(
        gate, up, self.gate_softcap.softcap, self.up_softcap.softcap
    )

    @torch.compile(dynamic=True)
    def _fused_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        return (w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).to(dt)

    mik.Inkling2LoopRMSNorm.forward = lambda self, x: _fused_rmsnorm(x.contiguous(), self.weight, self.variance_epsilon)

    orig_unw_norm_fwd = mik.Inkling2LoopUnweightedRMSNorm.forward

    def fast_unw_rmsnorm_fwd(self, x: torch.Tensor) -> torch.Tensor:
        D = int(x.shape[-1])
        if x.is_cuda and D > 0 and (D & (D - 1)) == 0:
            return unweighted_rmsnorm_triton(x, self.eps)
        return orig_unw_norm_fwd(self, x)

    mik.Inkling2LoopUnweightedRMSNorm.forward = fast_unw_rmsnorm_fwd

    @torch.compile(dynamic=True)
    def _fused_l2_clip(x: torch.Tensor, thr: float) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
        return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(dt)

    mik.Inkling2LoopL2Clip.forward = lambda self, x: _fused_l2_clip(x.contiguous(), self.threshold)

    @torch.compile(dynamic=True)
    def _fused_scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, thr: float) -> torch.Tensor:
        dt = x.dtype
        xf = x.float() * scale.float()
        n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
        return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(dt)

    mik.Inkling2LoopScaledL2Clip.forward = lambda self, x, position_ids=None: _fused_scaled_l2_clip(
        x.contiguous(), self.scale, self.threshold
    )

    @torch.compile(dynamic=True)
    def _fused_log_scaled_l2_clip(
        x: torch.Tensor, scale: torch.Tensor, thr: float, pos: torch.Tensor, alpha: float, n_floor: float
    ) -> torch.Tensor:
        dt = x.dtype
        xf = x.float() * scale.float()
        n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
        xf = xf * (thr / (n + 1e-6)).clamp(max=1.0)
        ls = 1.0 + alpha * torch.log(((pos + 1).float() / n_floor).clamp(min=1.0))
        return (xf * ls[..., None, None]).to(dt)

    mik.Inkling2LoopLogScaledL2Clip.forward = lambda self, x, position_ids: _fused_log_scaled_l2_clip(
        x.contiguous(),
        self.scale,
        self.l2_clip.threshold,
        position_ids,
        self.log_scale.log_scaling_alpha,
        self.log_scale.log_scaling_n_floor,
    )

    @torch.compile(dynamic=True)
    def _fused_gate_mul(attn_out: torch.Tensor, gate_raw: torch.Tensor) -> torch.Tensor:
        return (attn_out.float() * torch.sigmoid(gate_raw.float())).to(attn_out.dtype)

    def fast_gated_o_proj(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        gated = _fused_gate_mul(attn_output, self.gate_proj(hidden_states))
        return self.linear(gated)

    mik.Inkling2LoopGatedOutputProjection.forward = fast_gated_o_proj

    # 7. Fused Triton GQA + RelPosBias + Per-Head Sink + Ring-Buffer Sliding/Full Decode Attention (48 calls/tok)
    orig_slide_fwd = mik.Inkling2LoopSlidingAttention.forward
    orig_full_fwd = mik.Inkling2LoopFullAttention.forward

    def _run_fused_decode_attn(self, hidden_states, key_hidden_states, value_hidden_states, conv_mask, cache, cache_offset, kwargs):
        pos_ids = kwargs["position_ids"]
        query_states = self.q_proj(hidden_states, pos_ids)
        key_states = self.k_proj(key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        value_states = self.v_proj(value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

        rpb = self.relative_position_bias
        rel_lin = rpb.linear(hidden_states) if not isinstance(rpb.linear, torch.nn.Linear) else dense_gemv_triton(
            hidden_states.view(-1), rpb.linear.weight, out_dtype=hidden_states.dtype
        ).view(1, 1, -1)
        rel_states = rpb.norm(rel_lin.view(1, 1, self.num_heads, -1), pos_ids)
        sinks = dense_gemv_triton(hidden_states.view(-1), self.sink_proj.weight, out_dtype=hidden_states.dtype)

        cache_layer = cache.layers[self.layer_idx + cache_offset]
        attn_out = inkling2_decode_attn_triton(
            query_states,
            key_states,
            value_states,
            cache_layer.keys,
            cache_layer.values,
            rel_states,
            rpb.proj,
            sinks,
            _GRAPH_POS[0][0],
            self.scaling,
            is_sliding=self.is_sliding,
            sliding_window=self.sliding_window if self.sliding_window is not None else 1024,
            rel_extent=self.rel_extent,
        )
        return self.o_proj(attn_out.reshape(1, 1, -1), hidden_states), None

    def _run_chunked_prefill_attn(
        self, hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance,
        conv_mask, cache, cache_offset, kwargs,
    ):
        """Exact chunked prefill attention over only valid `[:kv_valid]` KV slots (cuts 12K-ctx prefill VRAM by ~80x!)."""
        input_shape = hidden_states.shape[:-1]
        B, Q = int(input_shape[0]), int(input_shape[1])
        pos_ids = kwargs["position_ids"]
        query_states = self.q_proj(hidden_states, pos_ids)
        key_states = self.k_proj(key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        value_states = self.v_proj(value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx + cache_offset, kwargs=kwargs)

        kv_valid = min(int(key_states.shape[2]), int(_PREFILL_KV_LEN[0]))
        k_rep = mik.repeat_kv(key_states[:, :, :kv_valid, :], self.num_key_value_groups)
        v_rep = mik.repeat_kv(value_states[:, :, :kv_valid, :], self.num_key_value_groups)
        sinks_all = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        D = int(query_states.shape[-1])
        attn_out = torch.empty((B, Q, self.num_heads, D), device=query_states.device, dtype=query_states.dtype)

        Q_CHUNK = 128
        for q0 in range(0, Q, Q_CHUNK):
            q1 = min(q0 + Q_CHUNK, Q)
            rd_c = relative_distance[..., q0:q1, :kv_valid]
            pb_c = self.relative_position_bias(hidden_states[:, q0:q1, :], rd_c, pos_ids[:, q0:q1])
            aw = torch.matmul(query_states[:, :, q0:q1, :], k_rep.transpose(2, 3)) * self.scaling + pb_c
            if attention_mask is not None:
                aw = aw + attention_mask[:, :, q0:q1, :kv_valid]
            combined = torch.cat([aw, sinks_all[:, :, q0:q1, :]], dim=-1).float()
            probs = F.softmax(combined, dim=-1)[..., :-1].to(query_states.dtype)
            attn_out[:, q0:q1, :, :] = torch.matmul(probs, v_rep).transpose(1, 2)

        attn_out = attn_out.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_out, hidden_states), None

    def fast_slide_attn_fwd(
        self, hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None,
        key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs,
    ):
        kh = hidden_states if key_hidden_states is None else key_hidden_states
        vh = hidden_states if value_hidden_states is None else value_hidden_states
        if _GRAPH_POS[0] is not None and hidden_states.is_cuda and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1 and cache is not None:
            return _run_fused_decode_attn(self, hidden_states, kh, vh, conv_mask, cache, cache_offset, kwargs)
        if _PREFILL_KV_LEN[0] is not None and hidden_states.is_cuda and hidden_states.shape[1] > 1 and cache is not None:
            return _run_chunked_prefill_attn(
                self, hidden_states, kh, vh, attention_mask, relative_distance, conv_mask, cache, cache_offset, kwargs
            )
        return orig_slide_fwd(
            self, hidden_states, attention_mask, relative_distance, conv_mask=conv_mask, cache=cache,
            key_hidden_states=key_hidden_states, value_hidden_states=value_hidden_states, cache_offset=cache_offset, **kwargs,
        )

    def fast_full_attn_fwd(
        self, hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance,
        conv_mask=None, cache=None, cache_offset=0, **kwargs,
    ):
        if _GRAPH_POS[0] is not None and hidden_states.is_cuda and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1 and cache is not None:
            return _run_fused_decode_attn(self, hidden_states, key_hidden_states, value_hidden_states, conv_mask, cache, cache_offset, kwargs)
        if _PREFILL_KV_LEN[0] is not None and hidden_states.is_cuda and hidden_states.shape[1] > 1 and cache is not None:
            return _run_chunked_prefill_attn(
                self, hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance,
                conv_mask, cache, cache_offset, kwargs,
            )
        return orig_full_fwd(
            self, hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance,
            conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
        )

    mik.Inkling2LoopSlidingAttention.forward = fast_slide_attn_fwd
    mik.Inkling2LoopFullAttention.forward = fast_full_attn_fwd

    orig_get_rel = mik.get_relative_distance

    def graph_safe_get_rel(inputs_embeds, cache, is_sliding):
        if _GRAPH_POS[0] is not None and inputs_embeds.shape[1] == 1:
            return None
        return orig_get_rel(inputs_embeds, cache, is_sliding)

    mik.get_relative_distance = graph_safe_get_rel


class Inkling2GraphEngine:
    """
    Single-Graph HIP/CUDA-Graph decode engine for compressed `Inkling-2-Mini`.
    Supports arbitrary context lengths (`1K..32K+`) via exact ring-buffer sliding KV caches
    and implements official Thinking Machines / Unsloth sampling + anti-loop thinking guard.
    """

    def __init__(self, model: Inkling2LoopForConditionalGeneration, tokenizer, max_cache_len: int = 8192):
        self.model = model
        self.tokenizer = tokenizer
        self.max_cache_len = int(max_cache_len)
        self.sliding_window = int(model.config.text_config.sliding_window_size)
        self.eos_id = int(model.config.eos_token_id)
        self.device = "cuda"
        self._warmed = False
        self.last_stats: Dict[str, object] = {}

    @torch.no_grad()
    def _warmup_compile(self) -> None:
        if self._warmed:
            return
        sc = StaticCache(config=self.model.config.text_config, max_cache_len=min(self.max_cache_len, 1024))
        dummy = torch.tensor([[1, 2, 3, 4]], device=self.device, dtype=torch.long)
        out = self.model(input_ids=dummy, cache=sc, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1:].argmax(dim=-1)
        g_pos = torch.tensor([[4]], device=self.device, dtype=torch.long)
        _GRAPH_POS[0] = g_pos
        try:
            mask_none = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            for step in range(2):
                g_pos.fill_(4 + step)
                out = self.model(input_ids=nxt, attention_mask=mask_none, position_ids=g_pos, cache=sc, use_cache=True, logits_to_keep=1)
                nxt = out.logits[:, -1:].argmax(dim=-1)
        finally:
            _GRAPH_POS[0] = None
        del sc, out, nxt, g_pos
        torch.cuda.synchronize()
        self._warmed = True

    @torch.no_grad()
    def _sample_next(
        self,
        logits_1d: torch.Tensor,
        gen_ids: List[int],
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repeat_penalty: float,
        presence_penalty: float,
        generator: Optional[torch.Generator],
    ) -> int:
        if temperature <= 0.0 and repeat_penalty == 1.0 and presence_penalty == 0.0:
            return int(logits_1d.argmax().item())

        logits = logits_1d.float().clone()
        if (repeat_penalty != 1.0 or presence_penalty != 0.0) and gen_ids:
            uniq = torch.tensor(list(set(gen_ids)), device=logits.device, dtype=torch.long)
            vals = logits[uniq]
            if repeat_penalty != 1.0:
                vals = torch.where(vals > 0.0, vals / repeat_penalty, vals * repeat_penalty)
            if presence_penalty != 0.0:
                vals = vals - presence_penalty
            logits[uniq] = vals

        if temperature <= 0.0:
            return int(logits.argmax().item())

        logits = logits / float(temperature)
        probs = F.softmax(logits, dim=-1)

        if min_p > 0.0:
            p_max = probs.max()
            probs = probs.masked_fill(probs < min_p * p_max, 0.0)

        if top_k > 0 and top_k < probs.shape[-1]:
            tk_v, tk_i = torch.topk(probs, top_k)
            probs = torch.zeros_like(probs).scatter_(0, tk_i, tk_v)

        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cm = torch.cumsum(sp, dim=-1)
            sp = sp.masked_fill(cm - sp > top_p, 0.0)
            s_sum = sp.sum()
            if float(s_sum.item()) > 0.0:
                return int(si[torch.multinomial(sp / s_sum, 1, generator=generator)].item())

        p_sum = probs.sum()
        if float(p_sum.item()) <= 0.0:
            return int(logits.argmax().item())
        return int(torch.multinomial(probs / p_sum, 1, generator=generator).item())

    @torch.no_grad()
    def generate(
        self,
        prompt: str | List[Dict[str, str]],
        max_new_tokens: int = 4096,
        reasoning_effort: str = "low",
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        max_thinking_tokens: int = 0,
        min_answer_tokens: int = 0,
        loop_guard: bool = True,
        seed: Optional[int] = None,
    ) -> Tuple[str, int, float, float]:
        """
        Generates response via single-graph HIP/CUDA-Graph replay.
        Defaults match official Thinking Machines / Unsloth settings (`temp=1.0, top_p=1.0, top_k=0, min_p=0.0`).
        Populates `self.last_stats` with `finish_reason` (`"stop"`, `"length"`, `"cache_full"`, `"answer_loop"`),
        `thinking_tokens`, `answer_tokens`, `thinking_capped`, and `loop_broken`.
        Returns `(raw_text, n_tokens, decode_tok_s, prefill_ms)`.
        """
        self._warmup_compile()
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        eff_arg: str | float = reasoning_effort
        try:
            if reasoning_effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                eff_arg = float(reasoning_effort)
        except Exception:
            eff_arg = reasoning_effort

        inp = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=eff_arg,
            return_dict=True,
            return_tensors="pt",
        )
        input_ids = inp["input_ids"].to(self.device)
        prompt_len = int(input_ids.shape[1])
        cache_room = self.max_cache_len - prompt_len - 1
        budget = min(int(max_new_tokens), cache_room)
        if budget <= 1:
            raise ValueError(f"Prompt ({prompt_len} tokens) exceeds max_cache_len={self.max_cache_len}")

        eff_max_think = int(max_thinking_tokens)
        if min_answer_tokens > 0 and budget > int(min_answer_tokens) + 64:
            max_allowed_think = budget - int(min_answer_tokens)
            eff_max_think = max_allowed_think if eff_max_think <= 0 else min(eff_max_think, max_allowed_think)

        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        sc = StaticCache(config=self.model.config.text_config, max_cache_len=self.max_cache_len)
        torch.cuda.synchronize()
        t_pre = time.time()
        _PREFILL_KV_LEN[0] = prompt_len
        try:
            out = self.model(input_ids=input_ids, cache=sc, use_cache=True, logits_to_keep=1)
        finally:
            _PREFILL_KV_LEN[0] = None
        # If prompt_len > sliding_window, align sliding layers into ring-buffer layout slot(t) = t & (W - 1)
        if prompt_len > self.sliding_window:
            shift = prompt_len & (self.sliding_window - 1)
            if shift != 0:
                for layer in sc.layers:
                    if getattr(layer, "is_sliding", False) and layer.keys is not None:
                        layer.keys.copy_(layer.keys.roll(shift, dims=-2))
                        layer.values.copy_(layer.values.roll(shift, dims=-2))
        torch.cuda.synchronize()
        prefill_ms = (time.time() - t_pre) * 1000.0

        tok0 = self._sample_next(out.logits[0, -1], [], temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, gen)
        gen_ids = [tok0]
        if tok0 == self.eos_id:
            self.last_stats = {
                "finish_reason": "stop",
                "prompt_tokens": prompt_len,
                "total_tokens": 1,
                "thinking_tokens": 0,
                "answer_tokens": 0,
                "thinking_capped": False,
                "loop_broken": False,
                "budget": budget,
                "max_cache_len": self.max_cache_len,
            }
            return self.tokenizer.decode(gen_ids, skip_special_tokens=False), 1, 0.0, prefill_ms

        in_thinking = tok0 == TOK_CONTENT_THINKING
        in_answer = tok0 == TOK_CONTENT_TEXT
        think_tokens: List[int] = []
        answer_tokens: List[int] = []
        total_think_tokens = 0
        completed_answer_blocks = 0
        thinking_closed_by_guard = False
        thinking_capped = False
        loop_broken = False
        grace_left = -1
        forced_queue: List[int] = []
        finish_reason = "cache_full" if cache_room <= int(max_new_tokens) else "length"

        cur_pos = prompt_len
        g_inp = torch.tensor([[tok0]], device=self.device, dtype=torch.long)
        g_pos_ids = torch.tensor([[cur_pos]], device=self.device, dtype=torch.long)
        _GRAPH_POS[0] = g_pos_ids

        g: Optional[torch.cuda.CUDAGraph] = torch.cuda.CUDAGraph()
        try:
            mask_none = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
            with torch.cuda.graph(g):
                g_logits = self.model(
                    input_ids=g_inp,
                    attention_mask=mask_none,
                    position_ids=g_pos_ids,
                    cache=sc,
                    use_cache=True,
                    logits_to_keep=1,
                ).logits[:, -1:]

            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(1, budget):
                g_pos_ids.fill_(cur_pos)
                g.replay()
                if forced_queue:
                    nxt = forced_queue.pop(0)
                else:
                    nxt = self._sample_next(
                        g_logits[0, 0], gen_ids, temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, gen
                    )
                gen_ids.append(nxt)
                if nxt == self.eos_id:
                    finish_reason = "stop"
                    break

                if nxt == TOK_CONTENT_THINKING:
                    in_answer = False
                    if thinking_closed_by_guard or (eff_max_think > 0 and total_think_tokens >= eff_max_think):
                        if completed_answer_blocks > 0:
                            # Already emitted a complete <|content_text|>...<|end_message|> answer;
                            # stop cleanly rather than forcing a duplicate rewrite pass.
                            gen_ids.pop()  # drop stray <|content_thinking|>
                            if gen_ids and gen_ids[-1] == TOK_MESSAGE_MODEL:
                                gen_ids.pop()
                            finish_reason = "stop"
                            break
                        # Prevent reopening a second thinking spiral before any answer is emitted.
                        in_thinking = False
                        forced_queue = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
                    else:
                        in_thinking = True
                        think_tokens.clear()
                        grace_left = -1
                elif nxt == TOK_CONTENT_TEXT:
                    in_thinking = False
                    in_answer = True
                    grace_left = -1
                elif nxt == TOK_END_MESSAGE:
                    if in_answer and answer_tokens:
                        completed_answer_blocks += 1
                    in_thinking = False
                    in_answer = False
                    grace_left = -1
                elif in_thinking:
                    think_tokens.append(nxt)
                    total_think_tokens += 1
                    hit_loop = loop_guard and len(think_tokens) >= 48 and _detect_token_loop(think_tokens)
                    if hit_loop:
                        in_thinking = False
                        thinking_closed_by_guard = True
                        loop_broken = True
                        grace_left = -1
                        forced_queue = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
                    elif eff_max_think > 0 and total_think_tokens >= eff_max_think:
                        if grace_left < 0:
                            grace_left = 32
                        tok_piece = self.tokenizer.decode([nxt], skip_special_tokens=False)
                        at_boundary = any(ch in tok_piece for ch in ("\n", ".", "!", "?"))
                        if at_boundary or grace_left == 0:
                            in_thinking = False
                            thinking_closed_by_guard = True
                            thinking_capped = True
                            grace_left = -1
                            forced_queue = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
                        else:
                            grace_left -= 1
                elif in_answer:
                    answer_tokens.append(nxt)
                    if loop_guard and len(answer_tokens) >= 160 and _detect_token_loop(answer_tokens, min_period=24, max_period=64, min_repeats=5):
                        loop_broken = True
                        finish_reason = "answer_loop"
                        break

                g_inp.fill_(nxt)
                cur_pos += 1
            torch.cuda.synchronize()
            dt = time.time() - t0
            n_dec = max(1, len(gen_ids) - 1)
            tok_s = n_dec / max(dt, 1e-6)
        finally:
            _GRAPH_POS[0] = None
            if g is not None:
                g.reset()
                del g
            del sc
            gc.collect()
            torch.cuda.synchronize()

        self.last_stats = {
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_len,
            "total_tokens": len(gen_ids),
            "thinking_tokens": total_think_tokens,
            "answer_tokens": len(answer_tokens),
            "thinking_capped": thinking_capped,
            "loop_broken": loop_broken,
            "budget": budget,
            "max_cache_len": self.max_cache_len,
        }
        return self.tokenizer.decode(gen_ids, skip_special_tokens=False), len(gen_ids), tok_s, prefill_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Ultra-fast HIP/CUDA-Graph inference for PRIME-Quant Inkling-2-Mini")
    ap.add_argument("--src-model", type=str, default="/data/prime_quant_models/Inkling-2-Mini")
    ap.add_argument("--checkpoint", type=str, default="/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors")
    ap.add_argument("--max-cache-len", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", type=str, default="low", help="none|minimal|low|medium|high|xhigh|max or float [0.0, 0.99]")
    ap.add_argument("--temperature", type=float, default=1.0, help="Official Inkling-2 default: 1.0 (avoid <0.6 to prevent reasoning loops)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Official Inkling-2 default: 1.0")
    ap.add_argument("--top-k", type=int, default=0, help="Official Inkling-2 default: 0 (disabled)")
    ap.add_argument("--min-p", type=float, default=0.0, help="Official Inkling-2 default: 0.0")
    ap.add_argument("--repeat-penalty", type=float, default=1.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--max-thinking-tokens", type=int, default=0, help="Hard cap on thinking block tokens (0 = unlimited)")
    ap.add_argument("--min-answer-tokens", type=int, default=0, help="Guarantee at least N answer tokens by capping thinking if needed")
    ap.add_argument("--no-loop-guard", action="store_true", help="Disable automatic CoT/answer repetition-loop breaker")
    ap.add_argument("--greedy", action="store_true", help="Override temperature=0.0 for deterministic greedy decoding")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--raw", action="store_true", help="Print raw Inkling-2 tokens instead of parsed thinking/answer")
    ap.add_argument("--interactive", action="store_true", help="Launch multi-turn interactive terminal chat")
    ap.add_argument("--prompt", type=str, action="append", default=None, help="Prompt(s) to run (repeatable)")
    args = ap.parse_args()

    temp = 0.0 if args.greedy else args.temperature
    install_inkling2_fast_ops()

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.src_model)
    cfg = AutoConfig.from_pretrained(args.src_model)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    stats = load_prime_safetensors(model, args.checkpoint, device="cuda", compute_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    print(
        f"[loaded] {os.path.basename(args.checkpoint)} in {time.time() - t0:.2f}s | "
        f"VRAM={stats['resident_vram_mb'] / 1e3:.3f} GB | 2-bit={stats['modules_2bit']} | 4-bit={stats['modules_4bit']} | "
        f"ctx={args.max_cache_len} | temp={temp} top_p={args.top_p} effort={args.reasoning_effort}",
        flush=True,
    )

    engine = Inkling2GraphEngine(model, tokenizer, max_cache_len=args.max_cache_len)

    if args.interactive:
        history: List[Dict[str, str]] = []
        print("Interactive Inkling-2-Mini chat (type 'exit' or '/reset' to clear history).", flush=True)
        while True:
            try:
                user_msg = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_msg or user_msg.lower() in ("exit", "quit"):
                break
            if user_msg == "/reset":
                history.clear()
                print("[history cleared]")
                continue
            history.append({"role": "user", "content": user_msg})
            raw, n_tok, tok_s, pre_ms = engine.generate(
                history,
                max_new_tokens=args.max_new_tokens,
                reasoning_effort=args.reasoning_effort,
                temperature=temp,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=args.min_p,
                repeat_penalty=args.repeat_penalty,
                presence_penalty=args.presence_penalty,
                max_thinking_tokens=args.max_thinking_tokens,
                min_answer_tokens=args.min_answer_tokens,
                loop_guard=not args.no_loop_guard,
                seed=args.seed,
            )
            thinking, answer = parse_inkling_output(raw)
            history.append({"role": "assistant", "content": answer})
            fr = engine.last_stats.get("finish_reason", "unknown")
            warn = f" | finish={fr}" if fr != "stop" else ""
            if args.raw:
                print(f"\n[{n_tok} toks @ {tok_s:.2f} tok/s | prefill {pre_ms:.0f} ms{warn}]\n{raw}", flush=True)
            else:
                if thinking:
                    print(f"\n[Thinking]\n{thinking}\n", flush=True)
                print(f"[Assistant | {n_tok} toks @ {tok_s:.2f} tok/s | prefill {pre_ms:.0f} ms{warn}]\n{answer}", flush=True)
        return

    prompts = args.prompt or [
        "Write a concise, bug-free Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` with edge-case handling and a quick doctest.",
        "Find and fix the subtle infinite-loop / boundary bug in this Python binary search and show the exact failing input:\n```python\ndef first_ge(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi + 1) // 2\n        if arr[mid] >= target:\n            hi = mid\n        else:\n            lo = mid + 1\n    return lo\n```",
    ]
    for i, pr in enumerate(prompts):
        raw, n_tok, tok_s, pre_ms = engine.generate(
            pr,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.reasoning_effort,
            temperature=temp,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            repeat_penalty=args.repeat_penalty,
            presence_penalty=args.presence_penalty,
            max_thinking_tokens=args.max_thinking_tokens,
            min_answer_tokens=args.min_answer_tokens,
            loop_guard=not args.no_loop_guard,
            seed=args.seed,
        )
        fr = engine.last_stats.get("finish_reason", "unknown")
        warn = f" | finish={fr}" if fr != "stop" else ""
        print(
            f"\n{'=' * 78}\n[Prompt {i + 1}] prefill={pre_ms:.1f} ms | generated={n_tok} toks @ {tok_s:.2f} tok/s{warn}\n{'=' * 78}",
            flush=True,
        )
        if args.raw:
            print(raw, flush=True)
        else:
            thinking, answer = parse_inkling_output(raw)
            if thinking:
                print(f"[Thinking]\n{thinking}\n", flush=True)
            print(f"[Answer]\n{answer}", flush=True)


if __name__ == "__main__":
    main()
