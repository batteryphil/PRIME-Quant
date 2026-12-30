#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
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
from prime_quant.hip_rdna4 import get_hip_rdna4_ext
from prime_quant.live_runtime import (
    PrimeLiveModule,
    PrimeLiveMoEExperts,
    _gemv_moe_gu_act_fast,
    _gemv_p4_g32_gated_fast,
    _gemv_p4_g32_kv_batched_fast,
    _gemv_prime_g32_fast,
)
from inkling2_kernels import (
    attn_res_1launch_triton,
    attn_res_step_triton,
    csa_select_topk_tiles_gpu,
    dense_gemv_triton,
    dyn_short_conv1d_step_res_triton,
    inkling2_decode_attn_gqa_splitkv_triton,
    inkling2_decode_attn_triton,
    inkling2_qkv_prep_full_triton,
    inkling2_qkv_prep_sliding_triton,
    message_gate_qkv_batched_triton,
    message_gate_triton,
    moe_reduce_conv_res_bf16_triton,
    rmsnorm_to_bf16_triton,
    router_gemv_topk_triton,
    router_topk_triton,
    short_conv1d_res_add_fp32_triton,
    short_conv1d_step_res_triton,
    unweighted_rmsnorm_triton,
)
from speculative_inkling2 import (
    PromptLookupDrafter,
    VerifyScratchBuffers,
    commit_verify_buffers_gpu,
    fast_model_verify_t5,
    verify_speculative_logits,
)
from vault_inkling_cache import VaultInklingCache
from inkling_grad_utils import capture_original_inkling_ops, run_text_model_with_grafts

# Special token IDs from Inkling-2-Mini tokenizer_config.json
TOK_MESSAGE_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010
TOK_CONTENT_INVOKE_TOOL_JSON = 200049

_GRAPH_POS: List[Optional[torch.Tensor]] = [None]
_LAST_FAST_DECODE_FN: List[Optional[Any]] = [None]
_LAST_H_FINAL_BUF: List[Optional[torch.Tensor]] = [None]
_PREFILL_KV_LEN: List[Optional[int]] = [None]
_VAULT_PREFILL_MODE: List[bool] = [False]
_USE_HIP_T1: List[bool] = [True]
_PATCHED = False


def fuse_inkling2_model_weights(model: Inkling2LoopForConditionalGeneration) -> None:
    """
    Zero-extra-VRAM weight packing for hyper-fused single-launch decode GEMVs:
      1. Sliding layers: packs `[Q(3072), O_gate(3072), Rel(384), K(1024), V(1024)]` into ONE
         contiguous `[8576, 2304]` `P4_G32` matrix (409 GB/s!) and slices views back to submodules.
      2. Full layers: packs `[Q(3072), O_gate(3072), Rel(384)]` into ONE `[6528, 2304]` `P4_G32` matrix.
      3. Loop layers (`6..17`): packs `[q, k, v]` MessageGate weights into contiguous `[3, ...]` tensors
         for 3-in-1 batched execution (3 launches instead of 9!), plus bit-exact BF16 copies (`0.0` diff,
         `2x` less GDDR6 traffic on decode & verify).
      4. Pre-materializes contiguous 2D `[C, 4]` static conv weights, `[32, H]` dyn_conv `weight_proj`,
         `[3, H]` full-layer norm weights, and bit-exact BF16 router weights for `T = 5` verify.
    """
    if getattr(model, "_prime_weights_fused", False):
        return
    layers = model.model.language_model.layers
    for layer in layers:
        attn = layer.self_attn
        q_m = attn.q_proj.linear
        k_m = attn.k_proj.linear
        v_m = attn.v_proj.linear
        og_m = attn.o_proj.gate_proj
        rp_m = attn.relative_position_bias.linear

        def _is_p4_nobias(m):
            return (
                isinstance(m, PrimeLiveModule)
                and m.op_kind == "linear"
                and m.fmt == "p4_0"
                and m.group_size == 32
                and m.bias is None
                and not m.tap_perm
                and m.q_pack.is_cuda
            )

        # Pack 5-in-1 (sliding) or 3-in-1 (full) P4_G32 attention projections with ZERO extra VRAM
        if attn.is_sliding and all(_is_p4_nobias(m) for m in (q_m, og_m, rp_m, k_m, v_m)):
            mods = (q_m, og_m, rp_m, k_m, v_m)
            qp_cat = torch.cat([m.q_pack for m in mods], dim=0).contiguous()
            df_cat = torch.cat([m.d_f16 for m in mods], dim=0).contiguous()
            off = 0
            for m in mods:
                r = m.rows
                m.q_pack = qp_cat[off : off + r]
                m.d_f16 = df_cat[off : off + r]
                off += r
            attn._fused_5_qp = qp_cat
            attn._fused_5_df = df_cat
            attn._fused_5_rows = int(qp_cat.shape[0])
            attn._fused_3_qp = qp_cat[: q_m.rows + og_m.rows + rp_m.rows]
            attn._fused_3_df = df_cat[: q_m.rows + og_m.rows + rp_m.rows]
            attn._fused_3_rows = int(q_m.rows + og_m.rows + rp_m.rows)
            attn._fused_cols = int(q_m.cols)
            attn._fused_pcols = int(q_m.pcols)
        elif all(_is_p4_nobias(m) for m in (q_m, og_m, rp_m)):
            mods = (q_m, og_m, rp_m)
            qp_cat = torch.cat([m.q_pack for m in mods], dim=0).contiguous()
            df_cat = torch.cat([m.d_f16 for m in mods], dim=0).contiguous()
            off = 0
            for m in mods:
                r = m.rows
                m.q_pack = qp_cat[off : off + r]
                m.d_f16 = df_cat[off : off + r]
                off += r
            attn._fused_5_qp = None
            attn._fused_3_qp = qp_cat
            attn._fused_3_df = df_cat
            attn._fused_3_rows = int(qp_cat.shape[0])
            attn._fused_cols = int(q_m.cols)
            attn._fused_pcols = int(q_m.pcols)
        else:
            attn._fused_5_qp = None
            attn._fused_3_qp = None

        # Pre-contiguous static/dynamic conv weights & scale tensors
        if hasattr(attn.k_proj.sconv, "conv1d"):
            attn.k_proj.sconv._w2d = attn.k_proj.sconv.conv1d.weight.squeeze(1).contiguous()
        if hasattr(attn.v_proj.sconv, "conv1d"):
            attn.v_proj.sconv._w2d = attn.v_proj.sconv.conv1d.weight.squeeze(1).contiguous()
        if hasattr(attn.k_proj.sconv, "weight_proj"):
            attn.k_proj.sconv._wp_c = attn.k_proj.sconv.weight_proj.weight.contiguous()
        if hasattr(attn.v_proj.sconv, "weight_proj"):
            attn.v_proj.sconv._wp_c = attn.v_proj.sconv.weight_proj.weight.contiguous()
        if hasattr(layer, "post_attention_convolution"):
            layer.post_attention_convolution._w2d = layer.post_attention_convolution.conv1d.weight.squeeze(1).contiguous()
        if hasattr(layer, "post_mlp_convolution"):
            layer.post_mlp_convolution._w2d = layer.post_mlp_convolution.conv1d.weight.squeeze(1).contiguous()
        attn.q_proj.norm._scale_c = attn.q_proj.norm.scale.contiguous()
        attn.relative_position_bias.norm._scale_c = attn.relative_position_bias.norm.scale.contiguous()
        attn.relative_position_bias._proj_c = attn.relative_position_bias.proj.contiguous()
        attn.sink_proj._w_c = attn.sink_proj.weight.contiguous()

        # Pack 3-in-1 QKV MessageGate weights + bit-exact BF16 fast-decode views (base checkpoint is BF16!)
        if hasattr(layer, "q_message_gate"):
            mgs = (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate)
            wdn = torch.stack([g.down_proj.weight.data for g in mgs], dim=0).contiguous()
            wfg = torch.stack([g.forget_gate_proj.weight.data for g in mgs], dim=0).contiguous()
            wmg = torch.stack([g.message_gate_proj.weight.data for g in mgs], dim=0).contiguous()
            for idx, g in enumerate(mgs):
                g.down_proj.weight.data = wdn[idx]
                g.forget_gate_proj.weight.data = wfg[idx]
                g.message_gate_proj.weight.data = wmg[idx]
            layer._mg_wdn_3 = wdn
            layer._mg_wfg_3 = wfg
            layer._mg_wmg_3 = wmg
            layer._mg_wfg_3_bf16 = wfg.to(torch.bfloat16).contiguous()
            layer._mg_wmg_3_bf16 = wmg.to(torch.bfloat16).contiguous()
        if hasattr(layer, "mlp_message_gate"):
            mg_m = layer.mlp_message_gate
            layer._mlp_mg_wfg_bf16 = mg_m.forget_gate_proj.weight.data.to(torch.bfloat16).contiguous()
            layer._mlp_mg_wmg_bf16 = mg_m.message_gate_proj.weight.data.to(torch.bfloat16).contiguous()
            layer._mlp_mg_wdn_1 = mg_m.down_proj.weight.data.unsqueeze(0).contiguous()
            layer._mlp_mg_wfg_1_bf16 = layer._mlp_mg_wfg_bf16.unsqueeze(0).contiguous()
            layer._mlp_mg_wmg_1_bf16 = layer._mlp_mg_wmg_bf16.unsqueeze(0).contiguous()

        # Bit-exact BF16 copy of MoE router weights for batched T=5 verify (keeps .weight FP32 for HF prefill)
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate") and hasattr(layer.mlp.gate, "weight"):
            layer.mlp.gate._w_bf16 = layer.mlp.gate.weight.data.to(torch.bfloat16).contiguous()

        # Pack 3-in-1 full-layer RMSNorm weights
        if hasattr(layer, "q_input_layernorm"):
            ln3 = torch.stack(
                [layer.q_input_layernorm.weight.data, layer.k_input_layernorm.weight.data, layer.v_input_layernorm.weight.data],
                dim=0,
            ).contiguous()
            layer.q_input_layernorm.weight.data = ln3[0]
            layer.k_input_layernorm.weight.data = ln3[1]
            layer.v_input_layernorm.weight.data = ln3[2]
            layer._qkv_ln_w_3 = ln3

    model._prime_weights_fused = True
    torch.cuda.empty_cache()


def parse_inkling_response(raw_text: str) -> Tuple[str, str, List[Dict[str, object]]]:
    """Splits raw Inkling-2 output into `(thinking, answer, openai_tool_calls)` matching `response_template`."""
    import json as _json
    import uuid as _uuid

    end_pat = r"(?=<\|(?:end_message|content_model_end_sampling|content_[a-z_]+)\|>|$)"
    thinks = re.findall(rf"<\|content_thinking\|>(.*?){end_pat}", raw_text, flags=re.DOTALL)
    answers = re.findall(
        rf"<\|content_(?:text|tool_error|invoke_tool_text)\|>(.*?){end_pat}",
        raw_text,
        flags=re.DOTALL,
    )
    tool_raws = re.findall(
        rf"<\|content_invoke_tool_json\|>(.*?){end_pat}",
        raw_text,
        flags=re.DOTALL,
    )
    thinking = "\n".join(t.strip() for t in thinks if t.strip())
    answer = "\n".join(a.strip() for a in answers if a.strip())

    tool_calls: List[Dict[str, object]] = []
    for raw_tc in tool_raws:
        s = raw_tc.strip()
        if not s:
            continue
        try:
            obj = _json.loads(s)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name", "")).strip()
        if not name:
            continue
        args = obj.get("args", obj.get("arguments", {}))
        if isinstance(args, str):
            args_str = args
        else:
            args_str = _json.dumps(args if args is not None else {}, ensure_ascii=False)
        tool_calls.append(
            {
                "id": f"call_{_uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )

    if not thinking and not answer and not tool_calls:
        cleaned = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
        return "", cleaned, []
    return thinking, answer, tool_calls


def parse_inkling_output(raw_text: str) -> Tuple[str, str]:
    """Splits raw Inkling-2 output into `(thinking, answer)` strings."""
    thinking, answer, _ = parse_inkling_response(raw_text)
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
    capture_original_inkling_ops()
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

    def _run_vault_chunk_attn(
        self, hidden_states, key_hidden_states, value_hidden_states, conv_mask, cache: VaultInklingCache, cache_offset, kwargs,
    ):
        """Exact O(1)-VRAM chunked prefill attention for `VaultInklingCache` (40 sliding ring + 8 VAULT global banks)."""
        input_shape = hidden_states.shape[:-1]
        B, Q = int(input_shape[0]), int(input_shape[1])
        cli = self.layer_idx + cache_offset
        pos_ids = kwargs["position_ids"]
        query_states = self.q_proj(hidden_states, pos_ids)
        key_states = self.k_proj(key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        value_states = self.v_proj(value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

        if self.is_sliding:
            k_ctx, v_ctx, kv_pos = cache.update_sliding_chunk(cli, key_states, value_states)
        else:
            k_ctx, v_ctx, kv_pos = cache.update_global_chunk(cli, key_states, value_states)

        k_rep = mik.repeat_kv(k_ctx, self.num_key_value_groups)
        v_rep = mik.repeat_kv(v_ctx, self.num_key_value_groups)
        sinks_all = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        D = int(query_states.shape[-1])
        attn_out = torch.empty((B, Q, self.num_heads, D), device=query_states.device, dtype=query_states.dtype)

        track_sal = (not self.is_sliding) and (cli == cache.last_global_cli)
        sal_accum = torch.zeros((Q,), device=query_states.device, dtype=torch.float32) if track_sal else None
        q_pos_1d = pos_ids[0].to(torch.long)

        Q_CHUNK = 128
        nv_prior = int(cache.n_valid_global)
        apply_vb = (not self.is_sliding) and cache.has_vault_bias and nv_prior > 0
        for q0 in range(0, Q, Q_CHUNK):
            q1 = min(q0 + Q_CHUNK, Q)
            rd_c = q_pos_1d[q0:q1, None] - kv_pos[None, :]
            pb_c = self.relative_position_bias(hidden_states[:, q0:q1, :], rd_c, pos_ids[:, q0:q1])
            aw = torch.matmul(query_states[:, :, q0:q1, :], k_rep.transpose(2, 3)) * self.scaling + pb_c
            if apply_vb:
                aw[:, 0::3, :, :nv_prior] = aw[:, 0::3, :, :nv_prior] + cache.vault_bias_gpu[:nv_prior].to(aw.dtype)
            if self.is_sliding:
                invalid = (rd_c < 0) | (rd_c >= self.sliding_window)
            else:
                invalid = rd_c < 0
            aw = aw.masked_fill(invalid[None, None, :, :], -1.0e9)
            combined = torch.cat([aw, sinks_all[:, :, q0:q1, :]], dim=-1).float()
            probs = F.softmax(combined, dim=-1)[..., :-1]
            if track_sal:
                sal_accum += probs[..., -Q:].sum(dim=(0, 1, 2))
            attn_out[:, q0:q1, :, :] = torch.matmul(probs.to(query_states.dtype), v_rep).transpose(1, 2)

        if track_sal and sal_accum is not None:
            cache.record_chunk_attn_salience(cli, sal_accum / max(Q * self.num_heads, 1))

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
        if _VAULT_PREFILL_MODE[0] and isinstance(cache, VaultInklingCache) and hidden_states.is_cuda:
            return _run_vault_chunk_attn(self, hidden_states, kh, vh, conv_mask, cache, cache_offset, kwargs)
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
        if _VAULT_PREFILL_MODE[0] and isinstance(cache, VaultInklingCache) and hidden_states.is_cuda:
            return _run_vault_chunk_attn(self, hidden_states, key_hidden_states, value_hidden_states, conv_mask, cache, cache_offset, kwargs)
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
        if (_GRAPH_POS[0] is not None and inputs_embeds.shape[1] == 1) or _VAULT_PREFILL_MODE[0]:
            return None
        return orig_get_rel(inputs_embeds, cache, is_sliding)

    mik.get_relative_distance = graph_safe_get_rel

    # 8. Hyper-Fused v2.5 Decode Path (~760 kernels/tok vs 1,708 baseline; zero aten::cat, zero sink/dyn_conv GEMVs!)
    def _fast_decoder_layer_decode(self, hidden_states, bs_buf, s_cur, messages, cache, cache_offset):
        attn = self.self_attn
        if getattr(attn, "_fused_3_qp", None) is None:
            return None
        cli = attn.layer_idx + cache_offset
        k_st = cache.get_conv_state(cli, state_idx=0)
        v_st = cache.get_conv_state(cli, state_idx=1)
        c2_st = cache.get_conv_state(cli, state_idx=2)
        c3_st = cache.get_conv_state(cli, state_idx=3)
        if k_st is None or v_st is None or c2_st is None or c3_st is None:
            return None
        o_lin = attn.o_proj.linear
        if not (isinstance(o_lin, PrimeLiveModule) and o_lin.fmt in ("p4_0", "p2_0") and o_lin.bias is None and o_lin.group_size == 32):
            return None
        if not isinstance(self.mlp.experts, PrimeLiveMoEExperts):
            return None

        cur_pos = _GRAPH_POS[0][0]
        block_residual = hidden_states
        is_slide = attn.is_sliding
        q_rows = attn.num_heads * attn.head_dim          # 3072
        og_rows = q_rows                                 # 3072
        rp_rows = attn.num_heads * 16                    # 384
        kv_rows = attn.num_key_value_heads * attn.head_dim  # 1024
        m4 = messages.view(4, -1) if messages is not None else None

        hip_ext = get_hip_rdna4_ext() if _USE_HIP_T1[0] else None

        # ---- 1. Pre-Attention 1-Launch AttnRes (+ fused RMSNorm->BF16 when no MessageGate!) + Fused QKV GEMVs ----
        if is_slide:
            if m4 is None:
                if self.attention_input is not None:
                    # Single-launch fused AttnRes + input_layernorm -> BF16 (`1` kernel instead of `3`!)
                    qkv_h = attn_res_1launch_triton(
                        bs_buf, hidden_states, self.attention_input.query, s_cur,
                        ln_w=self.input_layernorm.weight, eps_ln=self.input_layernorm.variance_epsilon, shared_ln_w=True,
                    )[0]
                else:
                    qkv_h = rmsnorm_to_bf16_triton(
                        hidden_states.view(1, -1), self.input_layernorm.weight, self.input_layernorm.variance_epsilon, shared_w=True
                    )[0]
                if attn._fused_5_qp is not None:
                    all5 = _gemv_prime_g32_fast(
                        qkv_h, attn._fused_5_qp, attn._fused_5_df, None, "p4_0",
                        attn._fused_5_rows, attn._fused_cols, attn._fused_pcols,
                    )
                    q_raw = all5[:q_rows]
                    o_gate = all5[q_rows : q_rows + og_rows]
                    rel_raw = all5[q_rows + og_rows : q_rows + og_rows + rp_rows]
                    k_raw = all5[q_rows + og_rows + rp_rows : q_rows + og_rows + rp_rows + kv_rows]
                    v_raw = all5[q_rows + og_rows + rp_rows + kv_rows :]
                else:
                    all3 = _gemv_prime_g32_fast(
                        qkv_h, attn._fused_3_qp, attn._fused_3_df, None, "p4_0",
                        attn._fused_3_rows, attn._fused_cols, attn._fused_pcols,
                    )
                    q_raw, o_gate, rel_raw = all3[:q_rows], all3[q_rows : q_rows + og_rows], all3[q_rows + og_rows :]
                    k_raw = attn.k_proj.linear(qkv_h)
                    v_raw = attn.v_proj.linear(qkv_h)
                q_h = qkv_h
            else:
                # Loop pass 2/3 sliding: 1-launch AttnRes -> 2-launch QKV MessageGate+RMSNorm -> QKV GEMVs
                h_ar = attn_res_1launch_triton(bs_buf, hidden_states, self.attention_input.query, s_cur, ln_w=None)
                qkv_bf16 = message_gate_qkv_batched_triton(
                    h_ar, m4[:3], self._mg_wdn_3,
                    getattr(self, "_mg_wfg_3_bf16", self._mg_wfg_3),
                    getattr(self, "_mg_wmg_3_bf16", self._mg_wmg_3),
                    self.input_layernorm.weight, self.q_message_gate.norm.eps, self.input_layernorm.variance_epsilon,
                    shared_h=True, shared_ln_w=True,
                )
                q_h, k_h, v_h = qkv_bf16[0], qkv_bf16[1], qkv_bf16[2]
                km, vm = attn.k_proj.linear, attn.v_proj.linear
                if (
                    hip_ext is not None
                    and hasattr(hip_ext, "gemv_p4_qkv3_kv_fused_t1_hip")
                    and attn._fused_cols == attn._fused_pcols
                    and km.cols == km.pcols
                    and (attn._fused_pcols & 31) == 0
                ):
                    all3, k_raw, v_raw = hip_ext.gemv_p4_qkv3_kv_fused_t1_hip(
                        q_h, k_h, v_h, attn._fused_3_qp, attn._fused_3_df,
                        km.q_pack, km.d_f16, vm.q_pack, vm.d_f16,
                    )
                    q_raw, o_gate, rel_raw = all3[:q_rows], all3[q_rows : q_rows + og_rows], all3[q_rows + og_rows :]
                else:
                    all3 = _gemv_prime_g32_fast(
                        q_h, attn._fused_3_qp, attn._fused_3_df, None, "p4_0",
                        attn._fused_3_rows, attn._fused_cols, attn._fused_pcols,
                    )
                    q_raw, o_gate, rel_raw = all3[:q_rows], all3[q_rows : q_rows + og_rows], all3[q_rows + og_rows :]
                    k_raw, v_raw = _gemv_p4_g32_kv_batched_fast(
                        k_h, v_h, km.q_pack, km.d_f16, vm.q_pack, vm.d_f16, km.rows, km.cols, km.pcols
                    )

            # ---- 2. Single-launch QKV prep + FUSED sink_proj + BF16/INT8 KV ring write ----
            cache_layer = cache.layers[cli]
            k_sc = getattr(cache_layer, "k_scales", None)
            v_sc = getattr(cache_layer, "v_scales", None)
            q_out, rel_out, sinks = inkling2_qkv_prep_sliding_triton(
                q_raw, rel_raw, k_raw, v_raw, q_h, attn.sink_proj._w_c,
                attn.q_proj.norm._scale_c, attn.relative_position_bias.norm._scale_c,
                k_st, attn.k_proj.sconv._w2d, v_st, attn.v_proj.sconv._w2d,
                cache_layer.keys, cache_layer.values, cur_pos,
                attn.q_proj.norm.threshold, attn.relative_position_bias.norm.threshold, attn.v_proj.norm.eps,
                sliding_window=attn.sliding_window if attn.sliding_window is not None else 1024,
                k_scale=k_sc, v_scale=v_sc,
            )
            # ---- 3. 320 GB/s GQA-3Q Split-KV Sliding Attention + FREE fused o_gate sigmoid in reduce ----
            attn_out = inkling2_decode_attn_gqa_splitkv_triton(
                q_out, cache_layer.keys, cache_layer.values, rel_out, attn.relative_position_bias._proj_c,
                sinks, cur_pos, attn.scaling, is_sliding=True,
                sliding_window=attn.sliding_window if attn.sliding_window is not None else 1024,
                rel_extent=attn.rel_extent, o_gate=o_gate, num_splits=8,
                k_scale=k_sc, v_scale=v_sc,
            )
        else:
            # Full attention layer (L5, L11, L17, L23)
            if m4 is None:
                # Single-launch parallel-Q AttnRes (Q=3) + 3-in-1 q/k/v input_layernorm -> [3, H] BF16!
                qkv_bf16 = attn_res_1launch_triton(
                    bs_buf, hidden_states, self.attention_input.query, s_cur,
                    ln_w=self._qkv_ln_w_3, eps_ln=self.q_input_layernorm.variance_epsilon, shared_ln_w=False,
                )
            else:
                qkv_ar = attn_res_1launch_triton(bs_buf, hidden_states, self.attention_input.query, s_cur, ln_w=None)
                qkv_bf16 = message_gate_qkv_batched_triton(
                    qkv_ar, m4[:3], self._mg_wdn_3,
                    getattr(self, "_mg_wfg_3_bf16", self._mg_wfg_3),
                    getattr(self, "_mg_wmg_3_bf16", self._mg_wmg_3),
                    self._qkv_ln_w_3, self.q_message_gate.norm.eps, self.q_input_layernorm.variance_epsilon,
                    shared_h=False, shared_ln_w=False,
                )
            q_h, k_h, v_h = qkv_bf16[0], qkv_bf16[1], qkv_bf16[2]
            km, vm = attn.k_proj.linear, attn.v_proj.linear
            if (
                hip_ext is not None
                and hasattr(hip_ext, "gemv_p4_qkv3_kv_fused_t1_hip")
                and attn._fused_cols == attn._fused_pcols
                and km.cols == km.pcols
                and (attn._fused_pcols & 31) == 0
            ):
                all3, k_raw, v_raw = hip_ext.gemv_p4_qkv3_kv_fused_t1_hip(
                    q_h, k_h, v_h, attn._fused_3_qp, attn._fused_3_df,
                    km.q_pack, km.d_f16, vm.q_pack, vm.d_f16,
                )
                q_raw, o_gate, rel_raw = all3[:q_rows], all3[q_rows : q_rows + og_rows], all3[q_rows + og_rows :]
            else:
                all3 = _gemv_prime_g32_fast(
                    q_h, attn._fused_3_qp, attn._fused_3_df, None, "p4_0",
                    attn._fused_3_rows, attn._fused_cols, attn._fused_pcols,
                )
                q_raw, o_gate, rel_raw = all3[:q_rows], all3[q_rows : q_rows + og_rows], all3[q_rows + og_rows :]
                k_raw, v_raw = _gemv_p4_g32_kv_batched_fast(
                    k_h, v_h, km.q_pack, km.d_f16, vm.q_pack, vm.d_f16, km.rows, km.cols, km.pcols
                )

            cache_layer = cache.layers[cli]
            k_sc = getattr(cache_layer, "k_scales", None)
            v_sc = getattr(cache_layer, "v_scales", None)
            is_vault = isinstance(cache, VaultInklingCache)
            # Single-launch QKV prep + FUSED sink_proj + FUSED k_dw/v_dw DynShortConv + BF16/INT8 KV write!
            q_out, rel_out, sinks = inkling2_qkv_prep_full_triton(
                q_raw, rel_raw, k_raw, v_raw, q_h, k_h, v_h,
                attn.sink_proj._w_c, attn.k_proj.sconv._wp_c, attn.v_proj.sconv._wp_c,
                attn.q_proj.norm._scale_c, attn.relative_position_bias.norm._scale_c,
                k_st, attn.k_proj.sconv.static_weight,
                v_st, attn.v_proj.sconv.static_weight,
                cache_layer.keys, cache_layer.values, cur_pos,
                attn.q_proj.norm.l2_clip.threshold, attn.relative_position_bias.norm.l2_clip.threshold,
                attn.v_proj.norm.eps, attn.q_proj.norm.log_scale.log_scaling_alpha, attn.q_proj.norm.log_scale.log_scaling_n_floor,
                write_slot=cache.write_slot_gpu if is_vault else None,
                slot_pos=cache.slot_pos_gpu if is_vault else None,
                k_scale=k_sc, v_scale=v_sc,
            )
            use_csa = is_vault and cache.csa_topk_tiles > 0
            stride_reuse = use_csa and bool(getattr(cache, "_stride_reuse_mode", False))
            rec_tm = use_csa and (not stride_reuse) and cache.is_csa_anchor(cli)
            use_ct = use_csa and (stride_reuse or cache.is_csa_follower(cli))
            ct_buf, cn_buf = cache.csa_tiles_for(cli) if use_csa else (None, None)
            if rec_tm:
                cache.csa_tile_max_gpu.fill_(-0x7F000000)
            attn_out = inkling2_decode_attn_gqa_splitkv_triton(
                q_out, cache_layer.keys, cache_layer.values, rel_out, attn.relative_position_bias._proj_c,
                sinks, cur_pos, attn.scaling, is_sliding=False,
                sliding_window=1024, rel_extent=attn.rel_extent,
                n_valid=cache.n_valid_gpu if is_vault else None,
                slot_pos=cache.slot_pos_gpu if is_vault else None,
                vault_bias=(cache.vault_bias_gpu if (is_vault and cache.has_vault_bias) else None),
                o_gate=o_gate, num_splits=8,
                k_scale=k_sc, v_scale=v_sc,
                tile_max=cache.csa_tile_max_gpu if rec_tm else None,
                csa_tiles=ct_buf if use_ct else None,
                csa_n_tiles=cn_buf if use_ct else None,
            )
            if rec_tm:
                pin_t = max(1, (cache.pin_prefix + 63) // 64)
                rec_t = max(2, (cache.recent_keep + 63) // 64)
                csa_select_topk_tiles_gpu(
                    cache.csa_tile_max_gpu, cache.n_valid_gpu,
                    ct_buf, cn_buf,
                    topk_tiles=cache.csa_topk_tiles, pin_tiles=pin_t, recent_tiles=rec_t,
                )

        # ---- 4. Ultra-Fused 1-Launch RDNA4 HIP O_proj + PostAttn ShortConv (FP32 or BF16!) + Residual / BS Append ----
        if (
            hip_ext is not None
            and attn_out.dtype == torch.bfloat16
            and c2_st.dtype in (torch.bfloat16, torch.float32)
            and c2_st.is_contiguous()
            and self.post_attention_convolution._w2d.dtype == torch.float32
            and o_lin.cols == o_lin.pcols
            and (o_lin.pcols & 31) == 0
        ):
            _o_fn = hip_ext.o_proj_conv_res_t1_hip if o_lin.fmt == "p4_0" else hip_ext.o_proj_conv_res_t1_p2_hip
            res_fp32 = _o_fn(
                attn_out.view(-1), o_lin.q_pack, o_lin.d_f16,
                c2_st, self.post_attention_convolution._w2d,
                block_residual, bs_buf[s_cur] if self.is_block_boundary else None,
            )
            s_mlp = s_cur + 1 if self.is_block_boundary else s_cur
        else:
            o_out = _gemv_prime_g32_fast(
                attn_out.view(-1), o_lin.q_pack, o_lin.d_f16, None, o_lin.fmt, o_lin.rows, o_lin.cols, o_lin.pcols
            )
            if self.is_block_boundary:
                res_fp32 = short_conv1d_res_add_fp32_triton(
                    o_out, c2_st, self.post_attention_convolution._w2d,
                    block_residual=block_residual, bs_dst_slot=bs_buf[s_cur],
                )
                s_mlp = s_cur + 1
            else:
                res_fp32 = short_conv1d_res_add_fp32_triton(
                    o_out, c2_st, self.post_attention_convolution._w2d,
                    block_residual=block_residual, bs_dst_slot=None,
                )
                s_mlp = s_cur

        # ---- 5. MLP 1-Launch AttnRes (+ fused 2-launch B=1 MessageGate+RMSNorm when m4 present!) ----
        if m4 is None:
            mlp_bf16 = attn_res_1launch_triton(
                bs_buf, res_fp32, self.mlp_input.query, s_mlp,
                ln_w=self.post_attention_layernorm.weight, eps_ln=self.post_attention_layernorm.variance_epsilon, shared_ln_w=True,
            )[0]
        else:
            mlp_h = attn_res_1launch_triton(bs_buf, res_fp32, self.mlp_input.query, s_mlp, ln_w=None)
            if hasattr(self, "_mlp_mg_wdn_1") and hasattr(self, "_mlp_mg_wfg_1_bf16"):
                mlp_bf16 = message_gate_qkv_batched_triton(
                    mlp_h, m4[3:4], self._mlp_mg_wdn_1, self._mlp_mg_wfg_1_bf16, self._mlp_mg_wmg_1_bf16,
                    self.post_attention_layernorm.weight, self.mlp_message_gate.norm.eps, self.post_attention_layernorm.variance_epsilon,
                    shared_h=True, shared_ln_w=True,
                )[0]
            else:
                mlp_h = message_gate_triton(
                    mlp_h.view(1, 1, -1), m4[3:4].view(1, 1, -1),
                    self.mlp_message_gate.down_proj.weight,
                    getattr(self, "_mlp_mg_wfg_bf16", self.mlp_message_gate.forget_gate_proj.weight),
                    getattr(self, "_mlp_mg_wmg_bf16", self.mlp_message_gate.message_gate_proj.weight),
                    self.mlp_message_gate.norm.eps,
                ).view(1, -1)
                mlp_bf16 = rmsnorm_to_bf16_triton(
                    mlp_h, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon, shared_w=True
                )[0]

        # ---- 6. Fast BF16 Router (+ FREE Fused Q8 Quant!) + Ultra-Fused RDNA4 MoE ----
        gate = self.mlp.gate
        w_gate = getattr(gate, "_w_bf16", gate.weight)
        exp = self.mlp.experts
        use_hip_moe = (
            hip_ext is not None
            and exp.group_size == 32
            and exp.fmt in ("p2_0", "p4_0", "p2_v4")
            and exp.dn_fmt in ("p2_0", "p4_0", "p2_v4")
            and exp._fused_act is not None
            and exp.gu_rows == 2 * exp.intermediate_dim
            and (exp.intermediate_dim & 31) == 0
            and int(gate.top_k) == 8
            and c3_st.dtype in (torch.bfloat16, torch.float32)
            and c3_st.is_contiguous()
            and self.post_mlp_convolution._w2d.dtype == torch.float32
        )
        force_sd4 = (exp.fmt == "p2_v4") or (exp.dn_fmt == "p2_v4")
        use_preq = use_hip_moe and (force_sd4 or os.environ.get("PRIME_HIP_T1_MOE_FDOT2", "0") != "1") and hasattr(hip_ext, "moe_gu_dn_fused_t1_sd4_preq_hip")
        if use_preq:
            top_k_w, top_k_i, mlp_q8, mlp_sc = router_gemv_topk_triton(
                mlp_bf16, w_gate, gate.e_score_correction_bias, gate.top_k, gate.routed_scaling_factor, return_q8=True
            )
            if mlp_q8 is not None and mlp_sc is not None:
                return hip_ext.moe_gu_dn_fused_t1_sd4_preq_hip(
                    mlp_q8, mlp_sc, exp.gu_q, exp.gu_d, exp.dn_q, exp.dn_d,
                    top_k_i, top_k_w, c3_st, self.post_mlp_convolution._w2d, res_fp32,
                    exp.intermediate_dim, exp._fused_act[0], exp._fused_act[1],
                    exp.fmt == "p4_0", exp.dn_fmt == "p4_0",
                    exp.fmt == "p2_v4", exp.dn_fmt == "p2_v4",
                )
            return hip_ext.moe_gu_dn_fused_t1_sd4_hip(
                mlp_bf16, exp.gu_q, exp.gu_d, exp.dn_q, exp.dn_d,
                top_k_i, top_k_w, c3_st, self.post_mlp_convolution._w2d, res_fp32,
                exp.intermediate_dim, exp._fused_act[0], exp._fused_act[1],
                exp.fmt == "p4_0", exp.dn_fmt == "p4_0",
                exp.fmt == "p2_v4", exp.dn_fmt == "p2_v4",
            )
        top_k_w, top_k_i = router_gemv_topk_triton(
            mlp_bf16, w_gate, gate.e_score_correction_bias, gate.top_k, gate.routed_scaling_factor
        )
        if use_hip_moe:
            if force_sd4 or os.environ.get("PRIME_HIP_T1_MOE_FDOT2", "0") != "1":
                return hip_ext.moe_gu_dn_fused_t1_sd4_hip(
                    mlp_bf16, exp.gu_q, exp.gu_d, exp.dn_q, exp.dn_d,
                    top_k_i, top_k_w, c3_st, self.post_mlp_convolution._w2d, res_fp32,
                    exp.intermediate_dim, exp._fused_act[0], exp._fused_act[1],
                    exp.fmt == "p4_0", exp.dn_fmt == "p4_0",
                    exp.fmt == "p2_v4", exp.dn_fmt == "p2_v4",
                )
            h_mid = _gemv_moe_gu_act_fast(
                mlp_bf16, exp.gu_q, exp.gu_d, top_k_i, exp.fmt,
                exp.intermediate_dim, int(mlp_bf16.shape[-1]), exp.gu_pcols, exp.num_experts,
                exp._fused_act[0], exp._fused_act[1],
            )
            return hip_ext.moe_dn_fused_t1_hip(
                h_mid, exp.dn_q, exp.dn_d, top_k_i, top_k_w,
                c3_st, self.post_mlp_convolution._w2d, res_fp32, exp.dn_fmt == "p4_0",
            )
        kh_f32 = exp.forward_decode_kh_f32(mlp_bf16, top_k_i)
        if kh_f32 is None:
            return None
        return moe_reduce_conv_res_bf16_triton(
            kh_f32, top_k_i, top_k_w, c3_st, self.post_mlp_convolution._w2d, res_fp32, exp.num_experts
        )

    # 9. Zero-Cat Fixed-Buffer Inkling2LoopTextModel.forward Decode Path + Fused Final AttnRes+Norm
    orig_text_model_fwd = mik.Inkling2LoopTextModel.forward

    def fast_text_model_fwd(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (
            _GRAPH_POS[0] is not None
            and cache is not None
            and ((input_ids is not None and input_ids.is_cuda and input_ids.shape == (1, 1))
                 or (inputs_embeds is not None and inputs_embeds.is_cuda and inputs_embeds.shape[:2] == (1, 1)))
            and len(cache.layers) > self.config.num_hidden_layers
            and getattr(self.layers[0].self_attn, "_fused_3_qp", None) is not None
        ):
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            H = int(inputs_embeds.shape[-1])
            dt = inputs_embeds.dtype
            dev = inputs_embeds.device
            # Two tiny pre-allocated [12, H] buffers (55 KB total) eliminate ALL 16 aten::cat kernels/tok!
            bs_a = torch.empty((12, H), device=dev, dtype=dt)
            bs_b = torch.empty((12, H), device=dev, dtype=dt)
            bs_cur = bs_a
            s_cur = 0
            hidden_states = inputs_embeds

            loop_start = self.config.loop_layer_index_start
            loop_end = self.config.loop_layer_index_end
            num_loop_layers = loop_end - loop_start

            # Pre-loop layers (L0..L5)
            _eng = getattr(self, "_active_engram", None)
            for _l_idx, layer in enumerate(self.layers[:loop_start]):
                hidden_states = _fast_decoder_layer_decode(layer, hidden_states, bs_cur, s_cur, None, cache, 0)
                if layer.is_block_boundary:
                    s_cur += 1
                if _eng is not None and _l_idx == 2:
                    hidden_states = _eng(hidden_states)

            pre_loop_h = hidden_states
            num_pre = s_cur
            _rlf = getattr(self, "_active_loop_rlf", None)
            _rlf_prev_h = pre_loop_h if _rlf is not None else None
            _rlf_z = _rlf.init_state(_rlf_prev_h) if _rlf is not None else None

            # First pass over loop layers (L6..L17)
            for layer in self.layers[loop_start:loop_end]:
                hidden_states = _fast_decoder_layer_decode(layer, hidden_states, bs_cur, s_cur, None, cache, 0)
                if layer.is_block_boundary:
                    s_cur += 1

            _vg = getattr(self, "_active_varloop_gate", None)
            _vg_mode = getattr(self, "_varloop_mode", "p3")
            _vg_stats = getattr(self, "_varloop_stats", None)
            _vg_exited_p2 = False

            # Subsequent loop passes (passes 2 & 3)
            for loop_idx in range(1, self.config.loop_num_passes):
                prev_bs = bs_cur[num_pre + 1 :]
                prev_s = s_cur - (num_pre + 1)
                prev_h = hidden_states
                _kb = getattr(self, "_active_kan_bridge", None)
                if _kb is not None:
                    prev_h = _kb.step(prev_h, loop_idx)
                if _rlf is not None:
                    prev_h, _rlf_z = _rlf.step(loop_idx - 1, prev_h, _rlf_prev_h, _rlf_z)
                    _rlf_prev_h = prev_h

                bs_next = bs_b if (bs_cur is bs_a) else bs_a
                if loop_idx == 1 and num_pre > 0:
                    bs_b[:num_pre].copy_(bs_a[:num_pre])
                bs_cur = bs_next
                s_cur = num_pre
                hidden_states = pre_loop_h

                cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
                for loop_layer_idx, layer in enumerate(self.layers[loop_start:loop_end]):
                    messages = attn_res_1launch_triton(
                        prev_bs, prev_h, self.message_input.query[loop_layer_idx], prev_s, ln_w=None
                    )
                    hidden_states = _fast_decoder_layer_decode(
                        layer, hidden_states, bs_cur, s_cur, messages, cache, cache_offset
                    )
                    if layer.is_block_boundary:
                        s_cur += 1

                if (
                    loop_idx == 1
                    and _vg is not None
                    and getattr(_vg, "enable_p2_exit", False)
                    and _vg_mode in ("p2_exit", "adaptive_234")
                ):
                    _exit_p2 = (_vg_mode == "p2_exit")
                    if _vg_mode == "adaptive_234":
                        _tau_p2 = float(getattr(self, "_varloop_p2_threshold", 0.85))
                        _p2_h = float(torch.sigmoid(_vg.p2_halt_logit(hidden_states)).item())
                        if _p2_h >= _tau_p2:
                            _exit_p2 = True
                    if _exit_p2:
                        hidden_states = _vg.apply_p2_exit(hidden_states)
                        if _vg_mode == "adaptive_234" and cache is not None:
                            from inkling_varloop_gate import _copy_cache_step
                            _pos_now = int(_GRAPH_POS[0].item())
                            _src_base = self.config.num_hidden_layers
                            for _rp in range(1, (self.config.loop_num_passes - 1) + _vg.extra_passes):
                                _dst_base = self.config.num_hidden_layers + _rp * num_loop_layers
                                for _li in range(num_loop_layers):
                                    _copy_cache_step(cache, _src_base + _li, _dst_base + _li, _pos_now)
                        if _vg_stats is not None:
                            _vg_stats[2] = _vg_stats.get(2, 0) + 1
                        _vg_exited_p2 = True
                        break

            if (not _vg_exited_p2) and _vg is not None and _vg_mode not in ("p3", "p2_exit"):
                from inkling_varloop_gate import _copy_cache_step
                _vg_tau = float(getattr(self, "_varloop_halt_threshold", 0.504))
                _used_p = int(self.config.loop_num_passes)
                _target_ex = 1 if _vg_mode in ("p4", "adaptive_234") else _vg.extra_passes
                for _vk in range(_vg.extra_passes):
                    if _vk >= _target_ex:
                        break
                    _halt = False
                    if _vg_mode in ("adaptive", "adaptive_234"):
                        _ph = float(torch.sigmoid(_vg.halt_logit(_vk, hidden_states)).item())
                        if _ph >= _vg_tau:
                            _halt = True
                    if _halt:
                        if _vg_mode in ("adaptive", "adaptive_234") and cache is not None:
                            _pos_now = int(_GRAPH_POS[0].item())
                            _src_base = self.config.num_hidden_layers + (self.config.loop_num_passes + _vk - 2) * num_loop_layers
                            for _rk in range(_vk, _vg.extra_passes):
                                _dst_base = self.config.num_hidden_layers + (self.config.loop_num_passes + _rk - 1) * num_loop_layers
                                for _li in range(num_loop_layers):
                                    _copy_cache_step(cache, _src_base + _li, _dst_base + _li, _pos_now)
                        break
                    prev_bs = bs_cur[num_pre + 1 :]
                    prev_s = s_cur - (num_pre + 1)
                    prev_h = hidden_states
                    prev_h_msg = _vg.adapt_msg(_vk, prev_h)
                    bs_core = bs_b if (bs_cur is bs_a) else bs_a
                    if num_pre > 0:
                        bs_core[:num_pre].copy_(bs_cur[:num_pre])
                    s_core = num_pre
                    h_core = pre_loop_h
                    _c_off = self.config.num_hidden_layers + (self.config.loop_num_passes + _vk - 1) * num_loop_layers - loop_start
                    for loop_layer_idx, layer in enumerate(self.layers[loop_start:loop_end]):
                        messages = attn_res_1launch_triton(
                            prev_bs, prev_h_msg, self.message_input.query[loop_layer_idx], prev_s, ln_w=None
                        )
                        h_core = _fast_decoder_layer_decode(
                            layer, h_core, bs_core, s_core, messages, cache, _c_off
                        )
                        if layer.is_block_boundary:
                            s_core += 1
                    hidden_states, _bs_blend = _vg.apply_step_flat(
                        _vk, prev_h, bs_cur[num_pre:s_cur], h_core, bs_core[num_pre:s_core]
                    )
                    bs_cur[num_pre:s_cur].copy_(_bs_blend)
                    _used_p += 1
                if _vg_stats is not None:
                    _vg_stats[_used_p] = _vg_stats.get(_used_p, 0) + 1
            elif (not _vg_exited_p2) and _vg_stats is not None:
                _vg_stats[int(self.config.loop_num_passes)] = _vg_stats.get(int(self.config.loop_num_passes), 0) + 1

            if _rlf is not None and not _vg_exited_p2:
                hidden_states, _rlf_z = _rlf.step(int(self.config.loop_num_passes) - 1, hidden_states, _rlf_prev_h, _rlf_z)

            # Post-loop layers (L18..L23)
            for layer in self.layers[loop_end:]:
                hidden_states = _fast_decoder_layer_decode(layer, hidden_states, bs_cur, s_cur, None, cache, 0)
                if layer.is_block_boundary:
                    s_cur += 1

            # Single-launch fused final_input AttnRes + final RMSNorm -> [1, 1, H] BF16!
            h_final = attn_res_1launch_triton(
                bs_cur, hidden_states, self.final_input.query, s_cur,
                ln_w=self.norm.weight, eps_ln=self.norm.variance_epsilon, shared_ln_w=True,
            ).view(1, 1, H)
            _als = getattr(self, "_active_als_vec", None)
            if _als is not None:
                h_final = h_final + _als.view(1, 1, -1).to(h_final.dtype)
            if _LAST_H_FINAL_BUF[0] is not None:
                _LAST_H_FINAL_BUF[0].copy_(h_final[0, 0])
            return mik.MoeModelOutputWithPast(last_hidden_state=h_final, cache=cache)

        _kb = getattr(self, "_active_kan_bridge", None)
        _eng = getattr(self, "_active_engram", None)
        _rlf_pre = getattr(self, "_active_loop_rlf", None)
        _als_pre = getattr(self, "_active_als_vec", None)
        if _kb is not None or _eng is not None or _rlf_pre is not None or _als_pre is not None:
            _eng_tbl = getattr(self, "_active_engram_table", None)
            _e_vec = None
            if _eng is not None and _eng_tbl is not None and input_ids is not None:
                e_cpu, _ = _eng_tbl.lookup(input_ids)
                dev = inputs_embeds.device if inputs_embeds is not None else input_ids.device
                _e_vec = e_cpu.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
            out_g, _ = run_text_model_with_grafts(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                kan_bridge=_kb,
                engram_mod=_eng,
                engram_vec=_e_vec,
                loop_rlf=_rlf_pre,
                als_vec=_als_pre,
                **kwargs,
            )
            return out_g

        _vg = getattr(self, "_active_varloop_gate", None)
        _vg_mode = getattr(self, "_varloop_mode", "p3")
        if _vg is not None and _vg_mode != "p3":
            from inkling_varloop_gate import prefill_with_varloop_gate
            return prefill_with_varloop_gate(
                self, _vg, _vg_mode,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        return orig_text_model_fwd(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    mik.Inkling2LoopTextModel.forward = fast_text_model_fwd
    _LAST_FAST_DECODE_FN[0] = _fast_decoder_layer_decode

    # 10. Fused lm_head + logit_softcap -> FP32 directly during T=1 decode (kills 6 trailing elementwise kernels!)
    orig_condgen_fwd = mik.Inkling2LoopForConditionalGeneration.forward

    def fast_condgen_fwd(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        lm = self.lm_head
        if (
            _GRAPH_POS[0] is not None
            and pixel_values is None
            and mm_encoder_outputs is None
            and labels is None
            and cache is not None
            and input_ids is not None
            and input_ids.is_cuda
            and input_ids.shape == (1, 1)
            and isinstance(lm, PrimeLiveModule)
            and lm.fmt == "p4_0"
            and lm.group_size == 32
            and not lm.tap_perm
        ):
            outputs = self.model.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                **kwargs,
            )
            logits_1d = _gemv_prime_g32_fast(
                outputs.last_hidden_state.view(-1),
                lm.q_pack, lm.d_f16, lm.bias, "p4_0", lm.rows, lm.cols, lm.pcols,
                softcap=float(self.logit_softcap.softcap),
                out_dtype=torch.float32,
            )
            return mik.Inkling2LoopCausalLMOutputWithPast(
                loss=None,
                logits=logits_1d.view(1, 1, -1),
                cache=outputs.cache,
            )
        return orig_condgen_fwd(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    mik.Inkling2LoopForConditionalGeneration.forward = fast_condgen_fwd

    # Keep standalone DecoderLayer hooks in case a caller invokes a single layer directly during _GRAPH_POS
    for cls, has_msg in (
        (mik.Inkling2LoopSlidingDecoderLayer, False),
        (mik.Inkling2LoopFullDecoderLayer, False),
        (mik.Inkling2LoopSlidingLoopDecoderLayer, True),
        (mik.Inkling2LoopFullLoopDecoderLayer, True),
    ):
        orig_cls_fwd = cls.forward

        def _make_fast_layer_fwd(_orig, _has_msg):
            if _has_msg:
                def _fast_fwd(
                    self, hidden_states, block_states, messages=None, attention_mask=None,
                    relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs,
                ):
                    if _GRAPH_POS[0] is not None and hidden_states.is_cuda and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1 and cache is not None:
                        s_cur = int(block_states.shape[-2])
                        bs_tmp = torch.empty((s_cur + 2, int(hidden_states.shape[-1])), device=hidden_states.device, dtype=hidden_states.dtype)
                        if s_cur > 0:
                            bs_tmp[:s_cur].copy_(block_states.view(s_cur, -1))
                        res = _fast_decoder_layer_decode(self, hidden_states, bs_tmp, s_cur, messages, cache, cache_offset)
                        if res is not None:
                            return res
                    return _orig(
                        self, hidden_states, block_states, messages, attention_mask=attention_mask,
                        relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
                    )
            else:
                def _fast_fwd(
                    self, hidden_states, block_states, attention_mask=None,
                    relative_distance=None, conv_mask=None, cache=None, **kwargs,
                ):
                    if _GRAPH_POS[0] is not None and hidden_states.is_cuda and hidden_states.shape[0] == 1 and hidden_states.shape[1] == 1 and cache is not None:
                        s_cur = int(block_states.shape[-2])
                        bs_tmp = torch.empty((s_cur + 2, int(hidden_states.shape[-1])), device=hidden_states.device, dtype=hidden_states.dtype)
                        if s_cur > 0:
                            bs_tmp[:s_cur].copy_(block_states.view(s_cur, -1))
                        res = _fast_decoder_layer_decode(self, hidden_states, bs_tmp, s_cur, None, cache, 0)
                        if res is not None:
                            return res
                    return _orig(
                        self, hidden_states, block_states, attention_mask=attention_mask,
                        relative_distance=relative_distance, conv_mask=conv_mask, cache=cache, **kwargs,
                    )
            return _fast_fwd

        cls.forward = _make_fast_layer_fwd(orig_cls_fwd, has_msg)


class Inkling2GraphEngine:
    """
    Hyper-Fused Single-Graph HIP/CUDA-Graph + VAULT O(1) 100K+ Engine for `Inkling-2-Mini`.
    Supports arbitrary context lengths (`1K..100K+`) inside `16 GB` VRAM via exact ring-buffer
    sliding KV caches (`40` passes) + VAULT `O(1)` Segment-Evicted KV Memory (`8` global passes).
    """

    def __init__(
        self,
        model: Inkling2LoopForConditionalGeneration,
        tokenizer,
        max_cache_len: int = 8192,
        vault_mode: str = "auto",
        vault_budget: int = 3584,
        vault_recall: bool = True,
        vault_chunk_size: int = 1024,
        kv_quant: str = "int8",
        csa_topk_tiles: int = 0,
        kv_stride: int = 1,
        pin_prefix: int = 128,
        reuse_prefix: bool = False,
        speculative: bool = True,
        hip_kernels: bool = True,
        eagle_drafter: Any = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_cache_len = int(max_cache_len)
        self.sliding_window = int(model.config.text_config.sliding_window_size)
        self.eos_id = int(model.config.eos_token_id)
        self.device = "cuda"
        self.vault_mode = str(vault_mode).lower()
        self.vault_budget = int(vault_budget)
        self.vault_recall = bool(vault_recall)
        self.vault_chunk_size = int(vault_chunk_size)
        self.kv_quant = str(kv_quant).lower()
        assert self.kv_quant in ("bf16", "int8", "fp4"), f"Unsupported kv_quant={kv_quant!r}"
        self.csa_topk_tiles = int(csa_topk_tiles)
        self.kv_stride = max(1, int(kv_stride))
        self.pin_prefix = int(pin_prefix)
        self.reuse_prefix = bool(reuse_prefix)
        self.speculative = bool(speculative)
        self.hip_kernels = bool(hip_kernels)
        self.eagle_drafter = eagle_drafter
        self._h_t1_buf = torch.zeros((int(model.config.text_config.hidden_size),), device=self.device, dtype=torch.bfloat16)
        self._live_vault_cache: Optional[VaultInklingCache] = None
        self._live_token_ids: List[int] = []
        self._cpu_prefix_bank: List[Tuple[List[int], Dict[str, Any]]] = []
        self._cpu_prefix_max_slots: int = 8
        self._last_prompt_ids: List[int] = []
        self._spec_corpus_ids: List[int] = []
        self._spec_corpus_max: int = 8192
        self._role_marker_ids: Optional[List[int]] = None
        self._last_gen_ids: List[int] = []
        self._warmed = False
        self._warmed_vault_quant: Optional[str] = None
        self._warmed_spec_static = False
        self._warmed_spec_vault_quant: Optional[str] = None
        self._verify_scratch: Optional[VerifyScratchBuffers] = None
        self.last_stats: Dict[str, object] = {}
        fuse_inkling2_model_weights(self.model)

    def _can_use_speculative(self) -> bool:
        if not self.speculative or self.kv_quant == "fp4" or get_hip_rdna4_ext() is None:
            return False
        lm_mod = self.model.model.language_model
        if (
            getattr(lm_mod, "_active_engram", None) is not None
            or getattr(lm_mod, "_active_loop_rlf", None) is not None
            or getattr(lm_mod, "_active_als_vec", None) is not None
        ):
            return False
        if getattr(lm_mod.layers[0].self_attn, "_fused_5_qp", None) is None:
            return False
        lm = self.model.lm_head
        if not (isinstance(lm, PrimeLiveModule) and lm.fmt == "p4_0" and lm.group_size == 32 and not lm.tap_perm):
            return False
        for layer in lm_mod.layers:
            exp = layer.mlp.experts
            if not (
                isinstance(exp, PrimeLiveMoEExperts)
                and exp.group_size == 32
                and exp.fmt in ("p2_0", "p4_0", "p2_v4")
                and exp.dn_fmt in ("p2_0", "p4_0", "p2_v4")
                and exp._fused_act is not None
                and int(layer.mlp.gate.top_k) == 8
            ):
                return False
        return True

    def _get_verify_scratch(self) -> VerifyScratchBuffers:
        if self._verify_scratch is None:
            tcfg = self.model.config.text_config
            l_start = int(tcfg.loop_layer_index_start)
            l_end = int(tcfg.loop_layer_index_end)
            n_passes = int(tcfg.num_hidden_layers) + (int(tcfg.loop_num_passes) - 1) * (l_end - l_start)
            self._verify_scratch = VerifyScratchBuffers(
                num_passes=n_passes,
                M=5,
                H=int(tcfg.hidden_size),
                num_kv_heads=int(tcfg.num_key_value_heads),
                head_dim=int(tcfg.head_dim),
                device=self.device,
                dtype=torch.bfloat16,
            )
        return self._verify_scratch

    def _get_role_marker_ids(self) -> List[int]:
        if self._role_marker_ids is None:
            try:
                self._role_marker_ids = self.tokenizer.encode("--- AGENT ROLE ---", add_special_tokens=False)
            except Exception:
                self._role_marker_ids = []
        return self._role_marker_ids

    def _find_subseq_start(self, seq: List[int], pat: List[int], min_pos: int = 256) -> int:
        plen = len(pat)
        if plen == 0 or len(seq) < min_pos + plen:
            return -1
        first = pat[0]
        limit = len(seq) - plen + 1
        for i in range(min_pos, limit):
            if seq[i] == first and seq[i : i + plen] == pat:
                return i
        return -1

    def _common_prefix_len(self, a: List[int], b: List[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _save_cpu_prefix_snapshot(self, tok_ids: List[int], sc: VaultInklingCache) -> None:
        if len(tok_ids) < 256:
            return
        # Skip duplicate exact-length match already in bank
        for idx, (existing_ids, _) in enumerate(self._cpu_prefix_bank):
            if existing_ids == tok_ids:
                item = self._cpu_prefix_bank.pop(idx)
                self._cpu_prefix_bank.append(item)
                return
        snap = sc.snapshot_exact_to_cpu()
        if snap is None:
            return
        self._cpu_prefix_bank.append((list(tok_ids), snap))
        while len(self._cpu_prefix_bank) > self._cpu_prefix_max_slots:
            self._cpu_prefix_bank.pop(0)

    def _append_spec_corpus(self, new_ids: List[int]) -> None:
        if not new_ids:
            return
        # Append with a sentinel token separator so matches cannot bridge across unrelated turns
        self._spec_corpus_ids.append(TOK_END_MESSAGE)
        self._spec_corpus_ids.extend(new_ids)
        if len(self._spec_corpus_ids) > self._spec_corpus_max:
            self._spec_corpus_ids = self._spec_corpus_ids[-self._spec_corpus_max :]

    def reset_prefix_cache(self) -> None:
        self._live_vault_cache = None
        self._live_token_ids = []
        self._cpu_prefix_bank.clear()
        self._last_prompt_ids = []
        self._spec_corpus_ids.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _warmup_compile(self, need_vault: bool = False) -> None:
        mask_none = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        _USE_HIP_T1[0] = self.hip_kernels
        can_spec = self._can_use_speculative()
        hip_ext = get_hip_rdna4_ext() if can_spec else None

        _eng = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_engram", None)
        _eng_tbl = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_engram_table", None)
        if _eng is not None and _eng_tbl is not None:
            _eng_tbl.init_stream([1, 2, 3, 4])
            _eng.update_stream_vec(_eng_tbl.lookup_step(5))

        if (not self._warmed) or (can_spec and not need_vault and not self._warmed_spec_static):
            sc = StaticCache(config=self.model.config.text_config, max_cache_len=min(self.max_cache_len, 1024))
            dummy = torch.tensor([[1, 2, 3, 4]], device=self.device, dtype=torch.long)
            out = self.model(input_ids=dummy, cache=sc, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1:].argmax(dim=-1)
            g_pos = torch.tensor([[4]], device=self.device, dtype=torch.long)
            _GRAPH_POS[0] = g_pos
            try:
                for step in range(2):
                    g_pos.fill_(4 + step)
                    out = self.model(input_ids=nxt, attention_mask=mask_none, position_ids=g_pos, cache=sc, use_cache=True, logits_to_keep=1)
                    nxt = out.logits[:, -1:].argmax(dim=-1)
            finally:
                _GRAPH_POS[0] = None
            if can_spec and not self._warmed_spec_static:
                scratch = self._get_verify_scratch()
                scratch.v_inp.copy_(torch.tensor([[1, 2, 3, 4, 5]], device=self.device, dtype=torch.long))
                scratch.v_start_pos.fill_(6)
                scratch.c_n_acc.fill_(2)
                _ = fast_model_verify_t5(self.model, scratch.v_inp, scratch.v_start_pos, sc, scratch, hip_ext, is_vault=False)
                commit_verify_buffers_gpu(self.model, sc, scratch, is_vault=False)
                self._warmed_spec_static = True
            del sc, out, nxt, g_pos
            torch.cuda.synchronize()
            self._warmed = True

        vault_key = (self.kv_quant, self.csa_topk_tiles > 0, self.kv_stride > 1)
        if need_vault and (self._warmed_vault_quant != vault_key or (can_spec and self._warmed_spec_vault_quant != self.kv_quant)):
            vc = VaultInklingCache(
                self.model.config.text_config, tokenizer=None, global_budget=256, decode_reserve=64,
                pin_prefix=16, recent_keep=64, vault_recall=False, kv_quant=self.kv_quant,
                csa_topk_tiles=self.csa_topk_tiles, kv_stride=self.kv_stride, device=self.device,
            )
            dummy = torch.tensor([[1, 2, 3, 4]], device=self.device, dtype=torch.long)
            pos0 = torch.arange(0, 4, device=self.device, dtype=torch.long).unsqueeze(0)
            vc.begin_chunk(0)
            _VAULT_PREFILL_MODE[0] = True
            try:
                h_out = self.model.model(input_ids=dummy, attention_mask=mask_none, position_ids=pos0, cache=vc, use_cache=True).last_hidden_state
            finally:
                _VAULT_PREFILL_MODE[0] = False
            vc.commit_chunk([1, 2, 3, 4], h_out)
            nxt = torch.tensor([[5]], device=self.device, dtype=torch.long)
            g_pos = torch.tensor([[4]], device=self.device, dtype=torch.long)
            _GRAPH_POS[0] = g_pos
            try:
                for idx_b, vb_flag in enumerate((False, True)):
                    vc.has_vault_bias = vb_flag
                    vc.prepare_decode_step()
                    g_pos.fill_(4 + idx_b)
                    _ = self.model(input_ids=nxt, attention_mask=mask_none, position_ids=g_pos, cache=vc, use_cache=True, logits_to_keep=1)
                if self.csa_topk_tiles > 0 and self.kv_stride > 1:
                    vc.has_vault_bias = False
                    vc.set_stride_reuse_mode(True)
                    _ = self.model(input_ids=nxt, attention_mask=mask_none, position_ids=g_pos, cache=vc, use_cache=True, logits_to_keep=1)
            finally:
                vc.set_stride_reuse_mode(False)
                _GRAPH_POS[0] = None
            if can_spec and self._warmed_spec_vault_quant != self.kv_quant:
                scratch = self._get_verify_scratch()
                scratch.v_inp.copy_(torch.tensor([[1, 2, 3, 4, 5]], device=self.device, dtype=torch.long))
                scratch.v_start_pos.fill_(vc.seen_tokens)
                vc.n_valid_gpu.fill_(vc.n_valid_global)
                scratch.c_write_slot.fill_(vc.n_valid_global)
                scratch.c_n_acc.fill_(2)
                for vb_flag in (False, True):
                    vc.has_vault_bias = vb_flag
                    _ = fast_model_verify_t5(self.model, scratch.v_inp, scratch.v_start_pos, vc, scratch, hip_ext, is_vault=True)
                commit_verify_buffers_gpu(self.model, vc, scratch, is_vault=True)
                self._warmed_spec_vault_quant = self.kv_quant
            del vc, h_out, nxt, g_pos
            torch.cuda.synchronize()
            self._warmed_vault_quant = vault_key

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
        prompt: str | List[Dict[str, object]],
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
        tools: Optional[List[Dict[str, object]]] = None,
        on_delta: Optional[object] = None,
        stop_strings: Optional[List[str]] = None,
    ) -> Tuple[str, int, float, float]:
        """
        Generates response via single-graph HIP/CUDA-Graph replay (+ optional Exact Lossless
        `T = 5` Prompt-Lookup Speculative Decoding breaking past the single-token GDDR6 ceiling).
        Defaults match official Thinking Machines / Unsloth settings (`temp=1.0, top_p=1.0, top_k=0, min_p=0.0`).
        Populates `self.last_stats` with `finish_reason`, `thinking_tokens`, `answer_tokens`,
        `thinking_capped`, `loop_broken`, `vault`, and `speculative`.
        Returns `(raw_text, n_tokens, decode_tok_s, prefill_ms)`.
        """
        _USE_HIP_T1[0] = self.hip_kernels
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        eff_arg: str | float = reasoning_effort
        try:
            if reasoning_effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                eff_arg = float(reasoning_effort)
        except Exception:
            eff_arg = reasoning_effort

        tpl_kwargs: Dict[str, object] = dict(
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=eff_arg,
            return_dict=True,
            return_tensors="pt",
        )
        if tools:
            tpl_kwargs["tools"] = tools
        inp = self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
        input_ids = inp["input_ids"].to(self.device)
        prompt_len = int(input_ids.shape[1])

        use_vault = (
            self.vault_mode == "on"
            or (
                self.vault_mode == "auto"
                and (
                    self.max_cache_len > 16384
                    or prompt_len > 4096
                    or (self.reuse_prefix and prompt_len >= 256 and prompt_len <= self.vault_budget)
                )
            )
        )
        self._warmup_compile(need_vault=use_vault)

        if use_vault:
            cache_room = max(int(max_new_tokens) + 1, 2048)
            budget = int(max_new_tokens)
        else:
            cache_room = self.max_cache_len - prompt_len - 1
            budget = min(int(max_new_tokens), cache_room)
            if budget <= 1:
                raise ValueError(f"Prompt ({prompt_len} tokens) exceeds max_cache_len={self.max_cache_len}")

        can_spec = self._can_use_speculative() and budget >= 6

        eff_max_think = int(max_thinking_tokens)
        if min_answer_tokens > 0 and budget > int(min_answer_tokens) + 64:
            max_allowed_think = budget - int(min_answer_tokens)
            eff_max_think = max_allowed_think if eff_max_think <= 0 else min(eff_max_think, max_allowed_think)

        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        mask_none = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        vault_info: Dict[str, object] = {}
        reused_prefix_tokens = 0
        _kb = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_kan_bridge", None)
        _eng = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_engram", None)
        _eng_tbl = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_engram_table", None)
        _kb_base_scale = float(getattr(_kb, "runtime_scale", 0.0)) if _kb is not None else 0.0
        _kb_think_only = bool(getattr(_kb, "gate_to_thinking_only", True)) if _kb is not None else True

        prompt_ids_list = input_ids[0].cpu().tolist() if (use_vault or can_spec or (_eng is not None and _eng_tbl is not None)) else []

        def _set_kb_scale(val: float) -> None:
            if _kb is not None and hasattr(_kb, "set_live_scale"):
                _kb.set_live_scale(val)

        # Full KAN scale during prompt prefill & reasoning; gated off in answer/tool tokens to prevent self-doubt stuttering
        _set_kb_scale(_kb_base_scale)

        torch.cuda.synchronize()
        t_pre = time.time()
        eagle_h_cur: Optional[torch.Tensor] = None
        if use_vault:
            q_tail = min(192, prompt_len) if prompt_len > self.vault_budget else 0
            eff_pin = max(self.pin_prefix, min(1536, self.vault_budget // 3)) if tools else self.pin_prefix
            live_ok = (
                self.reuse_prefix
                and self._live_vault_cache is not None
                and self._live_vault_cache.kv_quant == self.kv_quant
                and self._live_vault_cache.csa_topk_tiles == self.csa_topk_tiles
                and self._live_vault_cache.pin_prefix == eff_pin
                and len(self._live_token_ids) > 0
                and prompt_len <= self.vault_budget
                and prompt_len + budget + 64 <= self._live_vault_cache.max_global_slots
                and self._live_vault_cache.seen_tokens == len(self._live_token_ids)
                and self._live_vault_cache.n_valid_global == self._live_vault_cache.seen_tokens
            )
            gpu_match_len = (
                len(self._live_token_ids)
                if (live_ok and prompt_len > len(self._live_token_ids) and prompt_ids_list[: len(self._live_token_ids)] == self._live_token_ids)
                else 0
            )
            best_cpu_idx = -1
            best_cpu_len = 0
            if self.reuse_prefix and prompt_len <= self.vault_budget:
                for idx, (s_ids, s_snap) in enumerate(self._cpu_prefix_bank):
                    slen = len(s_ids)
                    if (
                        slen > best_cpu_len
                        and slen < prompt_len
                        and s_snap.get("kv_quant") == self.kv_quant
                        and s_snap.get("csa_topk_tiles") == self.csa_topk_tiles
                        and s_snap.get("pin_prefix") == eff_pin
                        and s_snap.get("sliding_window") == self.sliding_window
                        and prompt_ids_list[:slen] == s_ids
                    ):
                        best_cpu_len = slen
                        best_cpu_idx = idx

            if gpu_match_len > 0 and gpu_match_len >= best_cpu_len:
                sc = self._live_vault_cache
                start_offset = gpu_match_len
                reused_prefix_tokens = start_offset
                reuse_mode_label = "exact_full_reuse_gpu"
            elif best_cpu_idx >= 0:
                s_ids, s_snap = self._cpu_prefix_bank.pop(best_cpu_idx)
                self._cpu_prefix_bank.append((s_ids, s_snap))
                dec_reserve = max(2048, min(budget + q_tail + 64, 4608))
                if self.reuse_prefix:
                    dec_reserve = max(dec_reserve, 4608)
                need_slots = self.vault_budget + dec_reserve
                if (
                    self._live_vault_cache is not None
                    and self._live_vault_cache.kv_quant == self.kv_quant
                    and self._live_vault_cache.csa_topk_tiles == self.csa_topk_tiles
                    and self._live_vault_cache.max_global_slots >= prompt_len + budget + 64
                    and self._live_vault_cache.max_global_slots >= need_slots
                ):
                    sc = self._live_vault_cache
                    sc.pin_prefix = eff_pin
                else:
                    self._live_vault_cache = None
                    self._live_token_ids = []
                    sc = VaultInklingCache(
                        self.model.config.text_config,
                        tokenizer=self.tokenizer,
                        global_budget=self.vault_budget,
                        decode_reserve=dec_reserve,
                        sliding_window=self.sliding_window,
                        pin_prefix=eff_pin,
                        vault_recall=self.vault_recall,
                        kv_quant=self.kv_quant,
                        csa_topk_tiles=self.csa_topk_tiles,
                        kv_stride=self.kv_stride,
                        device=self.device,
                        dtype=torch.bfloat16,
                    )
                sc.restore_exact_from_cpu(s_snap)
                start_offset = best_cpu_len
                reused_prefix_tokens = start_offset
                reuse_mode_label = "exact_full_reuse_cpu"
            else:
                if self._live_vault_cache is not None:
                    self._live_vault_cache = None
                    self._live_token_ids = []
                dec_reserve = max(2048, min(budget + q_tail + 64, 4608))
                if self.reuse_prefix:
                    dec_reserve = max(dec_reserve, 4608)
                sc = VaultInklingCache(
                    self.model.config.text_config,
                    tokenizer=self.tokenizer,
                    global_budget=self.vault_budget,
                    decode_reserve=dec_reserve,
                    sliding_window=self.sliding_window,
                    pin_prefix=eff_pin,
                    vault_recall=self.vault_recall,
                    kv_quant=self.kv_quant,
                    csa_topk_tiles=self.csa_topk_tiles,
                    kv_stride=self.kv_stride,
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                start_offset = 0
                reuse_mode_label = "exact_full"

            # Identify exact shared-prefix checkpoint boundary (e.g. swarm role split or common prefix with last turn)
            checkpoint_len = 0
            if self.reuse_prefix and prompt_len <= self.vault_budget:
                marker_pos = self._find_subseq_start(prompt_ids_list, self._get_role_marker_ids(), min_pos=256)
                if marker_pos > start_offset and marker_pos < prompt_len:
                    checkpoint_len = marker_pos
                elif self._last_prompt_ids:
                    cpl = self._common_prefix_len(prompt_ids_list, self._last_prompt_ids)
                    if cpl > max(start_offset, 255) and cpl < prompt_len:
                        checkpoint_len = cpl

            body_end = prompt_len - q_tail
            chunk_sz = self.vault_chunk_size
            _VAULT_PREFILL_MODE[0] = True
            try:
                last_h = None
                c0 = start_offset
                while c0 < body_end:
                    c1 = min(c0 + chunk_sz, body_end)
                    if checkpoint_len > c0 and checkpoint_len < c1:
                        c1 = checkpoint_len
                    chunk = input_ids[:, c0:c1]
                    pos_c = torch.arange(c0, c1, device=self.device, dtype=torch.long).unsqueeze(0)
                    sc.begin_chunk(c0)
                    h_c = self.model.model(
                        input_ids=chunk, attention_mask=mask_none, position_ids=pos_c, cache=sc, use_cache=True
                    ).last_hidden_state
                    sc.commit_chunk(prompt_ids_list[c0:c1], h_c)
                    if checkpoint_len > 0 and c1 == checkpoint_len:
                        self._save_cpu_prefix_snapshot(prompt_ids_list[:c1], sc)
                    last_h = h_c[:, -1:, :]
                    c0 = c1
                if q_tail > 0:
                    vault_info = sc.prepare_for_decode(prompt_ids_list[body_end:])
                    chunk = input_ids[:, body_end:prompt_len]
                    pos_c = torch.arange(body_end, prompt_len, device=self.device, dtype=torch.long).unsqueeze(0)
                    sc.begin_chunk(body_end)
                    h_c = self.model.model(
                        input_ids=chunk, attention_mask=mask_none, position_ids=pos_c, cache=sc, use_cache=True
                    ).last_hidden_state
                    sc.append_question_tail_direct(q_tail)
                    last_h = h_c[:, -1:, :]
                else:
                    vault_info = {
                        "mode": reuse_mode_label,
                        "kv_quant": sc.kv_quant,
                        "reused_prefix": reused_prefix_tokens,
                        "matched_segs": 0,
                        "n_valid_global": sc.n_valid_global,
                        "vram_mb": round(sc.vram_mb(), 1),
                    }
            finally:
                _VAULT_PREFILL_MODE[0] = False
            first_logits = self.model.logit_softcap(self.model.lm_head(last_h).float())[0, -1]
            if self.eagle_drafter is not None and last_h is not None:
                eagle_h_cur = last_h[0, -1].detach().clone()
                if h_c is not None and h_c.shape[1] >= 2:
                    t_tail = prompt_ids_list[-int(h_c.shape[1]) + 1 :]
                    self.eagle_drafter.prefill_tail(h_c[0, :-1].detach(), t_tail)
                else:
                    self.eagle_drafter.reset()
        else:
            _vg = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_varloop_gate", None)
            _vg_mode = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_varloop_mode", "p3")
            if _vg is not None and _vg_mode not in ("p3", "p2_exit"):
                _orig_np = int(self.model.config.text_config.loop_num_passes)
                self.model.config.text_config.loop_num_passes = _orig_np + _vg.extra_passes
                try:
                    sc = StaticCache(config=self.model.config.text_config, max_cache_len=self.max_cache_len)
                finally:
                    self.model.config.text_config.loop_num_passes = _orig_np
            else:
                sc = StaticCache(config=self.model.config.text_config, max_cache_len=self.max_cache_len)
            _PREFILL_KV_LEN[0] = prompt_len
            try:
                if self.eagle_drafter is not None:
                    h_pre = self.model.model(input_ids=input_ids, cache=sc, use_cache=True).last_hidden_state
                    eagle_h_cur = h_pre[0, -1].detach().clone()
                    if h_pre.shape[1] >= 2:
                        self.eagle_drafter.prefill_tail(h_pre[0, -192:-1].detach(), prompt_ids_list[-min(191, h_pre.shape[1] - 1) :])
                    else:
                        self.eagle_drafter.reset()
                    out = type("_Out", (), {"logits": self.model.logit_softcap(self.model.lm_head(h_pre[:, -1:, :]).float())})()
                else:
                    out = self.model(input_ids=input_ids, cache=sc, use_cache=True, logits_to_keep=1)
            finally:
                _PREFILL_KV_LEN[0] = None
            if prompt_len > self.sliding_window:
                shift = prompt_len & (self.sliding_window - 1)
                if shift != 0:
                    for layer in sc.layers:
                        if getattr(layer, "is_sliding", False) and layer.keys is not None:
                            layer.keys.copy_(layer.keys.roll(shift, dims=-2))
                            layer.values.copy_(layer.values.roll(shift, dims=-2))
            first_logits = out.logits[0, -1]
        torch.cuda.synchronize()
        prefill_ms = (time.time() - t_pre) * 1000.0

        tok0 = self._sample_next(first_logits, [], temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, gen)
        gen_ids = [tok0]
        if tok0 == self.eos_id:
            sc_stride_stats = sc.stride_stats() if (use_vault and isinstance(sc, VaultInklingCache)) else None
            self._last_gen_ids = list(gen_ids)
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
                "vault": {**vault_info, **({"stride_kv": sc_stride_stats} if use_vault else {})},
                "speculative": {"enabled": can_spec, "verify_calls": 0, "draft_tokens_proposed": 0, "draft_tokens_accepted": 0, "avg_tokens_per_verify": 0.0, "t1_steps": 0, "spec_tokens": 0},
            }
            return self.tokenizer.decode(gen_ids, skip_special_tokens=False), 1, 0.0, prefill_ms

        in_thinking = tok0 == TOK_CONTENT_THINKING
        in_answer = tok0 == TOK_CONTENT_TEXT
        _set_kb_scale(_kb_base_scale if (in_thinking or not _kb_think_only) else 0.0)
        think_tokens: List[int] = []
        answer_tokens: List[int] = []
        total_think_tokens = 0
        completed_answer_blocks = 0
        thinking_closed_by_guard = False
        thinking_capped = False
        loop_broken = False
        grace_left = -1
        forced_queue: List[int] = []
        finish_reason = "cache_full" if (not use_vault and cache_room <= int(max_new_tokens)) else "length"

        close_think_seq = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL] if tools else [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
        _stops = [s for s in (stop_strings or []) if isinstance(s, str) and s]
        _s_think_ids: List[int] = []
        _s_think_sent = 0
        _s_ans_ids: List[int] = []
        _s_ans_sent = 0
        in_tool_json = False
        tool_json_tokens = 0

        def _flush_stream(kind: str, force: bool = False) -> bool:
            nonlocal _s_think_sent, _s_ans_sent, finish_reason
            if on_delta is None and not _stops:
                return False
            if kind == "reasoning":
                if not _s_think_ids or (not force and (len(_s_think_ids) & 3) != 0):
                    return False
                full = self.tokenizer.decode(_s_think_ids, skip_special_tokens=True)
                if not force and full.endswith("\ufffd"):
                    return False
                delta = full[_s_think_sent:]
                if delta:
                    _s_think_sent = len(full)
                    if on_delta is not None:
                        on_delta("reasoning", delta)
                return False
            if not _s_ans_ids or (not force and (len(_s_ans_ids) & 3) != 0 and not _stops):
                return False
            full = self.tokenizer.decode(_s_ans_ids, skip_special_tokens=True)
            if not force and full.endswith("\ufffd"):
                return False
            hit_stop = False
            cut_pos = len(full)
            if _stops:
                for st_s in _stops:
                    idx = full.find(st_s)
                    if idx != -1 and idx < cut_pos:
                        cut_pos = idx
                        hit_stop = True
            safe_end = cut_pos
            if not hit_stop and _stops and not force:
                max_hold = max(len(st_s) for st_s in _stops) - 1
                safe_end = max(_s_ans_sent, len(full) - max_hold)
            delta = full[_s_ans_sent:safe_end]
            if delta:
                _s_ans_sent = safe_end
                if on_delta is not None:
                    on_delta("content", delta)
            if hit_stop:
                finish_reason = "stop"
                return True
            return False

        def _handle_emitted_token(nxt: int) -> bool:
            nonlocal in_thinking, in_answer, in_tool_json, tool_json_tokens, total_think_tokens, completed_answer_blocks
            nonlocal thinking_closed_by_guard, thinking_capped, loop_broken, grace_left, forced_queue, finish_reason
            nonlocal _s_think_sent, _s_ans_sent
            gen_ids.append(nxt)
            if nxt == self.eos_id:
                _flush_stream("reasoning", force=True)
                _flush_stream("content", force=True)
                in_tool_json = False
                finish_reason = "stop"
                return True

            if nxt == TOK_CONTENT_THINKING:
                _flush_stream("content", force=True)
                in_answer = False
                in_tool_json = False
                if thinking_closed_by_guard or (eff_max_think > 0 and total_think_tokens >= eff_max_think):
                    if completed_answer_blocks > 0:
                        gen_ids.pop()  # drop stray <|content_thinking|>
                        if gen_ids and gen_ids[-1] == TOK_MESSAGE_MODEL:
                            gen_ids.pop()
                        finish_reason = "stop"
                        return True
                    in_thinking = False
                    _set_kb_scale(0.0)
                    forced_queue = list(close_think_seq)
                else:
                    in_thinking = True
                    _set_kb_scale(_kb_base_scale)
                    think_tokens.clear()
                    _s_think_ids.clear()
                    _s_think_sent = 0
                    grace_left = -1
            elif nxt == TOK_CONTENT_TEXT:
                _flush_stream("reasoning", force=True)
                in_thinking = False
                in_tool_json = False
                in_answer = True
                _set_kb_scale(0.0 if _kb_think_only else _kb_base_scale)
                _s_ans_ids.clear()
                _s_ans_sent = 0
                grace_left = -1
            elif nxt == TOK_CONTENT_INVOKE_TOOL_JSON:
                _flush_stream("reasoning", force=True)
                _flush_stream("content", force=True)
                in_thinking = False
                in_answer = False
                in_tool_json = True
                _set_kb_scale(0.0)
                tool_json_tokens = 0
                grace_left = -1
                if on_delta is not None:
                    on_delta("tool_progress", "0")
            elif nxt == TOK_END_MESSAGE:
                _flush_stream("reasoning", force=True)
                _flush_stream("content", force=True)
                if in_answer and answer_tokens:
                    completed_answer_blocks += 1
                in_thinking = False
                in_answer = False
                in_tool_json = False
                _set_kb_scale(0.0)
                grace_left = -1
            elif in_tool_json:
                tool_json_tokens += 1
                if on_delta is not None and (tool_json_tokens % 24 == 0):
                    on_delta("tool_progress", str(tool_json_tokens))
            elif in_thinking:
                think_tokens.append(nxt)
                total_think_tokens += 1
                if on_delta is not None:
                    _s_think_ids.append(nxt)
                    _flush_stream("reasoning", force=False)
                hit_loop = loop_guard and len(think_tokens) >= 48 and _detect_token_loop(think_tokens)
                if hit_loop:
                    _flush_stream("reasoning", force=True)
                    in_thinking = False
                    _set_kb_scale(0.0)
                    thinking_closed_by_guard = True
                    loop_broken = True
                    grace_left = -1
                    forced_queue = list(close_think_seq)
                elif eff_max_think > 0 and total_think_tokens >= eff_max_think:
                    if grace_left < 0:
                        grace_left = 32
                    tok_piece = self.tokenizer.decode([nxt], skip_special_tokens=False)
                    at_boundary = any(ch in tok_piece for ch in ("\n", ".", "!", "?"))
                    if at_boundary or grace_left == 0:
                        _flush_stream("reasoning", force=True)
                        in_thinking = False
                        _set_kb_scale(0.0)
                        thinking_closed_by_guard = True
                        thinking_capped = True
                        grace_left = -1
                        forced_queue = list(close_think_seq)
                    else:
                        grace_left -= 1
            elif in_answer:
                answer_tokens.append(nxt)
                if on_delta is not None or _stops:
                    _s_ans_ids.append(nxt)
                    if _flush_stream("content", force=False):
                        return True
                if loop_guard and len(answer_tokens) >= 160 and _detect_token_loop(answer_tokens, min_period=24, max_period=64, min_repeats=5):
                    _flush_stream("content", force=True)
                    loop_broken = True
                    finish_reason = "answer_loop"
                    return True
            return False

        cur_pos = prompt_len
        cur_tok = tok0
        if _eng is not None and _eng_tbl is not None:
            _eng_tbl.init_stream(prompt_ids_list)
            _eng.update_stream_vec(_eng_tbl.lookup_step(cur_tok))
        g_inp = torch.tensor([[cur_tok]], device=self.device, dtype=torch.long)
        g_pos_ids = torch.tensor([[cur_pos]], device=self.device, dtype=torch.long)
        _GRAPH_POS[0] = g_pos_ids

        _vg = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_active_varloop_gate", None)
        _vg_mode = getattr(getattr(getattr(self.model, "model", None), "language_model", None), "_varloop_mode", "p3")
        _vg_no_graph = (_vg is not None and _vg_mode in ("adaptive", "adaptive_234"))
        g: Optional[torch.cuda.CUDAGraph] = None if _vg_no_graph else torch.cuda.CUDAGraph()
        g_reuse: Optional[torch.cuda.CUDAGraph] = None
        g_t5: Optional[torch.cuda.CUDAGraph] = None
        g_com: Optional[torch.cuda.CUDAGraph] = None
        g_logits: Optional[torch.Tensor] = None
        g_reuse_logits: Optional[torch.Tensor] = None
        v_logits: Optional[torch.Tensor] = None
        drafter: Optional[PromptLookupDrafter] = None
        scratch: Optional[VerifyScratchBuffers] = None
        v_inp_cpu: Optional[torch.Tensor] = None
        spec_verify_calls = 0
        spec_draft_proposed = 0
        spec_draft_accepted = 0
        spec_tokens = 0
        t1_steps = 0
        pl_verify_calls = 0
        use_eagle = (self.eagle_drafter is not None) and can_spec and (eagle_h_cur is not None)
        _LAST_H_FINAL_BUF[0] = self._h_t1_buf if use_eagle else None

        try:
            if not _vg_no_graph:
                if use_vault:
                    sc.set_stride_reuse_mode(False)
                with torch.cuda.graph(g):
                    g_logits = self.model(
                        input_ids=g_inp,
                        attention_mask=mask_none,
                        position_ids=g_pos_ids,
                        cache=sc,
                        use_cache=True,
                        logits_to_keep=1,
                    ).logits[:, -1:]
                if use_vault and self.csa_topk_tiles > 0 and self.kv_stride > 1:
                    sc.set_stride_reuse_mode(True)
                    g_reuse = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_reuse):
                        g_reuse_logits = self.model(
                            input_ids=g_inp,
                            attention_mask=mask_none,
                            position_ids=g_pos_ids,
                            cache=sc,
                            use_cache=True,
                            logits_to_keep=1,
                        ).logits[:, -1:]
                    sc.set_stride_reuse_mode(False)
                    sc.reset_stride_state()

            if can_spec:
                hip_ext = get_hip_rdna4_ext()
                scratch = self._get_verify_scratch()
                scratch.v_inp.fill_(cur_tok)
                scratch.v_start_pos.fill_(cur_pos)
                scratch.c_n_acc.fill_(1)
                if use_vault:
                    sc.n_valid_gpu.fill_(sc.n_valid_global)
                    scratch.c_write_slot.fill_(sc.n_valid_global)
                g_t5 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_t5):
                    v_logits = fast_model_verify_t5(
                        self.model, scratch.v_inp, scratch.v_start_pos, sc, scratch, hip_ext, is_vault=use_vault
                    )
                g_com = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_com):
                    commit_verify_buffers_gpu(self.model, sc, scratch, is_vault=use_vault)
                seed_ids = (self._spec_corpus_ids + [TOK_END_MESSAGE] if self._spec_corpus_ids else []) + prompt_ids_list + [tok0]
                drafter = PromptLookupDrafter(seed_ids, max_draft=4)
                v_inp_cpu = torch.empty((1, 5), dtype=torch.long)

            torch.cuda.synchronize()
            t0 = time.time()
            while len(gen_ids) < budget:
                remaining = budget - len(gen_ids)
                draft_res = None
                draft_src = ""
                if (
                    drafter is not None
                    and g_t5 is not None
                    and g_com is not None
                    and scratch is not None
                    and v_logits is not None
                    and v_inp_cpu is not None
                    and not forced_queue
                    and remaining >= 5
                    and (not use_vault or sc.n_valid_global + 5 <= sc.max_global_slots)
                ):
                    draft_res = drafter.draft()
                    if draft_res is not None:
                        draft_src = "pl"
                    elif use_eagle and eagle_h_cur is not None:
                        e_ids = self.eagle_drafter.draft_k4(eagle_h_cur, cur_tok)
                        if e_ids is not None:
                            draft_res = (e_ids, -1)
                            draft_src = "eagle"

                if draft_res is not None:
                    draft_ids, matched_n = draft_res
                    # Keep KAN thinking->answer/tool scale flips 100% bit-exact with T=1 decode
                    if (
                        _kb is not None
                        and _kb_think_only
                        and (
                            cur_tok in (TOK_END_MESSAGE, TOK_CONTENT_TEXT)
                            or any(d in (TOK_END_MESSAGE, TOK_CONTENT_TEXT) for d in draft_ids)
                        )
                    ):
                        draft_res = None
                if draft_res is not None:
                    draft_ids, matched_n = draft_res
                    v_inp_cpu[0, 0] = cur_tok
                    v_inp_cpu[0, 1] = draft_ids[0]
                    v_inp_cpu[0, 2] = draft_ids[1]
                    v_inp_cpu[0, 3] = draft_ids[2]
                    v_inp_cpu[0, 4] = draft_ids[3]
                    scratch.v_inp.copy_(v_inp_cpu)
                    scratch.v_start_pos.fill_(cur_pos)
                    if use_vault:
                        sc.n_valid_gpu.fill_(sc.n_valid_global)
                    g_t5.replay()

                    accepted, n_draft_ok = verify_speculative_logits(
                        v_logits,
                        draft_ids,
                        gen_ids,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repeat_penalty=repeat_penalty,
                        presence_penalty=presence_penalty,
                        generator=gen,
                    )
                    emitted: List[int] = []
                    stop_now = False
                    for t_acc in accepted:
                        emitted.append(t_acc)
                        stop_now = _handle_emitted_token(t_acc)
                        if stop_now or forced_queue or len(gen_ids) >= budget:
                            break
                    k_emit = len(emitted)
                    eff_draft_ok = min(n_draft_ok, k_emit - 1)
                    scratch.c_n_acc.fill_(k_emit)
                    if use_vault:
                        scratch.c_write_slot.fill_(sc.n_valid_global)
                    g_com.replay()
                    if use_vault:
                        for m_i in range(k_emit):
                            w_slot = sc.n_valid_global + m_i
                            if w_slot == len(sc.slot_pos_host):
                                sc.slot_pos_host.append(cur_pos + m_i)
                            elif w_slot < len(sc.slot_pos_host):
                                sc.slot_pos_host[w_slot] = cur_pos + m_i
                        sc.n_valid_global += k_emit
                        sc.seen_tokens += k_emit
                        sc.n_valid_gpu.fill_(sc.n_valid_global)
                        sc.write_slot_gpu.fill_(sc.n_valid_global)
                        sc.reset_stride_state()
                    if use_eagle and eagle_h_cur is not None:
                        self.eagle_drafter.commit_step(eagle_h_cur, cur_tok)
                        for m_i in range(k_emit - 1):
                            self.eagle_drafter.commit_step(scratch.h_final_out[m_i], emitted[m_i])
                        eagle_h_cur = scratch.h_final_out[k_emit - 1].clone()
                    cur_pos += k_emit
                    cur_tok = emitted[-1]
                    g_inp.fill_(cur_tok)
                    drafter.extend(emitted)
                    if draft_src == "pl":
                        drafter.record_outcome(matched_n, eff_draft_ok)
                        pl_verify_calls += 1
                    elif draft_src == "eagle":
                        self.eagle_drafter.record_outcome(eff_draft_ok, k_emit)
                    spec_verify_calls += 1
                    spec_draft_proposed += 4
                    spec_draft_accepted += eff_draft_ok
                    spec_tokens += k_emit
                    if stop_now:
                        break
                else:
                    g_pos_ids.fill_(cur_pos)
                    use_reuse = sc.prepare_decode_step() if use_vault else False
                    if use_reuse and g_reuse is not None and g_reuse_logits is not None:
                        g_reuse.replay()
                        _step_logits = g_reuse_logits[0, 0]
                    elif g is not None:
                        g.replay()
                        _step_logits = g_logits[0, 0]
                    else:
                        _step_logits = self.model(
                            input_ids=g_inp,
                            attention_mask=mask_none,
                            position_ids=g_pos_ids,
                            cache=sc,
                            use_cache=True,
                            logits_to_keep=1,
                        ).logits[0, 0]
                    t1_steps += 1
                    if forced_queue:
                        nxt = forced_queue.pop(0)
                    else:
                        nxt = self._sample_next(
                            _step_logits, gen_ids, temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty, gen
                        )
                    stop_now = _handle_emitted_token(nxt)
                    if use_eagle and eagle_h_cur is not None:
                        self.eagle_drafter.commit_step(eagle_h_cur, cur_tok)
                        eagle_h_cur = self._h_t1_buf.clone()
                    cur_pos += 1
                    cur_tok = nxt
                    g_inp.fill_(cur_tok)
                    if _eng is not None and _eng_tbl is not None:
                        _eng.update_stream_vec(_eng_tbl.lookup_step(cur_tok))
                    if drafter is not None:
                        drafter.extend([cur_tok])
                    if stop_now:
                        break

            _flush_stream("reasoning", force=True)
            _flush_stream("content", force=True)
            torch.cuda.synchronize()
            dt = time.time() - t0
            n_dec = max(1, len(gen_ids) - 1)
            tok_s = n_dec / max(dt, 1e-6)
        finally:
            _LAST_H_FINAL_BUF[0] = None
            _set_kb_scale(_kb_base_scale)
            _GRAPH_POS[0] = None
            g_logits = None
            g_reuse_logits = None
            v_logits = None
            for gr in (g_com, g_t5, g_reuse, g):
                if gr is not None:
                    gr.reset()
            del g_com, g_t5, g_reuse, g
            sc_stride_stats = sc.stride_stats() if (use_vault and isinstance(sc, VaultInklingCache)) else None
            expected_cached = prompt_ids_list + gen_ids[:-1]
            if (
                use_vault
                and self.reuse_prefix
                and isinstance(sc, VaultInklingCache)
                and sc.seen_tokens == len(expected_cached)
                and sc.n_valid_global == sc.seen_tokens
                and sc.seen_tokens <= self.vault_budget
            ):
                self._save_cpu_prefix_snapshot(expected_cached, sc)
                self._live_vault_cache = sc
                self._live_token_ids = expected_cached
            else:
                if self._live_vault_cache is sc:
                    self._live_vault_cache = None
                    self._live_token_ids = []
                del sc
                gc.collect()
            if prompt_ids_list:
                self._last_prompt_ids = list(prompt_ids_list)
            if self.reuse_prefix and gen_ids:
                self._append_spec_corpus(gen_ids)
            torch.cuda.synchronize()

        self._last_gen_ids = list(gen_ids)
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
            "vault": {**vault_info, **({"stride_kv": sc_stride_stats} if use_vault else {})},
            "speculative": {
                "enabled": can_spec,
                "verify_calls": spec_verify_calls,
                "pl_verify_calls": pl_verify_calls,
                "draft_tokens_proposed": spec_draft_proposed,
                "draft_tokens_accepted": spec_draft_accepted,
                "avg_tokens_per_verify": round(spec_tokens / spec_verify_calls, 2) if spec_verify_calls > 0 else 0.0,
                "t1_steps": t1_steps,
                "spec_tokens": spec_tokens,
                **({"eagle3": self.eagle_drafter.stats()} if use_eagle else {}),
            },
        }
        return self.tokenizer.decode(gen_ids, skip_special_tokens=False), len(gen_ids), tok_s, prefill_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Hyper-Fused HIP/CUDA-Graph + VAULT O(1) 100K+ inference for PRIME-Quant Inkling-2-Mini")
    ap.add_argument("--src-model", type=str, default="/data/prime_quant_models/Inkling-2-Mini")
    ap.add_argument("--checkpoint", type=str, default="/data/prime_quant_models/inkling2_mini_p2_v4_maxcomp.safetensors")
    ap.add_argument("--max-cache-len", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--vault", type=str, default="auto", choices=["auto", "on", "off"], help="VAULT O(1) 100K+ global KV eviction mode")
    ap.add_argument("--vault-budget", type=int, default=3584, help="Fixed GPU global KV slot budget for VAULT O(1) mode")
    ap.add_argument("--no-vault-recall", action="store_true", help="Strict zero-CPU-RAM O(1) VAULT mode (disables CPU segment recall archive)")
    ap.add_argument("--kv-quant", type=str, default="int8", choices=["int8", "bf16", "fp4"], help="KV cache precision for VAULT mode (int8=2x smaller, fp4=3.2x smaller E2M1)")
    ap.add_argument("--csa-topk-tiles", type=int, default=0, help="CSA2 cross-layer top-K 64-token tiles for follower global layers (0=disabled)")
    ap.add_argument(
        "--kv-stride",
        type=int,
        default=1,
        help="StrideKV periodic tile reuse stride for VAULT+CSA2 decode (1=every step, 2=reuse on odd steps; arXiv:2612.35527)",
    )
    ap.add_argument("--reuse-prefix", action="store_true", help="Reuse live KV prefix across monotonic multi-turn chat/agent turns")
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
    ap.add_argument("--no-speculative", action="store_true", help="Disable Exact Lossless T=5 Prompt-Lookup Speculative Decoding")
    ap.add_argument("--no-hip-kernels", action="store_true", help="Disable native RDNA4 HIP C++ kernels on T=1 decode (fallback to Triton)")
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
        f"ctx={args.max_cache_len} vault={args.vault} kv={args.kv_quant} spec={not args.no_speculative} hip={not args.no_hip_kernels} | "
        f"temp={temp} top_p={args.top_p} effort={args.reasoning_effort}",
        flush=True,
    )

    engine = Inkling2GraphEngine(
        model,
        tokenizer,
        max_cache_len=args.max_cache_len,
        vault_mode=args.vault,
        vault_budget=args.vault_budget,
        vault_recall=not args.no_vault_recall,
        kv_quant=args.kv_quant,
        csa_topk_tiles=args.csa_topk_tiles,
        kv_stride=args.kv_stride,
        reuse_prefix=args.reuse_prefix or args.interactive,
        speculative=not args.no_speculative,
        hip_kernels=not args.no_hip_kernels,
    )

    def _fmt_spec(st: Dict[str, object]) -> str:
        sp = st.get("speculative") or {}
        if isinstance(sp, dict) and sp.get("verify_calls", 0) > 0:
            return f" | spec={sp['avg_tokens_per_verify']:.2f} tok/verify ({sp['spec_tokens']}t/{sp['verify_calls']}v)"
        return ""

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
                engine.reset_prefix_cache()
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
            sp_s = _fmt_spec(engine.last_stats)
            if args.raw:
                print(f"\n[{n_tok} toks @ {tok_s:.2f} tok/s | prefill {pre_ms:.0f} ms{sp_s}{warn}]\n{raw}", flush=True)
            else:
                if thinking:
                    print(f"\n[Thinking]\n{thinking}\n", flush=True)
                print(f"[Assistant | {n_tok} toks @ {tok_s:.2f} tok/s | prefill {pre_ms:.0f} ms{sp_s}{warn}]\n{answer}", flush=True)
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
        sp_s = _fmt_spec(engine.last_stats)
        print(
            f"\n{'=' * 78}\n[Prompt {i + 1}] prefill={pre_ms:.1f} ms | generated={n_tok} toks @ {tok_s:.2f} tok/s{sp_s}{warn}\n{'=' * 78}",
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
