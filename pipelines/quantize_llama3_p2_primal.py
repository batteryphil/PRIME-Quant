#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Pure-Prime Asymmetric 2-Bit (`P2_G32`) + `P4_G64` LLM Quantizer & `PRIMAL` Distiller
====================================================================================
End-to-end pipeline compressing `Llama-3 8B` (`16.06 GB` BF16) into a `2.75 GiB` (`2.95 GB`)
3-bank `STH3` v2 Wave32 SWAR binary (`<= 1.11 GiB` per OpenCL buffer):

  1. `P2_G32` (`[-23, -7, +5, +17]` + signed FP16 `±d`, `G = 32`, `2.50 bpw`):
     `85.94%` of the Transformer body (`o_proj`, `gate_proj`, `up_proj`, and interior `down_proj` L2..30).
  2. `P4_G64` (`[-127..+101]` + signed FP16 `±d`, `G = 64`, `4.25 bpw`):
     `embed_tokens`, `lm_head`, `q_proj`, `k_proj`, `v_proj`, and super-weight shield `L{0, 1, 31}.down_proj`.
  3. Zero-Runtime-Overhead Offline Similarity Pre-Transforms (`FP64 -> FP32`):
     - Grouped-Query Attention (`8 KV <-> 32 Q/O`) `H_128` Walsh-Hadamard head rotation (`v_proj <-> o_proj`).
     - Balanced SwiGLU `up_proj <-> down_proj` intermediate outlier equilibration.
  4. Scale-Invariant Schur-Metric Asymmetric Cholesky-GPTQ (`gptq_quantize_prime` with `G_ts`).
  5. Two-Stage Shadowless Proximal Gauss-Newton `PRIMAL` Healing (0 FP32 master shadow weights):
     - Stage A: 8-block (`4 layers/block`) validation-gated hidden-state + cosine healing.
     - Stage B: Upper-8-layer (`L24..31 + final_norm + P4_G64 lm_head`) exact Top-128 + Tail-Bucket Token-KL.

Usage:
    python pipelines/quantize_llama3_p2_primal.py \
        --model-path /path/to/Meta-Llama-3-8B-Instruct \
        --wikitext-parquet-dir /path/to/wikitext-2-raw-v1 \
        --out-bin ./llama3_8b_p2_primal_swar.bin \
        --report ./llama3_8b_p2_primal_report.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (  # noqa: E402
    DT_P2_G32,
    DT_P4_G64,
    P2_LUT_LIST,
    P4_LUT_LIST,
    PrimalLUTLinear,
    build_hadamard_f64,
    gptq_quantize_prime,
    pack_p2_u8,
    pack_p4_u8,
    sim_x_int8_group128,
    sim_x_int8_ste,
)

MAGIC = b"STH3"
VERSION = 2
HEADER_SIZE = 65536
PAGE_ALIGN = 4096
TENSOR_ALIGN = 64
ACT_GROUP_SIZE = 128
GLOBAL_HDR_FMT = "<4sIIIIQQQQQQQIIIIIIIffIIIIIQQQQQ"
LAYER_DESC_FMT = "<IIIIQQQQQQQQQQQQQQQQII"
SUPERWEIGHT_DOWN_LAYERS = {0, 1, 31}


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


class SafetensorShardReader:
    def __init__(self, snapshot_dir: str):
        self.snapshot_dir = snapshot_dir
        idx_path = os.path.join(snapshot_dir, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            st_single = "model.safetensors"
            with safe_open(os.path.join(snapshot_dir, st_single), framework="pt", device="cpu") as f:
                self.weight_map = {k: st_single for k in f.keys()}
        self._handles: Dict[str, Any] = {}

    def get(self, name: str) -> torch.Tensor:
        fname = self.weight_map[name]
        if fname not in self._handles:
            self._handles[fname] = safe_open(os.path.join(self.snapshot_dir, fname), framework="pt", device="cpu")
        return self._handles[fname].get_tensor(name)


def precompute_rope_cos_sin(seq_len: int, head_dim: int, theta: float, device: torch.device | str) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = pos.unsqueeze(1) * inv_freq.unsqueeze(0)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).view(1, 1, seq_len, head_dim)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).view(1, 1, seq_len, head_dim)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    L = x.shape[2]
    c, s = cos[:, :, :L, :].to(x.dtype), sin[:, :, :L, :].to(x.dtype)
    h = x.shape[-1] // 2
    return x * c + torch.cat([-x[..., h:], x[..., :h]], dim=-1) * s


def dequant_lut_idx(q_idx: torch.Tensor, d_f16: torch.Tensor, dtype_code: int, out_dtype: torch.dtype) -> torch.Tensor:
    out_f, in_f = q_idx.shape
    is_p2 = dtype_code == DT_P2_G32
    G = 32 if is_p2 else 64
    lut = torch.tensor(P2_LUT_LIST if is_p2 else P4_LUT_LIST, device=q_idx.device, dtype=torch.float32)
    qv = lut[q_idx.long()].view(out_f, in_f // G, G)
    return (qv * d_f16.float().unsqueeze(-1)).reshape(out_f, in_f).to(out_dtype)


def pack_lut_to_bytes(q_idx: torch.Tensor, d_f16: torch.Tensor, dtype_code: int) -> Tuple[bytes, bytes]:
    qc = q_idx.detach().cpu().to(torch.uint8).contiguous()
    dc = d_f16.detach().cpu().to(torch.float16).contiguous()
    if dtype_code == DT_P2_G32:
        pk = pack_p2_u8(qc).numpy()
    elif dtype_code == DT_P4_G64:
        pk = pack_p4_u8(qc).numpy()
    else:
        raise ValueError(f"Unsupported dtype_code={dtype_code}")
    return pk.tobytes(), dc.numpy().astype("<f2").tobytes()


def _build_general_chat_calib(tok: Any, n_seqs: int, seq_len: int) -> torch.Tensor:
    """Builds balanced multi-turn instruction, coding, math, and literary prose sequences in Llama-3 Chat format."""
    sys_prompts = [
        "You are a precise systems engineering and numerical computing assistant. Provide clear, rigorous derivations and idiomatic C99, OpenCL, and Python code.",
        "You are an eloquent literary writer and analytical thinker. Craft vivid, atmospheric prose and maintain exact factual recall across long multi-turn conversations.",
        "You are an autonomous tool-using assistant. Emit valid structured JSON tool invocations when requested and verify numerical budgets step by step.",
    ]
    exchanges = [
        (
            "Derive why a 4-level Pure-Prime asymmetric codebook `[-23, -7, +5, +17]` with a signed FP16 block scale `±d` outperforms uniform symmetric `[-3, -1, +1, +3]` on small `G=32` neural weight blocks.",
            "Two independent properties drive the SNR gain on `G = 32` weight blocks:\n\n"
            "1. **Gaussian Voronoi Outer-to-Inner Ratio:** For `N(0, 1)`, the 4-level Lloyd-Max levels are `±0.4528` and `±1.5104`, "
            "yielding a magnitude ratio of `3.336`, whereas uniform `[-3, -1, +1, +3]` is locked at `3.000`. The prime levels "
            "`|-23 / -7| = 3.286` and `|+17 / +5| = 3.400` straddle `3.336` closely.\n"
            "2. **Zero-Overhead Polarity Flip:** Empirical `G = 32` blocks exhibit sample skewness (`E[max(|x|) / second_extremum] ≈ 1.32`). "
            "Because the IEEE-754 `FP16` scale `d` already includes a sign bit, selecting `sign(d)` aligns `-23 * d` with whichever tail is heavier at `0` extra bits per weight.",
            "Write a clean PyTorch round-trip packer and unpacker for `P2_G32` (`4` two-bit indices per `uint8`).",
            "```python\nimport torch\n\ndef pack_p2_u8(q: torch.Tensor) -> torch.Tensor:\n"
            "    u = q.to(torch.uint8).contiguous()\n"
            "    return (u[:, 0::4] | (u[:, 1::4] << 2) | (u[:, 2::4] << 4) | (u[:, 3::4] << 6)).contiguous()\n\n"
            "def unpack_p2_u8(pk: torch.Tensor) -> torch.Tensor:\n"
            "    out = torch.empty((pk.shape[0], pk.shape[1] * 4), dtype=torch.uint8, device=pk.device)\n"
            "    for k in range(4):\n"
            "        out[:, k::4] = (pk >> (2 * k)) & 0x03\n"
            "    return out\n```",
        ),
        (
            "Emit a structured JSON tool call to inspect GPU memory via `rocm-smi` and record a benchmark checkpoint.",
            '```json\n{\n  "tool_calls": [\n    {"name": "run_shell", "arguments": {"command": "rocm-smi --showmeminfo vram"}},\n'
            '    {"name": "record_metric", "arguments": {"suite": "prime_quant_p2", "target_bpw": 2.50}}\n  ]\n}\n```',
            "If a 16,303 MB GPU holds a 2,952 MB 8B LLM and a 6,014 MB 4-bit 3D video diffusion stack, how much VRAM remains for activations?",
            "Subtracting both resident stacks from total device memory:\n"
            "- Remaining after 8B LLM: `16,303 MB - 2,952 MB = 13,351 MB`\n"
            "- Remaining after 3D video stack: `13,351 MB - 6,014 MB = 7,337 MB` (`7.17 GiB` free headroom).",
        ),
        (
            "Write an atmospheric opening paragraph set in a rain-swept Edinburgh bookshop at midnight.",
            "Rain lashed against the tall leaded panes of Victoria Street, turning the slick basalt cobblestones outside into "
            "ribbons of amber lantern-light while the heavy oak door clicked shut against the storm. Inside, the air carried "
            "two centuries of cedarwood, damp wool, and linen-rag paper. A single brass lamp burned beside the ledger desk, "
            "casting warm gold across towering shelves of gilded folio spines while the banked peat hearth settled with a quiet hiss.",
            "Continue the scene as the archivist opens an astronomy folio from 1672.",
            "Setting the lantern beside an oak reading stand, the archivist untied the faded crimson ribbon and lifted the calfskin "
            "cover. Copperplate star charts unfolded across thick laid paper, their engraved lunar eclipses and marginal ink "
            "calculations still crisp after three hundred winters.",
        ),
    ]
    all_ids: List[int] = []
    idx = 0
    target = n_seqs * seq_len + 512
    while len(all_ids) < target:
        sp = sys_prompts[idx % len(sys_prompts)]
        u1, a1, u2, a2 = exchanges[idx % len(exchanges)]
        if idx >= len(exchanges):
            sp = f"{sp} [Calibration Window #{idx + 1}]"
        txt = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sp}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{u1}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{a1}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{u2}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{a2}<|eot_id|>"
        )
        all_ids.extend(tok.encode(txt, add_special_tokens=False))
        idx += 1
    return torch.tensor(all_ids[: n_seqs * seq_len], dtype=torch.long).view(n_seqs, seq_len)


def load_calib_and_eval_sets(
    tok: Any,
    wt2_parquet_dir: Optional[str],
    n_wt2_cal: int = 32,
    n_chat_cal: int = 32,
    n_wt2_test: int = 20,
    seq_len: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    chat_cal = _build_general_chat_calib(tok, n_chat_cal, seq_len)
    if wt2_parquet_dir and os.path.isdir(wt2_parquet_dir):
        import pyarrow.parquet as pq

        train_pq = os.path.join(wt2_parquet_dir, "train-00000-of-00001.parquet")
        test_pq = os.path.join(wt2_parquet_dir, "test-00000-of-00001.parquet")
        train_rows = [t for t in pq.read_table(train_pq, columns=["text"])["text"].to_pylist() if t and t.strip()]
        test_rows = [t for t in pq.read_table(test_pq, columns=["text"])["text"].to_pylist() if t and t.strip()]
        train_toks = tok.encode("\n\n".join(train_rows[:4500]), add_special_tokens=False)
        wt2_cal = torch.tensor(train_toks[: n_wt2_cal * seq_len], dtype=torch.long).view(n_wt2_cal, seq_len)

        calib_list = []
        for i in range(max(n_wt2_cal, n_chat_cal)):
            if i < n_wt2_cal:
                calib_list.append(wt2_cal[i])
            if i < n_chat_cal:
                calib_list.append(chat_cal[i])
        calib_ids = torch.stack(calib_list, dim=0)

        test_toks = tok.encode("\n\n".join(test_rows), add_special_tokens=False)
        n_tok = n_wt2_test * seq_len
        test_ids = torch.tensor(test_toks[:n_tok], dtype=torch.long).view(n_wt2_test, seq_len)
        test_words = float(max(1, len(tok.decode(test_toks[:n_tok], skip_special_tokens=True).split())))
        return calib_ids, test_ids, test_words

    extra = _build_general_chat_calib(tok, n_wt2_cal + n_wt2_test, seq_len)
    calib_ids = torch.cat([extra[:n_wt2_cal], chat_cal], dim=0)
    test_ids = extra[n_wt2_cal:]
    test_words = float(max(1, len(tok.decode(test_ids.reshape(-1).tolist(), skip_special_tokens=True).split())))
    return calib_ids, test_ids, test_words


class StudentLlama3Layer(nn.Module):
    """OpenCL-faithful Llama-3 student layer with FP16 KV STE + Group-128 INT8 activation STE."""

    def __init__(
        self,
        in_norm: torch.Tensor,
        post_norm: torch.Tensor,
        q_idx: torch.Tensor, q_d: torch.Tensor,
        k_idx: torch.Tensor, k_d: torch.Tensor,
        v_idx: torch.Tensor, v_d: torch.Tensor,
        o_idx: torch.Tensor, o_d: torch.Tensor,
        g_idx: torch.Tensor, g_d: torch.Tensor,
        u_idx: torch.Tensor, u_d: torch.Tensor,
        dn_idx: torch.Tensor, dn_d: torch.Tensor,
        dn_dtype: int,
        grad_accum: int = 2,
        rms_eps: float = 1e-5,
    ):
        super().__init__()
        self.rms_eps = rms_eps
        self.in_norm = nn.Parameter(in_norm.detach().float().clone(), requires_grad=True)
        self.post_norm = nn.Parameter(post_norm.detach().float().clone(), requires_grad=True)
        self.register_buffer("q_idx", q_idx.to(torch.uint8).contiguous())
        self.register_buffer("q_d", q_d.to(torch.float16).contiguous())
        self.register_buffer("k_idx", k_idx.to(torch.uint8).contiguous())
        self.register_buffer("k_d", k_d.to(torch.float16).contiguous())
        self.register_buffer("v_idx", v_idx.to(torch.uint8).contiguous())
        self.register_buffer("v_d", v_d.to(torch.float16).contiguous())

        self.o_proj = PrimalLUTLinear(o_idx, o_d, DT_P2_G32, grad_accum=grad_accum)
        self.gate_proj = PrimalLUTLinear(g_idx, g_d, DT_P2_G32, grad_accum=grad_accum)
        self.up_proj = PrimalLUTLinear(u_idx, u_d, DT_P2_G32, grad_accum=grad_accum)
        self.down_proj = PrimalLUTLinear(dn_idx, dn_d, dn_dtype, grad_accum=grad_accum)

    def primal_modules(self) -> List[PrimalLUTLinear]:
        return [self.o_proj, self.gate_proj, self.up_proj, self.down_proj]

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = h.shape
        hf = h.float()
        xn = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * self.in_norm).to(h.dtype)
        xq = sim_x_int8_ste(xn)

        qw = dequant_lut_idx(self.q_idx, self.q_d, DT_P4_G64, h.dtype)
        kw = dequant_lut_idx(self.k_idx, self.k_d, DT_P4_G64, h.dtype)
        vw = dequant_lut_idx(self.v_idx, self.v_d, DT_P4_G64, h.dtype)

        q = apply_rope(F.linear(xq, qw).view(B, L, 32, 128).transpose(1, 2), cos, sin)
        k = apply_rope(F.linear(xq, kw).view(B, L, 8, 128).transpose(1, 2), cos, sin)
        v = F.linear(xq, vw).view(B, L, 8, 128).transpose(1, 2)
        del qw, kw, vw

        k_f16 = k + (k.detach().to(torch.float16).to(k.dtype) - k.detach())
        v_f16 = v + (v.detach().to(torch.float16).to(v.dtype) - v.detach())
        att = F.scaled_dot_product_attention(q, k_f16.repeat_interleave(4, dim=1), v_f16.repeat_interleave(4, dim=1), is_causal=True)
        h = h + self.o_proj(att.transpose(1, 2).contiguous().view(B, L, D))

        hf2 = h.float()
        xn2 = (hf2 * torch.rsqrt(hf2.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * self.post_norm).to(h.dtype)
        sw = F.silu(self.gate_proj(xn2)) * self.up_proj(xn2)
        return h + self.down_proj(sw)


@torch.no_grad()
def forward_bf16_layer_batch(
    h_cpu: torch.Tensor,
    in_n: torch.Tensor,
    pst_n: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    vw: torch.Tensor,
    ow: torch.Tensor,
    gw: torch.Tensor,
    uw: torch.Tensor,
    dw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rms_eps: float,
    batch_sz: int = 8,
) -> torch.Tensor:
    dev = qw.device
    out_cpu = torch.empty_like(h_cpu)
    for i in range(0, h_cpu.shape[0], batch_sz):
        hb = h_cpu[i : i + batch_sz].to(dev, dtype=torch.bfloat16)
        B, L, D = hb.shape
        xn = (hb.float() * torch.rsqrt(hb.float().pow(2).mean(-1, keepdim=True) + rms_eps) * in_n.float()).to(torch.bfloat16)
        q = apply_rope(F.linear(xn, qw).view(B, L, 32, 128).transpose(1, 2), cos, sin)
        k = apply_rope(F.linear(xn, kw).view(B, L, 8, 128).transpose(1, 2), cos, sin)
        v = F.linear(xn, vw).view(B, L, 8, 128).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True)
        hb = hb + F.linear(att.transpose(1, 2).contiguous().view(B, L, D), ow)
        xn2 = (hb.float() * torch.rsqrt(hb.float().pow(2).mean(-1, keepdim=True) + rms_eps) * pst_n.float()).to(torch.bfloat16)
        hb = hb + F.linear(F.silu(F.linear(xn2, gw)) * F.linear(xn2, uw), dw)
        out_cpu[i : i + batch_sz] = hb.cpu()
    return out_cpu


@torch.no_grad()
def forward_student_layer_batch(
    layer: StudentLlama3Layer,
    h_cpu: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_sz: int = 4,
) -> torch.Tensor:
    dev = layer.in_norm.device
    out_cpu = torch.empty_like(h_cpu)
    layer.eval()
    for i in range(0, h_cpu.shape[0], batch_sz):
        hb = h_cpu[i : i + batch_sz].to(device=dev, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ob = layer(hb, cos, sin)
        out_cpu[i : i + batch_sz] = ob.to(h_cpu.dtype).cpu()
    return out_cpu


@torch.no_grad()
def eval_ppl_from_hidden(
    h_test_cpu: torch.Tensor,
    test_ids_cpu: torch.Tensor,
    norm_w_gpu: torch.Tensor,
    lm_w_gpu: torch.Tensor,
    rms_eps: float,
    test_words: float,
    quantize_act: bool,
) -> Dict[str, float]:
    dev = lm_w_gpu.device
    nll_sum = 0.0
    n_pred = 0
    for i in range(h_test_cpu.shape[0]):
        h = h_test_cpu[i : i + 1].to(device=dev, dtype=torch.float32)
        hn = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + rms_eps) * norm_w_gpu.float()
        if quantize_act:
            hn = sim_x_int8_group128(hn)
        lg = F.linear(hn[:, :-1, :].to(lm_w_gpu.dtype), lm_w_gpu)[0].float()
        tgt = test_ids_cpu[i, 1:].to(dev)
        nll_sum += float(F.cross_entropy(lg, tgt, reduction="sum").item())
        n_pred += int(tgt.numel())
    return {
        "token_ppl": round(math.exp(nll_sum / max(1, n_pred)), 4),
        "word_ppl": round(math.exp(nll_sum / max(1.0, test_words)), 4),
        "nll_nats_per_tok": round(nll_sum / max(1, n_pred), 5),
    }


def _block_discrepancy_loss(hs: torch.Tensor, ht: torch.Tensor) -> torch.Tensor:
    hs_f, ht_f = hs.float(), ht.float()
    rel_mse = (hs_f - ht_f).pow(2).mean() / ht_f.pow(2).mean().clamp(min=1e-8)
    cos_pen = 1.0 - F.cosine_similarity(hs_f.reshape(-1, hs_f.shape[-1]), ht_f.reshape(-1, ht_f.shape[-1]), dim=-1).mean()
    return rel_mse + 0.5 * cos_pen


def heal_block_primal(
    blk_idx: int,
    layers: List[StudentLlama3Layer],
    hs_in_cpu: torch.Tensor,
    ht_out_cpu: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_train: int,
    steps: int = 72,
    grad_accum: int = 2,
    batch_per_micro: int = 2,
) -> Dict[str, Any]:
    dev = layers[0].in_norm.device
    train_hs, train_ht = hs_in_cpu[:n_train], ht_out_cpu[:n_train]
    val_hs, val_ht = hs_in_cpu[n_train:], ht_out_cpu[n_train:]

    p_mods: List[PrimalLUTLinear] = []
    lm_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = []
    for ly in layers:
        norm_params.extend([ly.in_norm, ly.post_norm])
        for pm in ly.primal_modules():
            pm.grad_accum = grad_accum
            p_mods.append(pm)
            lm_params.append(pm.log_mul)

    @torch.no_grad()
    def eval_val() -> float:
        tot, cnt = 0.0, 0
        for i in range(0, val_hs.shape[0], 2):
            x = val_hs[i : i + 2].to(device=dev, dtype=torch.bfloat16)
            t = val_ht[i : i + 2].to(device=dev, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ly in layers:
                    x = ly(x, cos, sin)
            tot += float(_block_discrepancy_loss(x, t).item()) * x.shape[0]
            cnt += x.shape[0]
        return tot / max(1, cnt)

    def snapshot_state() -> Dict[str, Any]:
        return {
            "q_idx": [m.q_idx.detach().cpu().clone() for m in p_mods],
            "log_mul": [m.log_mul.detach().cpu().clone() for m in p_mods],
            "norms": [p.detach().cpu().clone() for p in norm_params],
        }

    @torch.no_grad()
    def restore_state(st: Dict[str, Any]) -> None:
        for m, q_c, lm_c in zip(p_mods, st["q_idx"], st["log_mul"]):
            m.q_idx.copy_(q_c.to(dev))
            m.log_mul.copy_(lm_c.to(dev))
        for p, nc in zip(norm_params, st["norms"]):
            p.copy_(nc.to(dev))

    init_val = eval_val()
    best_val, best_st, best_flips = init_val, snapshot_state(), 0
    base_lr_lm, base_lr_nm = 8.0e-3, 1.5e-4
    opt = torch.optim.AdamW([
        {"params": lm_params, "lr": base_lr_lm, "weight_decay": 0.0},
        {"params": norm_params, "lr": base_lr_nm, "weight_decay": 0.0},
    ])

    rng = torch.Generator().manual_seed(1337 + blk_idx * 97)
    perm = torch.randperm(train_hs.shape[0], generator=rng).tolist()
    cursor, warmup, total_flips = 0, 6, 0

    for step in range(1, steps + 1):
        lr_m = (step / float(warmup)) if step <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        opt.param_groups[0]["lr"] = base_lr_lm * lr_m
        opt.param_groups[1]["lr"] = base_lr_nm * lr_m

        cos_v = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps - 1)))
        v_gain = (0.16 + 0.22 * cos_v) if step > warmup else 0.0
        thresh = int(round(30 - 6 * cos_v))
        max_flips_mat = max(8, int(round(8 + 16 * cos_v)))
        for m in p_mods:
            m.vote_gain = v_gain

        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            idxs = []
            for _k in range(batch_per_micro):
                if cursor >= len(perm):
                    perm = torch.randperm(train_hs.shape[0], generator=rng).tolist()
                    cursor = 0
                idxs.append(perm[cursor])
                cursor += 1
            x = train_hs[idxs].to(device=dev, dtype=torch.bfloat16)
            t = train_ht[idxs].to(device=dev, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ly in layers:
                    x = torch.utils.checkpoint.checkpoint(ly, x, cos, sin, use_reentrant=False)
                loss = _block_discrepancy_loss(x, t) / float(grad_accum)
            loss.backward()

        torch.nn.utils.clip_grad_norm_(lm_params + norm_params, 1.0)
        opt.step()
        if step > warmup:
            for m in p_mods:
                total_flips += m.apply_lut_step_capped(thresh, max_flips_mat)
        if step in (steps // 2, steps):
            cur_v = eval_val()
            if cur_v < best_val:
                best_val, best_st, best_flips = cur_v, snapshot_state(), total_flips

    restore_state(best_st)
    return {"block": blk_idx, "val_loss_before": round(init_val, 6), "val_loss_after": round(best_val, 6), "committed_flips": best_flips}


def heal_upper_head_kl_primal(
    upper_layers: List[StudentLlama3Layer],
    final_norm_param: nn.Parameter,
    lm_w_deq_bf16: torch.Tensor,
    hs_l24_cpu: torch.Tensor,
    ht_l32_cpu: torch.Tensor,
    calib_ids_cpu: torch.Tensor,
    teach_top_val_cpu: torch.Tensor,
    teach_top_idx_cpu: torch.Tensor,
    teach_lse_t2_cpu: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_train: int,
    rms_eps: float = 1e-5,
    steps: int = 140,
    grad_accum: int = 4,
    temp: float = 2.0,
) -> Dict[str, Any]:
    dev = lm_w_deq_bf16.device
    p_mods: List[PrimalLUTLinear] = []
    lm_params: List[nn.Parameter] = []
    norm_params: List[nn.Parameter] = [final_norm_param]
    for ly in upper_layers:
        norm_params.extend([ly.in_norm, ly.post_norm])
        for pm in ly.primal_modules():
            pm.grad_accum = grad_accum
            pm.vote_buf.zero_()
            pm.ema_initialized = False
            pm.gw_rms_ema = 0.0
            pm.u_rms_ema = 0.0
            p_mods.append(pm)
            lm_params.append(pm.log_mul)

    def _kl_value_and_grad(
        s_logits_bf16: torch.Tensor,
        t_val_f16: torch.Tensor,
        t_idx_i32: torch.Tensor,
        t_lse_f32: torch.Tensor,
        tgt_ids: torch.Tensor,
        need_grad: bool,
    ) -> Tuple[float, Optional[torch.Tensor]]:
        N, _ = s_logits_bf16.shape
        t_idx = t_idx_i32.long()
        log_pt_top = (t_val_f16.float() / temp) - t_lse_f32.float().unsqueeze(-1)
        pt_top = log_pt_top.exp()
        pt_tail = (1.0 - pt_top.sum(dim=-1, keepdim=True)).clamp(min=1e-7)

        s_sc = s_logits_bf16.detach().float() / temp
        lse_s = torch.logsumexp(s_sc, dim=-1, keepdim=True)
        log_ps_top = s_sc.gather(1, t_idx) - lse_s
        ps_top = log_ps_top.exp()
        ps_tail = (1.0 - ps_top.sum(dim=-1, keepdim=True)).clamp(min=1e-7)

        kl_tok = (pt_top * (log_pt_top - log_ps_top)).sum(dim=-1) + (pt_tail * (pt_tail.log() - ps_tail.log())).squeeze(-1)
        ce_val = F.cross_entropy(s_logits_bf16[:-1].detach().float(), tgt_ids[1:], reduction="mean")
        loss_val = float(((temp * temp) * kl_tok.mean() + 0.05 * ce_val).item())
        if not need_grad:
            return loss_val, None

        ps_all = (s_sc - lse_s).exp()
        g = ps_all * (1.0 - (pt_tail / ps_tail))
        g.scatter_(1, t_idx, ps_top - pt_top)
        g.mul_(temp / float(N))
        ps_t1 = F.softmax(s_logits_bf16[:-1].detach().float(), dim=-1)
        ps_t1.scatter_add_(1, tgt_ids[1:].unsqueeze(1), torch.full((N - 1, 1), -1.0, device=dev))
        g[:-1].add_(ps_t1, alpha=0.05 / float(max(1, N - 1)))
        return loss_val, g.to(s_logits_bf16.dtype)

    n_val = max(1, hs_l24_cpu.shape[0] - n_train)

    @torch.no_grad()
    def eval_val_kl() -> float:
        tot = 0.0
        for vi in range(n_train, hs_l24_cpu.shape[0]):
            x = hs_l24_cpu[vi : vi + 1].to(device=dev, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ly in upper_layers:
                    x = ly(x, cos, sin)
                xf = x.float()
                xn = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + rms_eps) * final_norm_param).to(torch.bfloat16)
                xq = sim_x_int8_group128(xn.float()).to(torch.bfloat16)
                slg = F.linear(xq[0], lm_w_deq_bf16)
            lv, _ = _kl_value_and_grad(slg, teach_top_val_cpu[vi].to(dev), teach_top_idx_cpu[vi].to(dev), teach_lse_t2_cpu[vi].to(dev), calib_ids_cpu[vi].to(dev), need_grad=False)
            tot += lv
        return tot / float(n_val)

    def snapshot() -> Dict[str, Any]:
        return {
            "q_idx": [m.q_idx.detach().cpu().clone() for m in p_mods],
            "log_mul": [m.log_mul.detach().cpu().clone() for m in p_mods],
            "norms": [p.detach().cpu().clone() for p in norm_params],
        }

    @torch.no_grad()
    def restore(st: Dict[str, Any]) -> None:
        for m, qc, lmc in zip(p_mods, st["q_idx"], st["log_mul"]):
            m.q_idx.copy_(qc.to(dev))
            m.log_mul.copy_(lmc.to(dev))
        for p, nc in zip(norm_params, st["norms"]):
            p.copy_(nc.to(dev))

    init_val = eval_val_kl()
    best_val, best_st, best_flips = init_val, snapshot(), 0
    base_lr_lm, base_lr_nm = 7.5e-3, 1.2e-4
    opt = torch.optim.AdamW([
        {"params": lm_params, "lr": base_lr_lm, "weight_decay": 0.0},
        {"params": norm_params, "lr": base_lr_nm, "weight_decay": 0.0},
    ])

    rng = torch.Generator().manual_seed(20261123)
    perm = torch.randperm(n_train, generator=rng).tolist()
    cursor, warmup, total_flips = 0, 10, 0

    for step in range(1, steps + 1):
        lr_m = (step / float(warmup)) if step <= warmup else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        opt.param_groups[0]["lr"] = base_lr_lm * lr_m
        opt.param_groups[1]["lr"] = base_lr_nm * lr_m

        cos_v = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, steps - 1)))
        v_gain = (0.18 + 0.22 * cos_v) if step > warmup else 0.0
        thresh = int(round(30 - 6 * cos_v))
        max_flips_mat = max(8, int(round(8 + 16 * cos_v)))
        for m in p_mods:
            m.vote_gain = v_gain

        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            if cursor >= len(perm):
                perm = torch.randperm(n_train, generator=rng).tolist()
                cursor = 0
            si = perm[cursor]
            cursor += 1
            x = hs_l24_cpu[si : si + 1].to(device=dev, dtype=torch.bfloat16)
            ht = ht_l32_cpu[si : si + 1].to(device=dev, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ly in upper_layers:
                    x = torch.utils.checkpoint.checkpoint(ly, x, cos, sin, use_reentrant=False)
                hid_loss = 0.10 * _block_discrepancy_loss(x, ht)
                xf = x.float()
                xn = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + rms_eps) * final_norm_param).to(torch.bfloat16)
                slg = F.linear(sim_x_int8_ste(xn)[0], lm_w_deq_bf16)

            _, grad_slg = _kl_value_and_grad(slg, teach_top_val_cpu[si].to(dev), teach_top_idx_cpu[si].to(dev), teach_lse_t2_cpu[si].to(dev), calib_ids_cpu[si].to(dev), need_grad=True)
            assert grad_slg is not None
            total_proxy = (slg * (grad_slg / float(grad_accum))).sum() + (hid_loss / float(grad_accum))
            total_proxy.backward()

        torch.nn.utils.clip_grad_norm_(lm_params + norm_params, 1.0)
        opt.step()
        if step > warmup:
            for m in p_mods:
                total_flips += m.apply_lut_step_capped(thresh, max_flips_mat)
        if step in (steps // 4, steps // 2, (3 * steps) // 4, steps):
            cur_v = eval_val_kl()
            if cur_v < best_val:
                best_val, best_st, best_flips = cur_v, snapshot(), total_flips

    restore(best_st)
    return {"val_kl_before": round(init_val, 5), "val_kl_after": round(best_val, 5), "committed_flips": best_flips}


def build_llama3_p2_primal(
    model_path: str,
    out_bin_path: str,
    report_path: str,
    wikitext_parquet_dir: Optional[str] = None,
    device_str: str = "cuda",
    block_steps: int = 72,
    upper_kl_steps: int = 140,
) -> Dict[str, Any]:
    from transformers import AutoTokenizer

    t_t0 = time.time()
    with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as cf:
        cfg = json.load(cf)

    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = d_model // n_heads
    ffn_dim = int(cfg["intermediate_size"])
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 500000.0))

    dev = torch.device(device_str)
    tok = AutoTokenizer.from_pretrained(model_path)
    reader = SafetensorShardReader(model_path)
    h128_f64 = build_hadamard_f64(head_dim, device=dev)
    cos_512, sin_512 = precompute_rope_cos_sin(512, head_dim, rope_theta, dev)

    calib_ids, test_ids, test_words = load_calib_and_eval_sets(tok, wikitext_parquet_dir, 32, 32, 20, 512)
    n_cal_total = calib_ids.shape[0]
    n_train = max(8, n_cal_total - 8)

    prompt_str = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are a concise technical assistant.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Explain why orthogonal Walsh-Hadamard rotations preserve Euclidean group norms.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long)

    # Stage 0: Bank 0 (`embed_tokens` + `lm_head` -> P4_G64) & BF16 Teacher stream
    emb_bf16 = reader.get("model.embed_tokens.weight")
    emb_q_idx, emb_q_d, _ = gptq_quantize_prime(emb_bf16.float(), d_model, fmt="p4_0", group_size=64, H_in=None, device=device_str)
    emb_w_bytes, emb_s_bytes = pack_lut_to_bytes(emb_q_idx, emb_q_d, DT_P4_G64)
    emb_deq_cpu = dequant_lut_idx(emb_q_idx.to(dev), emb_q_d.to(dev), DT_P4_G64, torch.bfloat16).cpu()
    del emb_q_idx, emb_q_d

    ht_cal = emb_bf16[calib_ids].contiguous()
    hs_cal = emb_deq_cpu[calib_ids].contiguous()
    ht_test = emb_bf16[test_ids].contiguous()
    hs_gptq_test = emb_deq_cpu[test_ids].contiguous()
    hs_primal_test = hs_gptq_test.clone()
    ht_prompt = emb_bf16[prompt_t].contiguous()
    hs_prompt = emb_deq_cpu[prompt_t].contiguous()
    del emb_bf16, emb_deq_cpu

    for li in range(n_layers):
        pfx = f"model.layers.{li}"
        in_n = reader.get(f"{pfx}.input_layernorm.weight").to(dev, dtype=torch.bfloat16)
        pst_n = reader.get(f"{pfx}.post_attention_layernorm.weight").to(dev, dtype=torch.bfloat16)
        qw = reader.get(f"{pfx}.self_attn.q_proj.weight").to(dev, dtype=torch.bfloat16)
        kw = reader.get(f"{pfx}.self_attn.k_proj.weight").to(dev, dtype=torch.bfloat16)
        vw = reader.get(f"{pfx}.self_attn.v_proj.weight").to(dev, dtype=torch.bfloat16)
        ow = reader.get(f"{pfx}.self_attn.o_proj.weight").to(dev, dtype=torch.bfloat16)
        gw = reader.get(f"{pfx}.mlp.gate_proj.weight").to(dev, dtype=torch.bfloat16)
        uw = reader.get(f"{pfx}.mlp.up_proj.weight").to(dev, dtype=torch.bfloat16)
        dw = reader.get(f"{pfx}.mlp.down_proj.weight").to(dev, dtype=torch.bfloat16)

        ht_cal = forward_bf16_layer_batch(ht_cal, in_n, pst_n, qw, kw, vw, ow, gw, uw, dw, cos_512, sin_512, rms_eps, batch_sz=8)
        ht_test = forward_bf16_layer_batch(ht_test, in_n, pst_n, qw, kw, vw, ow, gw, uw, dw, cos_512, sin_512, rms_eps, batch_sz=10)
        ht_prompt = forward_bf16_layer_batch(ht_prompt, in_n, pst_n, qw, kw, vw, ow, gw, uw, dw, cos_512, sin_512, rms_eps, batch_sz=1)
        del in_n, pst_n, qw, kw, vw, ow, gw, uw, dw

    norm_orig_cpu = reader.get("model.norm.weight").float().contiguous()
    norm_orig_gpu = norm_orig_cpu.to(dev)
    lm_bf16_gpu = reader.get("lm_head.weight").to(dev, dtype=torch.bfloat16)
    bf16_ppl = eval_ppl_from_hidden(ht_test, test_ids, norm_orig_gpu, lm_bf16_gpu, rms_eps, test_words, quantize_act=False)

    teach_top_val = torch.empty((n_cal_total, 512, 128), dtype=torch.float16)
    teach_top_idx = torch.empty((n_cal_total, 512, 128), dtype=torch.int32)
    teach_lse_t2 = torch.empty((n_cal_total, 512), dtype=torch.float32)
    with torch.no_grad():
        for i in range(n_cal_total):
            h = ht_cal[i : i + 1].to(dev, dtype=torch.float32)
            hn = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + rms_eps) * norm_orig_gpu).to(torch.bfloat16)
            lg = F.linear(hn[0], lm_bf16_gpu)
            tv, ti = torch.topk(lg, k=128, dim=-1)
            teach_top_val[i] = tv.to(torch.float16).cpu()
            teach_top_idx[i] = ti.to(torch.int32).cpu()
            teach_lse_t2[i] = torch.logsumexp(lg.float() / 2.0, dim=-1).cpu()
        hp = ht_prompt.to(dev, dtype=torch.float32)
        hpn = (hp[:, -1, :] * torch.rsqrt(hp[:, -1, :].pow(2).mean(-1, keepdim=True) + rms_eps) * norm_orig_gpu).to(torch.bfloat16)
        bf16_prompt_logits = F.linear(hpn, lm_bf16_gpu)[0].float().cpu()

    ht_l32_cal = ht_cal
    ht_cal = reader.get("model.embed_tokens.weight")[calib_ids].contiguous()

    lm_q_idx, lm_q_d, _ = gptq_quantize_prime(lm_bf16_gpu.float().cpu(), d_model, fmt="p4_0", group_size=64, H_in=None, device=device_str)
    lm_w_bytes, lm_s_bytes = pack_lut_to_bytes(lm_q_idx, lm_q_d, DT_P4_G64)
    lm_deq_bf16 = dequant_lut_idx(lm_q_idx.to(dev), lm_q_d.to(dev), DT_P4_G64, torch.bfloat16)
    del lm_bf16_gpu, lm_q_idx, lm_q_d
    gc.collect()
    torch.cuda.empty_cache()

    exported_layers: List[Optional[Dict[str, Any]]] = [None] * n_layers
    block_logs: List[Dict[str, Any]] = []
    upper_layers_gpu: List[StudentLlama3Layer] = []
    hs_l24_cal_saved: Optional[torch.Tensor] = None
    hs_l24_test_saved: Optional[torch.Tensor] = None
    hs_l24_prompt_saved: Optional[torch.Tensor] = None
    final_norm_param = nn.Parameter(norm_orig_cpu.clone().to(dev))

    for blk in range(8):
        l_start, l_end = blk * 4, blk * 4 + 4
        ht_cur = ht_cal
        teach_layers_xform = []
        for li in range(l_start, l_end):
            pfx = f"model.layers.{li}"
            in_n = reader.get(f"{pfx}.input_layernorm.weight").to(dev, dtype=torch.float32)
            pst_n = reader.get(f"{pfx}.post_attention_layernorm.weight").to(dev, dtype=torch.float32)
            qw_raw = reader.get(f"{pfx}.self_attn.q_proj.weight").to(dev, dtype=torch.bfloat16)
            kw_raw = reader.get(f"{pfx}.self_attn.k_proj.weight").to(dev, dtype=torch.bfloat16)
            vw_raw = reader.get(f"{pfx}.self_attn.v_proj.weight").to(dev, dtype=torch.bfloat16)
            ow_raw = reader.get(f"{pfx}.self_attn.o_proj.weight").to(dev, dtype=torch.bfloat16)
            gw_raw = reader.get(f"{pfx}.mlp.gate_proj.weight").to(dev, dtype=torch.bfloat16)
            uw_raw = reader.get(f"{pfx}.mlp.up_proj.weight").to(dev, dtype=torch.bfloat16)
            dw_raw = reader.get(f"{pfx}.mlp.down_proj.weight").to(dev, dtype=torch.bfloat16)

            ht_cur = forward_bf16_layer_batch(
                ht_cur, in_n.to(torch.bfloat16), pst_n.to(torch.bfloat16),
                qw_raw, kw_raw, vw_raw, ow_raw, gw_raw, uw_raw, dw_raw, cos_512, sin_512, rms_eps, batch_sz=8
            )

            wv64 = vw_raw.double().view(n_kv_heads, head_dim, d_model)
            vw_xf = torch.einsum("ij,gjk->gik", h128_f64, wv64).reshape(n_kv_heads * head_dim, d_model).float().cpu()
            wo64 = ow_raw.double().view(d_model, n_heads, head_dim)
            ow_xf = torch.einsum("ohj,ij->ohi", wo64, h128_f64).reshape(d_model, d_model).float().cpu()

            wd64, wu64 = dw_raw.double(), uw_raw.double()
            col_n = wd64.norm(dim=0).clamp(min=1e-12)
            lo_clip, hi_clip = (0.50, 1.50) if li in SUPERWEIGHT_DOWN_LAYERS else (0.35, 2.00)
            sc = (col_n.median() / col_n).clamp(lo_clip, hi_clip)
            dw_xf = (wd64 * sc.unsqueeze(0)).float().cpu()
            uw_xf = (wu64 / sc.unsqueeze(1)).float().cpu()

            teach_layers_xform.append({
                "li": li, "in_n": in_n.cpu(), "pst_n": pst_n.cpu(),
                "qw": qw_raw.float().cpu(), "kw": kw_raw.float().cpu(), "vw": vw_xf, "ow": ow_xf,
                "gw": gw_raw.float().cpu(), "uw": uw_xf, "dw": dw_xf,
            })
            del in_n, pst_n, qw_raw, kw_raw, vw_raw, ow_raw, gw_raw, uw_raw, dw_raw
        ht_blk_out = ht_cur

        hs_step, ht_step = hs_cal, ht_cal
        blk_student_layers: List[StudentLlama3Layer] = []
        n_tok_tr = float(n_train * 512)

        for item in teach_layers_xform:
            li = item["li"]
            in_n, pst_n = item["in_n"].to(dev), item["pst_n"].to(dev)
            qw_t, kw_t, vw_t = item["qw"].to(dev), item["kw"].to(dev), item["vw"].to(dev)
            ow_t, gw_t, uw_t, dw_t = item["ow"].to(dev), item["gw"].to(dev), item["uw"].to(dev), item["dw"].to(dev)
            dn_dt = DT_P4_G64 if li in SUPERWEIGHT_DOWN_LAYERS else DT_P2_G32

            h_qkv = torch.zeros((d_model, d_model), device=dev, dtype=torch.float32)
            g_qkv = torch.zeros((d_model, d_model), device=dev, dtype=torch.float32)
            for bi in range(0, n_train, 8):
                hs_b = hs_step[bi : bi + 8].to(dev, dtype=torch.float32)
                ht_b = ht_step[bi : bi + 8].to(dev, dtype=torch.float32)
                xs = sim_x_int8_group128(hs_b * torch.rsqrt(hs_b.pow(2).mean(-1, keepdim=True) + rms_eps) * in_n).reshape(-1, d_model).to(torch.bfloat16)
                xt = (ht_b * torch.rsqrt(ht_b.pow(2).mean(-1, keepdim=True) + rms_eps) * in_n).reshape(-1, d_model).to(torch.bfloat16)
                h_qkv.add_((xs.t() @ xs).float())
                g_qkv.add_((xt.t() @ xs).float())
            h_qkv.mul_(1.0 / n_tok_tr)
            g_qkv.mul_(1.0 / n_tok_tr)

            qkv_cat = torch.cat([qw_t, kw_t, vw_t], dim=0)
            qkv_idx, qkv_d, _ = gptq_quantize_prime(
                qkv_cat, d_model, fmt="p4_0", group_size=64, H_in=h_qkv, device=device_str,
                G_ts=g_qkv, alpha_asym=0.55, max_frob_ratio=None,
            )
            del qkv_cat, h_qkv, g_qkv
            kv_dim = n_kv_heads * head_dim
            qi, ki, vi = qkv_idx[:d_model].to(dev), qkv_idx[d_model : d_model + kv_dim].to(dev), qkv_idx[d_model + kv_dim :].to(dev)
            qd, kd, vd = qkv_d[:d_model].to(dev), qkv_d[d_model : d_model + kv_dim].to(dev), qkv_d[d_model + kv_dim :].to(dev)
            qw_s = dequant_lut_idx(qi, qd, DT_P4_G64, torch.bfloat16)
            kw_s = dequant_lut_idx(ki, kd, DT_P4_G64, torch.bfloat16)
            vw_s = dequant_lut_idx(vi, vd, DT_P4_G64, torch.bfloat16)

            h_o = torch.zeros((d_model, d_model), device=dev, dtype=torch.float32)
            g_o = torch.zeros((d_model, d_model), device=dev, dtype=torch.float32)
            ao_s_cache, ao_t_cache = [], []
            qw_tb, kw_tb, vw_tb = qw_t.to(torch.bfloat16), kw_t.to(torch.bfloat16), vw_t.to(torch.bfloat16)
            for bi in range(0, n_cal_total, 8):
                hs_b = hs_step[bi : bi + 8].to(dev, dtype=torch.float32)
                ht_b = ht_step[bi : bi + 8].to(dev, dtype=torch.float32)
                b = hs_b.shape[0]
                xs_in = sim_x_int8_group128(hs_b * torch.rsqrt(hs_b.pow(2).mean(-1, keepdim=True) + rms_eps) * in_n).to(torch.bfloat16)
                xt_in = (ht_b * torch.rsqrt(ht_b.pow(2).mean(-1, keepdim=True) + rms_eps) * in_n).to(torch.bfloat16)

                qs = apply_rope(F.linear(xs_in, qw_s).view(b, 512, n_heads, head_dim).transpose(1, 2), cos_512, sin_512)
                ks = apply_rope(F.linear(xs_in, kw_s).view(b, 512, n_kv_heads, head_dim).transpose(1, 2), cos_512, sin_512).to(torch.float16).to(torch.bfloat16)
                vs = F.linear(xs_in, vw_s).view(b, 512, n_kv_heads, head_dim).transpose(1, 2).to(torch.float16).to(torch.bfloat16)
                aos_q = sim_x_int8_group128(F.scaled_dot_product_attention(qs, ks.repeat_interleave(n_heads // n_kv_heads, 1), vs.repeat_interleave(n_heads // n_kv_heads, 1), is_causal=True).transpose(1, 2).contiguous().view(b, 512, d_model).float()).to(torch.bfloat16)

                qt = apply_rope(F.linear(xt_in, qw_tb).view(b, 512, n_heads, head_dim).transpose(1, 2), cos_512, sin_512)
                kt = apply_rope(F.linear(xt_in, kw_tb).view(b, 512, n_kv_heads, head_dim).transpose(1, 2), cos_512, sin_512)
                vt = F.linear(xt_in, vw_tb).view(b, 512, n_kv_heads, head_dim).transpose(1, 2)
                aot = F.scaled_dot_product_attention(qt, kt.repeat_interleave(n_heads // n_kv_heads, 1), vt.repeat_interleave(n_heads // n_kv_heads, 1), is_causal=True).transpose(1, 2).contiguous().view(b, 512, d_model)

                if bi < n_train:
                    xs2, xt2 = aos_q.reshape(-1, d_model), aot.reshape(-1, d_model)
                    h_o.add_((xs2.t() @ xs2).float())
                    g_o.add_((xt2.t() @ xs2).float())
                ao_s_cache.append(aos_q.cpu())
                ao_t_cache.append(aot.cpu())
            del qw_s, kw_s, vw_s, qw_tb, kw_tb, vw_tb, qw_t, kw_t, vw_t
            h_o.mul_(1.0 / n_tok_tr)
            g_o.mul_(1.0 / n_tok_tr)

            oi_c, od_c, _ = gptq_quantize_prime(
                ow_t, d_model, fmt="p2_0", group_size=32, H_in=h_o, device=device_str,
                G_ts=g_o, alpha_asym=0.55, max_frob_ratio=None,
            )
            oi, od = oi_c.to(dev), od_c.to(dev)
            ow_s = dequant_lut_idx(oi, od, DT_P2_G32, torch.bfloat16)
            ow_tb = ow_t.to(torch.bfloat16)
            del h_o, g_o, ow_t

            h_mlp = torch.zeros((d_model, d_model), device=dev, dtype=torch.float32)
            g_mlp = torch.zeros((d_model, d_model), device=dev, dtype=torch.float32)
            hs_mid_list, ht_mid_list = [], []
            for idx_b, bi in enumerate(range(0, n_cal_total, 8)):
                hs_m = hs_step[bi : bi + 8].to(dev, dtype=torch.bfloat16) + F.linear(ao_s_cache[idx_b].to(dev), ow_s)
                ht_m = ht_step[bi : bi + 8].to(dev, dtype=torch.bfloat16) + F.linear(ao_t_cache[idx_b].to(dev), ow_tb)
                if bi < n_train:
                    xsm = sim_x_int8_group128(hs_m.float() * torch.rsqrt(hs_m.float().pow(2).mean(-1, keepdim=True) + rms_eps) * pst_n).reshape(-1, d_model).to(torch.bfloat16)
                    xtm = (ht_m.float() * torch.rsqrt(ht_m.float().pow(2).mean(-1, keepdim=True) + rms_eps) * pst_n).reshape(-1, d_model).to(torch.bfloat16)
                    h_mlp.add_((xsm.t() @ xsm).float())
                    g_mlp.add_((xtm.t() @ xsm).float())
                hs_mid_list.append(hs_m.cpu())
                ht_mid_list.append(ht_m.cpu())
            del ao_s_cache, ao_t_cache, ow_s, ow_tb
            h_mlp.mul_(1.0 / n_tok_tr)
            g_mlp.mul_(1.0 / n_tok_tr)

            gu_cat = torch.cat([gw_t, uw_t], dim=0)
            gu_idx, gu_d, _ = gptq_quantize_prime(
                gu_cat, d_model, fmt="p2_0", group_size=32, H_in=h_mlp, device=device_str,
                G_ts=g_mlp, alpha_asym=0.55, max_frob_ratio=None,
            )
            del gu_cat, h_mlp, g_mlp
            gi, ui = gu_idx[:ffn_dim].to(dev), gu_idx[ffn_dim:].to(dev)
            gd, ud = gu_d[:ffn_dim].to(dev), gu_d[ffn_dim:].to(dev)
            gw_s = dequant_lut_idx(gi, gd, DT_P2_G32, torch.bfloat16)
            uw_s = dequant_lut_idx(ui, ud, DT_P2_G32, torch.bfloat16)
            gw_tb, uw_tb = gw_t.to(torch.bfloat16), uw_t.to(torch.bfloat16)
            del gw_t, uw_t

            n_dn_tr = min(n_train, 40)
            n_tok_dn = float(n_dn_tr * 512)
            h_dn = torch.zeros((ffn_dim, ffn_dim), device=dev, dtype=torch.float32)
            g_dn = torch.zeros((ffn_dim, ffn_dim), device=dev, dtype=torch.float32)
            for idx_b, bi in enumerate(range(0, n_dn_tr, 8)):
                hs_m, ht_m = hs_mid_list[idx_b].to(dev), ht_mid_list[idx_b].to(dev)
                xsm = sim_x_int8_group128(hs_m.float() * torch.rsqrt(hs_m.float().pow(2).mean(-1, keepdim=True) + rms_eps) * pst_n).to(torch.bfloat16)
                xtm = (ht_m.float() * torch.rsqrt(ht_m.float().pow(2).mean(-1, keepdim=True) + rms_eps) * pst_n).to(torch.bfloat16)
                sw_s = sim_x_int8_group128((F.silu(F.linear(xsm, gw_s)) * F.linear(xsm, uw_s)).float()).reshape(-1, ffn_dim).to(torch.bfloat16)
                sw_t = (F.silu(F.linear(xtm, gw_tb)) * F.linear(xtm, uw_tb)).reshape(-1, ffn_dim)
                h_dn.add_((sw_s.t() @ sw_s).float())
                g_dn.add_((sw_t.t() @ sw_s).float())
            h_dn.mul_(1.0 / n_tok_dn)
            g_dn.mul_(1.0 / n_tok_dn)
            del gw_s, uw_s

            dn_fmt = "p4_0" if dn_dt == DT_P4_G64 else "p2_0"
            dn_grp = 64 if dn_dt == DT_P4_G64 else 32
            di_c, dd_c, _ = gptq_quantize_prime(
                dw_t, ffn_dim, fmt=dn_fmt, group_size=dn_grp, H_in=h_dn, device=device_str,
                G_ts=g_dn, alpha_asym=0.50, max_frob_ratio=None,
            )
            di, dd = di_c.to(dev), dd_c.to(dev)
            dw_tb = dw_t.to(torch.bfloat16)
            del h_dn, g_dn, dw_t, hs_mid_list

            stu_ly = StudentLlama3Layer(in_n, pst_n, qi, qd, ki, kd, vi, vd, oi, od, gi, gd, ui, ud, di, dd, dn_dt, 2, rms_eps).to(dev)
            blk_student_layers.append(stu_ly)
            hs_gptq_test = forward_student_layer_batch(stu_ly, hs_gptq_test, cos_512, sin_512, batch_sz=10)
            hs_step = forward_student_layer_batch(stu_ly, hs_step, cos_512, sin_512, batch_sz=8)

            ht_next_chunks = []
            for idx_b in range(len(ht_mid_list)):
                ht_m = ht_mid_list[idx_b].to(dev)
                xtm = (ht_m.float() * torch.rsqrt(ht_m.float().pow(2).mean(-1, keepdim=True) + rms_eps) * pst_n).to(torch.bfloat16)
                ht_next_chunks.append((ht_m + F.linear(F.silu(F.linear(xtm, gw_tb)) * F.linear(xtm, uw_tb), dw_tb)).cpu())
            ht_step = torch.cat(ht_next_chunks, dim=0)
            del ht_mid_list, ht_next_chunks, gw_tb, uw_tb, dw_tb

        del teach_layers_xform, hs_step, ht_step
        gc.collect()
        torch.cuda.empty_cache()

        if blk == 6:
            hs_l24_cal_saved = hs_cal.clone()
            hs_l24_test_saved = hs_primal_test.clone()
            hs_l24_prompt_saved = hs_prompt.clone()

        cur_blk_steps = block_steps if blk < 7 else max(36, block_steps // 2)
        b_stat = heal_block_primal(blk, blk_student_layers, hs_cal, ht_blk_out, cos_512, sin_512, n_train=n_train, steps=cur_blk_steps, grad_accum=2)
        block_logs.append(b_stat)

        for stu_ly in blk_student_layers:
            hs_cal = forward_student_layer_batch(stu_ly, hs_cal, cos_512, sin_512, batch_sz=8)
            hs_primal_test = forward_student_layer_batch(stu_ly, hs_primal_test, cos_512, sin_512, batch_sz=10)
            hs_prompt = forward_student_layer_batch(stu_ly, hs_prompt, cos_512, sin_512, batch_sz=1)
        ht_cal = ht_blk_out
        print(f"[Block {blk}/7 L{l_start:02d}..L{l_end-1:02d}] val_loss: {b_stat['val_loss_before']:.5f} -> {b_stat['val_loss_after']:.5f} | flips={b_stat['committed_flips']}", flush=True)

        if blk < 6:
            for off_i, stu_ly in enumerate(blk_student_layers):
                li = l_start + off_i
                exported_layers[li] = {
                    "in_norm": stu_ly.in_norm.detach().float().cpu().clone(),
                    "post_norm": stu_ly.post_norm.detach().float().cpu().clone(),
                    "q": (stu_ly.q_idx.cpu().clone(), stu_ly.q_d.cpu().clone()),
                    "k": (stu_ly.k_idx.cpu().clone(), stu_ly.k_d.cpu().clone()),
                    "v": (stu_ly.v_idx.cpu().clone(), stu_ly.v_d.cpu().clone()),
                    "o": stu_ly.o_proj.export_idx_and_d(),
                    "gate": stu_ly.gate_proj.export_idx_and_d(),
                    "up": stu_ly.up_proj.export_idx_and_d(),
                    "down": stu_ly.down_proj.export_idx_and_d(),
                    "down_dtype": stu_ly.down_proj.dtype_code,
                }
            del blk_student_layers
            gc.collect()
            torch.cuda.empty_cache()
        else:
            upper_layers_gpu.extend(blk_student_layers)

    gptq_ppl = eval_ppl_from_hidden(hs_gptq_test, test_ids, norm_orig_gpu, lm_deq_bf16, rms_eps, test_words, quantize_act=True)
    blk_primal_ppl = eval_ppl_from_hidden(hs_primal_test, test_ids, norm_orig_gpu, lm_deq_bf16, rms_eps, test_words, quantize_act=True)

    assert hs_l24_cal_saved is not None and hs_l24_test_saved is not None and hs_l24_prompt_saved is not None
    upper_kl_stat = heal_upper_head_kl_primal(
        upper_layers=upper_layers_gpu,
        final_norm_param=final_norm_param,
        lm_w_deq_bf16=lm_deq_bf16,
        hs_l24_cpu=hs_l24_cal_saved,
        ht_l32_cpu=ht_l32_cal,
        calib_ids_cpu=calib_ids,
        teach_top_val_cpu=teach_top_val,
        teach_top_idx_cpu=teach_top_idx,
        teach_lse_t2_cpu=teach_lse_t2,
        cos=cos_512,
        sin=sin_512,
        n_train=n_train,
        rms_eps=rms_eps,
        steps=upper_kl_steps,
        grad_accum=4,
        temp=2.0,
    )

    hs_final_test = hs_l24_test_saved
    hs_final_prompt = hs_l24_prompt_saved
    for off_i, stu_ly in enumerate(upper_layers_gpu):
        li = 24 + off_i
        hs_final_test = forward_student_layer_batch(stu_ly, hs_final_test, cos_512, sin_512, batch_sz=10)
        hs_final_prompt = forward_student_layer_batch(stu_ly, hs_final_prompt, cos_512, sin_512, batch_sz=1)
        exported_layers[li] = {
            "in_norm": stu_ly.in_norm.detach().float().cpu().clone(),
            "post_norm": stu_ly.post_norm.detach().float().cpu().clone(),
            "q": (stu_ly.q_idx.cpu().clone(), stu_ly.q_d.cpu().clone()),
            "k": (stu_ly.k_idx.cpu().clone(), stu_ly.k_d.cpu().clone()),
            "v": (stu_ly.v_idx.cpu().clone(), stu_ly.v_d.cpu().clone()),
            "o": stu_ly.o_proj.export_idx_and_d(),
            "gate": stu_ly.gate_proj.export_idx_and_d(),
            "up": stu_ly.up_proj.export_idx_and_d(),
            "down": stu_ly.down_proj.export_idx_and_d(),
            "down_dtype": stu_ly.down_proj.dtype_code,
        }

    primal_ppl = eval_ppl_from_hidden(hs_final_test, test_ids, final_norm_param.detach(), lm_deq_bf16, rms_eps, test_words, quantize_act=True)
    with torch.no_grad():
        hp_s = hs_final_prompt.to(dev, dtype=torch.float32)
        hpn_s = hp_s[:, -1, :] * torch.rsqrt(hp_s[:, -1, :].pow(2).mean(-1, keepdim=True) + rms_eps) * final_norm_param.detach().float()
        swar_prompt_logits = F.linear(sim_x_int8_group128(hpn_s).to(torch.bfloat16), lm_deq_bf16)[0].float().cpu()

    final_norm_cpu = final_norm_param.detach().float().cpu().contiguous()
    del upper_layers_gpu, lm_deq_bf16
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2: Write 3-Bank `STH3` v2 Binary (`<= 1.19 GB` per OpenCL Buffer)
    os.makedirs(os.path.dirname(os.path.abspath(out_bin_path)), exist_ok=True)
    tmp_path = out_bin_path + ".tmp"
    with open(tmp_path, "wb") as f_out:
        f_out.write(b"\x00" * HEADER_SIZE)

        def write_aligned_blob(cur_rel: int, data: bytes, align: int = TENSOR_ALIGN) -> Tuple[int, int]:
            aligned_rel = align_up(cur_rel, align)
            if aligned_rel > cur_rel:
                f_out.write(b"\x00" * (aligned_rel - cur_rel))
            f_out.write(data)
            return aligned_rel, aligned_rel + len(data)

        bank0_off = HEADER_SIZE
        cur0 = 0
        embed_w_rel, cur0 = write_aligned_blob(cur0, emb_w_bytes)
        embed_s_rel, cur0 = write_aligned_blob(cur0, emb_s_bytes)
        lm_w_rel, cur0 = write_aligned_blob(cur0, lm_w_bytes)
        lm_s_rel, cur0 = write_aligned_blob(cur0, lm_s_bytes)
        norm_f_rel, cur0 = write_aligned_blob(cur0, final_norm_cpu.numpy().astype("<f4").tobytes())
        bank0_size = align_up(cur0, PAGE_ALIGN)
        if bank0_size > cur0:
            f_out.write(b"\x00" * (bank0_size - cur0))

        layer_descs_bytes: List[bytes] = []

        def write_layer_bank(l_lo: int, l_hi: int, bank_idx: int) -> int:
            cur_b = 0
            for li in range(l_lo, l_hi):
                ed = exported_layers[li]
                assert ed is not None
                in_r, cur_b = write_aligned_blob(cur_b, ed["in_norm"].numpy().astype("<f4").tobytes())
                ps_r, cur_b = write_aligned_blob(cur_b, ed["post_norm"].numpy().astype("<f4").tobytes())
                qw_b, qs_b = pack_lut_to_bytes(ed["q"][0], ed["q"][1], DT_P4_G64)
                kw_b, ks_b = pack_lut_to_bytes(ed["k"][0], ed["k"][1], DT_P4_G64)
                vw_b, vs_b = pack_lut_to_bytes(ed["v"][0], ed["v"][1], DT_P4_G64)
                ow_b, os_b = pack_lut_to_bytes(ed["o"][0], ed["o"][1], DT_P2_G32)
                gw_b, gs_b = pack_lut_to_bytes(ed["gate"][0], ed["gate"][1], DT_P2_G32)
                uw_b, us_b = pack_lut_to_bytes(ed["up"][0], ed["up"][1], DT_P2_G32)
                dn_dt = int(ed["down_dtype"])
                dw_b, ds_b = pack_lut_to_bytes(ed["down"][0], ed["down"][1], dn_dt)

                qw_r, cur_b = write_aligned_blob(cur_b, qw_b)
                qs_r, cur_b = write_aligned_blob(cur_b, qs_b)
                kw_r, cur_b = write_aligned_blob(cur_b, kw_b)
                ks_r, cur_b = write_aligned_blob(cur_b, ks_b)
                vw_r, cur_b = write_aligned_blob(cur_b, vw_b)
                vs_r, cur_b = write_aligned_blob(cur_b, vs_b)
                ow_r, cur_b = write_aligned_blob(cur_b, ow_b)
                os_r, cur_b = write_aligned_blob(cur_b, os_b)
                gw_r, cur_b = write_aligned_blob(cur_b, gw_b)
                gs_r, cur_b = write_aligned_blob(cur_b, gs_b)
                uw_r, cur_b = write_aligned_blob(cur_b, uw_b)
                us_r, cur_b = write_aligned_blob(cur_b, us_b)
                dw_r, cur_b = write_aligned_blob(cur_b, dw_b)
                ds_r, cur_b = write_aligned_blob(cur_b, ds_b)

                ld_raw = struct.pack(
                    LAYER_DESC_FMT,
                    bank_idx, DT_P4_G64, DT_P2_G32, DT_P2_G32,
                    in_r, ps_r,
                    qw_r, qs_r, kw_r, ks_r, vw_r, vs_r, ow_r, os_r,
                    gw_r, gs_r, uw_r, us_r, dw_r, ds_r,
                    DT_P4_G64, dn_dt,
                )
                layer_descs_bytes.append(ld_raw + b"\x00" * (256 - len(ld_raw)))
            b_sz = align_up(cur_b, PAGE_ALIGN)
            if b_sz > cur_b:
                f_out.write(b"\x00" * (b_sz - cur_b))
            return b_sz

        bank1_off = bank0_off + bank0_size
        bank1_size = write_layer_bank(0, 16, 1)
        bank2_off = bank1_off + bank1_size
        bank2_size = write_layer_bank(16, 32, 2)
        file_size = bank2_off + bank2_size

        cos_sim = float(F.cosine_similarity(bf16_prompt_logits.unsqueeze(0), swar_prompt_logits.unsqueeze(0)).item())
        total_flips_all = sum(int(b["committed_flips"]) for b in block_logs) + int(upper_kl_stat["committed_flips"])

        report: Dict[str, Any] = {
            "model": "Llama-3-8B (STH3 v2 Pure-Prime Asymmetric P2_G32 + P4_G64 + PRIMAL)",
            "binary_path": out_bin_path,
            "file_size_bytes": file_size,
            "file_size_gib": round(file_size / (1024 ** 3), 3),
            "wikitext2_test_perplexity": {
                "bf16_teacher": bf16_ppl,
                "two_pass_gptq_p2_g32": gptq_ppl,
                "blockwise_primal_p2_g32": blk_primal_ppl,
                "full_primal_kl_p2_g32": primal_ppl,
            },
            "logit_cosine_sim": round(cos_sim, 5),
            "total_committed_discrete_flips": total_flips_all,
            "build_seconds": round(time.time() - t_t0, 1),
        }

        gh_raw = struct.pack(
            GLOBAL_HDR_FMT,
            MAGIC, VERSION, HEADER_SIZE, ACT_GROUP_SIZE, 1,
            file_size,
            bank0_off, bank0_size, bank1_off, bank1_size, bank2_off, bank2_size,
            vocab_size, d_model, n_layers, n_heads, n_kv_heads, head_dim, ffn_dim,
            rms_eps, rope_theta,
            128000, 128001, 128009, 128006, 128007,
            embed_w_rel, embed_s_rel, lm_w_rel, lm_s_rel, norm_f_rel,
        )
        f_out.seek(0)
        f_out.write(gh_raw + b"\x00" * (256 - len(gh_raw)))
        for ld_b in layer_descs_bytes:
            f_out.write(ld_b)
        meta_json = json.dumps(report, indent=2).encode("utf-8")
        if 8448 + len(meta_json) < HEADER_SIZE:
            f_out.seek(8448)
            f_out.write(meta_json)

    os.replace(tmp_path, out_bin_path)
    if report_path:
        with open(report_path, "w", encoding="utf-8") as rf:
            json.dump(report, rf, indent=2)
    print(f"[SUCCESS] Wrote {out_bin_path} ({report['file_size_gib']} GiB) | PPL={primal_ppl['token_ppl']} | Cos={cos_sim:.5f}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Llama-3 8B Pure-Prime P2_G32 + P4_G64 SWAR Builder & PRIMAL Distiller")
    ap.add_argument("--model-path", required=True, help="Path to local Llama-3 8B safetensors directory")
    ap.add_argument("--out-bin", required=True, help="Output path for STH3 v2 .bin file")
    ap.add_argument("--report", default="llama3_8b_p2_primal_report.json", help="Output JSON report path")
    ap.add_argument("--wikitext-parquet-dir", default="", help="Optional path to offline wikitext-2-raw-v1 parquet dir")
    ap.add_argument("--device", default="cuda", help="Compute device (default: cuda)")
    ap.add_argument("--block-steps", type=int, default=72, help="Stage-A PRIMAL steps per 4-layer block")
    ap.add_argument("--upper-kl-steps", type=int, default=140, help="Stage-B Upper-8-layer Top-128 KL steps")
    args = ap.parse_args()
    build_llama3_p2_primal(
        model_path=args.model_path,
        out_bin_path=args.out_bin,
        report_path=args.report,
        wikitext_parquet_dir=args.wikitext_parquet_dir or None,
        device_str=args.device,
        block_steps=args.block_steps,
        upper_kl_steps=args.upper_kl_steps,
    )


if __name__ == "__main__":
    main()
