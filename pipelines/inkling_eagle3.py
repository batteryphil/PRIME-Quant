#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Bartsch Personal-Free & 5% Commercial Profit-Share License v1.0 (see LICENSE).
"""
Inkling-EAGLE-3 / LoopFlash Lossless Draft Head (~20.8 MB BF16, ~10.4M params)
==============================================================================
Lightweight 1-layer causal GQA Transformer draft head conditioned on target
`h_final[t]` and next token embedding `emb(x_{t+1})`, paired with a sliced
`32,768`-token 4-bit `d2t` `lm_head` shortlist (~42 MB VRAM, ~0.14 ms/step).

Design:
  - Strictly lossless when paired with our existing `T=5` batched HIP-Graph
    verifier (`speculative_inkling2.py`) + exact Leviathan rejection sampling.
  - Draft KV cache (`[1, 2, 256, 128]`, ~1.0 MB BF16) is always grounded on
    exact accepted target `h_final` states — zero drift across long sequences.
  - Adaptive EMA acceptance gate temporarily backs off if rolling acceptance
    drops below break-even so high-entropy novel text never slows down.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [1, 1, L, D//2]
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


class InklingEagle3Drafter(nn.Module):
    """~10.4M param (~20.8 MB BF16) single-layer causal GQA EAGLE-3 draft head."""

    def __init__(
        self,
        hidden_size: int = 2304,
        d_draft: int = 768,
        num_q_heads: int = 6,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        d_ff: int = 1536,
        max_window: int = 256,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        assert num_q_heads * head_dim == d_draft
        assert num_q_heads % num_kv_heads == 0
        self.hidden_size = int(hidden_size)
        self.d_draft = int(d_draft)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.kv_repeat = self.num_q_heads // self.num_kv_heads
        self.d_ff = int(d_ff)
        self.max_window = int(max_window)
        self.rope_base = float(rope_base)

        # Input fusion: RMSNorm(h_prev) || RMSNorm(emb_next) -> d_draft
        self.h_norm = _RMSNorm(self.hidden_size)
        self.e_norm = _RMSNorm(self.hidden_size)
        self.fc_in = nn.Linear(self.hidden_size * 2, self.d_draft, bias=False)

        # Single causal GQA attention block
        self.attn_norm = _RMSNorm(self.d_draft)
        self.q_proj = nn.Linear(self.d_draft, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_draft, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_draft, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, self.d_draft, bias=False)

        # SwiGLU MLP
        self.mlp_norm = _RMSNorm(self.d_draft)
        self.gate_proj = nn.Linear(self.d_draft, self.d_ff, bias=False)
        self.up_proj = nn.Linear(self.d_draft, self.d_ff, bias=False)
        self.down_proj = nn.Linear(self.d_ff, self.d_draft, bias=False)

        # Residual prediction back to target hidden_size
        self.out_norm = _RMSNorm(self.d_draft)
        self.fc_out = nn.Linear(self.d_draft, self.hidden_size, bias=False)

        # Precomputed RoPE table for positions [0, max_window * 2) (non-persistent buffer)
        rope_len = max(self.max_window * 2, 1024)
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(rope_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, rope_len, self.head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, rope_len, self.head_dim // 2), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # Smaller residual output init for smooth early training
        nn.init.normal_(self.fc_out.weight, mean=0.0, std=0.01)

    def _get_rope(self, start: int, length: int, dtype: torch.dtype, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        end = start + length
        if end > self.rope_cos.shape[2]:
            new_len = max(end + 256, self.rope_cos.shape[2] * 2)
            inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
            t = torch.arange(new_len, device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            self.rope_cos = freqs.cos().view(1, 1, new_len, self.head_dim // 2)
            self.rope_sin = freqs.sin().view(1, 1, new_len, self.head_dim // 2)
        return (
            self.rope_cos[:, :, start:end, :].to(device=device, dtype=dtype),
            self.rope_sin[:, :, start:end, :].to(device=device, dtype=dtype),
        )

    def _fuse_inputs(self, h_prev: torch.Tensor, e_next: torch.Tensor) -> torch.Tensor:
        hn = self.h_norm(h_prev)
        en = self.e_norm(e_next)
        return self.fc_in(torch.cat([hn, en], dim=-1))

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mlp_norm(x)
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))

    def forward_train(self, h_seq: torch.Tensor, e_seq: torch.Tensor) -> torch.Tensor:
        """Full causal forward over `[B, L, H]` sequences. Returns predicted `h_next` `[B, L, H]`."""
        B, L, _ = h_seq.shape
        x = self._fuse_inputs(h_seq, e_seq)
        a_in = self.attn_norm(x)
        q = self.q_proj(a_in).view(B, L, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(a_in).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(a_in).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self._get_rope(0, L, q.dtype, q.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.kv_repeat > 1:
            k_rep = k.repeat_interleave(self.kv_repeat, dim=1)
            v_rep = v.repeat_interleave(self.kv_repeat, dim=1)
        else:
            k_rep, v_rep = k, v

        if L > self.max_window:
            # Sliding causal window mask matching decode window
            idx = torch.arange(L, device=x.device)
            dist = idx[:, None] - idx[None, :]
            allow = (dist >= 0) & (dist < self.max_window)
            mask = torch.zeros((1, 1, L, L), device=x.device, dtype=q.dtype).masked_fill(~allow, float("-inf"))
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.d_draft)
        x = x + self.o_proj(attn_out)
        x = x + self._mlp(x)
        return h_seq + self.fc_out(self.out_norm(x))

    def step_decode(
        self,
        h_t: torch.Tensor,      # [1, 1, H]
        e_t: torch.Tensor,      # [1, 1, H]
        kv_k: torch.Tensor,     # [1, num_kv_heads, max_window, head_dim]
        kv_v: torch.Tensor,     # [1, num_kv_heads, max_window, head_dim]
        pos_idx: int,
    ) -> torch.Tensor:
        """Single-step decode updating KV cache slot `pos_idx` (slides when full). Returns `[1, 1, H]`."""
        x = self._fuse_inputs(h_t, e_t)
        a_in = self.attn_norm(x)
        q = self.q_proj(a_in).view(1, 1, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(a_in).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(a_in).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

        slot = pos_idx % self.max_window
        cos, sin = self._get_rope(pos_idx, 1, q.dtype, q.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        kv_k[:, :, slot : slot + 1, :].copy_(k)
        kv_v[:, :, slot : slot + 1, :].copy_(v)

        valid_len = min(pos_idx + 1, self.max_window)
        k_use = kv_k[:, :, :valid_len, :]
        v_use = kv_v[:, :, :valid_len, :]
        if self.kv_repeat > 1:
            k_rep = k_use.repeat_interleave(self.kv_repeat, dim=1)
            v_rep = v_use.repeat_interleave(self.kv_repeat, dim=1)
        else:
            k_rep, v_rep = k_use, v_use

        # Exact attention over all currently valid ring slots (order-invariant in softmax)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * scale
        probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(1, 1, self.d_draft)

        x = x + self.o_proj(attn_out)
        x = x + self._mlp(x)
        return h_t + self.fc_out(self.out_norm(x))

    def config_dict(self) -> Dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "d_draft": self.d_draft,
            "num_q_heads": self.num_q_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "d_ff": self.d_ff,
            "max_window": self.max_window,
            "rope_base": self.rope_base,
        }


class ShortlistLMHead:
    """Fast 32K 4-bit sliced `lm_head` over `d2t_ids` (~42 MB VRAM, ~0.14 ms/step)."""

    def __init__(
        self,
        q_pack_32k: torch.Tensor,
        d_f16_32k: torch.Tensor,
        d2t_ids: torch.Tensor,
        bias_32k: Optional[torch.Tensor] = None,
        softcap: float = 0.0,
        hip_ext: Any = None,
    ) -> None:
        self.q_pack = q_pack_32k.contiguous()
        self.d_f16 = d_f16_32k.contiguous()
        self.d2t_ids = d2t_ids.to(device=q_pack_32k.device, dtype=torch.long).contiguous()
        self.bias = bias_32k.contiguous() if bias_32k is not None else None
        self.softcap = float(softcap)
        self.hip_ext = hip_ext
        self.vocab_k = int(self.d2t_ids.shape[0])
        self._bf16_w: Optional[torch.Tensor] = None

    @classmethod
    def from_prime_lm_head(cls, lm_head: Any, d2t_ids: torch.Tensor, hip_ext: Any = None) -> "ShortlistLMHead":
        ids = d2t_ids.to(device=lm_head.q_pack.device, dtype=torch.long)
        qp = lm_head.q_pack.index_select(0, ids).contiguous()
        df = lm_head.d_f16.index_select(0, ids).contiguous()
        bias = lm_head.bias.index_select(0, ids).contiguous() if getattr(lm_head, "bias", None) is not None else None
        return cls(qp, df, ids, bias_32k=bias, hip_ext=hip_ext)

    def dequant_bf16_weight(self) -> torch.Tensor:
        """Dequantize the 32K P4_G32 shortlist to BF16 (`~150 MB`) for fast training backward."""
        from prime_quant.live_runtime import _unpack_packed_2d_fast

        rows = int(self.q_pack.shape[0])
        pcols = int(self.d_f16.shape[1]) * 32
        w = _unpack_packed_2d_fast(self.q_pack, self.d_f16, "p4_0", rows, pcols, 32, torch.bfloat16)
        return w.contiguous()

    @torch.no_grad()
    def argmax_token(self, h_1xH: torch.Tensor) -> int:
        """Return target-vocab argmax token ID mapped back through `d2t_ids`."""
        x = h_1xH.reshape(-1).to(torch.bfloat16).contiguous()
        if self.hip_ext is not None:
            logits = self.hip_ext.gemv_t1_hip(
                x, self.q_pack, self.d_f16, self.bias, True, 0.0, False, False, False
            )
        else:
            if self._bf16_w is None:
                self._bf16_w = self.dequant_bf16_weight()
            logits = F.linear(x.unsqueeze(0), self._bf16_w, self.bias)[0]
        local_idx = int(logits.argmax().item())
        return int(self.d2t_ids[local_idx].item())


class InklingEagle3Runtime:
    """Inference runtime wrapper with drift-free KV rollback & adaptive EMA gating."""

    def __init__(
        self,
        drafter: InklingEagle3Drafter,
        shortlist_head: ShortlistLMHead,
        embed_fn: Any,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        min_ema_accept: float = 2.0,
        cooldown_steps: int = 6,
    ) -> None:
        self.drafter = drafter.to(device=device, dtype=dtype).eval()
        self.shortlist_head = shortlist_head
        self.embed_fn = embed_fn
        self.device = device
        self.dtype = dtype
        self.min_ema_accept = float(min_ema_accept)
        self.cooldown_steps = int(cooldown_steps)

        self.kv_k = torch.zeros(
            (1, drafter.num_kv_heads, drafter.max_window, drafter.head_dim),
            device=device,
            dtype=dtype,
        )
        self.kv_v = torch.zeros(
            (1, drafter.num_kv_heads, drafter.max_window, drafter.head_dim),
            device=device,
            dtype=dtype,
        )
        self.pos: int = 0
        self.ema_accept: float = 3.0
        self.cooldown_left: int = 0
        self.verify_calls: int = 0
        self.draft_proposed: int = 0
        self.draft_accepted: int = 0
        self.tokens_emitted: int = 0

    def reset(self) -> None:
        self.kv_k.zero_()
        self.kv_v.zero_()
        self.pos = 0
        self.ema_accept = 3.0
        self.cooldown_left = 0
        self.verify_calls = 0
        self.draft_proposed = 0
        self.draft_accepted = 0
        self.tokens_emitted = 0

    @torch.no_grad()
    def _embed_1(self, tok_id: int) -> torch.Tensor:
        t = torch.tensor([[int(tok_id)]], device=self.device, dtype=torch.long)
        e = self.embed_fn(t)
        return e.view(1, 1, self.drafter.hidden_size).to(self.dtype)

    @torch.no_grad()
    def commit_step(self, h_target_1xH: torch.Tensor, tok_next: int) -> None:
        """Advance draft KV cache by 1 exact target `(h_final[t], tok[t+1])` pair."""
        h_in = h_target_1xH.view(1, 1, self.drafter.hidden_size).to(device=self.device, dtype=self.dtype)
        e_in = self._embed_1(tok_next)
        _ = self.drafter.step_decode(h_in, e_in, self.kv_k, self.kv_v, self.pos)
        self.pos += 1

    @torch.no_grad()
    def prefill_tail(self, h_seq: torch.Tensor, tok_next_ids: List[int]) -> None:
        """Warm draft KV cache with up to `max_window` recent prompt `(h[t], tok[t+1])` pairs."""
        self.reset()
        n = min(len(tok_next_ids), int(h_seq.shape[0]), self.drafter.max_window - 8)
        if n <= 0:
            return
        h_slice = h_seq[-n:]
        t_slice = tok_next_ids[-n:]
        for i in range(n):
            self.commit_step(h_slice[i], t_slice[i])

    @torch.no_grad()
    def draft_k4(self, h_last_1xH: torch.Tensor, tok_last: int) -> Optional[List[int]]:
        """Autoregressively draft 4 candidate tokens and roll draft KV state cleanly back."""
        if self.cooldown_left > 0:
            self.cooldown_left -= 1
            return None

        saved_pos = self.pos
        # Backup only the <= 4 ring slots that speculative drafting will overwrite
        backup: List[Tuple[int, torch.Tensor, torch.Tensor]] = []
        drafts: List[int] = []
        h_cur = h_last_1xH.view(1, 1, self.drafter.hidden_size).to(device=self.device, dtype=self.dtype)
        t_cur = int(tok_last)

        try:
            for k in range(4):
                slot = (saved_pos + k) % self.drafter.max_window
                backup.append(
                    (
                        slot,
                        self.kv_k[:, :, slot : slot + 1, :].clone(),
                        self.kv_v[:, :, slot : slot + 1, :].clone(),
                    )
                )
                e_cur = self._embed_1(t_cur)
                h_next = self.drafter.step_decode(h_cur, e_cur, self.kv_k, self.kv_v, saved_pos + k)
                tok_pred = self.shortlist_head.argmax_token(h_next)
                drafts.append(tok_pred)
                h_cur = h_next
                t_cur = tok_pred
        finally:
            for slot, k_old, v_old in reversed(backup):
                self.kv_k[:, :, slot : slot + 1, :].copy_(k_old)
                self.kv_v[:, :, slot : slot + 1, :].copy_(v_old)
            self.pos = saved_pos

        return drafts

    def record_outcome(self, n_draft_ok: int, k_emit: int) -> None:
        self.verify_calls += 1
        self.draft_proposed += 4
        self.draft_accepted += int(n_draft_ok)
        self.tokens_emitted += int(k_emit)
        self.ema_accept = 0.80 * self.ema_accept + 0.20 * float(k_emit)
        if self.verify_calls >= 4 and self.ema_accept < self.min_ema_accept:
            self.cooldown_left = self.cooldown_steps
            self.ema_accept = max(self.ema_accept, self.min_ema_accept + 0.25)

    def stats(self) -> Dict[str, Any]:
        return {
            "verify_calls": self.verify_calls,
            "draft_proposed": self.draft_proposed,
            "draft_accepted": self.draft_accepted,
            "tokens_emitted": self.tokens_emitted,
            "avg_tokens_per_verify": round(self.tokens_emitted / max(self.verify_calls, 1), 2),
        }


def save_eagle3_checkpoint(
    path: str,
    drafter: InklingEagle3Drafter,
    d2t_ids: torch.Tensor,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    torch.save(
        {
            "config": drafter.config_dict(),
            "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in drafter.state_dict().items()},
            "d2t_ids": d2t_ids.detach().cpu().to(torch.long),
            "meta": meta or {},
        },
        path,
    )


def load_eagle3_runtime(
    ckpt_path: str,
    model: Any,
    *,
    hip_ext: Any = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[InklingEagle3Runtime, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    drafter = InklingEagle3Drafter(**cfg)
    drafter.load_state_dict(payload["state_dict"], strict=True)
    d2t_ids = payload["d2t_ids"].to(device=device, dtype=torch.long)

    shortlist_head = ShortlistLMHead.from_prime_lm_head(model.lm_head, d2t_ids, hip_ext=hip_ext)
    lm_mod = model.model.language_model
    emb = lm_mod.embed_tokens

    from prime_quant.live_runtime import PrimeLiveModule, _unpack_packed_2d_fast

    def _embed_fn(inp_ids: torch.Tensor) -> torch.Tensor:
        if isinstance(emb, PrimeLiveModule) and emb.op_kind == "embedding":
            flat = inp_ids.reshape(-1)
            w2 = _unpack_packed_2d_fast(
                emb.q_pack.index_select(0, flat),
                emb.d_f16.index_select(0, flat),
                emb.fmt,
                int(flat.shape[0]),
                emb.pcols,
                emb.group_size,
                emb.compute_dtype,
            )
            if emb.pcols > emb.cols:
                w2 = w2[:, : emb.cols]
            en = getattr(emb, "embed_norm", None)
            if en is not None and hasattr(en, "weight"):
                eps = float(getattr(en, "variance_epsilon", getattr(en, "eps", 1e-6)))
                xf = w2.float()
                w2 = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(w2.dtype) * en.weight
            return w2.view(*inp_ids.shape, emb.cols)
        return emb(inp_ids)

    rt = InklingEagle3Runtime(drafter, shortlist_head, _embed_fn, device=device, dtype=dtype)
    return rt, dict(payload.get("meta") or {})
