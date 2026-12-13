#!/usr/bin/env python3
"""
Fast Static-KV + INT8-KV + VAULT O(1) Budgeted KV Runner for Nanbeige/Nanbeige4.3-3B
(Supports BF16, PRIME-Quant P4_G32 / P2_V4, Full-Step RDNA4 HIP Graph, and Speculative Verify).
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    from nanbeige_hip_kernels import get_nanbeige_hip_ext
except Exception:
    def get_nanbeige_hip_ext():
        return None

try:
    from nanbeige_spec_drafter import PromptLookupSuffixDrafter, verify_speculative_logits
except Exception:
    PromptLookupSuffixDrafter = None
    verify_speculative_logits = None


def _extract_shingles_from_text(text: str) -> Tuple[List[int], float]:
    import re
    toks = re.findall(r"[a-z0-9_-]{3,}", text.lower())
    hs = [hash(t) & 0xFFFFFFFFFFFFFFFF for t in set(toks)]
    return hs, float(len(hs))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)


def fix_nanbeige_rotary_buffers(model: torch.nn.Module, device: str = "cuda") -> None:
    """Recompute non-persistent rotary_emb.inv_freq after meta-device load_prime_safetensors."""
    layers = getattr(getattr(model, "model", model), "layers", [])
    for layer in layers:
        re_mod = getattr(getattr(layer, "self_attn", None), "rotary_emb", None)
        if re_mod is not None and hasattr(re_mod, "_compute_inv_freq"):
            inv_freq = re_mod._compute_inv_freq(device=device)
            re_mod.register_buffer("inv_freq", inv_freq, persistent=False)


def _quantize_kv_int8(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-head per-token INT8 KV quantization: [1, H_kv, S, D] -> (int8, fp16 scale [1, H_kv, S, 1])."""
    amax = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(t.float() / scale.float()), -127.0, 127.0).to(torch.int8)
    return q, scale


def _dequantize_kv_int8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return q.to(dtype) * scale.to(dtype)


@dataclass
class ArchivedKVSegment:
    pos_start: int
    pos_end: int
    shingles: set
    rarity: float
    k_cpu: torch.Tensor
    v_cpu: torch.Tensor
    k_scale: Optional[torch.Tensor] = None
    v_scale: Optional[torch.Tensor] = None


class StaticNanbeigeKVCache:
    """
    44-layer static KV buffer with optional symmetric INT8 compression and VAULT O(1) eviction.
    Preserves exact original `position_ids` per slot so RoPE relative phases remain exact after eviction.
    """

    def __init__(
        self,
        num_logical_layers: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        kv_quant: str = "none",
        vault_budget: int = 0,
        sink_tokens: int = 64,
        recent_tokens: int = 1024,
        vault_recall: bool = False,
    ):
        self.num_logical_layers = num_logical_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.vault_budget = int(vault_budget)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.vault_recall = bool(vault_recall)
        self.kv_quant = kv_quant
        self.dtype = dtype
        self.device = device

        # When vault_budget > 0, cap physical GPU buffer at vault_budget + 512 headroom
        if self.vault_budget > 0:
            self.capacity = self.vault_budget + 512
            if self.recent_tokens > self.vault_budget // 2:
                self.recent_tokens = max(128, self.vault_budget // 2)
        else:
            self.capacity = int(capacity)

        if kv_quant == "int8":
            self.k_buf = torch.zeros((num_logical_layers, 1, num_kv_heads, self.capacity, head_dim), device=device, dtype=torch.int8)
            self.v_buf = torch.zeros((num_logical_layers, 1, num_kv_heads, self.capacity, head_dim), device=device, dtype=torch.int8)
            self.k_scale = torch.ones((num_logical_layers, 1, num_kv_heads, self.capacity, 1), device=device, dtype=torch.float16)
            self.v_scale = torch.ones((num_logical_layers, 1, num_kv_heads, self.capacity, 1), device=device, dtype=torch.float16)
        else:
            self.k_buf = torch.zeros((num_logical_layers, 1, num_kv_heads, self.capacity, head_dim), device=device, dtype=dtype)
            self.v_buf = torch.zeros((num_logical_layers, 1, num_kv_heads, self.capacity, head_dim), device=device, dtype=dtype)
            self.k_scale = None
            self.v_scale = None

        self.slot_pos = torch.full((self.capacity,), -1, device="cpu", dtype=torch.long)
        self.slot_salience = torch.zeros((self.capacity,), device="cpu", dtype=torch.float32)
        self.slot_salience_gpu = (
            torch.zeros((self.capacity,), device=device, dtype=torch.float32)
            if self.vault_budget > 0
            else None
        )
        self.slot_token_ids: List[int] = []
        self.cur_len = 0
        self.total_seen = 0
        self.evictions = 0
        self.archived_segments: List[ArchivedKVSegment] = []

    def reset(self) -> None:
        self.cur_len = 0
        self.total_seen = 0
        self.evictions = 0
        self.slot_pos.fill_(-1)
        self.slot_salience.zero_()
        if self.slot_salience_gpu is not None:
            self.slot_salience_gpu.zero_()
        self.slot_token_ids.clear()
        self.archived_segments.clear()

    def vram_bytes(self) -> int:
        b = self.k_buf.numel() * self.k_buf.element_size() + self.v_buf.numel() * self.v_buf.element_size()
        if self.k_scale is not None:
            b += self.k_scale.numel() * self.k_scale.element_size() + self.v_scale.numel() * self.v_scale.element_size()
        return int(b)

    def write(self, layer_idx: int, start_slot: int, k: torch.Tensor, v: torch.Tensor) -> None:
        s = k.shape[2]
        end_slot = start_slot + s
        if self.kv_quant == "int8":
            kq, ks = _quantize_kv_int8(k)
            vq, vs = _quantize_kv_int8(v)
            self.k_buf[layer_idx, :, :, start_slot:end_slot, :].copy_(kq)
            self.v_buf[layer_idx, :, :, start_slot:end_slot, :].copy_(vq)
            self.k_scale[layer_idx, :, :, start_slot:end_slot, :].copy_(ks)
            self.v_scale[layer_idx, :, :, start_slot:end_slot, :].copy_(vs)
        else:
            self.k_buf[layer_idx, :, :, start_slot:end_slot, :].copy_(k)
            self.v_buf[layer_idx, :, :, start_slot:end_slot, :].copy_(v)
        if self.vault_budget > 0 and layer_idx == self.num_logical_layers - 1:
            sal = k.float().norm(dim=-1).mean(dim=1).squeeze(0)
            if self.slot_salience_gpu is not None:
                self.slot_salience_gpu[start_slot:end_slot].copy_(sal)
            else:
                self.slot_salience[start_slot:end_slot] = sal.cpu()

    def write_slot_graph_safe(self, layer_idx: int, slot_idx: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """HIP-Graph-safe 1-token KV write via index_copy_."""
        if self.kv_quant == "int8":
            kq, ks = _quantize_kv_int8(k)
            vq, vs = _quantize_kv_int8(v)
            self.k_buf[layer_idx].index_copy_(2, slot_idx, kq)
            self.v_buf[layer_idx].index_copy_(2, slot_idx, vq)
            self.k_scale[layer_idx].index_copy_(2, slot_idx, ks)
            self.v_scale[layer_idx].index_copy_(2, slot_idx, vs)
        else:
            self.k_buf[layer_idx].index_copy_(2, slot_idx, k)
            self.v_buf[layer_idx].index_copy_(2, slot_idx, v)

    def read_all_graph_safe(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.kv_quant == "int8":
            k = _dequantize_kv_int8(self.k_buf[layer_idx], self.k_scale[layer_idx], self.dtype)
            v = _dequantize_kv_int8(self.v_buf[layer_idx], self.v_scale[layer_idx], self.dtype)
            return k, v
        return self.k_buf[layer_idx], self.v_buf[layer_idx]

    def read(self, layer_idx: int, valid_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.kv_quant == "int8":
            k = _dequantize_kv_int8(self.k_buf[layer_idx, :, :, :valid_len, :], self.k_scale[layer_idx, :, :, :valid_len, :], self.dtype)
            v = _dequantize_kv_int8(self.v_buf[layer_idx, :, :, :valid_len, :], self.v_scale[layer_idx, :, :, :valid_len, :], self.dtype)
            return k, v
        return self.k_buf[layer_idx, :, :, :valid_len, :], self.v_buf[layer_idx, :, :, :valid_len, :]

    def maybe_evict_vault(self, tokenizer=None, force: bool = False) -> None:
        if self.vault_budget <= 0:
            return
        if not force and self.cur_len <= self.vault_budget:
            return
        keep_target = max(self.sink_tokens + self.recent_tokens + 32, int(self.vault_budget * 0.75))
        keep_target = min(keep_target, max(self.sink_tokens + self.recent_tokens + 16, self.vault_budget - min(256, self.vault_budget // 4)))
        if self.cur_len <= keep_target:
            return

        n = self.cur_len
        if self.slot_salience_gpu is not None:
            self.slot_salience[:n].copy_(self.slot_salience_gpu[:n].cpu())

        sink_n = min(self.sink_tokens, n)
        recent_n = min(self.recent_tokens, max(0, n - sink_n))
        mid_start = sink_n
        mid_end = n - recent_n
        landmark_cap = max(0, keep_target - sink_n - recent_n)

        mid_indices = list(range(mid_start, mid_end))
        if self.vault_recall:
            seg_size = 64
            segs = [list(range(s0, min(s0 + seg_size, mid_end))) for s0 in range(mid_start, mid_end, seg_size)]
            segs = [sg for sg in segs if len(sg) > 0]
            n_keep_segs = landmark_cap // seg_size
            if n_keep_segs > 0 and len(segs) > n_keep_segs:
                seg_scores = [(float(self.slot_salience[sg[0] : sg[-1] + 1].mean().item()), si) for si, sg in enumerate(segs)]
                seg_scores.sort(reverse=True)
                keep_seg_set = {si for _, si in seg_scores[:n_keep_segs]}
            elif n_keep_segs >= len(segs):
                keep_seg_set = set(range(len(segs)))
            else:
                keep_seg_set = set()
            top_mid = [idx for si, sg in enumerate(segs) if si in keep_seg_set for idx in sg]
            evict_segs = [sg for si, sg in enumerate(segs) if si not in keep_seg_set]
        else:
            if landmark_cap > 0 and len(mid_indices) > landmark_cap:
                mid_sal = self.slot_salience[mid_start:mid_end]
                top_rel = torch.topk(mid_sal, k=landmark_cap, largest=True).indices.tolist()
                top_mid = sorted(mid_start + i for i in top_rel)
            else:
                top_mid = []
            keep_set_tmp = set(top_mid)
            evict_segs = [[i for i in range(mid_start, mid_end) if i not in keep_set_tmp]]

        keep_idx = list(range(0, sink_n)) + top_mid + list(range(mid_end, n))

        if self.vault_recall and tokenizer is not None and len(self.slot_token_ids) >= n:
            for seg_slots in evict_segs:
                if len(seg_slots) < 8:
                    continue
                tids = [self.slot_token_ids[i] for i in seg_slots]
                txt = tokenizer.decode(tids, skip_special_tokens=True)
                sh, rarity = _extract_shingles_from_text(txt)
                if not sh:
                    continue
                idx_t = torch.tensor(seg_slots, device=self.device, dtype=torch.long)
                k_cpu = self.k_buf[:, 0, :, idx_t, :].cpu()
                v_cpu = self.v_buf[:, 0, :, idx_t, :].cpu()
                ks_cpu = self.k_scale[:, 0, :, idx_t, :].cpu() if self.k_scale is not None else None
                vs_cpu = self.v_scale[:, 0, :, idx_t, :].cpu() if self.v_scale is not None else None
                self.archived_segments.append(
                    ArchivedKVSegment(
                        pos_start=int(self.slot_pos[seg_slots[0]].item()),
                        pos_end=int(self.slot_pos[seg_slots[-1]].item()),
                        shingles=set(sh),
                        rarity=rarity,
                        k_cpu=k_cpu,
                        v_cpu=v_cpu,
                        k_scale=ks_cpu,
                        v_scale=vs_cpu,
                    )
                )

        keep_t = torch.tensor(keep_idx, device=self.device, dtype=torch.long)
        new_len = len(keep_idx)
        self.k_buf[:, :, :, :new_len, :].copy_(self.k_buf[:, :, :, keep_t, :])
        self.v_buf[:, :, :, :new_len, :].copy_(self.v_buf[:, :, :, keep_t, :])
        if self.k_scale is not None:
            self.k_scale[:, :, :, :new_len, :].copy_(self.k_scale[:, :, :, keep_t, :])
            self.v_scale[:, :, :, :new_len, :].copy_(self.v_scale[:, :, :, keep_t, :])

        self.slot_pos[:new_len].copy_(self.slot_pos[keep_idx])
        self.slot_salience[:new_len].copy_(self.slot_salience[keep_idx])
        if self.slot_salience_gpu is not None:
            self.slot_salience_gpu[:new_len].copy_(self.slot_salience_gpu[keep_t])
        if len(self.slot_token_ids) >= n:
            self.slot_token_ids = [self.slot_token_ids[i] for i in keep_idx]
        self.cur_len = new_len
        self.evictions += 1

    def recall_for_query(self, query_text: str, max_segs: int = 3) -> int:
        """Swap top shingle-matched archived segments into Zone 2 without exceeding capacity."""
        if not self.vault_recall or not self.archived_segments:
            return 0
        q_sh, _ = _extract_shingles_from_text(query_text)
        if not q_sh:
            return 0
        q_set = set(q_sh)
        scored: List[Tuple[float, int]] = []
        for idx, seg in enumerate(self.archived_segments):
            ov = len(q_set & seg.shingles)
            if ov > 0:
                score = ov + 0.05 * seg.rarity
                scored.append((score, idx))
        if not scored:
            return 0
        scored.sort(reverse=True)
        chosen = [self.archived_segments[idx] for _, idx in scored[:max_segs]]
        recalled_toks = 0
        for seg in chosen:
            slen = seg.k_cpu.shape[2]
            if self.cur_len + slen + 64 > self.capacity:
                break
            s0 = self.cur_len
            s1 = s0 + slen
            self.k_buf[:, 0, :, s0:s1, :].copy_(seg.k_cpu.to(self.device))
            self.v_buf[:, 0, :, s0:s1, :].copy_(seg.v_cpu.to(self.device))
            if self.k_scale is not None and seg.k_scale is not None:
                self.k_scale[:, 0, :, s0:s1, :].copy_(seg.k_scale.to(self.device))
                self.v_scale[:, 0, :, s0:s1, :].copy_(seg.v_scale.to(self.device))
            self.cur_len = s1
            recalled_toks += slen
        return recalled_toks


def _is_p4_hip_module(mod: Any) -> bool:
    return (
        getattr(mod, "fmt", None) == "p4_0"
        and getattr(mod, "group_size", None) == 32
        and getattr(mod, "bias", None) is None
        and not bool(getattr(mod, "tap_perm", False))
        and hasattr(mod, "q_pack")
        and hasattr(mod, "d_f16")
        and mod.q_pack.is_cuda
    )


class NanbeigeFastRunner:
    """
    Low-overhead inference runner for Nanbeige4.3-3B (BF16 or PRIME-Quant).
    When running P4_G32 on RDNA4 ROCm with `use_hip_graph=True` (default on CUDA),
    fuses QKV weights at load time and runs a 100% HIP-graphed fused decode pipeline.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        max_cache_len: int = 2048,
        kv_quant: str = "none",
        vault_budget: int = 0,
        vault_recall: bool = False,
        kan_bridge: Optional[Any] = None,
        kan_alpha: float = 0.75,
        use_hip_graph: Optional[bool] = None,
        spec_mode: str = "off",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = model.config
        self.device = device
        self.dtype = dtype
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_loops = int(getattr(self.cfg, "num_loops", 2))
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.num_heads))
        self.hidden_size = int(self.cfg.hidden_size)
        self.intermediate_size = int(self.cfg.intermediate_size)
        self.n_rep = self.num_heads // self.num_kv_heads
        self.skip_loop_final_norm = bool(getattr(self.cfg, "skip_loop_final_norm", False))
        self._rms_eps = float(getattr(self.cfg, "rms_norm_eps", 1e-5))
        self._attn_scale = 1.0 / math.sqrt(self.head_dim)
        self.kan_bridge = kan_bridge
        self.kan_alpha = float(kan_alpha)

        self.kv = StaticNanbeigeKVCache(
            num_logical_layers=self.num_layers * self.num_loops,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            capacity=max_cache_len,
            device=device,
            dtype=dtype,
            kv_quant=kv_quant,
            vault_budget=vault_budget,
            vault_recall=vault_recall,
        )

        # Precompute exact RoPE cos/sin table once to eliminate 44x per-token trig recomputation
        rope_mod = self.model.model.layers[0].self_attn.rotary_emb
        max_rope_len = max(int(max_cache_len), 65536 if int(vault_budget) > 0 else 16384)
        with torch.no_grad():
            dummy_v = torch.empty((1, 1, max_rope_len, self.head_dim), device=device, dtype=dtype)
            all_pos = torch.arange(max_rope_len, device=device, dtype=torch.long).unsqueeze(0)
            cos_t, sin_t = rope_mod(dummy_v, all_pos)
            self.cos_table = cos_t.squeeze(0).to(dtype).contiguous()  # [max_rope_len, head_dim]
            self.sin_table = sin_t.squeeze(0).to(dtype).contiguous()

        is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        self._hip_ext = get_nanbeige_hip_ext() if is_cuda else None
        self._hip_fused_ok = self._init_fused_hip_weights() if self._hip_ext is not None else False

        if use_hip_graph is None:
            self.use_hip_graph = bool(is_cuda and self._hip_fused_ok)
        else:
            self.use_hip_graph = bool(use_hip_graph and is_cuda and (self._hip_fused_ok or self.kv.capacity <= 4096))

        self._decode_graph = None
        self._graph_captured = False
        self._verify_graph = None
        self._verify_graph_captured = False
        self.spec_mode = (spec_mode or "off").lower()
        self.last_spec_stats: Dict[str, Any] = {}
        self._splitkv_num_splits = 16
        if self.use_hip_graph:
            if self._hip_fused_ok:
                self._init_hip_graph_buffers()
            else:
                self._g_tok = torch.zeros((1, 1), device=device, dtype=torch.long)
                self._g_pos = torch.zeros((1,), device=device, dtype=torch.long)
                self._g_slot = torch.zeros((1,), device=device, dtype=torch.long)
                self._g_mask = torch.full((1, 1, 1, self.kv.capacity), float("-inf"), device=device, dtype=dtype)
                self._g_logits = torch.empty((1, self.cfg.vocab_size), device=device, dtype=torch.float32)

    def _init_fused_hip_weights(self) -> bool:
        try:
            emb = self.model.model.embed_tokens
            lmh = self.model.lm_head
            if not (_is_p4_hip_module(emb) and _is_p4_hip_module(lmh)):
                return False
            self._emb_q = emb.q_pack
            self._emb_d = emb.d_f16
            self._lm_q = lmh.q_pack
            self._lm_d = lmh.d_f16
            self._final_norm_w = self.model.model.norm.weight.contiguous()

            hip_layers = []
            q_dim = self.num_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            for layer in self.model.model.layers:
                attn = layer.self_attn
                mlp = layer.mlp
                mods = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
                if not all(_is_p4_hip_module(m) for m in mods):
                    return False

                # Fuse Q, K, V into contiguous [q_dim + 2*kv_dim, ...] and re-point views (0 MB net extra VRAM)
                qkv_q = torch.cat([attn.q_proj.q_pack, attn.k_proj.q_pack, attn.v_proj.q_pack], dim=0).contiguous()
                qkv_d = torch.cat([attn.q_proj.d_f16, attn.k_proj.d_f16, attn.v_proj.d_f16], dim=0).contiguous()
                attn.q_proj.q_pack = qkv_q[:q_dim]
                attn.q_proj.d_f16 = qkv_d[:q_dim]
                attn.k_proj.q_pack = qkv_q[q_dim : q_dim + kv_dim]
                attn.k_proj.d_f16 = qkv_d[q_dim : q_dim + kv_dim]
                attn.v_proj.q_pack = qkv_q[q_dim + kv_dim :]
                attn.v_proj.d_f16 = qkv_d[q_dim + kv_dim :]

                hip_layers.append((
                    layer.input_layernorm.weight.contiguous(),
                    qkv_q, qkv_d,
                    attn.o_proj.q_pack, attn.o_proj.d_f16,
                    layer.post_attention_layernorm.weight.contiguous(),
                    mlp.gate_proj.q_pack, mlp.gate_proj.d_f16,
                    mlp.up_proj.q_pack, mlp.up_proj.d_f16,
                    mlp.down_proj.q_pack, mlp.down_proj.d_f16,
                ))
            self._hip_layers = hip_layers
            torch.cuda.empty_cache()
            return True
        except Exception:
            return False

    def _init_hip_graph_buffers(self) -> None:
        dev = self.device
        dt = self.dtype
        qkv_dim = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        self._h_meta = torch.zeros((4,), device="cpu", dtype=torch.long).pin_memory()
        self._g_meta = torch.zeros((4,), device=dev, dtype=torch.long)
        self._g_tok = self._g_meta[0:1]
        self._g_pos = self._g_meta[1:2]
        self._g_slot = self._g_meta[2:3]
        self._g_cur_len = self._g_meta[3:4]

        self._g_h = torch.empty((self.hidden_size,), device=dev, dtype=dt)
        self._g_norm = torch.empty((self.hidden_size,), device=dev, dtype=dt)
        self._g_qkv = torch.empty((qkv_dim,), device=dev, dtype=dt)
        self._g_q = torch.empty((self.num_heads, self.head_dim), device=dev, dtype=dt)
        self._g_attn_out = torch.empty((self.num_heads, self.head_dim), device=dev, dtype=dt)
        self._g_mlp_h = torch.empty((self.intermediate_size,), device=dev, dtype=dt)
        self._g_logits = torch.empty((self.cfg.vocab_size,), device=dev, dtype=torch.float32)
        self._g_blk_val = torch.empty((128,), device=dev, dtype=torch.float32)
        self._g_blk_idx = torch.empty((128,), device=dev, dtype=torch.long)
        self._g_next_tok = torch.empty((1,), device=dev, dtype=torch.long)

        ns = self._splitkv_num_splits
        self._g_p_out = torch.empty((ns, self.num_heads, self.head_dim), device=dev, dtype=torch.float32)
        self._g_p_m = torch.empty((ns, self.num_heads), device=dev, dtype=torch.float32)
        self._g_p_l = torch.empty((ns, self.num_heads), device=dev, dtype=torch.float32)

    def _init_verify5_graph_buffers(self) -> None:
        dev = self.device
        dt = self.dtype
        M = 5
        qkv_dim = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        self._v5_h_meta = torch.zeros((16,), device="cpu", dtype=torch.long).pin_memory()
        self._v5_g_meta = torch.zeros((16,), device=dev, dtype=torch.long)
        self._v5_tok = self._v5_g_meta[0:5]
        self._v5_pos = self._v5_g_meta[5:10]
        self._v5_slot = self._v5_g_meta[10:15]
        self._v5_base_len = self._v5_g_meta[15:16]

        self._v5_h = torch.empty((M, self.hidden_size), device=dev, dtype=dt)
        self._v5_norm = torch.empty((M, self.hidden_size), device=dev, dtype=dt)
        self._v5_qkv = torch.empty((M, qkv_dim), device=dev, dtype=dt)
        self._v5_q = torch.empty((M, self.num_heads, self.head_dim), device=dev, dtype=dt)
        self._v5_attn = torch.empty((M, self.num_heads, self.head_dim), device=dev, dtype=dt)
        self._v5_mlp = torch.empty((M, self.intermediate_size), device=dev, dtype=dt)
        self._v5_logits = torch.empty((M, self.cfg.vocab_size), device=dev, dtype=torch.float32)

        max_cols = max(self.intermediate_size, self.num_heads * self.head_dim, self.hidden_size)
        self._v5_xq_buf = torch.empty((M * max_cols,), device=dev, dtype=torch.int8)
        self._v5_xs_buf = torch.empty((M * (max_cols // 32),), device=dev, dtype=torch.float16)
        self._v5_xq_3k = self._v5_xq_buf[: M * self.hidden_size].view(M, self.hidden_size)
        self._v5_xs_3k = self._v5_xs_buf[: M * (self.hidden_size // 32)].view(M, self.hidden_size // 32)
        attn_dim = self.num_heads * self.head_dim
        self._v5_xq_6k = self._v5_xq_buf[: M * attn_dim].view(M, attn_dim)
        self._v5_xs_6k = self._v5_xs_buf[: M * (attn_dim // 32)].view(M, attn_dim // 32)
        self._v5_xq_10k = self._v5_xq_buf[: M * self.intermediate_size].view(M, self.intermediate_size)
        self._v5_xs_10k = self._v5_xs_buf[: M * (self.intermediate_size // 32)].view(M, self.intermediate_size // 32)

        ns = self._splitkv_num_splits
        self._v5_p_out = torch.empty((M, ns, self.num_heads, self.head_dim), device=dev, dtype=torch.float32)
        self._v5_p_m = torch.empty((M, ns, self.num_heads), device=dev, dtype=torch.float32)
        self._v5_p_l = torch.empty((M, ns, self.num_heads), device=dev, dtype=torch.float32)

    def _run_verify5_graph_body_hip(self) -> None:
        hip = self._hip_ext
        kv_i8 = (self.kv.kv_quant == "int8")
        rec_sal = (self.kv.vault_budget > 0 and self.kv.slot_salience_gpu is not None)
        last_c = self.num_loops * self.num_layers - 1
        ns = self._splitkv_num_splits
        M = 5

        hip.embed_p4_t1_hip(self._v5_tok, self._emb_q, self._emb_d, self._v5_h)
        for loop_idx in range(self.num_loops):
            base_c = loop_idx * self.num_layers
            for li, (in_nw, qkv_q, qkv_d, o_q, o_d, post_nw, g_q, g_d, u_q, u_d, dn_q, dn_d) in enumerate(self._hip_layers):
                c_idx = base_c + li
                kb = self.kv.k_buf[c_idx]
                vb = self.kv.v_buf[c_idx]
                ks = self.kv.k_scale[c_idx] if kv_i8 else None
                vs = self.kv.v_scale[c_idx] if kv_i8 else None

                hip.rmsnorm_bf16_hip(self._v5_h, in_nw, self._v5_norm, self._rms_eps)
                hip.gemm_p4_tm_sd4_out_hip(self._v5_norm, self._v5_xq_3k, self._v5_xs_3k, qkv_q, qkv_d, self._v5_qkv, False, False, False)
                hip.rope_kv_write_tm_hip(
                    self._v5_qkv, self.cos_table, self.sin_table,
                    self._v5_pos, self._v5_slot, self._v5_q,
                    kb, vb, ks, vs, self.kv.slot_salience_gpu,
                    kv_i8, bool(rec_sal and c_idx == last_c),
                    self.num_heads, self.num_kv_heads, self.head_dim,
                )
                hip.gqa_verify_tm_splitkv_hip(
                    self._v5_q, kb, vb, ks, vs,
                    self._v5_base_len, self._v5_p_out, self._v5_p_m, self._v5_p_l,
                    self._v5_attn, kv_i8, ns, self._attn_scale,
                )
                hip.gemm_p4_tm_sd4_out_hip(self._v5_attn.view(M, -1), self._v5_xq_6k, self._v5_xs_6k, o_q, o_d, self._v5_h, True, False, False)
                hip.rmsnorm_bf16_hip(self._v5_h, post_nw, self._v5_norm, self._rms_eps)
                hip.gemm_p4_tm_sd4_gate_up_silu_hip(self._v5_norm, self._v5_xq_3k, self._v5_xs_3k, g_q, g_d, u_q, u_d, self._v5_mlp, False)
                hip.gemm_p4_tm_sd4_out_hip(self._v5_mlp, self._v5_xq_10k, self._v5_xs_10k, dn_q, dn_d, self._v5_h, True, False, False)

            if not self.skip_loop_final_norm:
                hip.rmsnorm_bf16_hip(self._v5_h, self._final_norm_w, self._v5_h, self._rms_eps)
            if self.kan_bridge is not None and loop_idx < self.num_loops - 1:
                self._v5_h.copy_(self.kan_bridge.step(self._v5_h.unsqueeze(0), pass_idx=loop_idx).squeeze(0))

        if self.skip_loop_final_norm:
            hip.rmsnorm_bf16_hip(self._v5_h, self._final_norm_w, self._v5_h, self._rms_eps)
        hip.gemm_p4_tm_sd4_out_hip(self._v5_h, self._v5_xq_3k, self._v5_xs_3k, self._lm_q, self._lm_d, self._v5_logits, False, True, False)

    def _capture_verify5_graph(self) -> None:
        self._init_verify5_graph_buffers()
        cap = self.kv.capacity
        for m in range(5):
            self._v5_h_meta[m] = 1
            self._v5_h_meta[5 + m] = m
            self._v5_h_meta[10 + m] = cap - 5 + m
        self._v5_h_meta[15] = cap - 5
        self._v5_g_meta.copy_(self._v5_h_meta)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._run_verify5_graph_body_hip()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_verify5_graph_body_hip()
        self._verify_graph = g
        self._verify_graph_captured = True
        self.kv.k_buf[:, :, :, cap - 5 : cap, :].zero_()
        self.kv.v_buf[:, :, :, cap - 5 : cap, :].zero_()
        if self.kv.slot_salience_gpu is not None:
            self.kv.slot_salience_gpu[cap - 5 : cap].zero_()

    @torch.no_grad()
    def verify_tokens_5(self, tokens_5: List[int], start_pos: int, kan_thought_active: bool = True) -> torch.Tensor:
        """Verify 5 tokens `[cur_tok, d0, d1, d2, d3]` in one HIP Graph replay; returns `[5, V]` FP32 logits."""
        if not self._verify_graph_captured:
            self._capture_verify5_graph()
        if self.kan_bridge is not None:
            self.kan_bridge.set_live_scale(self.kan_alpha if kan_thought_active else 0.0)
        base_len = self.kv.cur_len
        for m in range(5):
            self._v5_h_meta[m] = int(tokens_5[m])
            self._v5_h_meta[5 + m] = start_pos + m
            self._v5_h_meta[10 + m] = base_len + m
        self._v5_h_meta[15] = base_len
        self._v5_g_meta.copy_(self._v5_h_meta, non_blocking=True)
        self._verify_graph.replay()
        return self._v5_logits

    def _get_cos_sin(self, attn, v: torch.Tensor, pos_ids: torch.Tensor, max_p: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if max_p is None:
            max_p = int(pos_ids.max().item())
        if max_p < self.cos_table.shape[0]:
            return self.cos_table[pos_ids], self.sin_table[pos_ids]
        return attn.rotary_emb(v, pos_ids)

    def _sync_graph_mask(self) -> None:
        if not self.use_hip_graph or self._hip_fused_ok:
            return
        self._g_mask.fill_(float("-inf"))
        if self.kv.cur_len > 0:
            self._g_mask[0, 0, 0, : self.kv.cur_len] = 0.0

    def _run_decode_graph_body_hip(self) -> None:
        hip = self._hip_ext
        kv_i8 = (self.kv.kv_quant == "int8")
        rec_sal = (self.kv.vault_budget > 0 and self.kv.slot_salience_gpu is not None)
        last_c = self.num_loops * self.num_layers - 1
        ns = self._splitkv_num_splits

        hip.embed_p4_t1_hip(self._g_tok, self._emb_q, self._emb_d, self._g_h)
        for loop_idx in range(self.num_loops):
            base_c = loop_idx * self.num_layers
            for li, (in_nw, qkv_q, qkv_d, o_q, o_d, post_nw, g_q, g_d, u_q, u_d, dn_q, dn_d) in enumerate(self._hip_layers):
                c_idx = base_c + li
                kb = self.kv.k_buf[c_idx]
                vb = self.kv.v_buf[c_idx]
                ks = self.kv.k_scale[c_idx] if kv_i8 else None
                vs = self.kv.v_scale[c_idx] if kv_i8 else None

                hip.rmsnorm_bf16_hip(self._g_h, in_nw, self._g_norm, self._rms_eps)
                hip.gemv_p4_t1_out_hip(self._g_norm, qkv_q, qkv_d, self._g_qkv, False, False)
                hip.rope_kv_write_tm_hip(
                    self._g_qkv, self.cos_table, self.sin_table,
                    self._g_pos, self._g_slot, self._g_q,
                    kb, vb, ks, vs, self.kv.slot_salience_gpu,
                    kv_i8, bool(rec_sal and c_idx == last_c),
                    self.num_heads, self.num_kv_heads, self.head_dim,
                )
                hip.gqa_decode_splitkv_hip(
                    self._g_q, kb, vb, ks, vs,
                    self._g_cur_len, self._g_p_out, self._g_p_m, self._g_p_l,
                    self._g_attn_out, kv_i8, ns, self._attn_scale,
                )
                hip.gemv_p4_add_t1_hip(self._g_attn_out.view(-1), o_q, o_d, self._g_h, False)
                hip.rmsnorm_bf16_hip(self._g_h, post_nw, self._g_norm, self._rms_eps)
                hip.gemv_p4_gate_up_silu_t1_hip(self._g_norm, g_q, g_d, u_q, u_d, self._g_mlp_h, False)
                hip.gemv_p4_add_t1_hip(self._g_mlp_h, dn_q, dn_d, self._g_h, False)

            if not self.skip_loop_final_norm:
                hip.rmsnorm_bf16_hip(self._g_h, self._final_norm_w, self._g_h, self._rms_eps)
            if self.kan_bridge is not None and loop_idx < self.num_loops - 1:
                self._g_h.copy_(self.kan_bridge.step(self._g_h.view(1, 1, -1), pass_idx=loop_idx).view(-1))

        if self.skip_loop_final_norm:
            hip.rmsnorm_bf16_hip(self._g_h, self._final_norm_w, self._g_h, self._rms_eps)
        hip.gemv_p4_t1_out_hip(self._g_h, self._lm_q, self._lm_d, self._g_logits, True, False)
        hip.argmax_f32_hip(self._g_logits, self._g_blk_val, self._g_blk_idx, self._g_next_tok)

    def _run_decode_graph_body_fallback(self) -> torch.Tensor:
        h = self.model.model.embed_tokens(self._g_tok).to(self.dtype)
        cos = self.cos_table.index_select(0, self._g_pos).unsqueeze(0)
        sin = self.sin_table.index_select(0, self._g_pos).unsqueeze(0)
        for loop_idx in range(self.num_loops):
            for li, layer in enumerate(self.model.model.layers):
                residual = h
                x = layer.input_layernorm(h)
                attn = layer.self_attn
                q = attn.q_proj(x).view(1, 1, self.num_heads, self.head_dim).transpose(1, 2)
                k = attn.k_proj(x).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = attn.v_proj(x).view(1, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
                q, k = _apply_rotary_pos_emb(q, k, cos, sin)

                c_idx = loop_idx * self.num_layers + li
                self.kv.write_slot_graph_safe(c_idx, self._g_slot, k, v)
                k_full, v_full = self.kv.read_all_graph_safe(c_idx)
                attn_out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=self._g_mask, is_causal=False, enable_gqa=True
                )
                attn_out = attn_out.transpose(1, 2).contiguous().reshape(1, 1, self.num_heads * self.head_dim)
                h = residual + attn.o_proj(attn_out)

                residual = h
                hn = layer.post_attention_layernorm(h)
                mlp = layer.mlp
                h = residual + mlp.down_proj(mlp.act_fn(mlp.gate_proj(hn)) * mlp.up_proj(hn))

            if not self.skip_loop_final_norm:
                h = self.model.model.norm(h)
            if self.kan_bridge is not None and loop_idx < self.num_loops - 1:
                h = self.kan_bridge.step(h, pass_idx=loop_idx)

        if self.skip_loop_final_norm:
            h = self.model.model.norm(h)
        return self.model.lm_head(h[:, -1:, :]).squeeze(1).float()

    def _capture_decode_graph(self) -> None:
        if self._hip_fused_ok:
            scratch_slot = self.kv.capacity - 1
            self._h_meta[0] = 1
            self._h_meta[1] = 0
            self._h_meta[2] = scratch_slot
            self._h_meta[3] = 1
            self._g_meta.copy_(self._h_meta)

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._run_decode_graph_body_hip()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_decode_graph_body_hip()
            self._decode_graph = g
            self._graph_captured = True
            self.kv.k_buf[:, :, :, scratch_slot, :].zero_()
            self.kv.v_buf[:, :, :, scratch_slot, :].zero_()
            if self.kv.slot_salience_gpu is not None:
                self.kv.slot_salience_gpu[scratch_slot] = 0.0
            return

        saved_mask_last = self._g_mask[0, 0, 0, -1].clone()
        self._g_slot.fill_(self.kv.capacity - 1)
        self._g_mask[0, 0, 0, -1] = 0.0
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                out = self._run_decode_graph_body_fallback()
                self._g_logits.copy_(out)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = self._run_decode_graph_body_fallback()
            self._g_logits.copy_(out)
        self._decode_graph = g
        self._graph_captured = True
        self._g_mask[0, 0, 0, -1] = saved_mask_last
        self.kv.k_buf[:, :, :, -1, :].zero_()
        self.kv.v_buf[:, :, :, -1, :].zero_()

    def _run_layer_step(
        self,
        layer,
        hidden_states: torch.Tensor,
        pos_ids: torch.Tensor,
        cache_layer_idx: int,
        write_start: int,
        is_prefill: bool,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        residual = hidden_states
        x = layer.input_layernorm(hidden_states)

        attn = layer.self_attn
        q = attn.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if cos is None or sin is None:
            cos, sin = attn.rotary_emb(v, pos_ids)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        self.kv.write(cache_layer_idx, write_start, k, v)
        valid_len = write_start + q_len
        k_full, v_full = self.kv.read(cache_layer_idx, valid_len)

        if str(self.device).startswith("cuda"):
            if q_len == 1:
                attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, is_causal=False, enable_gqa=True)
            elif write_start == 0:
                attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=None, is_causal=True, enable_gqa=True)
            else:
                mask = torch.ones((1, 1, q_len, valid_len), device=q.device, dtype=torch.bool)
                mask[:, :, :, write_start:] = torch.tril(torch.ones((q_len, q_len), device=q.device, dtype=torch.bool))
                attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=mask, is_causal=False, enable_gqa=True)
        else:
            k_rep = _repeat_kv(k_full, self.n_rep)
            v_rep = _repeat_kv(v_full, self.n_rep)
            if q_len == 1:
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=None, is_causal=False)
            elif write_start == 0:
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=None, is_causal=True)
            else:
                mask = torch.ones((1, 1, q_len, valid_len), device=q.device, dtype=torch.bool)
                mask[:, :, :, write_start:] = torch.tril(torch.ones((q_len, q_len), device=q.device, dtype=torch.bool))
                attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, self.num_heads * self.head_dim)
        hidden_states = residual + attn.o_proj(attn_out)

        residual = hidden_states
        h_norm = layer.post_attention_layernorm(hidden_states)
        mlp = layer.mlp
        hidden_states = residual + mlp.down_proj(mlp.act_fn(mlp.gate_proj(h_norm)) * mlp.up_proj(h_norm))
        return hidden_states

    def _launch_decode_graph_step(self, tok_id: int, start_pos: int, write_start: int, kan_thought_active: bool) -> None:
        if not self._graph_captured:
            self._capture_decode_graph()
        if self.kan_bridge is not None:
            self.kan_bridge.set_live_scale(self.kan_alpha if kan_thought_active else 0.0)
        if self._hip_fused_ok:
            self._h_meta[0] = tok_id
            self._h_meta[1] = start_pos
            self._h_meta[2] = write_start
            self._h_meta[3] = write_start + 1
            self._g_meta.copy_(self._h_meta, non_blocking=True)
        else:
            self._g_tok.fill_(tok_id)
            self._g_pos.fill_(start_pos)
            self._g_slot.fill_(write_start)
            self._g_mask[0, 0, 0, write_start] = 0.0
        self._decode_graph.replay()

    @torch.no_grad()
    def step_decode_greedy(self, tok_id: int, start_pos: int, kan_thought_active: bool = True) -> int:
        """Fastest T=1 greedy decode path using in-graph argmax (1 int64 transfer)."""
        write_start = self.kv.cur_len
        if write_start + 1 > self.kv.capacity - (1 if self.use_hip_graph else 0):
            self.kv.maybe_evict_vault(self.tokenizer, force=True)
            self._sync_graph_mask()
            write_start = self.kv.cur_len
            if write_start + 1 > self.kv.capacity:
                raise RuntimeError(f"KV capacity {self.kv.capacity} exceeded (write_start={write_start})")

        if self.use_hip_graph and self._hip_fused_ok and write_start < self.kv.capacity - 1:
            self._launch_decode_graph_step(tok_id, start_pos, write_start, kan_thought_active)
            self.kv.slot_pos[write_start] = start_pos
            if self.kv.vault_recall or self.kv.vault_budget > 0:
                self.kv.slot_token_ids.append(tok_id)
            self.kv.cur_len = write_start + 1
            self.kv.total_seen += 1
            if self.kv.vault_budget > 0 and self.kv.cur_len > self.kv.vault_budget:
                self.kv.maybe_evict_vault(self.tokenizer)
            return int(self._g_next_tok.item())

        logits = self.forward_tokens(
            torch.tensor([[tok_id]], device=self.device, dtype=torch.long),
            start_pos=start_pos,
            kan_thought_active=kan_thought_active,
        )
        return int(logits.argmax(dim=-1).item())

    @torch.no_grad()
    def forward_tokens(self, input_ids: torch.Tensor, start_pos: int, kan_thought_active: bool = True) -> torch.Tensor:
        """
        Forward one chunk `[1, S]` (prefill or S=1 decode) advancing the KV cache.
        Returns last-token logits `[1, vocab_size]` in FP32.
        """
        q_len = int(input_ids.shape[1])
        write_start = self.kv.cur_len
        if write_start + q_len > self.kv.capacity:
            self.kv.maybe_evict_vault(self.tokenizer, force=True)
            self._sync_graph_mask()
            write_start = self.kv.cur_len
            if write_start + q_len > self.kv.capacity:
                raise RuntimeError(f"KV capacity {self.kv.capacity} exceeded (write_start={write_start}, q_len={q_len})")

        if q_len == 1 and self.use_hip_graph and write_start < self.kv.capacity - 1:
            tok_id = int(input_ids[0, 0].item())
            self._launch_decode_graph_step(tok_id, start_pos, write_start, kan_thought_active)
            self.kv.slot_pos[write_start] = start_pos
            if self.kv.vault_recall or self.kv.vault_budget > 0:
                self.kv.slot_token_ids.append(tok_id)
            self.kv.cur_len = write_start + 1
            self.kv.total_seen += 1
            if self.kv.vault_budget > 0 and self.kv.cur_len > self.kv.vault_budget:
                self.kv.maybe_evict_vault(self.tokenizer)
                self._sync_graph_mask()
            return self._g_logits.view(1, -1).clone()

        pos_ids = torch.arange(start_pos, start_pos + q_len, device=self.device, dtype=torch.long).unsqueeze(0)
        h = self.model.model.embed_tokens(input_ids).to(self.dtype)

        max_p = start_pos + q_len - 1
        if max_p < self.cos_table.shape[0]:
            cos = self.cos_table[start_pos : start_pos + q_len].unsqueeze(0)
            sin = self.sin_table[start_pos : start_pos + q_len].unsqueeze(0)
        else:
            cos, sin = None, None

        if self.kan_bridge is not None:
            self.kan_bridge.set_live_scale(self.kan_alpha if kan_thought_active else 0.0)

        for loop_idx in range(self.num_loops):
            for li, layer in enumerate(self.model.model.layers):
                h = self._run_layer_step(
                    layer, h, pos_ids,
                    cache_layer_idx=loop_idx * self.num_layers + li,
                    write_start=write_start,
                    is_prefill=(q_len > 1),
                    cos=cos,
                    sin=sin,
                )
            if not self.skip_loop_final_norm:
                h = self.model.model.norm(h)
            if self.kan_bridge is not None and loop_idx < self.num_loops - 1:
                h = self.kan_bridge.step(h, pass_idx=loop_idx)

        if self.skip_loop_final_norm:
            h = self.model.model.norm(h)

        self.kv.slot_pos[write_start : write_start + q_len] = torch.arange(start_pos, start_pos + q_len, dtype=torch.long)
        if self.kv.vault_recall or self.kv.vault_budget > 0 or q_len > 1:
            self.kv.slot_token_ids.extend(int(t) for t in input_ids[0].tolist())
        else:
            self.kv.slot_token_ids.append(int(input_ids[0, 0].item()))
        self.kv.cur_len = write_start + q_len
        self.kv.total_seen += q_len
        if self.kv.vault_budget > 0:
            self.kv.maybe_evict_vault(self.tokenizer)
        self._sync_graph_mask()

        logits = self.model.lm_head(h[:, -1:, :]).squeeze(1).float()
        return logits

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 512,
        query_hint: Optional[str] = None,
        kan_thought_active: bool = True,
    ) -> torch.Tensor:
        self.kv.reset()
        self._sync_graph_mask()
        seq_len = int(input_ids.shape[1])
        # When VAULT is off, process up to 4096 tokens in a single FlashAttention is_causal=True pass
        if self.kv.vault_budget == 0 and chunk_size < 4096:
            chunk_size = max(chunk_size, min(seq_len, 4096))
        use_tail_recall = bool(query_hint and self.kv.vault_recall and self.kv.vault_budget > 0 and seq_len > self.kv.vault_budget)
        body_len = (seq_len - 48) if use_tail_recall else seq_len
        logits = None
        pos = 0
        while pos < body_len:
            end = min(pos + chunk_size, body_len)
            logits = self.forward_tokens(
                input_ids[:, pos:end], start_pos=pos, kan_thought_active=kan_thought_active
            )
            pos = end
        if use_tail_recall and self.kv.archived_segments:
            self.kv.recall_for_query(query_hint)
            self._sync_graph_mask()
        if body_len < seq_len:
            logits = self.forward_tokens(
                input_ids[:, body_len:seq_len], start_pos=body_len, kan_thought_active=kan_thought_active
            )
        return logits

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
    ) -> int:
        if temperature is None or temperature <= 0.0:
            return int(logits.argmax(dim=-1).item())
        scaled = logits.float() / max(float(temperature), 1e-5)
        if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
            vals, _ = torch.topk(scaled, int(top_k), dim=-1)
            scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
        if top_p is not None and 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove_mask = (cum_probs - probs) > float(top_p)
            remove_mask[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            probs = torch.softmax(sorted_logits, dim=-1)
            sampled_sorted = torch.multinomial(probs, num_samples=1)
            return int(sorted_idx.gather(-1, sampled_sorted).item())
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    @torch.no_grad()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
        min_new_tokens: int = 0,
        eos_token_id: Optional[int] = None,
        enable_thinking: bool = False,
        query_hint: Optional[str] = None,
        prefill_chunk_size: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        kan_decode_mode: str = "auto",
        kan_prefill_active: Optional[bool] = None,
        spec_mode: Optional[str] = None,
        _emit_text: bool = True,
    ):
        """
        Streaming generator yielding `(token_id, text_piece, stats_dict)` per token.
        `kan_decode_mode`: `"auto"` (active in prefill/reasoning, gated off after `</think>`), `"on"`, or `"off"`.
        """
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        end_think_id = self.tokenizer.convert_tokens_to_ids("</think>") if hasattr(self.tokenizer, "convert_tokens_to_ids") else None

        def _sync():
            if str(self.device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

        mode = (kan_decode_mode or "auto").lower()
        if kan_prefill_active is None:
            prefill_kan = (mode != "off")
        else:
            prefill_kan = bool(kan_prefill_active) and (mode != "off")

        chunk_sz = prefill_chunk_size if self.kv.vault_budget == 0 else min(prefill_chunk_size, 512)

        _sync()
        t0 = time.perf_counter()
        logits = self.prefill(
            input_ids,
            chunk_size=chunk_sz,
            query_hint=query_hint,
            kan_thought_active=prefill_kan,
        )
        _sync()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        if min_new_tokens > 0 and eos_token_id is not None:
            logits = logits.clone()
            logits[:, eos_token_id] = -1e9
        next_tok = self._sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)

        if mode == "on":
            thought_active = True
        elif mode == "off":
            thought_active = False
        else:
            thought_active = bool(enable_thinking) if enable_thinking else bool(prefill_kan)
        if mode == "auto" and end_think_id is not None and next_tok == end_think_id:
            thought_active = False

        generated: List[int] = [next_tok]
        prev_text = ""
        if _emit_text:
            cur_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            delta = cur_text[len(prev_text):]
            prev_text = cur_text
        else:
            delta = ""
        stats: Dict[str, Any] = {
            "prefill_ms": prefill_ms,
            "decode_tok_s": 0.0,
            "generated_tokens": 1,
            "prompt_tokens": int(input_ids.shape[1]),
            "evictions": int(getattr(self.kv, "evictions", 0)),
        }
        yield next_tok, delta, stats

        if next_tok == eos_token_id and len(generated) >= min_new_tokens:
            return

        cur_pos = int(input_ids.shape[1])
        use_fast_greedy = bool((temperature is None or temperature <= 0.0) and self.use_hip_graph and self._hip_fused_ok)
        eff_spec = (spec_mode if spec_mode is not None else self.spec_mode).lower()
        use_spec = bool(
            eff_spec in ("auto", "on")
            and self.use_hip_graph
            and self._hip_fused_ok
            and PromptLookupSuffixDrafter is not None
            and verify_speculative_logits is not None
            and max_new_tokens >= 6
        )
        drafter = (
            PromptLookupSuffixDrafter(input_ids[0].tolist() + [next_tok], max_draft=4, min_ngram=2, max_ngram=5)
            if use_spec
            else None
        )
        spec_verify_calls = 0
        spec_draft_tokens = 0
        spec_accepted_draft = 0
        spec_t1_calls = 0

        _sync()
        t_dec0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            step = len(generated)
            rem = max_new_tokens - step
            can_spec = (
                use_spec
                and rem >= 5
                and step >= min_new_tokens
                and (self.kv.cur_len + 6 <= self.kv.capacity - 5)
                and (self.kv.vault_budget == 0 or self.kv.cur_len + 6 <= self.kv.vault_budget)
            )
            draft_res = None
            if can_spec:
                if eff_spec == "on":
                    drafter.n2_cooldown = 0
                    drafter.ema_accept = max(drafter.ema_accept, 0.60)
                draft_res = drafter.draft()
                if draft_res is not None and mode == "auto" and thought_active and end_think_id is not None:
                    if end_think_id in draft_res[0]:
                        draft_res = None

            if draft_res is not None:
                draft_ids, matched_n = draft_res
                base_len = self.kv.cur_len
                logits_5 = self.verify_tokens_5([next_tok] + draft_ids, start_pos=cur_pos, kan_thought_active=thought_active)
                accepted, n_draft_ok = verify_speculative_logits(
                    logits_5, draft_ids, temperature=temperature, top_p=top_p, top_k=top_k
                )
                spec_verify_calls += 1
                spec_draft_tokens += len(draft_ids)
                spec_accepted_draft += n_draft_ok
                drafter.record_outcome(matched_n, n_draft_ok)

                # Trim if EOS appears mid-batch
                hit_eos = False
                emit_list: List[int] = []
                for tok_a in accepted:
                    emit_list.append(tok_a)
                    if tok_a == eos_token_id and (len(generated) + len(emit_list)) >= min_new_tokens:
                        hit_eos = True
                        break

                n_commit = len(emit_list)
                self.kv.slot_pos[base_len : base_len + n_commit] = torch.arange(cur_pos, cur_pos + n_commit, dtype=torch.long)
                if self.kv.vault_recall or self.kv.vault_budget > 0:
                    self.kv.slot_token_ids.extend([next_tok] + emit_list[:-1])
                self.kv.cur_len = base_len + n_commit
                self.kv.total_seen += n_commit
                cur_pos += n_commit
                drafter.extend(emit_list)
                next_tok = emit_list[-1]

                for tok_a in emit_list:
                    generated.append(tok_a)
                    if mode == "auto" and end_think_id is not None and tok_a == end_think_id:
                        thought_active = False
                    if _emit_text:
                        cur_text = self.tokenizer.decode(generated, skip_special_tokens=True)
                        if cur_text.startswith(prev_text):
                            delta = cur_text[len(prev_text):]
                            prev_text = cur_text
                        else:
                            delta = ""
                        _sync()
                        dec_sec = max(time.perf_counter() - t_dec0, 1e-6)
                        stats = {
                            "prefill_ms": prefill_ms,
                            "decode_tok_s": (len(generated) - 1) / dec_sec,
                            "generated_tokens": len(generated),
                            "prompt_tokens": int(input_ids.shape[1]),
                            "evictions": int(getattr(self.kv, "evictions", 0)),
                        }
                    yield tok_a, delta, stats
                if hit_eos:
                    break
                continue

            # Standard T=1 step
            spec_t1_calls += 1
            if use_fast_greedy and step >= min_new_tokens:
                next_tok = self.step_decode_greedy(next_tok, start_pos=cur_pos, kan_thought_active=thought_active)
            else:
                step_in = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
                logits = self.forward_tokens(step_in, start_pos=cur_pos, kan_thought_active=thought_active)
                if step < min_new_tokens and eos_token_id is not None:
                    logits = logits.clone()
                    logits[:, eos_token_id] = -1e9
                next_tok = self._sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k)
            cur_pos += 1
            generated.append(next_tok)
            if drafter is not None:
                drafter.extend([next_tok])
            if mode == "auto" and end_think_id is not None and next_tok == end_think_id:
                thought_active = False

            if _emit_text:
                cur_text = self.tokenizer.decode(generated, skip_special_tokens=True)
                if cur_text.startswith(prev_text):
                    delta = cur_text[len(prev_text):]
                    prev_text = cur_text
                else:
                    delta = ""
                _sync()
                dec_sec = max(time.perf_counter() - t_dec0, 1e-6)
                stats = {
                    "prefill_ms": prefill_ms,
                    "decode_tok_s": (len(generated) - 1) / dec_sec,
                    "generated_tokens": len(generated),
                    "prompt_tokens": int(input_ids.shape[1]),
                    "evictions": int(getattr(self.kv, "evictions", 0)),
                }
            yield next_tok, delta, stats
            if next_tok == eos_token_id and len(generated) >= min_new_tokens:
                break

        self.last_spec_stats = {
            "spec_mode": eff_spec,
            "verify_calls": spec_verify_calls,
            "draft_tokens": spec_draft_tokens,
            "accepted_draft": spec_accepted_draft,
            "mean_accept_per_verify": round((spec_accepted_draft + spec_verify_calls) / spec_verify_calls, 3) if spec_verify_calls > 0 else 0.0,
            "t1_calls": spec_t1_calls,
        }
        if not _emit_text:
            _sync()
            dec_sec = max(time.perf_counter() - t_dec0, 1e-6)
            stats["decode_tok_s"] = max(len(generated) - 1, 1) / dec_sec
            stats["generated_tokens"] = len(generated)
            stats["evictions"] = int(getattr(self.kv, "evictions", 0))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 512,
        min_new_tokens: int = 0,
        eos_token_id: Optional[int] = None,
        enable_thinking: bool = False,
        query_hint: Optional[str] = None,
        prefill_chunk_size: int = 4096,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 0,
        kan_decode_mode: str = "auto",
        kan_prefill_active: Optional[bool] = None,
        spec_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, float, float]:
        """
        Autoregressive generation returning `(generated_ids [1, N], prefill_ms, decode_tok_s)`.
        """
        toks: List[int] = []
        last_stats: Dict[str, Any] = {}
        for tok_id, _, stats in self.generate_stream(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            enable_thinking=enable_thinking,
            query_hint=query_hint,
            prefill_chunk_size=prefill_chunk_size,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            kan_decode_mode=kan_decode_mode,
            kan_prefill_active=kan_prefill_active,
            spec_mode=spec_mode,
            _emit_text=False,
        ):
            toks.append(tok_id)
            last_stats = stats
        return (
            torch.tensor([toks], device=self.device, dtype=torch.long),
            float(last_stats.get("prefill_ms", 0.0)),
            float(last_stats.get("decode_tok_s", 0.0)),
        )
