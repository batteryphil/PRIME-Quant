#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant 10M-Parameter TinyStories From-Scratch Training Benchmark
=====================================================================
Trains a ~10.13M-parameter Llama-style Transformer (84.4% quantized body) completely from
random initialization on TinyStories across 5 modes:
  1. `bf16`          - Standard BF16 mixed-precision baseline (FP32 master weights + AdamW)
  2. `qat_p4`        - Master-weight QAT-STE on `P4_G32` (`4.50 bpw`)
  3. `qat_p2`        - Master-weight QAT-STE on `P2_G32` (`2.50 bpw`)
  4. `shadowless_p4` - Zero-master-weight `PrimeScratchLinear` (`P4_G32`, `4.50 bpw`)
  5. `shadowless_p2` - Zero-master-weight `PrimeScratchLinear` (`P2_G32`, `2.50 bpw`)

Every quantized model is exported via `.to_live_module()` -> `save_prime_safetensors()`,
re-hydrated into a `torch.device("meta")` skeleton via `load_prime_safetensors()`, and
verified for held-out validation loss parity and compressed story generation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Allow running directly via `python pipelines/train_tinystories_10m_scratch.py`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (
    PrimeLiveModule,
    PrimeQATLinear,
    PrimeScratchLinear,
    load_prime_safetensors,
    save_prime_safetensors,
    set_submod,
)


@dataclass
class TinyLlamaConfig:
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_dim: int = 896
    max_seq_len: int = 256
    rope_base: float = 10000.0
    norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight.to(x.dtype)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len, head_dim = q.shape[-2], q.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


def _make_body_linear(
    in_features: int,
    out_features: int,
    mode: str,
    init_std: float,
    group_size: int = 32,
    skip_init: bool = False,
) -> nn.Module:
    if mode == "bf16" or skip_init:
        lin = nn.Linear(in_features, out_features, bias=False)
        if not skip_init and not lin.weight.is_meta:
            nn.init.normal_(lin.weight, mean=0.0, std=init_std)
        return lin
    if mode == "qat_p4":
        return PrimeQATLinear(in_features, out_features, fmt="p4_0", group_size=group_size, bias=False, init_std=init_std)
    if mode == "qat_p2":
        return PrimeQATLinear(in_features, out_features, fmt="p2_0", group_size=group_size, bias=False, init_std=init_std)
    if mode == "shadowless_p4":
        return PrimeScratchLinear(in_features, out_features, fmt="p4_0", group_size=group_size, bias=False, init_std=init_std)
    if mode == "shadowless_p2":
        return PrimeScratchLinear(in_features, out_features, fmt="p2_0", group_size=group_size, bias=False, init_std=init_std)
    raise ValueError(f"Unknown mode: {mode}")


class TinyLlamaBlock(nn.Module):
    def __init__(self, cfg: TinyLlamaConfig, mode: str, skip_init: bool = False):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.rope_base = cfg.rope_base
        kv_dim = self.n_kv_heads * self.head_dim

        std_in = 0.02
        std_res = 0.02 / math.sqrt(2.0 * cfg.n_layers)

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.q_proj = _make_body_linear(cfg.d_model, cfg.d_model, mode, std_in, skip_init=skip_init)
        self.k_proj = _make_body_linear(cfg.d_model, kv_dim, mode, std_in, skip_init=skip_init)
        self.v_proj = _make_body_linear(cfg.d_model, kv_dim, mode, std_in, skip_init=skip_init)
        self.o_proj = _make_body_linear(cfg.d_model, cfg.d_model, mode, std_res, skip_init=skip_init)

        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.gate_proj = _make_body_linear(cfg.d_model, cfg.ffn_dim, mode, std_in, skip_init=skip_init)
        self.up_proj = _make_body_linear(cfg.d_model, cfg.ffn_dim, mode, std_in, skip_init=skip_init)
        self.down_proj = _make_body_linear(cfg.ffn_dim, cfg.d_model, mode, std_res, skip_init=skip_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, base=self.rope_base)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(attn)

        h2 = self.ffn_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class TinyLlamaLM(nn.Module):
    def __init__(
        self,
        cfg: TinyLlamaConfig,
        mode: str = "bf16",
        compute_dtype: torch.dtype = torch.bfloat16,
        skip_init: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.compute_dtype = compute_dtype
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if not skip_init and not self.embed_tokens.weight.is_meta:
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([TinyLlamaBlock(cfg, mode, skip_init=skip_init) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.tie_weights()

    def tie_weights(self) -> None:
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(idx)
        if self.compute_dtype is not None and x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        for blk in self.layers:
            x = blk(x)
        x = self.norm(x)
        return F.linear(x, self.lm_head.weight.to(x.dtype))

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 120,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_id: int = 0,
        seed: int = 1234,
    ) -> List[int]:
        dev = next(self.parameters()).device
        use_amp = dev.type == "cuda" and self.compute_dtype in (torch.bfloat16, torch.float16)
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.cfg.max_seq_len :]
            with torch.amp.autocast(device_type=dev.type, dtype=self.compute_dtype, enabled=use_amp):
                logits = self(ctx)[:, -1, :].float()
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                mask = cum_p - sorted_p > top_p
                sorted_p = sorted_p.masked_fill(mask, 0.0)
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sample = torch.multinomial(sorted_p, num_samples=1, generator=gen)
                nxt = sorted_idx.gather(-1, sample)
            tok = int(nxt.item())
            if tok == eos_id:
                break
            ids = torch.cat([ids, nxt], dim=1)
        return ids[0].tolist()


def discover_tinystories_dir(explicit_dir: Optional[str]) -> str:
    if explicit_dir:
        return explicit_dir
    cands = sorted(
        glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/data"))
    )
    if not cands:
        raise FileNotFoundError(
            "Could not auto-discover TinyStories parquet directory under ~/.cache/huggingface/hub. "
            "Pass --data-dir explicitly."
        )
    return cands[-1]


def load_or_build_dataset(
    data_dir: str,
    cache_dir: str,
    vocab_size: int = 4096,
    target_train_tokens: int = 20_000_000,
    target_val_tokens: int = 512_000,
) -> Tuple[Tokenizer, np.ndarray, np.ndarray]:
    os.makedirs(cache_dir, exist_ok=True)
    tok_path = os.path.join(cache_dir, f"tinystories_bpe_{vocab_size}.json")
    train_npy = os.path.join(cache_dir, f"train_tok_{vocab_size}_{target_train_tokens}.npy")
    val_npy = os.path.join(cache_dir, f"val_tok_{vocab_size}_{target_val_tokens}.npy")

    train_shards = sorted(glob.glob(os.path.join(data_dir, "train-*.parquet")))
    val_shards = sorted(glob.glob(os.path.join(data_dir, "validation-*.parquet")))
    assert train_shards and val_shards, f"Expected train-*.parquet and validation-*.parquet in {data_dir}"

    if os.path.exists(tok_path):
        tok = Tokenizer.from_file(tok_path)
    else:
        t0 = time.time()
        print(f"[data] Training {vocab_size}-vocab ByteLevel BPE tokenizer on TinyStories...", flush=True)
        pf = pq.ParquetFile(train_shards[0])
        sample_texts: List[str] = []
        for batch in pf.iter_batches(batch_size=16384, columns=["text"]):
            sample_texts.extend(s for s in batch.column(0).to_pylist() if s)
            if len(sample_texts) >= 150_000:
                break
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(sample_texts, trainer=trainer)
        tok.save(tok_path)
        print(f"[data] Saved tokenizer ({tok.get_vocab_size()} vocab) in {time.time() - t0:.2f}s -> {tok_path}", flush=True)

    eos_id = tok.token_to_id("<|endoftext|>")
    assert eos_id == 0, f"Expected <|endoftext|> ID 0, got {eos_id}"

    def _tokenize_shards(shards: List[str], target_toks: int, out_path: str, tag: str) -> np.ndarray:
        if os.path.exists(out_path):
            return np.load(out_path)
        t0 = time.time()
        chunks: List[np.ndarray] = []
        total = 0
        for sp in shards:
            pf = pq.ParquetFile(sp)
            for batch in pf.iter_batches(batch_size=8192, columns=["text"]):
                texts = [s for s in batch.column(0).to_pylist() if s]
                encs = tok.encode_batch(texts)
                flat: List[int] = []
                for e in encs:
                    flat.extend(e.ids)
                    flat.append(eos_id)
                arr = np.asarray(flat, dtype=np.uint16)
                chunks.append(arr)
                total += arr.size
                if total >= target_toks:
                    break
            if total >= target_toks:
                break
        full = np.concatenate(chunks)[:target_toks]
        np.save(out_path, full)
        print(f"[data] Tokenized {tag}: {full.size:,} tokens in {time.time() - t0:.2f}s -> {out_path}", flush=True)
        return full

    train_arr = _tokenize_shards(train_shards, target_train_tokens, train_npy, "train")
    val_arr = _tokenize_shards(val_shards, target_val_tokens, val_npy, "val")
    return tok, train_arr, val_arr


def count_model_params(model: TinyLlamaLM) -> Dict[str, int]:
    body_params = 0
    for m in model.layers.modules():
        if isinstance(m, (nn.Linear, PrimeQATLinear, PrimeScratchLinear, PrimeLiveModule)):
            body_params += m.in_features * m.out_features
    emb_params = model.embed_tokens.weight.numel()
    norm_params = sum(
        m.weight.numel() for m in model.modules() if isinstance(m, RMSNorm)
    )
    total = body_params + emb_params + norm_params
    return {
        "total_params": int(total),
        "body_params": int(body_params),
        "emb_params": int(emb_params),
        "norm_params": int(norm_params),
        "body_share_pct": round(100.0 * body_params / total, 2),
    }


def measure_body_training_memory_bytes(model: TinyLlamaLM, optimizer: torch.optim.Optimizer) -> int:
    """Measures exact GPU memory (bytes) held by Transformer body weights/buffers + optimizer states."""
    body_mod_ptrs = set()
    total_bytes = 0
    body_param_objs = set()
    for blk in model.layers:
        for sub in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
            for p in sub.parameters(recurse=False):
                if p.data_ptr() not in body_mod_ptrs:
                    body_mod_ptrs.add(p.data_ptr())
                    total_bytes += p.numel() * p.element_size()
                body_param_objs.add(p)
            for b in sub.buffers(recurse=False):
                if b.data_ptr() not in body_mod_ptrs:
                    body_mod_ptrs.add(b.data_ptr())
                    total_bytes += b.numel() * b.element_size()
    for p in body_param_objs:
        st = optimizer.state.get(p)
        if st:
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total_bytes += v.numel() * v.element_size()
    return int(total_bytes)


@torch.no_grad()
def evaluate_lm(
    model: nn.Module,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: str,
    max_batches: int = 64,
) -> Tuple[float, float]:
    model.eval()
    use_amp = device.startswith("cuda")
    stride = seq_len
    n_seqs = min(max_batches * batch_size, (val_tokens.size - 1) // stride)
    n_batches = n_seqs // batch_size
    total_loss = 0.0
    for bi in range(n_batches):
        starts = np.arange(bi * batch_size, (bi + 1) * batch_size) * stride
        x_np = np.stack([val_tokens[s : s + seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([val_tokens[s + 1 : s + 1 + seq_len] for s in starts]).astype(np.int64)
        xb = torch.from_numpy(x_np).to(device, non_blocking=True)
        yb = torch.from_numpy(y_np).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(xb)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1))
        total_loss += float(loss.item())
    avg_loss = total_loss / max(1, n_batches)
    return avg_loss, math.exp(min(avg_loss, 20.0))


def build_optimizer(
    model: TinyLlamaLM,
    lr: float,
    weight_decay: float,
    scale_lr_mult: float,
) -> torch.optim.Optimizer:
    decay_params: List[nn.Parameter] = []
    nodecay_params: List[nn.Parameter] = []
    scale_params: List[nn.Parameter] = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name.endswith(".d_mul"):
            scale_params.append(p)
        elif p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay, "base_lr": lr})
    if nodecay_params:
        groups.append({"params": nodecay_params, "lr": lr, "weight_decay": 0.0, "base_lr": lr})
    if scale_params:
        s_lr = lr * scale_lr_mult
        groups.append({"params": scale_params, "lr": s_lr, "weight_decay": 0.0, "base_lr": s_lr})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)


def lr_schedule_ratio(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def run_single_mode(
    mode: str,
    cfg: TinyLlamaConfig,
    tok: Tokenizer,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    args: argparse.Namespace,
    device: str,
) -> Dict[str, object]:
    print(f"\n{'=' * 78}\n[run] Mode: {mode} | steps={args.steps} | batch={args.batch_size} | seq={args.seq_len}\n{'=' * 78}", flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.empty_cache()

    compute_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = TinyLlamaLM(cfg, mode=mode, compute_dtype=compute_dtype).to(device)
    pstats = count_model_params(model)
    opt = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, scale_lr_mult=args.scale_lr_mult)
    scratch_mods = [m for m in model.modules() if isinstance(m, PrimeScratchLinear)]
    qat_mods = [m for m in model.modules() if isinstance(m, PrimeQATLinear)]

    # Deterministic stream of random starting offsets identical across all modes
    rng = np.random.default_rng(args.seed + 999)
    max_start = train_tokens.size - args.seq_len - 1
    batch_starts = rng.integers(0, max_start, size=(args.steps, args.batch_size))

    val_loss0, val_ppl0 = evaluate_lm(model, val_tokens, args.seq_len, args.eval_batch_size, device)
    print(f"  step    0 | val_loss={val_loss0:.4f} | val_ppl={val_ppl0:.2f}", flush=True)

    history: List[Dict[str, float]] = [{"step": 0, "val_loss": round(val_loss0, 4), "val_ppl": round(val_ppl0, 2)}]
    total_flips = 0
    total_rebal = 0
    body_mem_bytes = 0

    t_start = time.time()
    running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    running_n = 0

    for step in range(args.steps):
        model.train()
        ratio = lr_schedule_ratio(step, args.steps, args.warmup_steps, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * ratio

        if scratch_mods:
            if step < args.warmup_steps:
                g_mult = 0.45 + 0.55 * (float(step + 1) / float(max(1, args.warmup_steps)))
                f_mult = 1.0
            else:
                g_mult = 0.45 + 0.55 * ratio
                f_mult = 0.15 + 0.85 * ratio
            for sm in scratch_mods:
                sm.vote_gain = sm.base_vote_gain * g_mult
        else:
            f_mult = 1.0

        starts = batch_starts[step]
        x_np = np.stack([train_tokens[s : s + args.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([train_tokens[s + 1 : s + 1 + args.seq_len] for s in starts]).astype(np.int64)
        xb = torch.from_numpy(x_np).to(device, non_blocking=True)
        yb = torch.from_numpy(y_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logits = model(xb)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1:
            # Measure after optimizer state has been allocated
            body_mem_bytes = measure_body_training_memory_bytes(model, opt)

        if scratch_mods:
            for sm in scratch_mods:
                base_mf = 0.04 if sm.fmt == "p4_0" else 0.025
                sm.commit_votes(max_frac=base_mf * f_mult, return_count=False)
            if (
                args.rebalance_every > 0
                and (step + 1) % args.rebalance_every == 0
                and (step + 1) <= int(0.75 * args.steps)
            ):
                for sm in scratch_mods:
                    total_rebal += sm.rebalance_rails()

        running_loss_t.add_(loss.detach())
        running_n += 1

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.steps:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.time() - t_start
            toks_done = (step + 1) * args.batch_size * args.seq_len
            tps = toks_done / max(elapsed, 1e-6)
            tr_loss = float(running_loss_t.item()) / max(1, running_n)
            running_loss_t.zero_()
            running_n = 0
            if scratch_mods:
                total_flips = sum(int(sm.flips_total.item()) for sm in scratch_mods)
            vl, vp = evaluate_lm(model, val_tokens, args.seq_len, args.eval_batch_size, device)
            history.append({"step": step + 1, "train_loss": round(tr_loss, 4), "val_loss": round(vl, 4), "val_ppl": round(vp, 2)})
            extra = f" | flips={total_flips:,}" if scratch_mods else ""
            print(
                f"  step {step + 1:4d} | train={tr_loss:.4f} | val_loss={vl:.4f} | val_ppl={vp:6.2f} | "
                f"{tps / 1e3:6.1f}k tok/s{extra}",
                flush=True,
            )

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    train_secs = time.time() - t_start
    if scratch_mods:
        total_flips = sum(int(sm.flips_total.item()) for sm in scratch_mods)
    total_tokens = args.steps * args.batch_size * args.seq_len
    throughput_tps = total_tokens / max(train_secs, 1e-6)
    final_val_loss = history[-1]["val_loss"]
    final_val_ppl = history[-1]["val_ppl"]

    # Measure ±d polarity split for scratch or QAT (after export)
    pos_d_pct: Optional[float] = None
    neg_d_pct: Optional[float] = None
    export_val_loss: Optional[float] = None
    export_val_ppl: Optional[float] = None
    parity_delta: Optional[float] = None
    file_mb: Optional[float] = None
    resident_vram_mb: Optional[float] = None

    # Export quantized models to PrimeLiveModule + compressed SafeTensors and verify meta-reload parity!
    if scratch_mods or qat_mods:
        with torch.no_grad():
            for mname, mod in list(model.named_modules()):
                if isinstance(mod, (PrimeScratchLinear, PrimeQATLinear)):
                    live = mod.to_live_module(device=device, compute_dtype=compute_dtype)
                    set_submod(model, mname, live)
            model.embed_tokens.weight.data = model.embed_tokens.weight.data.to(compute_dtype)
            model.tie_weights()
            for mod in model.modules():
                if isinstance(mod, RMSNorm):
                    mod.weight.data = mod.weight.data.to(compute_dtype)

        st_path = os.path.join(args.out_dir, f"tinystories_10m_{mode}.safetensors")
        save_prime_safetensors(model, st_path)

        # Hydrate a brand-new torch.device("meta") skeleton from the compressed SafeTensors checkpoint
        with torch.device("meta"):
            skel = TinyLlamaLM(cfg, mode="bf16", compute_dtype=compute_dtype, skip_init=True)
        load_stats = load_prime_safetensors(skel, st_path, device=device, compute_dtype=compute_dtype)
        file_mb = float(load_stats["file_mb"])
        resident_vram_mb = float(load_stats["resident_vram_mb"])

        # Polarity statistics across all live quantized modules
        n_pos, n_tot = 0, 0
        for mod in skel.modules():
            if isinstance(mod, PrimeLiveModule):
                df = mod.d_f16.float()
                n_pos += int((df >= 0).sum().item())
                n_tot += int(df.numel())
        pos_d_pct = round(100.0 * n_pos / max(1, n_tot), 1)
        neg_d_pct = round(100.0 - pos_d_pct, 1)

        ev_l, ev_p = evaluate_lm(skel, val_tokens, args.seq_len, args.eval_batch_size, device)
        export_val_loss = round(ev_l, 4)
        export_val_ppl = round(ev_p, 2)
        parity_delta = round(abs(ev_l - final_val_loss), 5)
        print(
            f"  [export] {os.path.basename(st_path)} = {file_mb:.2f} MB | VRAM={resident_vram_mb:.2f} MB | "
            f"reload_val={export_val_loss:.4f} (Δ={parity_delta:.5f}) | polarity=+{pos_d_pct:.1f}%/-{neg_d_pct:.1f}%",
            flush=True,
        )
        gen_model: nn.Module = skel
    else:
        # Measure BF16 resident inference memory (all weights in compute_dtype)
        with torch.no_grad():
            model.to(compute_dtype)
            model.tie_weights()
        vram_bytes = sum(p.numel() * p.element_size() for p in set(model.parameters()))
        resident_vram_mb = round(vram_bytes / 1e6, 2)
        file_mb = resident_vram_mb
        gen_model = model

    # Generate qualitative TinyStories continuations
    prompts = [
        "Once upon a time, there was a little girl named Lily who",
        "One sunny morning, a small brown dog found a",
    ]
    samples: List[Dict[str, str]] = []
    for pi, pr in enumerate(prompts):
        p_ids = tok.encode(pr).ids
        out_ids = gen_model.generate(p_ids, max_new_tokens=110, temperature=0.7, top_p=0.9, eos_id=0, seed=700 + pi)
        text = tok.decode(out_ids, skip_special_tokens=True)
        samples.append({"prompt": pr, "output": text})
        print(f"  [sample {pi + 1}] {text.replace(chr(10), ' ')}", flush=True)

    body_bytes_per_param = round(body_mem_bytes / max(1, pstats["body_params"]), 2)
    result = {
        "mode": mode,
        "params": pstats,
        "steps": args.steps,
        "tokens_seen": total_tokens,
        "train_secs": round(train_secs, 2),
        "throughput_tok_s": round(throughput_tps, 1),
        "body_train_mem_mb": round(body_mem_bytes / 1e6, 2),
        "body_train_bytes_per_param": body_bytes_per_param,
        "final_val_loss": final_val_loss,
        "final_val_ppl": final_val_ppl,
        "export_val_loss": export_val_loss,
        "export_val_ppl": export_val_ppl,
        "parity_delta": parity_delta,
        "file_mb": file_mb,
        "resident_vram_mb": resident_vram_mb,
        "total_flips": total_flips,
        "total_rebalances": total_rebal,
        "pos_d_pct": pos_d_pct,
        "neg_d_pct": neg_d_pct,
        "history": history,
        "samples": samples,
    }

    del model, opt
    if gen_model is not None:
        del gen_model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="10M TinyStories From-Scratch PRIME-Quant (P4/P2) Benchmark")
    ap.add_argument("--data-dir", type=str, default=None, help="Directory with TinyStories train/validation parquet files")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for tokenizer cache, checkpoints, and report")
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["bf16", "qat_p4", "qat_p2", "shadowless_p4", "shadowless_p2"],
        choices=["bf16", "qat_p4", "qat_p2", "shadowless_p4", "shadowless_p2"],
    )
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--scale-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--rebalance-every", type=int, default=250)
    ap.add_argument("--train-tokens", type=int, default=20_000_000)
    ap.add_argument("--val-tokens", type=int, default=512_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--merge-summary", action="store_true", help="Merge results into existing summary.json if present")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})", flush=True)

    data_dir = discover_tinystories_dir(args.data_dir)
    cfg = TinyLlamaConfig(max_seq_len=args.seq_len)
    tok, train_arr, val_arr = load_or_build_dataset(
        data_dir=data_dir,
        cache_dir=args.out_dir,
        vocab_size=cfg.vocab_size,
        target_train_tokens=args.train_tokens,
        target_val_tokens=args.val_tokens,
    )

    new_results = []
    for mode in args.modes:
        res = run_single_mode(mode, cfg, tok, train_arr, val_arr, args, device)
        new_results.append(res)

    summary_path = os.path.join(args.out_dir, "summary.json")
    if args.merge_summary and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        by_mode = {r["mode"]: r for r in existing}
        for r in new_results:
            by_mode[r["mode"]] = r
        order = ["bf16", "qat_p4", "qat_p2", "shadowless_p4", "shadowless_p2"]
        results = [by_mode[m] for m in order if m in by_mode] + [r for m, r in by_mode.items() if m not in order]
    else:
        results = new_results

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 112)
    print(
        f"{'Mode':<15} | {'ValLoss':>7} | {'ValPPL':>7} | {'ExportΔ':>8} | {'BodyTrainMB':>11} | "
        f"{'B/Param':>7} | {'DiskMB':>6} | {'tok/s':>8} | {'Flips':>10} | {'±d Split':>11}"
    )
    print("-" * 112)
    for r in results:
        ed = f"{r['parity_delta']:.5f}" if r["parity_delta"] is not None else "   n/a  "
        pol = f"+{r['pos_d_pct']:4.1f}/-{r['neg_d_pct']:4.1f}" if r["pos_d_pct"] is not None else "    n/a    "
        fl = f"{r['total_flips']:,}" if r["total_flips"] else "0"
        print(
            f"{r['mode']:<15} | {r['final_val_loss']:7.4f} | {r['final_val_ppl']:7.2f} | {ed:>8} | "
            f"{r['body_train_mem_mb']:9.2f}MB | {r['body_train_bytes_per_param']:7.2f} | "
            f"{r['file_mb']:6.2f} | {r['throughput_tok_s']:8.0f} | {fl:>10} | {pol:>11}"
        )
    print("=" * 112)
    print(f"[done] Full report saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
