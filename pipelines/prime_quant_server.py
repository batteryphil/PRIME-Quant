#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
PRIME-Quant Single-GPU Shared Local Daemon + OpenAI-Compatible API Server
=========================================================================
Runs a lightweight zero-VRAM FastAPI daemon on `http://127.0.0.1:8088` that shares
ONE `PRIME-Quant Inkling-2-Mini` GPU worker across:
  1. Antigravity's local offload MCP server (`pipelines/prime_quant_mcp.py`)
  2. Antigravity's `PreToolUse` log-overflow compressor (`pipelines/prime_quant_cmdwrap.py`)
  3. Any external local client via OpenAI-compatible `/v1/chat/completions` & `/v1/models`

RX 9060 XT 16 GB VRAM Safety Architecture:
  - Parent daemon imports NO PyTorch/ROCm (`~35 MB` CPU RAM, `0 MB` VRAM).
  - GPU inference executes inside an isolated `--worker` child process spawned on demand
    (`~5.5s` cold hydrate for `maxcomp` `8.83 GB` or `looptop8` `10.87 GB`).
  - Idle watchdog (`--idle-unload-sec 300`) and `POST /gpu/unload` cleanly terminate the
    worker process, returning 100% of GPU VRAM back to OS baseline (zero residual HIP context).
  - Before spawning a worker, reads Linux AMDGPU sysfs `mem_info_vram_used` so it never
    steals VRAM from an already-running training, quantization, or gaming workload.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

DEFAULT_HOST = os.environ.get("PRIME_QUANT_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("PRIME_QUANT_PORT", "8088"))
DEFAULT_SRC_MODEL = os.environ.get("PRIME_QUANT_SRC_MODEL", "/data/prime_quant_models/Inkling-2-Mini")
DEFAULT_CHECKPOINT = os.environ.get(
    "PRIME_QUANT_CHECKPOINT",
    "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
)
P2_V4_CHECKPOINT = "/data/prime_quant_models/inkling2_mini_p2_v4_maxcomp.safetensors"
NANBEIGE43_DIR = os.environ.get(
    "PRIME_QUANT_NANBEIGE_DIR",
    "/data/prime_quant_models/nanbeige43_3b/hf_release_staging",
)
NANBEIGE43_CHECKPOINT = os.environ.get(
    "PRIME_QUANT_NANBEIGE_CKPT",
    "/data/prime_quant_models/nanbeige43_3b/nanbeige43_3b_p4_gptq.safetensors",
)
CHECKPOINT_ALIASES: Dict[str, str] = {
    "prime-quant/inkling-2-mini-swarm": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini-swarm-rag": DEFAULT_CHECKPOINT,
    "inkling-2-mini-swarm": DEFAULT_CHECKPOINT,
    "inkling-2-mini-swarm-rag": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini-rag": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini-smart": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini-smart-rag": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini-tir": DEFAULT_CHECKPOINT,
    "prime-quant/inkling-2-mini-tir-rag": DEFAULT_CHECKPOINT,
    "inkling-2-mini": DEFAULT_CHECKPOINT,
    "inkling-2-mini-rag": DEFAULT_CHECKPOINT,
    "inkling-2-mini-smart": DEFAULT_CHECKPOINT,
    "inkling-2-mini-smart-rag": DEFAULT_CHECKPOINT,
    "inkling-2-mini-tir": DEFAULT_CHECKPOINT,
    "inkling-2-mini-tir-rag": DEFAULT_CHECKPOINT,
    "inkling-2-mini-v2-maxcomp": P2_V4_CHECKPOINT,
    "inkling-2-mini-p2-v4": P2_V4_CHECKPOINT,
    "inkling-2-mini-p2-v4-rag": P2_V4_CHECKPOINT,
    "p2_v4": P2_V4_CHECKPOINT,
    "inkling-2-mini-v1-maxcomp": "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors",
    "inkling-2-mini-maxcomp": "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors",
    "maxcomp": "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors",
    "inkling-2-mini-looptop8": "/data/prime_quant_models/inkling2_mini_p2_looptop8.safetensors",
    "inkling-2-mini-looptop8-rag": "/data/prime_quant_models/inkling2_mini_p2_looptop8.safetensors",
    "looptop8": "/data/prime_quant_models/inkling2_mini_p2_looptop8.safetensors",
    "prime-quant/inkling-2-mini-3bit": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "prime-quant/inkling-2-mini-3bit-rag": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "inkling-2-mini-3bit": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "inkling-2-mini-3bit-rag": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "inkling-2-mini-p3": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "inkling-2-mini-p3-rag": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "p3": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "loop12": "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors",
    "prime-quant/inkling-2-mini-abliterated": "/data/prime_quant_models/inkling2_mini_p2_maxcomp_abliterated.safetensors",
    "prime-quant/inkling-2-mini-abliterated-rag": "/data/prime_quant_models/inkling2_mini_p2_maxcomp_abliterated.safetensors",
    "inkling-2-mini-abliterated": "/data/prime_quant_models/inkling2_mini_p2_maxcomp_abliterated.safetensors",
    "inkling-2-mini-abliterated-rag": "/data/prime_quant_models/inkling2_mini_p2_maxcomp_abliterated.safetensors",
    "abliterated": "/data/prime_quant_models/inkling2_mini_p2_maxcomp_abliterated.safetensors",
    "prime-quant/nanbeige-3b": NANBEIGE43_CHECKPOINT,
    "prime-quant/nanbeige-3b-rag": NANBEIGE43_CHECKPOINT,
    "nanbeige-3b": NANBEIGE43_CHECKPOINT,
    "nanbeige-3b-rag": NANBEIGE43_CHECKPOINT,
    "fast-3b": NANBEIGE43_CHECKPOINT,
}
DEFAULT_MODEL_ALIASES = frozenset(
    {
        "",
        "default",
        "prime-quant/inkling-2-mini-swarm",
        "prime-quant/inkling-2-mini-swarm-rag",
        "inkling-2-mini-swarm",
        "inkling-2-mini-swarm-rag",
        "prime-quant/inkling-2-mini",
        "prime-quant/inkling-2-mini-rag",
        "prime-quant/inkling-2-mini-smart",
        "prime-quant/inkling-2-mini-smart-rag",
        "prime-quant/inkling-2-mini-tir",
        "prime-quant/inkling-2-mini-tir-rag",
        "inkling-2-mini",
        "inkling-2-mini-rag",
        "inkling-2-mini-smart",
        "inkling-2-mini-smart-rag",
        "inkling-2-mini-tir",
        "inkling-2-mini-tir-rag",
    }
)
DEFAULT_IDLE_UNLOAD_SEC = int(os.environ.get("PRIME_QUANT_IDLE_UNLOAD_SEC", "300"))
DEFAULT_EXTERNAL_VRAM_GUARD_MB = int(os.environ.get("PRIME_QUANT_EXTERNAL_VRAM_GUARD_MB", "2560"))
WORKER_LOG_PATH = os.environ.get("PRIME_QUANT_WORKER_LOG", "/tmp/prime_quant_worker.log")
CONV_RAG_REPO = os.environ.get(
    "CONV_RAG_REPO",
    os.path.expanduser("~/.gemini/antigravity/scratch/conversation-rag"),
)

_RAG_LOCK = threading.Lock()
_RAG_STORE: Any = None
_GBRAIN_STORE: Any = None
_RAG_LOAD_ERR: Optional[str] = None


def _get_rag_store() -> Any:
    """Lazy-loads zero-VRAM CPU ONNX ConversationRagStore (never imports PyTorch/ROCm)."""
    global _RAG_STORE, _GBRAIN_STORE, _RAG_LOAD_ERR
    if _RAG_STORE is not None:
        return _RAG_STORE
    with _RAG_LOCK:
        if _RAG_STORE is not None:
            return _RAG_STORE
        try:
            if os.path.isdir(CONV_RAG_REPO) and CONV_RAG_REPO not in sys.path:
                sys.path.insert(0, CONV_RAG_REPO)
            from conv_rag.config import RagConfig
            from conv_rag.gbrain import GBrainStore
            from conv_rag.store import ConversationRagStore

            cfg = RagConfig()
            _RAG_STORE = ConversationRagStore(cfg)
            _GBRAIN_STORE = GBrainStore(cfg, rag_store=_RAG_STORE)
            _RAG_LOAD_ERR = None
            return _RAG_STORE
        except Exception as exc:
            _RAG_LOAD_ERR = f"{type(exc).__name__}: {exc}"
            return None


def _get_gbrain_store() -> Any:
    """Lazy-loads zero-VRAM GBrainStore sharing _RAG_STORE's ONNX embedder and SQLite DB."""
    if _GBRAIN_STORE is not None:
        return _GBRAIN_STORE
    _get_rag_store()
    return _GBRAIN_STORE


def _retrieve_rag_context(
    query: str,
    *,
    top_k: int = 6,
    mode: str = "hybrid",
    source_types: Optional[List[str]] = None,
    conversation_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    max_chars: int = 9000,
    min_dense_score: float = 0.0,
    auto_sync: bool = True,
) -> Dict[str, Any]:
    """Run fast CPU Above-the-Line (gbrain) + Below-the-Line (hybrid RAG) retrieval for Inkling-2-Mini."""
    store = _get_rag_store()
    gbrain = _get_gbrain_store()
    if store is None:
        return {
            "used": False,
            "reason": f"rag_unavailable: {_RAG_LOAD_ERR}",
            "context_block": "",
            "sources": [],
            "gbrain_facts": [],
            "retrieval_ms": 0.0,
        }
    q = (query or "").strip()
    if not q:
        return {
            "used": False,
            "reason": "empty_query",
            "context_block": "",
            "sources": [],
            "gbrain_facts": [],
            "retrieval_ms": 0.0,
        }

    t0 = time.perf_counter()
    gb_facts = []
    if gbrain is not None and not conversation_id:
        try:
            gb_facts = gbrain.recall_facts(q, limit=6)
        except Exception:
            gb_facts = []

    hits = store.search(
        query=q,
        top_k=max(1, min(20, int(top_k))),
        mode=mode,
        source_types=source_types,
        conversation_id=conversation_id,
        date_from=date_from,
        date_to=date_to,
        max_per_conversation=3 if not conversation_id else 0,
        include_subagents=True,
        auto_sync=auto_sync,
    )
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if not hits and not gb_facts:
        return {
            "used": False,
            "reason": "no_hits",
            "context_block": "",
            "sources": [],
            "gbrain_facts": [],
            "retrieval_ms": ms,
        }

    # Optional similarity gate for auto-RAG mode so unrelated regex/math prompts stay clean
    if min_dense_score > 0.0:
        best_rag = max((h.dense_score or 0.0) for h in hits) if hits else 0.0
        best_fact = max((f.dense_score or 0.0) for f in gb_facts) if gb_facts else 0.0
        best_cos = max(best_rag, best_fact)
        if best_cos < min_dense_score:
            return {
                "used": False,
                "reason": f"below_threshold (best_cos={best_cos:.3f} < {min_dense_score:.3f})",
                "best_dense_score": round(best_cos, 4),
                "context_block": "",
                "sources": [],
                "gbrain_facts": [],
                "retrieval_ms": ms,
            }
        hits = [h for h in hits if (h.dense_score is None or h.dense_score >= max(0.28, min_dense_score - 0.08))]
        gb_facts = [
            f
            for f in gb_facts
            if (f.dense_score is None or f.dense_score >= max(0.32, min_dense_score - 0.06))
        ]

    # Format Above-the-Line gbrain living truths first (compact, current truth)
    above_parts: List[str] = []
    gb_meta: List[Dict[str, Any]] = []
    used_chars = 0
    above_cap = min(2800, int(max_chars * 0.35))
    for i, f in enumerate(gb_facts[:6], start=1):
        line = f"[F{i}] {f.display_name}.{f.key} ({f.category} | {f.updated_at[:10]} | {f.trust_tier}): {f.content}"
        if used_chars + len(line) + 1 > above_cap:
            break
        above_parts.append(line)
        used_chars += len(line) + 1
        gb_meta.append(
            {
                "index": i,
                "entity": f.entity,
                "display_name": f.display_name,
                "key": f.key,
                "category": f.category,
                "date": f.updated_at[:10] if f.updated_at else "",
                "dense_score": round(f.dense_score, 4) if f.dense_score is not None else None,
            }
        )

    # Format Below-the-Line raw conversation excerpts second
    parts: List[str] = []
    sources: List[Dict[str, Any]] = []
    for i, h in enumerate(hits, start=1):
        date_s = h.created_at[:10] if h.created_at else "unknown"
        hdr = f"[M{i}] {h.title} (id={h.conversation_id[:8]} | {date_s} | {h.source_type} | {h.source_ref})\n"
        body = h.body_text.strip()
        block = f"{hdr}{body}\n"
        if used_chars + len(block) > max_chars:
            rem = max_chars - used_chars - len(hdr) - 16
            if rem < 120:
                break
            block = f"{hdr}{body[:rem].rstrip()} ...\n"
        parts.append(block)
        used_chars += len(block)
        sources.append(
            {
                "index": i,
                "conversation_id": h.conversation_id,
                "link": f"conversation://{h.conversation_id}",
                "title": h.title,
                "date": date_s,
                "source_type": h.source_type,
                "ref": h.source_ref,
                "dense_score": round(h.dense_score, 4) if h.dense_score is not None else None,
            }
        )

    blocks: List[str] = []
    if above_parts:
        blocks.append(
            "ABOVE THE LINE — Living Dev Memory (CURRENT VERIFIED TRUTH, supersedes older conflicting excerpts; cite [F#]):\n"
            + "\n".join(above_parts)
        )
    if parts:
        blocks.append(
            "BELOW THE LINE — Past Antigravity Conversation Excerpts (cite [M#] or conversation IDs; never fabricate details):\n\n"
            + "\n".join(parts)
        )
    context_block = "\n\n".join(blocks)
    return {
        "used": bool(context_block),
        "query": q[:200],
        "gbrain_facts_count": len(gb_meta),
        "hits_count": len(sources),
        "context_chars": len(context_block),
        "retrieval_ms": ms,
        "gbrain_facts": gb_meta,
        "sources": sources,
        "context_block": context_block,
    }


def _inject_rag_into_messages(messages: List[Dict[str, str]], context_block: str) -> List[Dict[str, str]]:
    """Prepend retrieved cross-conversation memory cleanly into system context."""
    if not context_block:
        return messages
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = (out[0]["content"].rstrip() + "\n\n" + context_block).strip()
    else:
        out.insert(0, {"role": "system", "content": context_block})
    return out


def read_amdgpu_vram_mb() -> Dict[str, Optional[float]]:
    """Reads live RX 9060 XT VRAM usage directly from Linux AMDGPU sysfs (<0.1ms, 0 torch)."""
    best_used: Optional[float] = None
    best_total: Optional[float] = None
    for total_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        used_path = total_path.replace("mem_info_vram_total", "mem_info_vram_used")
        try:
            total_b = int(open(total_path, "r", encoding="utf-8").read().strip())
            used_b = int(open(used_path, "r", encoding="utf-8").read().strip())
            if best_total is None or total_b > best_total:
                best_total = total_b / (1024.0 * 1024.0)
                best_used = used_b / (1024.0 * 1024.0)
        except OSError:
            continue
    return {
        "sysfs_vram_used_mb": round(best_used, 1) if best_used is not None else None,
        "sysfs_vram_total_mb": round(best_total, 1) if best_total is not None else None,
    }


def detect_checkpoint_arch(checkpoint: str) -> str:
    return "nanbeige43" if "nanbeige" in os.path.basename(checkpoint).lower() else "inkling2"


def is_default_inkling_model(model: Optional[str]) -> bool:
    return (model or "").strip() in DEFAULT_MODEL_ALIASES


def is_smart_inkling_model(model: Optional[str]) -> bool:
    m = (model or "").strip().lower()
    return m.endswith("-smart") or m.endswith("-smart-rag") or m.endswith("-tir") or m.endswith("-tir-rag")


def is_swarm_inkling_model(model: Optional[str]) -> bool:
    m = (model or "").strip().lower()
    return m in (
        "prime-quant/inkling-2-mini-swarm",
        "prime-quant/inkling-2-mini-swarm-rag",
        "inkling-2-mini-swarm",
        "inkling-2-mini-swarm-rag",
    ) or m.endswith("-swarm") or m.endswith("-swarm-rag")


def required_free_vram_mb(checkpoint: str) -> float:
    if detect_checkpoint_arch(checkpoint) == "nanbeige43":
        return 4300.0
    try:
        sz_mb = os.path.getsize(checkpoint) / 1e6
    except OSError:
        sz_mb = 9000.0
    return round(max(10700.0, sz_mb + 1800.0), 1)


def select_checkpoint_for_vram(
    requested_ckpt: str,
    vram_used: Optional[float],
    vram_total: Optional[float],
    *,
    external_guard_mb: int = DEFAULT_EXTERNAL_VRAM_GUARD_MB,
    allow_downshift: bool = False,
    allow_fast_fallback: bool = False,
    force: bool = False,
    p2_v4_path: str = P2_V4_CHECKPOINT,
    nanbeige_path: str = NANBEIGE43_CHECKPOINT,
) -> tuple[str, Optional[str]]:
    """Verify VRAM headroom for requested_ckpt, transparently downshifting default alias if tight."""
    if force:
        return requested_ckpt, None

    vram_free = (vram_total - vram_used) if (vram_total is not None and vram_used is not None) else None
    req_free = required_free_vram_mb(requested_ckpt)
    guard_tripped = (
        external_guard_mb > 0 and vram_used is not None and vram_used > external_guard_mb
    )
    insufficient_free = vram_free is not None and vram_free < req_free

    if not insufficient_free and not (guard_tripped and vram_free is None):
        return requested_ckpt, None

    if allow_downshift and detect_checkpoint_arch(requested_ckpt) == "inkling2":
        if p2_v4_path != requested_ckpt and os.path.exists(p2_v4_path):
            p2_req = required_free_vram_mb(p2_v4_path)
            if vram_free is not None and vram_free >= p2_req:
                return p2_v4_path, os.path.basename(requested_ckpt)
        if allow_fast_fallback and os.path.exists(nanbeige_path):
            nb_req = required_free_vram_mb(nanbeige_path)
            if vram_free is not None and vram_free >= nb_req:
                return nanbeige_path, os.path.basename(requested_ckpt)

    raise RuntimeError(
        f"GPU_BUSY: RX 9060 XT currently has {vram_used or 0:.0f} MB VRAM used by another process "
        f"(guard threshold {external_guard_mb} MB, free {vram_free or 0:.0f} MB < req {req_free:.0f} MB). "
        f"Refusing to steal VRAM."
    )


def resolve_checkpoint(model_or_path: Optional[str], default_ckpt: str) -> str:
    if not model_or_path:
        return default_ckpt
    key = model_or_path.strip()
    if key in CHECKPOINT_ALIASES:
        cand = CHECKPOINT_ALIASES[key]
        if os.path.exists(cand):
            return cand
    if os.path.exists(key):
        return key
    return default_ckpt


# =============================================================================
# ISOLATED GPU WORKER MODE (`--worker`)
# =============================================================================

def _parse_nanbeige_response(raw_text: str) -> tuple[str, str, List[Dict[str, Any]]]:
    import re as _re

    thinking_parts: List[str] = []
    def _collect_think(m: Any) -> str:
        t = (m.group(1) or "").strip()
        if t:
            thinking_parts.append(t)
        return ""

    cleaned = _re.sub(r"<think>(.*?)</think>", _collect_think, raw_text, flags=_re.DOTALL)
    if "<think>" in cleaned and "</think>" not in cleaned:
        before, after = cleaned.split("<think>", 1)
        if after.strip():
            thinking_parts.append(after.strip())
        cleaned = before

    tool_calls: List[Dict[str, Any]] = []
    def _collect_tc(m: Any) -> str:
        body = (m.group(1) or "").strip()
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and obj.get("name"):
                args_val = obj.get("arguments", {})
                if not isinstance(args_val, str):
                    args_val = json.dumps(args_val, ensure_ascii=False)
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {"name": str(obj["name"]), "arguments": args_val},
                    }
                )
                return ""
        except Exception:
            pass
        return m.group(0)

    cleaned = _re.sub(r"<tool_call>(.*?)</tool_call>", _collect_tc, cleaned, flags=_re.DOTALL)
    return "\n".join(thinking_parts).strip(), cleaned.strip(), tool_calls


def _run_nanbeige_worker(args: argparse.Namespace, in_file: Any, out_file: Any, _send: Any) -> None:
    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    nb_portable_dir = os.path.join(repo_root, "portable_nanbeige43")
    nb_model_dir = args.nanbeige_dir if os.path.isdir(args.nanbeige_dir) else nb_portable_dir
    for p in (nb_portable_dir, nb_model_dir):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    from prime_quant import load_prime_safetensors
    from nanbeige_prime_runner import NanbeigeFastRunner, fix_nanbeige_rotary_buffers
    from run_nanbeige_prime import format_prompt_ids

    try:
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(nb_model_dir, trust_remote_code=True)
        cfg = AutoConfig.from_pretrained(nb_model_dir, trust_remote_code=True)
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.bfloat16)
        load_prime_safetensors(model, args.checkpoint, device="cuda")
        fix_nanbeige_rotary_buffers(model, "cuda")
        model.eval()

        runner = NanbeigeFastRunner(
            model=model,
            tokenizer=tokenizer,
            max_cache_len=min(int(args.max_cache_len), 4096),
            kv_quant="int8",
            vault_budget=min(int(args.vault_budget), 2048),
            vault_recall=True,
            kan_bridge=None,
            kan_alpha=0.0,
            use_hip_graph=(not args.no_hip_kernels),
            spec_mode=("off" if args.no_speculative else "auto"),
            device="cuda",
            dtype=torch.bfloat16,
        )
        torch.cuda.synchronize()
        load_sec = time.time() - t0
        _send(
            {
                "event": "ready",
                "ok": True,
                "arch": "nanbeige43",
                "load_sec": round(load_sec, 2),
                "checkpoint": args.checkpoint,
                "kan_bridge": False,
                "kan_scale": None,
                "resident_vram_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
                "vram_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
            }
        )
    except Exception as exc:
        _send({"event": "ready", "ok": False, "error": f"Nanbeige worker startup failed: {type(exc).__name__}: {exc}"})
        return

    for line in in_file:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _send({"ok": False, "error": f"Invalid IPC JSON: {exc}"})
            continue
        op = req.get("op")
        if op == "shutdown":
            try:
                _send({"ok": True, "event": "bye"})
            except BrokenPipeError:
                pass
            break
        if op != "generate":
            _send({"ok": False, "error": f"Unknown worker op: {op!r}"})
            continue

        try:
            messages = req["messages"]
            max_new_tokens = int(req.get("max_new_tokens", 1024))
            reasoning_effort = str(req.get("reasoning_effort", "minimal"))
            temperature = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 0))
            tools = req.get("tools", None)
            stop_strings = req.get("stop", None)
            do_stream = bool(req.get("stream", False))
            enable_thinking = reasoning_effort not in ("none", "minimal")

            inp, query_hint = format_prompt_ids(
                runner.tokenizer,
                messages,
                enable_thinking=enable_thinking,
                tools=tools,
                device="cuda",
            )
            pieces: List[str] = []
            last_stats: Dict[str, Any] = {}
            in_think = False
            for _, piece, s in runner.generate_stream(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p if top_p > 0 else 0.95,
                top_k=top_k,
                enable_thinking=enable_thinking,
                query_hint=query_hint,
                kan_decode_mode="off",
                kan_prefill_active=False,
                _emit_text=True,
            ):
                last_stats = s
                if piece:
                    pieces.append(piece)
                    if do_stream:
                        if "<think>" in piece:
                            in_think = True
                        ch = "thinking" if in_think else "content"
                        clean_piece = piece.replace("<think>", "").replace("</think>", "")
                        if clean_piece:
                            _send({"event": "delta", "channel": ch, "text": clean_piece})
                        if "</think>" in piece:
                            in_think = False

            raw_text = "".join(pieces)
            thinking, answer, tool_calls = _parse_nanbeige_response(raw_text)
            if stop_strings and answer:
                for st_s in stop_strings:
                    if isinstance(st_s, str) and st_s and st_s in answer:
                        answer = answer.split(st_s, 1)[0]
            if not answer and not tool_calls and thinking:
                answer = thinking

            gen_n = int(last_stats.get("generated_tokens", len(pieces)))
            finish_reason = "length" if gen_n >= max_new_tokens else "stop"
            spec_stats = getattr(runner, "last_spec_stats", {}) or {}
            stats = {
                "prompt_tokens": int(last_stats.get("prompt_tokens", int(inp.shape[1]))),
                "finish_reason": finish_reason,
                "speculative": {
                    "avg_tokens_per_verify": float(spec_stats.get("mean_accept_per_verify", 0.0)),
                },
            }
            _send(
                {
                    "event": "done",
                    "ok": True,
                    "answer": answer,
                    "thinking": thinking,
                    "tool_calls": tool_calls,
                    "raw": raw_text,
                    "n_tokens": gen_n,
                    "tok_s": round(float(last_stats.get("decode_tok_s", 0.0)), 2),
                    "prefill_ms": round(float(last_stats.get("prefill_ms", 0.0)), 1),
                    "stats": stats,
                    "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
                    "vram_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
                }
            )
        except Exception as exc:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _send({"event": "done", "ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _run_worker(args: argparse.Namespace) -> None:
    """Isolated GPU worker process. Communicates JSON lines exclusively over private pipe FDs."""
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pipelines_dir = os.path.dirname(os.path.abspath(__file__))
    for p in (repo_root, pipelines_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    in_file = os.fdopen(args.fd_in, "r", encoding="utf-8", buffering=1)
    out_file = os.fdopen(args.fd_out, "w", encoding="utf-8", buffering=1)

    def _send(obj: Dict[str, Any]) -> None:
        out_file.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out_file.flush()

    worker_arch = getattr(args, "worker_arch", "auto")
    if worker_arch == "auto":
        worker_arch = detect_checkpoint_arch(args.checkpoint)
    if worker_arch == "nanbeige43":
        _run_nanbeige_worker(args, in_file, out_file, _send)
        return

    try:
        import gc
        import torch
        from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration
        from prime_quant import load_prime_safetensors
        from chat_inkling2_p2 import (
            Inkling2GraphEngine,
            install_inkling2_fast_ops,
            parse_inkling_response,
        )

        t0 = time.time()
        install_inkling2_fast_ops()
        tokenizer = AutoTokenizer.from_pretrained(args.src_model)
        cfg = AutoConfig.from_pretrained(args.src_model)
        with torch.device("meta"):
            model = Inkling2LoopForConditionalGeneration(cfg)
        load_stats = load_prime_safetensors(
            model, args.checkpoint, device="cuda", compute_dtype=torch.bfloat16
        )

        # FastKAN Recurrence Bridge (Option 1)
        kan_bridge_path = getattr(args, "kan_bridge", "/data/prime_quant_models/inkling2_kan_bridge_reasoning.pt")
        kan_scale = float(getattr(args, "kan_scale", 0.75))
        kan_active = False
        if kan_bridge_path and os.path.exists(kan_bridge_path) and not getattr(args, "no_kan_bridge", False):
            try:
                from inkling_kan_bridge import InklingKANRecurrenceBridge
                h_size = cfg.text_config.hidden_size
                kan_bridge = InklingKANRecurrenceBridge(
                    hidden_size=h_size,
                    bottleneck_rank=256,
                    grid_size=8,
                    num_loop_passes=3,
                    dtype=torch.bfloat16,
                )
                kan_bridge.load_state_dict(torch.load(kan_bridge_path, map_location="cuda"))
                kan_bridge = kan_bridge.to(device="cuda", dtype=torch.bfloat16)
                kan_bridge.eval()
                kan_bridge.runtime_scale = kan_scale
                model.model.language_model._active_kan_bridge = kan_bridge
                kan_active = True
                print(f"[worker] FastKAN Recurrence Bridge active (alpha={kan_scale}) from {kan_bridge_path}", flush=True)
            except Exception as e:
                print(f"[worker warning] Failed to attach FastKAN bridge: {e}", flush=True)

        engine = Inkling2GraphEngine(
            model,
            tokenizer,
            max_cache_len=args.max_cache_len,
            vault_mode=args.vault_mode,
            vault_budget=args.vault_budget,
            vault_recall=True,
            kv_quant=args.kv_quant,
            csa_topk_tiles=args.csa_topk_tiles,
            kv_stride=args.kv_stride,
            reuse_prefix=(args.vault_mode != "off"),
            speculative=not args.no_speculative,
            hip_kernels=not args.no_hip_kernels,
        )
        native_delta_path = getattr(args, "native_delta", None)
        native_delta_scale = float(getattr(args, "native_delta_scale", 1.0))
        native_delta_active = False
        if native_delta_path and os.path.exists(native_delta_path):
            try:
                from inkling_native_tune import apply_native_delta
                apply_native_delta(native_delta_path, model, scale=native_delta_scale)
                native_delta_active = True
                print(
                    f"[worker] Applied native delta (scale={native_delta_scale}) from {native_delta_path}",
                    flush=True,
                )
            except Exception as e:
                print(f"[worker warning] Failed to apply native delta: {e}", flush=True)
        router_delta_path = os.environ.get("INKLING_ROUTER_DELTA_PATH", "").strip()
        if router_delta_path and os.path.exists(router_delta_path):
            try:
                from train_router_msg_grpo import apply_router_msg_delta
                apply_router_msg_delta(model, router_delta_path, scale=1.0)
                print(f"[worker] Applied native router+msg delta from {router_delta_path}", flush=True)
            except Exception as e:
                print(f"[worker warning] Failed to apply router delta: {e}", flush=True)
        eagle_drafter_path = getattr(args, "eagle_drafter", None)
        eagle_drafter_active = None
        if eagle_drafter_path and os.path.exists(eagle_drafter_path):
            try:
                from inkling_eagle3 import load_eagle3_runtime
                from prime_quant.hip_rdna4 import get_hip_rdna4_ext
                e_rt, e_meta = load_eagle3_runtime(
                    eagle_drafter_path,
                    model,
                    hip_ext=None if args.no_hip_kernels else get_hip_rdna4_ext(),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                engine.eagle_drafter = e_rt
                eagle_drafter_active = os.path.basename(eagle_drafter_path)
                print(
                    f"[worker] EAGLE-3 lossless draft head active from {eagle_drafter_path} (meta={e_meta})",
                    flush=True,
                )
            except Exception as e:
                print(f"[worker warning] Failed to attach EAGLE-3 draft head: {e}", flush=True)
        engine._warmup_compile(need_vault=False)
        torch.cuda.synchronize()
        load_sec = time.time() - t0
        _send(
            {
                "event": "ready",
                "ok": True,
                "load_sec": round(load_sec, 2),
                "checkpoint": args.checkpoint,
                "kan_bridge": kan_active,
                "kan_scale": kan_scale if kan_active else None,
                "native_delta": os.path.basename(native_delta_path) if native_delta_active else None,
                "native_delta_scale": native_delta_scale if native_delta_active else None,
                "eagle_drafter": eagle_drafter_active,
                "resident_vram_mb": round(float(load_stats.get("resident_vram_mb", 0.0)), 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
                "vram_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
            }
        )
    except Exception as exc:
        _send({"event": "ready", "ok": False, "error": f"Worker startup failed: {type(exc).__name__}: {exc}"})
        return

    for line in in_file:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _send({"ok": False, "error": f"Invalid IPC JSON: {exc}"})
            continue

        op = req.get("op")
        if op == "shutdown":
            try:
                _send({"ok": True, "event": "bye"})
            except BrokenPipeError:
                pass
            break

        if op == "generate":
            try:
                messages = req["messages"]
                max_new_tokens = int(req.get("max_new_tokens", 1024))
                reasoning_effort = str(req.get("reasoning_effort", "minimal"))
                temperature = float(req.get("temperature", 0.0))
                top_p = float(req.get("top_p", 1.0))
                top_k = int(req.get("top_k", 0))
                min_p = float(req.get("min_p", 0.0))
                repeat_penalty = float(req.get("repeat_penalty", 1.0))
                presence_penalty = float(req.get("presence_penalty", 0.0))
                max_thinking_tokens = int(req.get("max_thinking_tokens", 0))
                min_answer_tokens = int(req.get("min_answer_tokens", 0))
                tools = req.get("tools", None)
                stop_strings = req.get("stop", None)
                do_stream = bool(req.get("stream", False))
                seed = req.get("seed", None)
                if seed is not None:
                    seed = int(seed)

                def _emit_delta(ch: str, txt: str) -> None:
                    _send({"event": "delta", "channel": ch, "text": txt})

                raw_text, n_tok, tok_s, prefill_ms = engine.generate(
                    messages,
                    max_new_tokens=max_new_tokens,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=presence_penalty,
                    max_thinking_tokens=max_thinking_tokens,
                    min_answer_tokens=min_answer_tokens,
                    loop_guard=True,
                    seed=seed,
                    tools=tools,
                    on_delta=_emit_delta if do_stream else None,
                    stop_strings=stop_strings,
                )
                thinking, answer, tool_calls = parse_inkling_response(raw_text)
                if stop_strings and answer:
                    for st_s in stop_strings:
                        if isinstance(st_s, str) and st_s and st_s in answer:
                            answer = answer.split(st_s, 1)[0]
                if not answer and not tool_calls and thinking:
                    answer = thinking
                stats = dict(engine.last_stats)
                _send(
                    {
                        "event": "done",
                        "ok": True,
                        "answer": answer,
                        "thinking": thinking,
                        "tool_calls": tool_calls,
                        "raw": raw_text,
                        "n_tokens": int(n_tok),
                        "tok_s": round(float(tok_s), 2),
                        "prefill_ms": round(float(prefill_ms), 1),
                        "stats": stats,
                        "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
                        "vram_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
                    }
                )
            except Exception as exc:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _send({"event": "done", "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            _send({"ok": False, "error": f"Unknown worker op: {op!r}"})


# =============================================================================
# PARENT SUPERVISOR + WORKER LIFECYCLE MANAGER (0 MB VRAM WHEN IDLE)
# =============================================================================

class GPUWorkerManager:
    """Manages a single isolated GPU worker subprocess with lazy load & auto-idle unload."""

    def __init__(
        self,
        src_model: str,
        default_checkpoint: str,
        idle_unload_sec: int = DEFAULT_IDLE_UNLOAD_SEC,
        external_vram_guard_mb: int = DEFAULT_EXTERNAL_VRAM_GUARD_MB,
        max_cache_len: int = 8192,
        vault_mode: str = "auto",
        vault_budget: int = 3584,
        kv_quant: str = "int8",
        csa_topk_tiles: int = 0,
        kv_stride: int = 1,
        no_speculative: bool = False,
        no_hip_kernels: bool = False,
        kan_bridge: Optional[str] = "/data/prime_quant_models/inkling2_kan_bridge_reasoning.pt",
        kan_scale: float = 0.75,
        no_kan_bridge: bool = False,
        native_delta: Optional[str] = None,
        native_delta_scale: float = 1.0,
        eagle_drafter: Optional[str] = None,
        nanbeige_dir: str = NANBEIGE43_DIR,
    ):
        self.src_model = src_model
        self.default_checkpoint = default_checkpoint
        self.nanbeige_dir = nanbeige_dir
        self.idle_unload_sec = int(idle_unload_sec)
        self.external_vram_guard_mb = int(external_vram_guard_mb)
        self.max_cache_len = int(max_cache_len)
        self.vault_mode = vault_mode
        self.vault_budget = int(vault_budget)
        self.kv_quant = kv_quant
        self.csa_topk_tiles = int(csa_topk_tiles)
        self.kv_stride = max(1, int(kv_stride))
        self.no_speculative = bool(no_speculative)
        self.no_hip_kernels = bool(no_hip_kernels)
        self.kan_bridge = kan_bridge
        self.kan_scale = float(kan_scale)
        self.no_kan_bridge = bool(no_kan_bridge)
        self.native_delta = native_delta
        self.native_delta_scale = float(native_delta_scale)
        self.eagle_drafter = eagle_drafter
        self._native_delta_active: Optional[str] = None
        self._native_delta_scale_active: Optional[float] = None
        self._eagle_drafter_active: Optional[str] = None
        self._kan_bridge_active = False
        self._kan_scale: Optional[float] = float(kan_scale)

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._w_in = None
        self._w_out = None
        self._active_checkpoint: Optional[str] = None
        self._active_arch: Optional[str] = None
        self._downshifted_from: Optional[str] = None
        self._last_used_mono: float = 0.0
        self._load_sec: Optional[float] = None
        self._vram_allocated_mb: float = 0.0
        self._vram_reserved_mb: float = 0.0
        self._busy: bool = False
        self._stop_event = threading.Event()

        # Session & persistent cumulative telemetry
        self.started_at = time.time()
        self.requests_served: int = 0
        self.local_prompt_tokens_total: int = 0
        self.local_output_tokens_total: int = 0
        self.cloud_input_tokens_saved_est: int = 0
        self.cloud_output_tokens_saved_est: int = 0
        self.cloud_tokens_saved_est: int = 0
        self._stats_path = os.path.expanduser(
            os.environ.get(
                "PRIME_QUANT_STATS_PATH",
                "~/.gemini/antigravity/plugin_data/prime-quant-local/usage_stats.json",
            )
        )
        self._all_time: Dict[str, int] = {
            "requests_served": 0,
            "local_prompt_tokens_total": 0,
            "local_output_tokens_total": 0,
            "cloud_input_tokens_saved_est": 0,
            "cloud_output_tokens_saved_est": 0,
            "cloud_tokens_saved_est": 0,
        }
        self._load_all_time_stats()

        self._watchdog = threading.Thread(target=self._idle_watchdog_loop, daemon=True)
        self._watchdog.start()

    def _load_all_time_stats(self) -> None:
        try:
            if os.path.exists(self._stats_path):
                with open(self._stats_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    for k in self._all_time:
                        self._all_time[k] = int(data.get(k, 0) or 0)
        except Exception:
            pass

    def _save_all_time_stats_locked(self) -> None:
        try:
            os.makedirs(os.path.dirname(self._stats_path), exist_ok=True)
            tmp = self._stats_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._all_time, f, indent=2)
            os.replace(tmp, self._stats_path)
        except Exception:
            pass

    def _is_alive_locked(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _idle_watchdog_loop(self) -> None:
        while not self._stop_event.wait(timeout=15.0):
            if self.idle_unload_sec <= 0:
                continue
            with self._lock:
                if (
                    self._is_alive_locked()
                    and not self._busy
                    and self._last_used_mono > 0.0
                    and (time.monotonic() - self._last_used_mono) >= self.idle_unload_sec
                ):
                    self._unload_locked()

    def _unload_locked(self) -> Dict[str, Any]:
        before_sysfs = read_amdgpu_vram_mb()["sysfs_vram_used_mb"]
        was_loaded = self._is_alive_locked()
        if self._w_in is not None:
            try:
                self._w_in.write(json.dumps({"op": "shutdown"}) + "\n")
                self._w_in.flush()
            except Exception:
                pass
            try:
                self._w_in.close()
            except Exception:
                pass
            self._w_in = None
        if self._w_out is not None:
            try:
                self._w_out.close()
            except Exception:
                pass
            self._w_out = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            self._proc = None
        self._active_checkpoint = None
        self._active_arch = None
        self._downshifted_from = None
        self._vram_allocated_mb = 0.0
        self._vram_reserved_mb = 0.0
        self._last_used_mono = 0.0
        if was_loaded:
            time.sleep(0.25)
        after_sysfs = read_amdgpu_vram_mb()["sysfs_vram_used_mb"]
        return {
            "was_loaded": was_loaded,
            "sysfs_vram_before_mb": before_sysfs,
            "sysfs_vram_after_mb": after_sysfs,
        }

    def _ensure_loaded_locked(
        self,
        checkpoint: str,
        force: bool = False,
        *,
        allow_downshift: bool = False,
        allow_fast_fallback: bool = False,
    ) -> str:
        if self._is_alive_locked():
            if self._active_checkpoint == checkpoint:
                return checkpoint
            if (
                not force
                and allow_downshift
                and self._downshifted_from == os.path.basename(checkpoint)
                and self._active_checkpoint is not None
            ):
                return self._active_checkpoint
            self._unload_locked()

        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"PRIME-Quant checkpoint not found: {checkpoint}")

        sysfs = read_amdgpu_vram_mb()
        selected_ckpt, downshifted_from = select_checkpoint_for_vram(
            checkpoint,
            sysfs["sysfs_vram_used_mb"],
            sysfs["sysfs_vram_total_mb"],
            external_guard_mb=self.external_vram_guard_mb,
            allow_downshift=allow_downshift,
            allow_fast_fallback=allow_fast_fallback,
            force=force,
        )
        arch = detect_checkpoint_arch(selected_ckpt)
        if arch == "inkling2" and not os.path.exists(self.src_model):
            raise FileNotFoundError(f"Inkling-2 source model dir not found: {self.src_model}")
        if arch == "nanbeige43" and not os.path.exists(self.nanbeige_dir):
            raise FileNotFoundError(f"Nanbeige4.3-3B model dir not found: {self.nanbeige_dir}")

        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        os.set_inheritable(p2c_r, True)
        os.set_inheritable(c2p_w, True)

        env = os.environ.copy()
        env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            "--worker-arch",
            arch,
            "--fd-in",
            str(p2c_r),
            "--fd-out",
            str(c2p_w),
            "--src-model",
            self.src_model,
            "--nanbeige-dir",
            self.nanbeige_dir,
            "--checkpoint",
            selected_ckpt,
            "--max-cache-len",
            str(self.max_cache_len),
            "--vault-mode",
            self.vault_mode,
            "--vault-budget",
            str(self.vault_budget),
            "--kv-quant",
            self.kv_quant,
            "--csa-topk-tiles",
            str(self.csa_topk_tiles),
            "--kv-stride",
            str(self.kv_stride),
        ]
        if self.no_speculative:
            cmd.append("--no-speculative")
        if self.no_hip_kernels:
            cmd.append("--no-hip-kernels")
        if self.no_kan_bridge:
            cmd.append("--no-kan-bridge")
        elif self.kan_bridge:
            cmd.extend(["--kan-bridge", self.kan_bridge, "--kan-scale", str(self.kan_scale)])
        if self.native_delta:
            cmd.extend(["--native-delta", self.native_delta, "--native-delta-scale", str(self.native_delta_scale)])
        if self.eagle_drafter:
            cmd.extend(["--eagle-drafter", self.eagle_drafter])

        log_fp = open(WORKER_LOG_PATH, "a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fp,
                stderr=log_fp,
                pass_fds=(p2c_r, c2p_w),
                env=env,
            )
        finally:
            log_fp.close()
            os.close(p2c_r)
            os.close(c2p_w)

        w_in = os.fdopen(p2c_w, "w", encoding="utf-8", buffering=1)
        w_out = os.fdopen(c2p_r, "r", encoding="utf-8", buffering=1)

        ready_line = w_out.readline()
        if not ready_line:
            rc = proc.poll()
            try:
                w_in.close()
                w_out.close()
            except Exception:
                pass
            raise RuntimeError(f"GPU worker exited prematurely (rc={rc}). See {WORKER_LOG_PATH}")

        ready_msg = json.loads(ready_line)
        if not ready_msg.get("ok"):
            try:
                w_in.close()
                w_out.close()
                proc.wait(timeout=2.0)
            except Exception:
                pass
            raise RuntimeError(ready_msg.get("error", "GPU worker failed to initialize"))

        self._proc = proc
        self._w_in = w_in
        self._w_out = w_out
        self._active_checkpoint = selected_ckpt
        self._active_arch = str(ready_msg.get("arch") or arch)
        self._downshifted_from = downshifted_from
        self._load_sec = float(ready_msg.get("load_sec", 0.0))
        self._vram_allocated_mb = float(ready_msg.get("vram_allocated_mb", 0.0))
        self._vram_reserved_mb = float(ready_msg.get("vram_reserved_mb", 0.0))
        self._kan_bridge_active = bool(ready_msg.get("kan_bridge", False))
        self._kan_scale = float(ready_msg.get("kan_scale", self.kan_scale)) if self._kan_bridge_active else None
        self._native_delta_active = ready_msg.get("native_delta")
        self._native_delta_scale_active = (
            float(ready_msg.get("native_delta_scale", self.native_delta_scale))
            if self._native_delta_active
            else None
        )
        self._eagle_drafter_active = ready_msg.get("eagle_drafter")
        self._last_used_mono = time.monotonic()
        return selected_ckpt

    def status(self) -> Dict[str, Any]:
        sysfs = read_amdgpu_vram_mb()
        proc = self._proc
        loaded = proc is not None and proc.poll() is None
        last_used = self._last_used_mono
        active_ckpt = self._active_checkpoint
        idle_sec = round(time.monotonic() - last_used, 1) if loaded and last_used > 0 else None
        ttl_sec = (
            max(0.0, round(self.idle_unload_sec - (idle_sec or 0.0), 1))
            if loaded and self.idle_unload_sec > 0
            else None
        )
        return {
            "status": "ok",
            "pid": os.getpid(),
            "worker_pid": proc.pid if loaded and proc is not None else None,
            "loaded": loaded,
            "busy": self._busy,
            "arch": self._active_arch if loaded else None,
            "checkpoint": os.path.basename(active_ckpt) if active_ckpt else None,
            "downshifted_from": self._downshifted_from if loaded else None,
            "default_checkpoint": os.path.basename(self.default_checkpoint),
            "kan_bridge": self._kan_bridge_active if loaded else False,
            "kan_scale": self._kan_scale if loaded and self._kan_bridge_active else None,
            "native_delta": self._native_delta_active if loaded else None,
            "native_delta_scale": self._native_delta_scale_active if loaded and self._native_delta_active else None,
            "eagle_drafter": self._eagle_drafter_active if loaded else None,
            "load_sec": self._load_sec if loaded else None,
            "vram_allocated_mb": self._vram_allocated_mb if loaded else 0.0,
            "vram_reserved_mb": self._vram_reserved_mb if loaded else 0.0,
            "sysfs_vram_used_mb": sysfs["sysfs_vram_used_mb"],
            "sysfs_vram_total_mb": sysfs["sysfs_vram_total_mb"],
            "idle_sec": idle_sec,
            "idle_unload_sec": self.idle_unload_sec,
            "unload_in_sec": ttl_sec,
            "requests_served": self.requests_served,
            "local_prompt_tokens_total": self.local_prompt_tokens_total,
            "local_output_tokens_total": self.local_output_tokens_total,
            "cloud_input_tokens_saved_est": self.cloud_input_tokens_saved_est,
            "cloud_output_tokens_saved_est": self.cloud_output_tokens_saved_est,
            "cloud_tokens_saved_est": self.cloud_tokens_saved_est,
            "all_time": dict(self._all_time),
            "uptime_sec": round(time.time() - self.started_at, 1),
        }

    def unload(self) -> Dict[str, Any]:
        with self._lock:
            return self._unload_locked()

    def warmup(self, model: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        ckpt = resolve_checkpoint(model, self.default_checkpoint)
        allow_ds = is_default_inkling_model(model)
        with self._lock:
            active = self._ensure_loaded_locked(ckpt, force=force, allow_downshift=allow_ds)
            return {
                "loaded": True,
                "arch": self._active_arch,
                "checkpoint": os.path.basename(active),
                "downshifted_from": self._downshifted_from,
                "load_sec": self._load_sec,
                "vram_allocated_mb": self._vram_allocated_mb,
                "vram_reserved_mb": self._vram_reserved_mb,
            }

    def generate(
        self,
        messages: List[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        max_new_tokens: int = 1024,
        reasoning_effort: str = "minimal",
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        max_thinking_tokens: int = 0,
        min_answer_tokens: int = 0,
        seed: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        stop: Optional[List[str]] = None,
        on_delta: Optional[Any] = None,
        force: bool = False,
        allow_fast_fallback: bool = False,
        track_cloud_savings: bool = False,
        savings_mode: str = "compress",
    ) -> Dict[str, Any]:
        ckpt = resolve_checkpoint(model, self.default_checkpoint)
        allow_ds = is_default_inkling_model(model)
        with self._lock:
            self._busy = True
            try:
                active_ckpt = self._ensure_loaded_locked(
                    ckpt,
                    force=force,
                    allow_downshift=allow_ds,
                    allow_fast_fallback=allow_fast_fallback,
                )
                payload: Dict[str, Any] = {
                    "op": "generate",
                    "messages": messages,
                    "max_new_tokens": int(max_new_tokens),
                    "reasoning_effort": str(reasoning_effort),
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "min_p": float(min_p),
                    "repeat_penalty": float(repeat_penalty),
                    "presence_penalty": float(presence_penalty),
                    "max_thinking_tokens": int(max_thinking_tokens),
                    "min_answer_tokens": int(min_answer_tokens),
                    "seed": seed,
                    "stream": on_delta is not None,
                }
                if tools:
                    payload["tools"] = tools
                if stop:
                    payload["stop"] = stop
                assert self._w_in is not None and self._w_out is not None
                self._w_in.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self._w_in.flush()
                res: Optional[Dict[str, Any]] = None
                while True:
                    resp_line = self._w_out.readline()
                    if not resp_line:
                        self._unload_locked()
                        raise RuntimeError(f"GPU worker crashed during inference. See {WORKER_LOG_PATH}")
                    msg = json.loads(resp_line)
                    if msg.get("event") == "delta":
                        if on_delta is not None:
                            try:
                                on_delta(str(msg.get("channel", "content")), str(msg.get("text", "")))
                            except Exception:
                                pass
                        continue
                    res = msg
                    break
                assert res is not None
                if not res.get("ok"):
                    raise RuntimeError(res.get("error", "Unknown GPU worker error"))

                self._vram_allocated_mb = float(res.get("vram_allocated_mb", self._vram_allocated_mb))
                self._vram_reserved_mb = float(res.get("vram_reserved_mb", self._vram_reserved_mb))
                self._last_used_mono = time.monotonic()
                self.requests_served += 1

                stats = res.get("stats") or {}
                p_toks = int(stats.get("prompt_tokens", 0))
                o_toks = int(res.get("n_tokens", 0))
                ans_chars = len(res.get("answer", ""))
                ans_toks_est = max(1, ans_chars // 4)
                self.local_prompt_tokens_total += p_toks
                self.local_output_tokens_total += o_toks

                in_saved = 0
                out_saved = 0
                if track_cloud_savings:
                    mode = str(savings_mode or "compress").lower()
                    if mode == "chat_offload":
                        # Standalone local OpenAI-API request: avoided cloud prompt + completion completely
                        in_saved = p_toks
                        out_saved = o_toks
                    elif mode == "draft":
                        # Local draft/ask/extract: saved reading raw context + saved cloud output generation
                        in_saved = max(0, p_toks - ans_toks_est)
                        out_saved = ans_toks_est
                    else:
                        # Compression (distill/triage/codebase_qa): saved cloud input tokens net of brief returned
                        in_saved = max(0, p_toks - ans_toks_est)
                        out_saved = 0

                saved_est = in_saved + out_saved
                self.cloud_input_tokens_saved_est += in_saved
                self.cloud_output_tokens_saved_est += out_saved
                self.cloud_tokens_saved_est += saved_est

                self._all_time["requests_served"] += 1
                self._all_time["local_prompt_tokens_total"] += p_toks
                self._all_time["local_output_tokens_total"] += o_toks
                self._all_time["cloud_input_tokens_saved_est"] += in_saved
                self._all_time["cloud_output_tokens_saved_est"] += out_saved
                self._all_time["cloud_tokens_saved_est"] += saved_est
                self._save_all_time_stats_locked()

                res["cloud_input_tokens_saved_est"] = in_saved
                res["cloud_output_tokens_saved_est"] = out_saved
                res["cloud_tokens_saved_est"] = saved_est
                res["checkpoint"] = os.path.basename(active_ckpt)
                res["arch"] = self._active_arch
                res["downshifted_from"] = self._downshifted_from
                return res
            finally:
                self._busy = False

    def shutdown(self) -> None:
        self._stop_event.set()
        self.unload()


# =============================================================================
# FASTAPI HTTP + OPENAI-COMPATIBLE SERVER
# =============================================================================

try:
    from pydantic import BaseModel, ConfigDict, Field

    class ChatMessage(BaseModel):
        model_config = ConfigDict(extra="allow")
        role: str
        content: Any = ""
        name: Optional[str] = None
        tool_call_id: Optional[str] = None
        tool_calls: Optional[List[Dict[str, Any]]] = None
        reasoning_content: Optional[str] = None

    class ChatCompletionRequest(BaseModel):
        model_config = ConfigDict(extra="allow")
        model: str = "prime-quant/inkling-2-mini-swarm"
        messages: List[ChatMessage]
        max_tokens: Optional[int] = None
        max_completion_tokens: Optional[int] = None
        temperature: float = 0.0
        top_p: float = 1.0
        top_k: int = 0
        min_p: float = 0.0
        presence_penalty: float = 0.0
        frequency_penalty: float = 0.0
        repeat_penalty: float = 1.05
        seed: Optional[int] = None
        stream: bool = False
        stream_options: Optional[Dict[str, Any]] = None
        stop: Optional[Any] = None
        tools: Optional[List[Dict[str, Any]]] = None
        tool_choice: Optional[Any] = None
        # PRIME-Quant / Inkling-2 extensions
        reasoning_effort: str = "low"
        max_thinking_tokens: int = 1024
        min_answer_tokens: int = 0
        include_reasoning: bool = True
        force_gpu: bool = False
        allow_fast_fallback: bool = False
        smart_mode: Optional[str] = None  # None | "auto" | "swarm" | "code" | "math" | "reasoning" | "chat" | "off"
        # SmolSwarm 4-agent collaboration extensions (0 MB extra VRAM)
        swarm_agents: int = 4
        swarm_max_rounds: int = 4
        swarm_timeout: float = 0.0
        swarm_workspace: Optional[str] = None
        # Cross-Conversation RAG extensions (0 MB VRAM CPU ONNX + FTS5)
        use_rag: Any = False  # False | True | "auto"
        rag_top_k: int = 6
        rag_query: Optional[str] = None
        rag_mode: str = "hybrid"
        rag_source_types: Optional[List[str]] = None
        rag_conversation_id: Optional[str] = None
        rag_date_from: Optional[str] = None
        rag_date_to: Optional[str] = None
        rag_max_chars: int = 9000
        rag_min_score: Optional[float] = None
        rag_auto_sync: bool = True

    class DistillRequest(BaseModel):
        system: str = ""
        prompt: str
        model: Optional[str] = None
        max_output_tokens: int = Field(default=768, ge=32, le=8192)
        reasoning_effort: str = "minimal"
        temperature: float = 0.0
        repeat_penalty: float = 1.05
        max_thinking_tokens: int = 512
        min_answer_tokens: int = 256
        force_gpu: bool = False
        allow_fast_fallback: bool = True
        savings_mode: str = "compress"  # "compress" | "draft" | "chat_offload"
        smart_mode: Optional[str] = None  # None | "auto" | "swarm" | "tir" | "code" | "math" | "reasoning" | "chat" | "off"
        # SmolSwarm 4-agent collaboration extensions (0 MB extra VRAM)
        swarm_agents: int = 4
        swarm_max_rounds: int = 4
        swarm_timeout: float = 0.0
        swarm_workspace: Optional[str] = None
        # Cross-Conversation RAG extensions
        use_rag: Any = False  # False | True | "auto"
        rag_top_k: int = 6
        rag_query: Optional[str] = None
        rag_mode: str = "hybrid"
        rag_max_chars: int = 8000
        rag_min_score: Optional[float] = None
        rag_auto_sync: bool = True

    class RagSearchRequest(BaseModel):
        query: str
        top_k: int = Field(default=8, ge=1, le=30)
        mode: str = "hybrid"
        source_types: Optional[List[str]] = None
        conversation_id: Optional[str] = None
        date_from: Optional[str] = None
        date_to: Optional[str] = None
        max_per_conversation: int = 3
        include_subagents: bool = True
        auto_sync: bool = True

    class RagSyncRequest(BaseModel):
        force: bool = False
        conversation_id: Optional[str] = None

    class GBrainRememberRequest(BaseModel):
        entity: str
        key: str
        content: str
        category: str = "fact"
        provenance: str = "http_api"
        trust_tier: str = "verified"
        entity_type: str = "project"
        display_name: Optional[str] = None
        summary: Optional[str] = None

    class GBrainForgetRequest(BaseModel):
        entity: Optional[str] = None
        key: Optional[str] = None
        fact_id: Optional[int] = None
        reason: str = "deprecated"

    class GBrainLinkRequest(BaseModel):
        source_entity: str
        target_entity: str
        relationship: str
        note: str = ""

    class GBrainPackRequest(BaseModel):
        query: str
        token_budget: int = Field(default=600, ge=150, le=2500)
        entity: Optional[str] = None
        include_rag: bool = True
        rag_top_k: int = Field(default=4, ge=1, le=10)
        auto_sync: bool = True

    class WarmupRequest(BaseModel):
        model: Optional[str] = None
        force_gpu: bool = False
except ImportError:  # pragma: no cover - worker/utility-only fallback
    pass


def _trim_tail_repetition(text: str) -> str:
    """Trim degenerate repeating phrase tails (e.g. '; foo; bar; foo; bar; ...') if present."""
    if not text or len(text) < 120:
        return text
    s = text.rstrip()
    # Check repeating unit lengths from 12 to 180 chars occurring >= 3 consecutive times at the tail
    tail_window = s[-720:]
    n = len(tail_window)
    for unit_len in range(12, min(180, n // 3) + 1):
        unit = tail_window[n - unit_len :]
        if not unit.strip():
            continue
        reps = 1
        pos = n - unit_len
        while pos >= unit_len and tail_window[pos - unit_len : pos] == unit:
            reps += 1
            pos -= unit_len
        if reps >= 3:
            cut_abs = len(s) - (reps - 1) * unit_len
            return s[:cut_abs].rstrip(" ;,\t") + " [trimmed repetition]"
    return text


def _resolve_rag_mode(use_rag: Any, model: Optional[str], rag_min_score: Optional[float]) -> tuple[bool, float]:
    """Return (should_query_rag, min_dense_score_threshold)."""
    model_is_rag = bool(model and str(model).strip().lower().endswith("-rag"))
    if isinstance(use_rag, str):
        val = use_rag.strip().lower()
        if val in ("auto", "smart"):
            return True, (0.42 if rag_min_score is None else float(rag_min_score))
        if val in ("true", "1", "yes", "on", "always"):
            return True, (0.0 if rag_min_score is None else float(rag_min_score))
        if val in ("false", "0", "no", "off", ""):
            if not model_is_rag:
                return False, 0.0
    elif use_rag is True:
        return True, (0.0 if rag_min_score is None else float(rag_min_score))
    if model_is_rag:
        return True, (0.30 if rag_min_score is None else float(rag_min_score))
    return False, 0.0


def _normalize_messages(msgs: List[ChatMessage]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in msgs:
        content = m.content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") in ("text", "input_text", None):
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            content = "\n".join(parts)
        else:
            content = "" if content is None else str(content)

        raw_role = str(m.role or "user").strip().lower()
        if raw_role == "developer":
            role = "system"
        elif raw_role in ("system", "user", "assistant", "tool"):
            role = raw_role
        else:
            role = "user"

        entry: Dict[str, Any] = {"role": role, "content": content}
        if m.name:
            entry["name"] = str(m.name)
        if role == "tool" and m.tool_call_id:
            entry["tool_call_id"] = str(m.tool_call_id)
        if role == "assistant" and m.reasoning_content:
            entry["reasoning_content"] = str(m.reasoning_content)
        if role == "assistant" and m.tool_calls:
            norm_tcs: List[Dict[str, Any]] = []
            for tc in m.tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict) or not fn.get("name"):
                    continue
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
                tc_obj: Dict[str, Any] = {
                    "type": tc.get("type", "function"),
                    "function": {"name": str(fn["name"]), "arguments": parsed_args},
                }
                if tc.get("id"):
                    tc_obj["id"] = str(tc["id"])
                norm_tcs.append(tc_obj)
            if norm_tcs:
                entry["tool_calls"] = norm_tcs
        out.append(entry)
    return out


def create_app(manager: GPUWorkerManager):
    import asyncio
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse

    app = FastAPI(title="PRIME-Quant Inkling-2-Mini Local Server", version="1.3.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1")
    def v1_root() -> Dict[str, Any]:
        return {"object": "list", "data": [{"id": "v1", "object": "endpoint", "owned_by": "prime-quant-local"}], "ok": True}

    @app.get("/health")
    def health() -> Dict[str, Any]:
        st = manager.status()
        rag_db = os.path.join(
            os.environ.get(
                "CONV_RAG_DATA_DIR",
                os.path.expanduser("~/.gemini/antigravity/plugin_data/conversation-rag"),
            ),
            "rag.sqlite",
        )
        st["rag_wired"] = os.path.isdir(CONV_RAG_REPO) and os.path.isfile(rag_db)
        st["rag_loaded"] = _RAG_STORE is not None
        st["gbrain_loaded"] = _GBRAIN_STORE is not None
        return st

    @app.get("/rag/stats")
    async def rag_stats() -> Dict[str, Any]:
        store = await asyncio.to_thread(_get_rag_store)
        if store is None:
            raise HTTPException(status_code=503, detail=f"RAG unavailable: {_RAG_LOAD_ERR}")
        st = await asyncio.to_thread(store.stats)
        gb = _get_gbrain_store()
        if gb is not None:
            st["gbrain"] = await asyncio.to_thread(gb.stats)
        return st

    @app.post("/rag/search")
    async def rag_search(req: RagSearchRequest) -> Dict[str, Any]:
        store = await asyncio.to_thread(_get_rag_store)
        if store is None:
            raise HTTPException(status_code=503, detail=f"RAG unavailable: {_RAG_LOAD_ERR}")
        t0 = time.perf_counter()
        hits = await asyncio.to_thread(
            store.search,
            req.query,
            top_k=req.top_k,
            mode=req.mode,
            source_types=req.source_types,
            conversation_id=req.conversation_id,
            date_from=req.date_from,
            date_to=req.date_to,
            max_per_conversation=req.max_per_conversation,
            include_subagents=req.include_subagents,
            auto_sync=req.auto_sync,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "query": req.query,
            "elapsed_ms": ms,
            "hits": [h.to_dict() for h in hits],
        }

    @app.post("/rag/sync")
    async def rag_sync(req: RagSyncRequest = Body(default_factory=RagSyncRequest)) -> Dict[str, Any]:
        store = await asyncio.to_thread(_get_rag_store)
        if store is None:
            raise HTTPException(status_code=503, detail=f"RAG unavailable: {_RAG_LOAD_ERR}")
        return await asyncio.to_thread(
            store.sync,
            force=req.force,
            conversation_id=req.conversation_id,
        )

    @app.get("/gbrain/entities")
    async def gbrain_entities(entity_type: Optional[str] = None) -> Dict[str, Any]:
        gb = await asyncio.to_thread(_get_gbrain_store)
        if gb is None:
            raise HTTPException(status_code=503, detail=f"gbrain unavailable: {_RAG_LOAD_ERR}")
        ents = await asyncio.to_thread(gb.list_entities, entity_type=entity_type)
        return {"ok": True, "count": len(ents), "entities": ents}

    @app.get("/gbrain/entity/{name}")
    async def gbrain_entity(name: str, include_history: bool = True) -> Dict[str, Any]:
        gb = await asyncio.to_thread(_get_gbrain_store)
        if gb is None:
            raise HTTPException(status_code=503, detail=f"gbrain unavailable: {_RAG_LOAD_ERR}")
        return await asyncio.to_thread(gb.get_entity, name, include_history=include_history)

    @app.post("/gbrain/remember")
    async def gbrain_remember(req: GBrainRememberRequest) -> Dict[str, Any]:
        gb = await asyncio.to_thread(_get_gbrain_store)
        if gb is None:
            raise HTTPException(status_code=503, detail=f"gbrain unavailable: {_RAG_LOAD_ERR}")
        return await asyncio.to_thread(
            gb.remember,
            req.entity,
            req.key,
            req.content,
            category=req.category,
            provenance=req.provenance,
            trust_tier=req.trust_tier,
            entity_type=req.entity_type,
            display_name=req.display_name,
            summary=req.summary,
        )

    @app.post("/gbrain/forget")
    async def gbrain_forget(req: GBrainForgetRequest) -> Dict[str, Any]:
        gb = await asyncio.to_thread(_get_gbrain_store)
        if gb is None:
            raise HTTPException(status_code=503, detail=f"gbrain unavailable: {_RAG_LOAD_ERR}")
        return await asyncio.to_thread(
            gb.forget,
            entity=req.entity,
            key=req.key,
            fact_id=req.fact_id,
            reason=req.reason,
        )

    @app.post("/gbrain/link")
    async def gbrain_link(req: GBrainLinkRequest) -> Dict[str, Any]:
        gb = await asyncio.to_thread(_get_gbrain_store)
        if gb is None:
            raise HTTPException(status_code=503, detail=f"gbrain unavailable: {_RAG_LOAD_ERR}")
        return await asyncio.to_thread(
            gb.link,
            req.source_entity,
            req.target_entity,
            req.relationship,
            note=req.note,
        )

    @app.post("/gbrain/context_pack")
    async def gbrain_context_pack(req: GBrainPackRequest) -> Dict[str, Any]:
        gb = await asyncio.to_thread(_get_gbrain_store)
        if gb is None:
            raise HTTPException(status_code=503, detail=f"gbrain unavailable: {_RAG_LOAD_ERR}")
        t0 = time.perf_counter()
        pack = await asyncio.to_thread(
            gb.context_pack,
            req.query,
            token_budget=req.token_budget,
            entity=req.entity,
            include_rag=req.include_rag,
            rag_top_k=req.rag_top_k,
            auto_sync=req.auto_sync,
        )
        pack["ok"] = True
        pack["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return pack

    @app.post("/gpu/unload")
    def gpu_unload() -> Dict[str, Any]:
        res = manager.unload()
        return {"ok": True, **res}

    @app.post("/gpu/warmup")
    async def gpu_warmup(req: WarmupRequest = Body(default_factory=WarmupRequest)) -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(manager.warmup, req.model, req.force_gpu)
        except RuntimeError as exc:
            code = 503 if "GPU_BUSY" in str(exc) else 500
            raise HTTPException(status_code=code, detail=str(exc))

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        created = int(manager.started_at)
        models = []
        for mid in (
            "prime-quant/inkling-2-mini-swarm",
            "prime-quant/inkling-2-mini-swarm-rag",
            "prime-quant/inkling-2-mini",
            "prime-quant/inkling-2-mini-rag",
            "prime-quant/inkling-2-mini-smart",
            "prime-quant/inkling-2-mini-smart-rag",
            "prime-quant/inkling-2-mini-tir",
            "prime-quant/inkling-2-mini-tir-rag",
            "prime-quant/inkling-2-mini-3bit",
            "prime-quant/inkling-2-mini-3bit-rag",
            "inkling-2-mini-p2-v4",
            "inkling-2-mini-p2-v4-rag",
            "inkling-2-mini-maxcomp",
            "inkling-2-mini-looptop8",
            "inkling-2-mini-looptop8-rag",
            "prime-quant/inkling-2-mini-abliterated",
            "prime-quant/inkling-2-mini-abliterated-rag",
            "prime-quant/nanbeige-3b",
            "prime-quant/nanbeige-3b-rag",
        ):
            models.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": created,
                    "owned_by": "prime-quant-local",
                }
            )
        return {"object": "list", "data": models}

    def _resolve_budgets(
        max_answer_toks: int,
        reasoning_effort: str,
        req_think_cap: int,
        req_min_answer: int,
    ) -> tuple[str, int, int, int]:
        eff = reasoning_effort.lower().strip()
        if eff == "none":
            # Inkling2GraphEngine treats max_thinking_tokens=0 as UNLIMITED; use 1 to close any stray thinking immediately.
            think_cap = 1
        elif eff == "minimal":
            think_cap = min(max(64, int(req_think_cap)), 192) if req_think_cap > 0 else 160
        else:
            think_cap = max(0, int(req_think_cap))
        # Add 24-token protocol margin for <|end_message|><|message_model|><|content_text|> transitions
        overhead = (think_cap + 24) if think_cap > 0 else 256
        total_budget = max(64, int(max_answer_toks) + overhead)
        min_ans = max(int(req_min_answer), int(max_answer_toks))
        return eff, think_cap, total_budget, min_ans

    async def _run_smart_engine(
        *,
        user_prompt: str,
        prefix_msgs: List[Dict[str, str]],
        model: Optional[str],
        req_smart_mode: str,
        eff: str,
        max_toks: int,
        req_think_cap: int,
        repeat_penalty: float,
        force_gpu: bool,
        allow_fast_fallback: bool,
        savings_mode: str,
        seed: Optional[int] = 42,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        stop_list: Optional[List[str]] = None,
    ) -> tuple[str, Any, Dict[str, Any], Dict[str, Any]]:
        _this_dir = os.path.dirname(os.path.abspath(__file__))
        if _this_dir not in sys.path:
            sys.path.insert(0, _this_dir)
        from inkling_smart_engine import InklingSmartEngine

        smart_max_new = max(1024, min(int(max_toks), 2048))
        smart_think = min(600, int(req_think_cap) if int(req_think_cap) > 0 else 600)
        eff_smart = "medium" if eff in ("low", "minimal", "none") else eff

        class _ServerManagerAdapter:
            def __init__(self) -> None:
                self.prompt_tokens = 0
                self.completion_tokens = 0
                self.cloud_in_saved = 0
                self.cloud_out_saved = 0
                self.cloud_total_saved = 0
                self.last_res: Dict[str, Any] = {}

            def generate(self, prompt_or_msgs: Any, **kw: Any) -> Dict[str, Any]:
                if isinstance(prompt_or_msgs, list):
                    turn_msgs = list(prefix_msgs) + list(prompt_or_msgs)
                else:
                    turn_msgs = list(prefix_msgs) + [{"role": "user", "content": str(prompt_or_msgs)}]
                raw_stop = kw.get("stop_strings") if kw.get("stop_strings") is not None else kw.get("stop", stop_list)
                if isinstance(raw_stop, str):
                    turn_stop = [raw_stop] if raw_stop else stop_list
                elif isinstance(raw_stop, list):
                    turn_stop = [str(s) for s in raw_stop if isinstance(s, str) and s] or stop_list
                else:
                    turn_stop = stop_list
                res_turn = manager.generate(
                    turn_msgs,
                    model=model,
                    max_new_tokens=int(kw.get("max_new_tokens", smart_max_new)),
                    reasoning_effort=str(kw.get("reasoning_effort", eff_smart)),
                    temperature=float(kw.get("temperature", 0.0)),
                    top_p=float(kw.get("top_p", 1.0)),
                    top_k=0 if top_k is None else int(top_k),
                    min_p=0.0 if min_p is None else float(min_p),
                    repeat_penalty=float(repeat_penalty),
                    presence_penalty=0.0 if presence_penalty is None else float(presence_penalty),
                    max_thinking_tokens=int(kw.get("max_thinking_tokens", smart_think)),
                    min_answer_tokens=0,
                    seed=kw.get("seed", seed),
                    stop=turn_stop,
                    force=force_gpu,
                    allow_fast_fallback=allow_fast_fallback,
                    track_cloud_savings=True,
                    savings_mode=savings_mode,
                )
                st = res_turn.get("stats") or {}
                self.prompt_tokens += int(st.get("prompt_tokens", 0))
                self.completion_tokens += int(res_turn.get("n_tokens", 0))
                self.cloud_in_saved += int(res_turn.get("cloud_input_tokens_saved_est", 0))
                self.cloud_out_saved += int(res_turn.get("cloud_output_tokens_saved_est", 0))
                self.cloud_total_saved += int(res_turn.get("cloud_tokens_saved_est", 0))
                self.last_res = res_turn
                return res_turn

        adapter = _ServerManagerAdapter()
        smart_eng = InklingSmartEngine(adapter, sandbox_timeout=2.5)
        model_lower = (model or "").strip().lower()
        if req_smart_mode in ("auto", "code", "tir", "math", "reasoning", "chat"):
            smart_mode_arg = req_smart_mode
        elif model_lower.endswith("-tir") or model_lower.endswith("-tir-rag"):
            smart_mode_arg = "tir"
        else:
            smart_mode_arg = "auto"

        try:
            smart_answer = await asyncio.to_thread(
                smart_eng.solve_auto,
                user_prompt,
                mode=smart_mode_arg,
                reasoning_effort=eff_smart,
                max_new_tokens=smart_max_new,
                max_thinking_tokens=smart_think,
                seed=seed if seed is not None else 42,
            )
        except RuntimeError as exc:
            code = 503 if "GPU_BUSY" in str(exc) else 500
            raise HTTPException(status_code=code, detail=str(exc))

        return smart_answer, adapter, dict(adapter.last_res), dict(smart_eng.last_trace)

    async def _run_swarm_engine(
        *,
        task_prompt: str,
        model: Optional[str],
        eff: str,
        max_toks: int,
        req_think_cap: int,
        repeat_penalty: float,
        presence_penalty: float,
        force_gpu: bool,
        allow_fast_fallback: bool,
        savings_mode: str,
        swarm_agents: int = 4,
        swarm_max_rounds: int = 4,
        swarm_timeout: float = 0.0,
        swarm_workspace: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        _this_dir = os.path.dirname(os.path.abspath(__file__))
        if _this_dir not in sys.path:
            sys.path.insert(0, _this_dir)
        from inkling_swarm import SmolSwarmRunner, build_agent_specs, make_workspace_executor

        last_res_box: List[Dict[str, Any]] = [{}]
        base_model_solo = "prime-quant/inkling-2-mini"

        def _chat_fn(_base_url: str, _api_key: str, payload: dict[str, Any], _timeout: float) -> dict[str, Any]:
            raw_p_msgs = [ChatMessage(**m) for m in (payload.get("messages") or []) if isinstance(m, dict)]
            p_msgs = _normalize_messages(raw_p_msgs)
            p_tools = payload.get("tools") or None
            p_max = int(payload.get("max_tokens") or max_toks or 2048)
            p_eff = str(payload.get("reasoning_effort") or eff or "minimal")
            p_think = int(payload.get("max_thinking_tokens") if payload.get("max_thinking_tokens") is not None else req_think_cap)
            _, tc_cap, tot_bud, m_ans = _resolve_budgets(p_max, p_eff, p_think, 0)
            r = manager.generate(
                p_msgs,
                model=base_model_solo,
                max_new_tokens=tot_bud,
                reasoning_effort=p_eff,
                temperature=float(payload.get("temperature", 0.0)),
                top_p=float(payload.get("top_p", 1.0)),
                top_k=int(payload.get("top_k", 0)),
                min_p=float(payload.get("min_p", 0.0)),
                repeat_penalty=float(repeat_penalty),
                presence_penalty=float(presence_penalty),
                max_thinking_tokens=tc_cap,
                min_answer_tokens=m_ans,
                seed=payload.get("seed", seed),
                tools=p_tools,
                force=force_gpu,
                allow_fast_fallback=allow_fast_fallback,
                track_cloud_savings=True,
                savings_mode=savings_mode,
            )
            last_res_box[0] = r
            st = r.get("stats") or {}
            p_toks = int(st.get("prompt_tokens", 0))
            c_toks = int(r.get("n_tokens", 0))
            tcs = r.get("tool_calls") or []
            ans = r.get("answer", "")
            thk = r.get("thinking", "")
            msg_obj: Dict[str, Any] = {
                "role": "assistant",
                "content": ans if ans else (None if tcs else ""),
            }
            if thk:
                msg_obj["reasoning_content"] = thk
            if tcs:
                msg_obj["tool_calls"] = tcs
            fr = "tool_calls" if tcs else ("stop" if st.get("finish_reason") == "stop" else "length")
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": base_model_solo,
                "choices": [{"index": 0, "message": msg_obj, "finish_reason": fr}],
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            }

        ws_exec = None
        ws_dir = None
        domain = "reasoning"
        if swarm_workspace:
            ws_dir = os.path.abspath(os.path.expanduser(str(swarm_workspace)))
            ws_exec = make_workspace_executor(ws_dir)
            domain = "workspace"

        runner = SmolSwarmRunner(
            domain=domain,
            model=base_model_solo,
            reasoning_effort=eff,
            max_thinking_tokens=req_think_cap if req_think_cap > 0 else 1024,
            max_tokens=max(256, int(max_toks or 2048)),
            smart_mode="off",
            task_timeout=float(swarm_timeout),
            max_rounds=max(1, int(swarm_max_rounds)),
            agents=build_agent_specs(n_agents=max(1, min(4, int(swarm_agents)))),
            exec_workspace_tool=ws_exec,
            chat_fn=_chat_fn,
            workdir=ws_dir,
        )
        sw = await asyncio.to_thread(runner.run, task_prompt)
        return sw, last_res_box[0]

    @app.post("/distill")
    async def distill(req: DistillRequest) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = []
        if req.system.strip():
            messages.append({"role": "system", "content": req.system.strip()})
        messages.append({"role": "user", "content": req.prompt})

        rag_meta: Optional[Dict[str, Any]] = None
        do_rag, min_score = _resolve_rag_mode(req.use_rag, req.model, req.rag_min_score)
        if do_rag:
            q_text = req.rag_query or req.prompt[:600]
            rag_res = await asyncio.to_thread(
                _retrieve_rag_context,
                q_text,
                top_k=req.rag_top_k,
                mode=req.rag_mode,
                max_chars=req.rag_max_chars,
                min_dense_score=min_score,
                auto_sync=req.rag_auto_sync,
            )
            if rag_res.get("used"):
                messages = _inject_rag_into_messages(messages, rag_res["context_block"])
            rag_meta = {k: v for k, v in rag_res.items() if k != "context_block"}

        eff, think_cap, total_budget, min_ans = _resolve_budgets(
            int(req.max_output_tokens),
            req.reasoning_effort,
            int(req.max_thinking_tokens),
            int(req.min_answer_tokens),
        )

        _this_dir = os.path.dirname(os.path.abspath(__file__))
        if _this_dir not in sys.path:
            sys.path.insert(0, _this_dir)
        from inkling_smart_engine import classify_smart_route

        req_smart_mode = (req.smart_mode or "").strip().lower()
        use_swarm = (
            is_swarm_inkling_model(req.model) or req_smart_mode == "swarm"
        )
        if use_swarm:
            prompt_parts: List[str] = []
            for m in messages[:-1]:
                mc = str(m.get("content") or "").strip()
                if mc:
                    prompt_parts.append(f"[{m.get('role', 'system').upper()}]\n{mc}")
            prompt_parts.append(req.prompt)
            sw_prompt = "\n\n".join(prompt_parts)
            sw, last_res = await _run_swarm_engine(
                task_prompt=sw_prompt,
                model=req.model,
                eff=eff,
                max_toks=int(req.max_output_tokens),
                req_think_cap=int(req.max_thinking_tokens),
                repeat_penalty=float(req.repeat_penalty),
                presence_penalty=0.0,
                force_gpu=req.force_gpu,
                allow_fast_fallback=req.allow_fast_fallback,
                savings_mode=req.savings_mode,
                swarm_agents=int(req.swarm_agents),
                swarm_max_rounds=int(req.swarm_max_rounds),
                swarm_timeout=float(req.swarm_timeout),
                swarm_workspace=req.swarm_workspace,
                seed=42,
            )
            stats = last_res.get("stats") or {}
            cleaned_answer = _trim_tail_repetition(sw.get("final_answer") or "")
            p_toks = int(sw.get("prompt_tokens", 0))
            c_toks = int(sw.get("completion_tokens", 0))
            out_payload: Dict[str, Any] = {
                "ok": True,
                "answer": cleaned_answer,
                "thinking": last_res.get("thinking", ""),
                "prompt_tokens": p_toks,
                "output_tokens": c_toks,
                "tok_s": last_res.get("tok_s", 0.0),
                "prefill_ms": last_res.get("prefill_ms", 0.0),
                "finish_reason": "length" if sw.get("timed_out") else "stop",
                "cloud_input_tokens_saved_est": p_toks,
                "cloud_output_tokens_saved_est": c_toks,
                "cloud_tokens_saved_est": p_toks + c_toks,
                "checkpoint": last_res.get("checkpoint"),
                "arch": last_res.get("arch"),
                "downshifted_from": last_res.get("downshifted_from"),
                "swarm": {
                    "agents": int(req.swarm_agents),
                    "domain": sw.get("domain"),
                    "completed": sw.get("completed", False),
                    "timed_out": sw.get("timed_out", False),
                    "rounds": sw.get("rounds", 0),
                    "total_turns": sw.get("total_turns", 0),
                    "tool_calls_total": sw.get("tool_calls_total", 0),
                    "board_messages": len(sw.get("board_messages") or []),
                    "wall_sec": sw.get("wall_sec", 0.0),
                },
            }
            if rag_meta is not None:
                out_payload["rag"] = rag_meta
            return out_payload

        sys_lower = req.system.lower()
        is_strict_format = any(
            tok in sys_lower
            for tok in ("return only", "output only", "valid json", "unified diff", "target_slice")
        )
        auto_distill_candidate = (
            req_smart_mode == ""
            and req.savings_mode == "draft"
            and (not is_strict_format)
            and is_default_inkling_model(req.model)
            and len(req.prompt) <= 2400
        )
        default_route_guess = classify_smart_route(req.prompt) if auto_distill_candidate else "chat"
        use_smart = (
            req_smart_mode != "off"
            and (
                is_smart_inkling_model(req.model)
                or req_smart_mode in ("auto", "code", "math", "reasoning", "tir")
                or (auto_distill_candidate and default_route_guess != "chat")
            )
        )
        if use_smart:
            smart_answer, adapter, last_res, smart_trace = await _run_smart_engine(
                user_prompt=req.prompt,
                prefix_msgs=messages[:-1],
                model=req.model,
                req_smart_mode=req_smart_mode,
                eff=eff,
                max_toks=int(req.max_output_tokens),
                req_think_cap=int(req.max_thinking_tokens),
                repeat_penalty=float(req.repeat_penalty),
                force_gpu=req.force_gpu,
                allow_fast_fallback=req.allow_fast_fallback,
                savings_mode=req.savings_mode,
                seed=42,
            )
            stats = last_res.get("stats") or {}
            spec = stats.get("speculative") or {}
            cleaned_answer = _trim_tail_repetition(smart_answer)
            out_payload: Dict[str, Any] = {
                "ok": True,
                "answer": cleaned_answer,
                "thinking": last_res.get("thinking", ""),
                "prompt_tokens": adapter.prompt_tokens,
                "output_tokens": adapter.completion_tokens,
                "tok_s": last_res.get("tok_s", 0.0),
                "prefill_ms": last_res.get("prefill_ms", 0.0),
                "finish_reason": stats.get("finish_reason", "stop"),
                "spec_avg_tokens_per_verify": spec.get("avg_tokens_per_verify", 0.0),
                "cloud_input_tokens_saved_est": adapter.cloud_in_saved,
                "cloud_output_tokens_saved_est": adapter.cloud_out_saved,
                "cloud_tokens_saved_est": adapter.cloud_total_saved,
                "checkpoint": last_res.get("checkpoint"),
                "arch": last_res.get("arch"),
                "downshifted_from": last_res.get("downshifted_from"),
                "smart": smart_trace,
            }
            if rag_meta is not None:
                out_payload["rag"] = rag_meta
            return out_payload

        try:
            res = await asyncio.to_thread(
                manager.generate,
                messages,
                model=req.model,
                max_new_tokens=total_budget,
                reasoning_effort=eff,
                temperature=req.temperature,
                repeat_penalty=float(req.repeat_penalty),
                max_thinking_tokens=think_cap,
                min_answer_tokens=min_ans,
                force=req.force_gpu,
                allow_fast_fallback=req.allow_fast_fallback,
                track_cloud_savings=True,
                savings_mode=req.savings_mode,
            )
        except RuntimeError as exc:
            code = 503 if "GPU_BUSY" in str(exc) else 500
            raise HTTPException(status_code=code, detail=str(exc))

        stats = res.get("stats") or {}
        spec = stats.get("speculative") or {}
        cleaned_answer = _trim_tail_repetition(res["answer"])
        out_payload: Dict[str, Any] = {
            "ok": True,
            "answer": cleaned_answer,
            "thinking": res.get("thinking", ""),
            "prompt_tokens": int(stats.get("prompt_tokens", 0)),
            "output_tokens": int(res["n_tokens"]),
            "tok_s": res["tok_s"],
            "prefill_ms": res["prefill_ms"],
            "finish_reason": stats.get("finish_reason", "stop"),
            "spec_avg_tokens_per_verify": spec.get("avg_tokens_per_verify", 0.0),
            "cloud_input_tokens_saved_est": res.get("cloud_input_tokens_saved_est", 0),
            "cloud_output_tokens_saved_est": res.get("cloud_output_tokens_saved_est", 0),
            "cloud_tokens_saved_est": res.get("cloud_tokens_saved_est", 0),
            "checkpoint": res.get("checkpoint"),
            "arch": res.get("arch"),
            "downshifted_from": res.get("downshifted_from"),
        }
        if rag_meta is not None:
            out_payload["rag"] = rag_meta
        return out_payload

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        msgs = _normalize_messages(req.messages)
        if not msgs:
            raise HTTPException(status_code=400, detail="messages must be non-empty")

        rag_meta: Optional[Dict[str, Any]] = None
        do_rag, min_score = _resolve_rag_mode(req.use_rag, req.model, req.rag_min_score)
        if do_rag:
            # Anchor RAG query to the initial user task message during multi-turn tool sessions
            # so the system prompt stays byte-identical across tool turns (enabling KV prefix reuse!).
            has_tool_turns = any(m["role"] == "tool" or m.get("tool_calls") for m in msgs)
            if has_tool_turns:
                q_src = next((m["content"] for m in msgs if m["role"] == "user" and str(m["content"]).strip()), "")
            else:
                q_src = next((m["content"] for m in reversed(msgs) if m["role"] == "user" and str(m["content"]).strip()), "")
            q_text = req.rag_query or str(q_src)[:800]
            if len(q_text.strip()) >= 8:
                rag_res = await asyncio.to_thread(
                    _retrieve_rag_context,
                    q_text,
                    top_k=req.rag_top_k,
                    mode=req.rag_mode,
                    source_types=req.rag_source_types,
                    conversation_id=req.rag_conversation_id,
                    date_from=req.rag_date_from,
                    date_to=req.rag_date_to,
                    max_chars=req.rag_max_chars,
                    min_dense_score=min_score,
                    auto_sync=req.rag_auto_sync,
                )
                if rag_res.get("used"):
                    msgs = _inject_rag_into_messages(msgs, rag_res["context_block"])
                rag_meta = {k: v for k, v in rag_res.items() if k != "context_block"}

        max_toks = req.max_completion_tokens or req.max_tokens or 4096
        eff, think_cap, total_budget, min_ans = _resolve_budgets(
            int(max_toks),
            req.reasoning_effort,
            int(req.max_thinking_tokens),
            int(req.min_answer_tokens),
        )
        stop_list: Optional[List[str]] = None
        if isinstance(req.stop, str) and req.stop:
            stop_list = [req.stop]
        elif isinstance(req.stop, list):
            stop_list = [str(s) for s in req.stop if isinstance(s, str) and s]

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        _this_dir = os.path.dirname(os.path.abspath(__file__))
        if _this_dir not in sys.path:
            sys.path.insert(0, _this_dir)
        from inkling_smart_engine import classify_smart_route

        has_user_msg = any(m.get("role") == "user" for m in msgs)
        last_user_idx = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "user"), len(msgs) - 1) if msgs else 0
        prefix_msgs = msgs[:last_user_idx]
        user_prompt = str(msgs[last_user_idx].get("content") or "") if msgs else ""
        req_smart_mode = (req.smart_mode or "").strip().lower()
        use_swarm = (
            (not req.tools)
            and (getattr(req, "response_format", None) is None)
            and (req_smart_mode != "off")
            and (is_swarm_inkling_model(req.model) or req_smart_mode == "swarm")
        )
        if use_swarm:
            if len(msgs) == 1:
                sw_prompt = str(msgs[0].get("content") or "")
            else:
                sw_parts = []
                for m in msgs:
                    mc = str(m.get("content") or "").strip()
                    if mc:
                        sw_parts.append(f"[{m.get('role', 'user').upper()}]\n{mc}")
                sw_prompt = "\n\n".join(sw_parts)
            sw, last_res = await _run_swarm_engine(
                task_prompt=sw_prompt,
                model=req.model,
                eff=eff,
                max_toks=int(max_toks),
                req_think_cap=int(req.max_thinking_tokens),
                repeat_penalty=float(req.repeat_penalty),
                presence_penalty=float(req.presence_penalty),
                force_gpu=req.force_gpu,
                allow_fast_fallback=req.allow_fast_fallback,
                savings_mode="chat_offload",
                swarm_agents=int(req.swarm_agents),
                swarm_max_rounds=int(req.swarm_max_rounds),
                swarm_timeout=float(req.swarm_timeout),
                swarm_workspace=req.swarm_workspace,
                seed=req.seed,
            )
            sw_answer = sw.get("final_answer") or ""
            p_toks = int(sw.get("prompt_tokens", 0))
            c_toks = int(sw.get("completion_tokens", 0))
            fr = "length" if sw.get("timed_out") else "stop"
            swarm_meta = {
                "agents": int(req.swarm_agents),
                "domain": sw.get("domain"),
                "completed": sw.get("completed", False),
                "timed_out": sw.get("timed_out", False),
                "rounds": sw.get("rounds", 0),
                "total_turns": sw.get("total_turns", 0),
                "tool_calls_total": sw.get("tool_calls_total", 0),
                "board_messages": len(sw.get("board_messages") or []),
                "wall_sec": sw.get("wall_sec", 0.0),
            }
            if req.stream:
                async def _swarm_sse():
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': sw_answer}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': fr}], 'usage': {'prompt_tokens': p_toks, 'completion_tokens': c_toks, 'total_tokens': p_toks + c_toks}}, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    _swarm_sse(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            pq_meta: Dict[str, Any] = {
                "checkpoint": last_res.get("checkpoint"),
                "arch": last_res.get("arch"),
                "downshifted_from": last_res.get("downshifted_from"),
                "tok_s": last_res.get("tok_s"),
                "prefill_ms": last_res.get("prefill_ms"),
                "swarm": swarm_meta,
            }
            if rag_meta is not None:
                pq_meta["rag"] = rag_meta

            return {
                "id": comp_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": sw_answer}, "finish_reason": fr}],
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
                "prime_quant": pq_meta,
            }

        default_route_guess = (
            classify_smart_route(user_prompt)
            if (has_user_msg and is_default_inkling_model(req.model) and len(user_prompt) <= 2400)
            else "chat"
        )
        use_smart = (
            (not req.tools)
            and (getattr(req, "response_format", None) is None)
            and (req_smart_mode != "off")
            and (
                is_smart_inkling_model(req.model)
                or req_smart_mode in ("auto", "code", "math", "reasoning", "tir")
                or (is_default_inkling_model(req.model) and default_route_guess != "chat")
            )
        )
        if use_smart:
            smart_answer, adapter, last_res, smart_trace = await _run_smart_engine(
                user_prompt=user_prompt,
                prefix_msgs=prefix_msgs,
                model=req.model,
                req_smart_mode=req_smart_mode,
                eff=eff,
                max_toks=int(max_toks),
                req_think_cap=int(req.max_thinking_tokens),
                repeat_penalty=float(req.repeat_penalty),
                force_gpu=req.force_gpu,
                allow_fast_fallback=req.allow_fast_fallback,
                savings_mode="chat_offload",
                seed=req.seed if req.seed is not None else 42,
                top_k=req.top_k,
                min_p=req.min_p,
                presence_penalty=req.presence_penalty,
                stop_list=stop_list,
            )

            if req.stream:
                async def _smart_sse():
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': smart_answer}, 'finish_reason': None}]}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'id': comp_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': adapter.prompt_tokens, 'completion_tokens': adapter.completion_tokens, 'total_tokens': adapter.prompt_tokens + adapter.completion_tokens}}, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(
                    _smart_sse(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

            pq_meta: Dict[str, Any] = {
                "checkpoint": last_res.get("checkpoint"),
                "arch": last_res.get("arch"),
                "downshifted_from": last_res.get("downshifted_from"),
                "tok_s": last_res.get("tok_s"),
                "prefill_ms": last_res.get("prefill_ms"),
                "smart": smart_trace,
            }
            if rag_meta is not None:
                pq_meta["rag"] = rag_meta

            return {
                "id": comp_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": smart_answer}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": adapter.prompt_tokens,
                    "completion_tokens": adapter.completion_tokens,
                    "total_tokens": adapter.prompt_tokens + adapter.completion_tokens,
                },
                "prime_quant": pq_meta,
            }

        if req.stream:
            loop = asyncio.get_running_loop()
            q_events: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            def _on_delta(ch: str, txt: str) -> None:
                loop.call_soon_threadsafe(q_events.put_nowait, ("delta", (ch, txt)))

            def _run_stream_job() -> None:
                try:
                    r = manager.generate(
                        msgs,
                        model=req.model,
                        max_new_tokens=total_budget,
                        reasoning_effort=eff,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        top_k=req.top_k,
                        min_p=req.min_p,
                        repeat_penalty=float(req.repeat_penalty),
                        presence_penalty=req.presence_penalty,
                        max_thinking_tokens=think_cap,
                        min_answer_tokens=min_ans,
                        seed=req.seed,
                        tools=req.tools,
                        stop=stop_list,
                        on_delta=_on_delta,
                        force=req.force_gpu,
                        allow_fast_fallback=req.allow_fast_fallback,
                        track_cloud_savings=True,
                        savings_mode="chat_offload",
                    )
                    loop.call_soon_threadsafe(q_events.put_nowait, ("done", r))
                except Exception as exc:
                    loop.call_soon_threadsafe(q_events.put_nowait, ("error", exc))

            threading.Thread(target=_run_stream_job, daemon=True).start()

            async def _sse_gen():
                role_sent = False
                streamed_content = False
                head_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(head_chunk, ensure_ascii=False)}\n\n"
                role_sent = True

                while True:
                    ev_kind, payload = await q_events.get()
                    if ev_kind == "delta":
                        ch, txt = payload
                        if not txt:
                            continue
                        if ch == "reasoning":
                            if not req.include_reasoning:
                                continue
                            delta_obj = {"reasoning_content": txt}
                        elif ch == "tool_progress":
                            delta_obj = {"tool_progress": txt}
                        else:
                            streamed_content = True
                            delta_obj = {"content": txt}
                        chunk = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    elif ev_kind == "error":
                        err_chunk = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {"content": f"\n[Inkling Server Error: {payload}]"}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    elif ev_kind == "done":
                        res = payload
                        stats = res.get("stats") or {}
                        p_toks = int(stats.get("prompt_tokens", 0))
                        c_toks = int(res["n_tokens"])
                        tool_calls = res.get("tool_calls") or []
                        content = res.get("answer", "")
                        if tool_calls:
                            tc_deltas = [
                                {
                                    "index": idx,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {
                                        "name": tc["function"]["name"],
                                        "arguments": tc["function"]["arguments"],
                                    },
                                }
                                for idx, tc in enumerate(tool_calls)
                            ]
                            tc_chunk = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {"tool_calls": tc_deltas}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"
                            finish_reason = "tool_calls"
                        else:
                            if not streamed_content and content:
                                fb_chunk = {
                                    "id": comp_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req.model,
                                    "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(fb_chunk, ensure_ascii=False)}\n\n"
                            finish_reason = "stop" if stats.get("finish_reason") == "stop" else "length"

                        end_chunk = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": p_toks,
                                "completion_tokens": c_toks,
                                "total_tokens": p_toks + c_toks,
                            },
                        }
                        yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

            return StreamingResponse(
                _sse_gen(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            res = await asyncio.to_thread(
                manager.generate,
                msgs,
                model=req.model,
                max_new_tokens=total_budget,
                reasoning_effort=eff,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                min_p=req.min_p,
                repeat_penalty=float(req.repeat_penalty),
                presence_penalty=req.presence_penalty,
                max_thinking_tokens=think_cap,
                min_answer_tokens=min_ans,
                seed=req.seed,
                tools=req.tools,
                stop=stop_list,
                force=req.force_gpu,
                allow_fast_fallback=req.allow_fast_fallback,
                track_cloud_savings=True,
                savings_mode="chat_offload",
            )
        except RuntimeError as exc:
            code = 503 if "GPU_BUSY" in str(exc) else 500
            raise HTTPException(status_code=code, detail=str(exc))

        stats = res.get("stats") or {}
        p_toks = int(stats.get("prompt_tokens", 0))
        c_toks = int(res["n_tokens"])
        tool_calls = res.get("tool_calls") or []
        content = res.get("answer", "")
        if tool_calls:
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop" if stats.get("finish_reason") == "stop" else "length"

        msg_obj: Dict[str, Any] = {"role": "assistant", "content": content if content else (None if tool_calls else "")}
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls
        if req.include_reasoning and res.get("thinking"):
            msg_obj["reasoning_content"] = res["thinking"]

        pq_meta: Dict[str, Any] = {
            "checkpoint": res.get("checkpoint"),
            "arch": res.get("arch"),
            "downshifted_from": res.get("downshifted_from"),
            "tok_s": res["tok_s"],
            "prefill_ms": res["prefill_ms"],
            "speculative": stats.get("speculative"),
        }
        if rag_meta is not None:
            pq_meta["rag"] = rag_meta

        return {
            "id": comp_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
            },
            "prime_quant": pq_meta,
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="PRIME-Quant Inkling-2-Mini Local Daemon + OpenAI Server")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-arch", type=str, default="auto", help=argparse.SUPPRESS)
    ap.add_argument("--fd-in", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--fd-out", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--host", type=str, default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--src-model", type=str, default=DEFAULT_SRC_MODEL)
    ap.add_argument("--nanbeige-dir", type=str, default=NANBEIGE43_DIR)
    ap.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--idle-unload-sec", type=int, default=DEFAULT_IDLE_UNLOAD_SEC)
    ap.add_argument("--external-vram-guard-mb", type=int, default=DEFAULT_EXTERNAL_VRAM_GUARD_MB)
    ap.add_argument("--max-cache-len", type=int, default=8192)
    ap.add_argument("--vault-mode", type=str, default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--vault-budget", type=int, default=3584)
    ap.add_argument("--kv-quant", type=str, default="int8", choices=["int8", "bf16"])
    ap.add_argument("--csa-topk-tiles", type=int, default=0, help="CSA2 cross-layer top-K 64-token tiles for follower global layers (0=disabled)")
    ap.add_argument(
        "--kv-stride",
        type=int,
        default=1,
        help="StrideKV periodic tile reuse stride for VAULT+CSA2 decode (1=every step, 2=reuse on odd steps; arXiv:2612.35527)",
    )
    ap.add_argument("--no-speculative", action="store_true")
    ap.add_argument("--no-hip-kernels", action="store_true")
    ap.add_argument(
        "--kan-bridge",
        type=str,
        default="/data/prime_quant_models/inkling2_kan_bridge_reasoning.pt",
        help="Path to trained FastKAN recurrence bridge checkpoint",
    )
    ap.add_argument("--kan-scale", type=float, default=0.75, help="FastKAN recurrence injection alpha scale (default 0.75)")
    ap.add_argument("--no-kan-bridge", action="store_true", help="Disable FastKAN recurrence bridge")
    ap.add_argument("--native-delta", type=str, default=None, help="Optional BF16 native parameter delta (.pt) to merge at worker startup")
    ap.add_argument("--native-delta-scale", type=float, default=1.0, help="Scale multiplier for --native-delta (default 1.0)")
    ap.add_argument("--eagle-drafter", type=str, default=None, help="Optional EAGLE-3 lossless draft head checkpoint (.pt)")
    args = ap.parse_args()

    if args.worker:
        _run_worker(args)
        return

    import uvicorn

    manager = GPUWorkerManager(
        src_model=args.src_model,
        default_checkpoint=args.checkpoint,
        idle_unload_sec=args.idle_unload_sec,
        external_vram_guard_mb=args.external_vram_guard_mb,
        max_cache_len=args.max_cache_len,
        vault_mode=args.vault_mode,
        vault_budget=args.vault_budget,
        kv_quant=args.kv_quant,
        csa_topk_tiles=args.csa_topk_tiles,
        kv_stride=args.kv_stride,
        no_speculative=args.no_speculative,
        no_hip_kernels=args.no_hip_kernels,
        kan_bridge=args.kan_bridge,
        kan_scale=args.kan_scale,
        no_kan_bridge=args.no_kan_bridge,
        native_delta=args.native_delta,
        native_delta_scale=args.native_delta_scale,
        eagle_drafter=args.eagle_drafter,
        nanbeige_dir=args.nanbeige_dir,
    )

    def _cleanup(*_a: Any) -> None:
        manager.shutdown()

    signal.signal(signal.SIGTERM, lambda *a: (_cleanup(), sys.exit(0)))
    signal.signal(signal.SIGINT, lambda *a: (_cleanup(), sys.exit(0)))

    app = create_app(manager)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        manager.shutdown()


if __name__ == "__main__":
    main()
