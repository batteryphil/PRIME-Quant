#!/usr/bin/env python3
"""
Standalone CLI & OpenAI-compatible HTTP server for batteryphil/Nanbeige4.3-3B-PRIME-VAULT.
Copyright (c) 2026 Philip Bartsch (@batteryphil).
Licensed under the Bartsch Personal-Free & 5% Commercial Profit-Share License v1.0 (see LICENSE).
"""
from __future__ import annotations

import os

# Must be set before importing torch so AMD RDNA4 (gfx1200) uses AOTriton SDPA cleanly.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DEFAULT_HF_REPO = "batteryphil/Nanbeige4.3-3B-PRIME-VAULT"
WEIGHTS_FILENAME = "nanbeige43_3b_p4_gptq.safetensors"
KAN_FILENAME = "nanbeige43_kan_bridge.pt"
MODEL_PUBLIC_NAME = "prime-vault/nanbeige4.3-3b"


def ensure_repo_files(local_dir: str, hf_repo: str, need_kan: bool) -> str:
    """Return directory containing runtime code, configs, and weights; auto-download from HF if missing."""
    required = [
        "config.json",
        "tokenizer.json",
        "modeling_nanbeige.py",
        "nanbeige_prime_runner.py",
        "nanbeige_kan_bridge.py",
        "nanbeige_hip_kernels.py",
        "nanbeige_spec_drafter.py",
        os.path.join("prime_quant", "__init__.py"),
        WEIGHTS_FILENAME,
    ]
    if need_kan:
        required.append(KAN_FILENAME)
    if all(os.path.exists(os.path.join(local_dir, f)) for f in required):
        return local_dir

    print(f"[setup] Downloading missing assets from https://huggingface.co/{hf_repo} ...", flush=True)
    snap_dir = snapshot_download(
        repo_id=hf_repo,
        allow_patterns=["*.json", "*.py", "*.model", "*.safetensors", "*.pt", "prime_quant/*.py"],
    )
    if snap_dir not in sys.path:
        sys.path.insert(0, snap_dir)
    return snap_dir


def load_runner(args: argparse.Namespace):
    model_dir = ensure_repo_files(HERE, args.hf_repo, need_kan=(args.kan_mode != "off"))
    from prime_quant import load_prime_safetensors
    from nanbeige_kan_bridge import NanbeigeKANRecurrenceBridge
    from nanbeige_prime_runner import NanbeigeFastRunner, fix_nanbeige_rotary_buffers

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.bfloat16)

    load_prime_safetensors(model, os.path.join(model_dir, WEIGHTS_FILENAME), device=args.device)
    fix_nanbeige_rotary_buffers(model, args.device)
    model.eval()

    kan_bridge = None
    kan_path = os.path.join(model_dir, KAN_FILENAME)
    if os.path.exists(kan_path):
        kan_bridge = NanbeigeKANRecurrenceBridge(
            hidden_size=int(cfg.hidden_size),
            bottleneck_rank=256,
            grid_size=8,
            num_loop_passes=int(getattr(cfg, "num_loops", 2)),
            dtype=torch.bfloat16,
        ).to(args.device).eval()
        kan_bridge.load_state_dict(
            torch.load(kan_path, map_location=args.device, weights_only=True), strict=False
        )

    runner = NanbeigeFastRunner(
        model=model,
        tokenizer=tokenizer,
        max_cache_len=args.max_cache_len,
        kv_quant=args.kv_quant,
        vault_budget=args.vault_budget,
        vault_recall=(args.vault_budget > 0),
        kan_bridge=kan_bridge,
        kan_alpha=args.kan_scale,
        use_hip_graph=(False if args.no_hip_graph else None),
        spec_mode=args.spec_mode,
        device=args.device,
        dtype=torch.bfloat16,
    )
    dt = time.time() - t0
    vram_mb = (torch.cuda.memory_allocated() / 1e6) if str(args.device).startswith("cuda") and torch.cuda.is_available() else 0.0
    print(
        f"[ready] loaded in {dt:.2f}s | allocated={vram_mb:.1f} MB | hip_graph={runner.use_hip_graph} | spec={args.spec_mode} | "
        f"kan={args.kan_mode} (scale={args.kan_scale}) | vault_budget={args.vault_budget} | kv_quant={args.kv_quant} | max_cache={args.max_cache_len}",
        file=sys.stderr,
        flush=True,
    )
    return runner


def format_prompt_ids(
    tokenizer,
    messages: List[Dict[str, Any]],
    enable_thinking: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
    device: str = "cuda",
) -> Tuple[torch.Tensor, Optional[str]]:
    query_hint = None
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                query_hint = content
            break

    kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "enable_thinking": bool(enable_thinking),
    }
    if tools:
        kwargs["tools"] = tools

    try:
        inp = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        kwargs.pop("tools", None)
        inp = tokenizer.apply_chat_template(messages, **kwargs)

    if not isinstance(inp, torch.Tensor):
        inp = inp["input_ids"]
    return inp.to(device), query_hint


def _effective_kan_flags(kan_mode: str, tools: Optional[List[Any]]) -> Tuple[bool, str]:
    mode = (kan_mode or "off").lower()
    if mode == "off" or (mode == "auto" and bool(tools)):
        return False, "off"
    if mode == "on":
        return True, "on"
    return False, "auto"


def _print_summary(stats: Dict[str, Any]) -> None:
    print(
        f"\n[stats] prefill={stats.get('prefill_ms', 0.0):.1f}ms | decode={stats.get('decode_tok_s', 0.0):.1f} tok/s | "
        f"prompt={stats.get('prompt_tokens', 0)} gen={stats.get('generated_tokens', 0)} vault_evictions={stats.get('evictions', 0)}",
        file=sys.stderr,
        flush=True,
    )


def run_single_prompt(args: argparse.Namespace, runner) -> None:
    messages: List[Dict[str, Any]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})

    inp, query_hint = format_prompt_ids(
        runner.tokenizer, messages, enable_thinking=bool(args.think), device=args.device
    )
    kan_prefill, kan_decode = _effective_kan_flags(args.kan_mode, tools=None)
    stats: Dict[str, Any] = {}
    for _, piece, s in runner.generate_stream(
        input_ids=inp,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        enable_thinking=bool(args.think),
        query_hint=query_hint,
        kan_decode_mode=kan_decode,
        kan_prefill_active=kan_prefill,
    ):
        stats = s
        print(piece, end="", flush=True)
    _print_summary(stats)


def run_interactive(args: argparse.Namespace, runner) -> None:
    state = {"think": bool(args.think), "kan": args.kan_mode, "spec": args.spec_mode}
    history: List[Dict[str, Any]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    print(
        "Nanbeige4.3-3B PRIME-VAULT Interactive Chat\n"
        "Commands: /think | /nothink | /kan auto|on|off | /spec auto|on|off | /reset | /stats | /quit",
        flush=True,
    )
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            runner.kv.reset()
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("[reset] conversation & KV cache cleared.")
            continue
        if line == "/stats":
            alloc_mb = (torch.cuda.memory_allocated() / 1e6) if str(args.device).startswith("cuda") and torch.cuda.is_available() else 0.0
            print(f"[stats] allocated={alloc_mb:.1f} MB | kv_len={runner.kv.cur_len} | evictions={runner.kv.evictions}")
            continue
        if line == "/think":
            state["think"] = True
            print("[mode] think=True")
            continue
        if line == "/nothink":
            state["think"] = False
            print("[mode] think=False")
            continue
        if line.startswith("/kan"):
            parts = line.split()
            if len(parts) >= 2 and parts[1] in ("auto", "on", "off"):
                state["kan"] = parts[1]
                print(f"[mode] kan={state['kan']}")
            else:
                print("[usage] /kan auto|on|off")
            continue
        if line.startswith("/spec"):
            parts = line.split()
            if len(parts) >= 2 and parts[1] in ("auto", "on", "off"):
                state["spec"] = parts[1]
                print(f"[mode] spec={state['spec']}")
            else:
                print("[usage] /spec auto|on|off")
            continue

        history.append({"role": "user", "content": line})
        inp, query_hint = format_prompt_ids(
            runner.tokenizer, history, enable_thinking=state["think"], device=args.device
        )
        kan_prefill, kan_decode = _effective_kan_flags(state["kan"], tools=None)
        print("Assistant> ", end="", flush=True)
        chunks: List[str] = []
        stats: Dict[str, Any] = {}
        for _, piece, s in runner.generate_stream(
            input_ids=inp,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            enable_thinking=state["think"],
            query_hint=query_hint,
            kan_decode_mode=kan_decode,
            kan_prefill_active=kan_prefill,
            spec_mode=state["spec"],
        ):
            chunks.append(piece)
            stats = s
            print(piece, end="", flush=True)
        reply = "".join(chunks)
        history.append({"role": "assistant", "content": reply})
        _print_summary(stats)


def serve(args: argparse.Namespace, runner) -> None:
    gpu_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *msg_args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": MODEL_PUBLIC_NAME})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": MODEL_PUBLIC_NAME, "object": "model", "owned_by": "batteryphil"}]},
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "invalid json"})
                return

            messages = req.get("messages") or []
            tools = req.get("tools")
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or args.max_new_tokens)
            temperature = float(req.get("temperature", args.temperature))
            top_p = float(req.get("top_p", args.top_p))
            top_k = int(req.get("top_k", args.top_k))
            stream = bool(req.get("stream", False))
            enable_thinking = bool(req.get("enable_thinking", args.think))
            kan_mode = str(req.get("kan_mode", args.kan_mode))
            spec_mode = str(req.get("spec_mode", args.spec_mode))

            inp, query_hint = format_prompt_ids(
                runner.tokenizer, messages, enable_thinking=enable_thinking, tools=tools, device=args.device
            )
            kan_prefill, kan_decode = _effective_kan_flags(kan_mode, tools=tools)
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last_stats: Dict[str, Any] = {}
                with gpu_lock:
                    for _, piece, s in runner.generate_stream(
                        input_ids=inp,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        enable_thinking=enable_thinking,
                        query_hint=query_hint,
                        kan_decode_mode=kan_decode,
                        kan_prefill_active=kan_prefill,
                        spec_mode=spec_mode,
                    ):
                        last_stats = s
                        if piece:
                            chunk = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": MODEL_PUBLIC_NAME,
                                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                finish_reason = "length" if last_stats.get("generated_tokens", 0) >= max_tokens else "stop"
                end_chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_PUBLIC_NAME,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            parts: List[str] = []
            last_stats = {}
            with gpu_lock:
                for _, piece, s in runner.generate_stream(
                    input_ids=inp,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    enable_thinking=enable_thinking,
                    query_hint=query_hint,
                    kan_decode_mode=kan_decode,
                    kan_prefill_active=kan_prefill,
                    spec_mode=spec_mode,
                ):
                    parts.append(piece)
                    last_stats = s

            gen_n = int(last_stats.get("generated_tokens", 0))
            prompt_n = int(last_stats.get("prompt_tokens", int(inp.shape[1])))
            finish_reason = "length" if gen_n >= max_tokens else "stop"
            self._send_json(
                200,
                {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": MODEL_PUBLIC_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(parts)},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": gen_n,
                        "total_tokens": prompt_n + gen_n,
                    },
                    "stats": {
                        "prefill_ms": round(float(last_stats.get("prefill_ms", 0.0)), 2),
                        "decode_tok_s": round(float(last_stats.get("decode_tok_s", 0.0)), 2),
                        "vault_evictions": int(last_stats.get("evictions", 0)),
                    },
                },
            )

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] OpenAI API listening on http://{args.host}:{args.port}/v1 (model={MODEL_PUBLIC_NAME})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nanbeige4.3-3B-PRIME-VAULT standalone CLI & OpenAI API runner")
    p.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help="Hugging Face repo id for auto-download")
    p.add_argument("-p", "--prompt", default=None, help="Single prompt to run and exit")
    p.add_argument("--interactive", action="store_true", help="Start interactive terminal chat (default)")
    p.add_argument("--serve", action="store_true", help="Start OpenAI-compatible HTTP server")
    p.add_argument("--host", default="127.0.0.1", help="HTTP server bind host")
    p.add_argument("--port", type=int, default=8080, help="HTTP server bind port")
    p.add_argument("--system", default=None, help="Optional system prompt")
    p.add_argument("--think", action="store_true", help="Enable <think> chain-of-thought reasoning")
    p.add_argument("--kan-mode", choices=["off", "auto", "on"], default="off", help="FastKAN bridge mode (default off = pure P4-GPTQ; on = reasoning/math CoT)")
    p.add_argument("--kan-scale", type=float, default=0.75, help="FastKAN bridge residual scale")
    p.add_argument("--spec-mode", choices=["auto", "on", "off"], default="auto", help="Lossless T=5 prompt-lookup speculative decoding (default auto)")
    p.add_argument("--no-hip-graph", action="store_true", help="Disable full-step RDNA4 HIP Graph capture")
    p.add_argument("--vault-budget", type=int, default=0, help="VAULT O(1) KV token budget (e.g. 2048 for 8K-32K+ context)")
    p.add_argument("--kv-quant", choices=["none", "int8"], default="none", help="KV cache precision")
    p.add_argument("--max-cache-len", type=int, default=4096, help="Max KV cache sequence capacity")
    p.add_argument("--max-new-tokens", type=int, default=1024, help="Max tokens to generate")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    p.add_argument("--top-p", type=float, default=0.95, help="Nucleus top-p when temperature > 0")
    p.add_argument("--top-k", type=int, default=0, help="Top-k cutoff when temperature > 0 (0 = disabled)")
    p.add_argument("--device", default="cuda", help="Target compute device")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runner = load_runner(args)
    if args.serve:
        serve(args, runner)
    elif args.prompt is not None:
        run_single_prompt(args, runner)
    else:
        run_interactive(args, runner)


if __name__ == "__main__":
    main()
