#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Run Anywhere CLI / Interactive Chat / Multimodal / OpenAI Server for Qwen4-35B-A3B PRIME-Quant
=================================================================================================
Supports NVIDIA CUDA, AMD ROCm, Apple Silicon MPS, and CPU (+ optional AVX-512/AVX2/NEON SIMD).

Examples:
  python run_qwen4.py --repo batteryphil/Qwen4-35B-A3B-Abliterated-PRIME-P2 --prompt "Write a C99 lock-free ring buffer."
  python run_qwen4.py --model-dir ./Qwen4-35B-A3B-Abliterated-PRIME-P2 --chat
  python run_qwen4.py --model-dir ./Qwen4-35B-A3B-Abliterated-PRIME-P4 --image photo.png --prompt "Describe what you see."
  python run_qwen4.py --repo batteryphil/Qwen4-35B-A3B-Abliterated-PRIME-P2 --serve 8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

# Enable fast ROCm experimental SDPA automatically when running on AMD ROCm
if "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL" not in os.environ:
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

import torch
from transformers import (
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
    Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration,
    TextIteratorStreamer,
)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from prime_qwen4_runtime import load_prime_qwen4_sharded, resolve_prime_device
from prime_qwen4_loop import install_qwen4_loop
from prime_qwen4_fast import PrimeQwen4GraphDecoder


def resolve_model_dir(model_dir: Optional[str], repo_id: Optional[str]) -> str:
    if model_dir:
        return os.path.abspath(model_dir)
    if os.path.exists(os.path.join(HERE, "prime_index.json")):
        return HERE
    if os.path.exists(os.path.join(os.getcwd(), "prime_index.json")):
        return os.getcwd()
    if repo_id:
        from huggingface_hub import snapshot_download

        print(f"[download] Fetching {repo_id} via HuggingFace Hub (cached automatically)...", flush=True)
        return snapshot_download(repo_id=repo_id)
    raise FileNotFoundError("Specify --model-dir or --repo (or run inside a downloaded PRIME-Quant folder).")


class ThinkingBudgetLogitsProcessor(LogitsProcessor):
    """Forces a minimum (and optional maximum) thinking token budget before </think>."""

    def __init__(
        self,
        prompt_len: int,
        think_end_id: int,
        eos_ids: List[int],
        min_thinking_tokens: int = 0,
        max_thinking_tokens: int = 0,
    ):
        self.prompt_len = int(prompt_len)
        self.think_end_id = int(think_end_id)
        self.eos_ids = [int(x) for x in eos_ids if x is not None]
        self.min_thinking_tokens = max(0, int(min_thinking_tokens))
        self.max_thinking_tokens = max(0, int(max_thinking_tokens))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] < self.prompt_len:
            return scores
        gen_part = input_ids[:, self.prompt_len :]
        # Once </think> has been emitted, let generation proceed unconstrained
        if bool((gen_part == self.think_end_id).any().item()):
            return scores
        n_thought = int(gen_part.shape[1])
        if self.min_thinking_tokens > 0 and n_thought < self.min_thinking_tokens:
            scores[:, self.think_end_id] = -float("inf")
            for eid in self.eos_ids:
                if 0 <= eid < scores.shape[-1]:
                    scores[:, eid] = -float("inf")
        elif self.max_thinking_tokens > 0 and n_thought >= self.max_thinking_tokens:
            scores.fill_(-float("inf"))
            scores[:, self.think_end_id] = 0.0
        return scores


def load_model_and_tokenizer(
    m_dir: str,
    device: str = "auto",
    dtype_str: str = "bfloat16",
    max_gpu_vram_gb: Optional[float] = None,
    cpu_simd: bool = False,
    active_experts: Optional[int] = None,
    qsa_budget: Optional[int] = None,
    max_context: Optional[int] = None,
    loops: int = 1,
    loop_cd_omega: float = 0.0,
    loop_adapter: Optional[str] = None,
    use_graph: bool = True,
    kv_cache: str = "p4",
):
    t0 = time.time()
    dt = torch.float16 if dtype_str == "float16" else torch.bfloat16
    dev = resolve_prime_device(device)
    print(f"[init] Loading Qwen4-35B-A3B PRIME-Quant from {m_dir} (backend={dev}, dtype={dtype_str}, cpu_simd={cpu_simd})...", flush=True)

    cfg = Qwen4MoeConfig.from_pretrained(m_dir)
    if active_experts is not None and int(active_experts) > 0:
        cfg.text_config.num_experts_per_tok = int(active_experts)
    if qsa_budget is not None and int(qsa_budget) > 0:
        cfg.text_config.indexer_budget = int(qsa_budget)
    if max_context is not None and int(max_context) > 0:
        cfg.text_config.max_position_embeddings = int(max_context)

    tok = AutoTokenizer.from_pretrained(m_dir)
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration(cfg)
    stats = load_prime_qwen4_sharded(
        model, m_dir, device=dev, compute_dtype=dt, max_gpu_vram_gb=max_gpu_vram_gb, cpu_simd=cpu_simd
    )
    eff_loops = int(loops)
    if eff_loops > 1:
        has_local = os.path.isfile(os.path.join(m_dir, "loop_adapter", "loop_adapter_mlx.safetensors"))
        if has_local or loop_adapter:
            install_qwen4_loop(model, m_dir, loop_adapter, num_passes=eff_loops, loop_cd_omega=loop_cd_omega)
        else:
            eff_loops = 1

    graph_dec = None
    if use_graph and PrimeQwen4GraphDecoder.can_use(model, stats):
        try:
            graph_dec = PrimeQwen4GraphDecoder(model, num_passes=eff_loops, loop_cd_omega=loop_cd_omega, kv_cache=kv_cache)
            graph_dec.ensure_captured()
        except Exception as exc:
            print(f"[graph-fallback] {exc}", file=sys.stderr, flush=True)
            graph_dec = None
    model._prime_graph_decoder = graph_dec

    print(
        f"[ready] Loaded in {time.time() - t0:.2f}s | backend={stats['device']} | "
        f"GPU layers={stats['gpu_layers']}/{stats['gpu_layers'] + stats['cpu_layers']} | "
        f"VRAM={stats['resident_gpu_mb'] / 1000:.2f} GB | CPU RAM (incl. PLE)={stats['resident_cpu_mb'] / 1000:.2f} GB | "
        f"top_k={cfg.text_config.num_experts_per_tok}/{cfg.text_config.num_experts} | "
        f"loops={eff_loops} (loop_cd={loop_cd_omega}) | "
        f"qsa_budget={getattr(cfg.text_config, 'indexer_budget', 'n/a')} | "
        f"kv_cache={kv_cache if graph_dec is not None else 'bf16'} | "
        f"graph={'HIP/CUDA-Graph' if graph_dec is not None else 'eager'}",
        flush=True,
    )
    return model, tok, cfg, stats


def build_inputs(model_dir: str, tok, messages: List[Dict[str, Any]], image_path: Optional[str], reasoning_effort: str) -> Tuple[Dict[str, torch.Tensor], int]:
    if image_path:
        from PIL import Image
        from transformers import AutoImageProcessor

        img_proc = AutoImageProcessor.from_pretrained(model_dir)
        img = Image.open(image_path).convert("RGB")
        img_out = img_proc(images=[img], return_tensors="pt")
        n_img_toks = int(img_out["image_grid_thw"][0].prod().item()) // (int(img_proc.merge_size) ** 2)
        msgs = list(messages)
        if msgs and msgs[-1]["role"] == "user" and isinstance(msgs[-1]["content"], str):
            msgs[-1] = {
                "role": "user",
                "content": [{"type": "image", "image": img}, {"type": "text", "text": msgs[-1]["content"]}],
            }
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=(reasoning_effort != "off"), reasoning_effort=reasoning_effort,
        )
        text = text.replace("<|image_pad|>", "<|image_pad|>" * n_img_toks, 1)
        ids = tok.encode(text, add_special_tokens=False)
        t_ids = torch.tensor([ids], dtype=torch.long)
        img_id = tok.convert_tokens_to_ids("<|image_pad|>")
        mm_types = (t_ids == img_id).to(torch.long) if isinstance(img_id, int) and img_id >= 0 else torch.zeros_like(t_ids)
        return {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids), "mm_token_type_ids": mm_types, **img_out}, len(ids)

    prompt_text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=(reasoning_effort != "off"), reasoning_effort=reasoning_effort,
    )
    ids = tok.encode(prompt_text, add_special_tokens=False)
    t_ids = torch.tensor([ids], dtype=torch.long)
    return {"input_ids": t_ids, "attention_mask": torch.ones_like(t_ids)}, len(ids)


def generate_response(
    model, tok, model_dir: str, messages: List[Dict[str, Any]],
    max_new_tokens: int = 8192, temperature: float = 0.6, top_p: float = 0.95,
    reasoning_effort: str = "off", image_path: Optional[str] = None, stream: bool = True,
    min_thinking_tokens: int = 0, max_thinking_tokens: int = 0,
) -> Tuple[str, float, int]:
    min_think = max(0, int(min_thinking_tokens or 0))
    max_think = max(0, int(max_thinking_tokens or 0))
    if min_think > 0 and reasoning_effort == "off":
        print(f"[thinking-budget] Promoting reasoning_effort 'off' -> 'xhigh' for min_thinking_tokens={min_think}", file=sys.stderr, flush=True)
        reasoning_effort = "xhigh"

    inputs, prompt_len = build_inputs(model_dir, tok, messages, image_path, reasoning_effort)
    exec_dev = model.model.language_model.embed_tokens.q_pack.device
    inputs = {k: (v.to(exec_dev) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

    effective_max_new = max(int(max_new_tokens), min_think + 2048) if min_think > 0 else int(max_new_tokens)
    gen_kwargs: Dict[str, Any] = {
        **inputs,
        "max_new_tokens": effective_max_new,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    eos_ids = sorted({
        int(x)
        for x in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
        if isinstance(x, int) and x >= 0
    })
    think_lp = None
    if reasoning_effort != "off" and (min_think > 0 or max_think > 0):
        think_end_toks = tok.encode("</think>", add_special_tokens=False)
        think_end_id = int(think_end_toks[0]) if think_end_toks else 248069
        think_lp = ThinkingBudgetLogitsProcessor(
            prompt_len=prompt_len,
            think_end_id=think_end_id,
            eos_ids=eos_ids,
            min_thinking_tokens=min_think,
            max_thinking_tokens=max_think,
        )
        gen_kwargs["logits_processor"] = LogitsProcessorList([think_lp])

    gdec: Optional[PrimeQwen4GraphDecoder] = getattr(model, "_prime_graph_decoder", None)
    if gdec is not None and prompt_len < gdec.max_seq_len:
        eos_set = set(eos_ids)
        t0 = time.time()
        logits, _ = gdec.prefill(inputs)
        history_ids = inputs["input_ids"]
        gen_list: List[int] = []
        pending_ids: List[int] = []
        for _ in range(effective_max_new):
            sc = logits[:, -1, :].float()
            if think_lp is not None:
                sc = think_lp(history_ids, sc)
            if temperature <= 0.0:
                nxt = int(torch.argmax(sc, dim=-1).item())
            else:
                probs = torch.softmax(sc / float(temperature), dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sp, si = torch.sort(probs, descending=True, dim=-1)
                    keep = (torch.cumsum(sp, dim=-1) - sp) <= float(top_p)
                    keep[:, 0] = True
                    sp = sp.masked_fill(~keep, 0.0)
                    sp = sp / sp.sum(dim=-1, keepdim=True)
                    nxt = int(si[0, int(torch.multinomial(sp[0], 1).item())].item())
                else:
                    nxt = int(torch.multinomial(probs[0], 1).item())
            if nxt in eos_set:
                break
            gen_list.append(nxt)
            if think_lp is not None:
                history_ids = torch.cat(
                    [history_ids, torch.tensor([[nxt]], device=history_ids.device, dtype=torch.long)], dim=1
                )
            if stream:
                pending_ids.append(nxt)
                piece = tok.decode(pending_ids, skip_special_tokens=True)
                if "\ufffd" not in piece:
                    if piece:
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                    pending_ids.clear()
            if gdec.cur_pos >= gdec.max_seq_len:
                break
            logits = gdec.step(nxt)
        if stream:
            if pending_ids:
                piece = tok.decode(pending_ids, skip_special_tokens=True)
                if piece:
                    sys.stdout.write(piece)
            sys.stdout.write("\n")
            sys.stdout.flush()
        txt = tok.decode(gen_list, skip_special_tokens=True)
        dt = max(time.time() - t0, 1e-6)
        return txt, len(gen_list) / dt, len(gen_list)

    t0 = time.time()
    if stream:
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        th = threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
        th.start()
        chunks = []
        for piece in streamer:
            sys.stdout.write(piece)
            sys.stdout.flush()
            chunks.append(piece)
        th.join()
        sys.stdout.write("\n")
        txt = "".join(chunks)
        n_gen = len(tok.encode(txt, add_special_tokens=False))
    else:
        with torch.no_grad():
            out_ids = model.generate(**gen_kwargs)
        gen_ids = out_ids[0, prompt_len:]
        n_gen = int(gen_ids.numel())
        txt = tok.decode(gen_ids, skip_special_tokens=True)
    dt = max(time.time() - t0, 1e-6)
    return txt, n_gen / dt, n_gen


def serve_openai_api(
    model, tok, model_dir: str, port: int, model_name: str, default_effort: str,
    default_min_think: int = 0, default_max_think: int = 0, default_max_tokens: int = 8192,
) -> None:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model"}]})
            elif self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            ln = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(ln).decode("utf-8"))
            msgs = req.get("messages", [])
            max_t = int(req.get("max_tokens", default_max_tokens))
            temp = float(req.get("temperature", 0.6))
            top_p = float(req.get("top_p", 0.95))
            effort = str(req.get("reasoning_effort", default_effort))
            min_think = int(req.get("min_thinking_tokens", default_min_think))
            max_think = int(req.get("max_thinking_tokens", default_max_think))
            with lock:
                txt, tok_s, n_gen = generate_response(
                    model, tok, model_dir, msgs, max_new_tokens=max_t, temperature=temp,
                    top_p=top_p, reasoning_effort=effort, stream=False,
                    min_thinking_tokens=min_think, max_thinking_tokens=max_think,
                )
            self._send_json(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": n_gen, "tok_s": round(tok_s, 2)},
            })

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[serve] OpenAI API listening on http://127.0.0.1:{port}/v1/chat/completions (model={model_name})", flush=True)
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Portable Run-Anywhere Qwen4-35B-A3B PRIME-Quant Runner")
    ap.add_argument("--model-dir", type=str, default=None, help="Local model directory containing prime_index.json")
    ap.add_argument("--repo", type=str, default=None, help="HuggingFace repo ID (e.g. batteryphil/Qwen4-35B-A3B-Abliterated-PRIME-P2)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--max-gpu-vram-gb", type=float, default=None)
    ap.add_argument("--cpu-simd", action="store_true", help="JIT-compile bundled prime_simd_cpu.h (AVX-512/AVX2/NEON) for fast CPU decode")
    ap.add_argument("--no-graph", action="store_true", help="Disable single-replay HIPGraph / CUDAGraph decode")
    ap.add_argument("--kv-cache", type=str, default="p4", choices=["p4", "bf16"], help="QSA KV cache precision for HIP/CUDA-Graph decode (p4=PRIME-P4 4-bit G32 ~3.56x smaller, bf16=full precision)")
    ap.add_argument("--active-experts", "--top-k", dest="active_experts", type=int, default=16, help="Number of active routed experts per token (Qwen4 default is 8; 16 activates ~5.4B params/tok)")
    ap.add_argument("--loops", type=int, default=1, choices=[1, 2, 3], help="Pure-recurrence middle-layer L12..27 passes (1=default fast+highest accuracy, 2=balanced, 3=deepest recurrence via Looped-Qwen4)")
    ap.add_argument("--loop-cd-omega", type=float, default=0.0, help="Optional LoopCD-Hidden contrastive depth boost (e.g. 0.15 with --loops 3)")
    ap.add_argument("--loop-adapter", type=str, default=None, help="Optional path or HF repo ID for Looped-Qwen4 adapter")
    ap.add_argument("--qsa-budget", type=int, default=4096, help="QSA sparse attention KV window budget in tokens (stock default: 2048; increase e.g. 4096/8192/16384 for longer active recall)")
    ap.add_argument("--max-context", type=int, default=None, help="Optional override for max_position_embeddings (native Qwen4 default is 1,048,576)")
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--image", type=str, default=None, help="Optional image file path for multimodal vision-language prompt")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--serve", type=int, default=None, help="Run OpenAI-compatible HTTP server on PORT")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--min-thinking-tokens", type=int, default=0, help="Minimum thinking tokens before </think> is allowed (e.g. 25000 for deep budget-forced reasoning; auto-enables xhigh thinking)")
    ap.add_argument("--max-thinking-tokens", type=int, default=0, help="Optional cap on thinking tokens before forcing </think>")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--reasoning-effort", type=str, default="off", choices=["off", "low", "high", "xhigh"])
    args = ap.parse_args()

    m_dir = resolve_model_dir(args.model_dir, args.repo)
    model, tok, _cfg, _stats = load_model_and_tokenizer(
        m_dir, device=args.device, dtype_str=args.dtype, max_gpu_vram_gb=args.max_gpu_vram_gb,
        cpu_simd=args.cpu_simd, active_experts=args.active_experts, qsa_budget=args.qsa_budget,
        max_context=args.max_context, loops=args.loops, loop_cd_omega=args.loop_cd_omega,
        loop_adapter=args.loop_adapter, use_graph=(not args.no_graph), kv_cache=args.kv_cache,
    )

    if args.serve is not None:
        serve_openai_api(
            model, tok, m_dir, args.serve, args.repo or os.path.basename(m_dir), args.reasoning_effort,
            default_min_think=args.min_thinking_tokens, default_max_think=args.max_thinking_tokens,
            default_max_tokens=args.max_tokens,
        )
        return

    if args.prompt is not None:
        _, tps, ng = generate_response(
            model, tok, m_dir, [{"role": "user", "content": args.prompt}],
            max_new_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
            reasoning_effort=args.reasoning_effort, image_path=args.image, stream=True,
            min_thinking_tokens=args.min_thinking_tokens, max_thinking_tokens=args.max_thinking_tokens,
        )
        print(f"[stats] {ng} tokens in {ng / max(tps, 1e-6):.2f}s ({tps:.2f} tok/s)", flush=True)
        return

    # Interactive chat loop
    history: List[Dict[str, Any]] = []
    print("Interactive Qwen4-35B PRIME-Quant chat (type 'exit' or 'clear').", flush=True)
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        if q.lower() == "clear":
            history.clear()
            print("[cleared history]")
            continue
        history.append({"role": "user", "content": q})
        print("Qwen4> ", end="", flush=True)
        ans, tps, ng = generate_response(
            model, tok, m_dir, history,
            max_new_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
            reasoning_effort=args.reasoning_effort, stream=True,
            min_thinking_tokens=args.min_thinking_tokens, max_thinking_tokens=args.max_thinking_tokens,
        )
        history.append({"role": "assistant", "content": ans})
        print(f"  [{ng} tok @ {tps:.2f} tok/s]", flush=True)


if __name__ == "__main__":
    main()
