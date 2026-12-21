#!/usr/bin/env python3
"""Stage-2 SmolSwarm Native KL-Anchored Self-Distillation Trainer for Inkling-2-Mini.

Reuses `inkling_native_tune.py` to fine-tune the ~33.6M already-uncompressed native
control weights (`L6..L17` recurrent `message_gate`, `L6..L23` MoE routers, AttnRes queries)
directly on `p3_loop12` with `BF16StateAdamW` (0 MB GPU optimizer VRAM):
  - `0 MB` extra inference VRAM
  - `0 tok/s` speed overhead (merges cleanly into fused Triton/HIP buffers!)
  - KL-anchored against base `p3_loop12` + WikiText-2 retention passages so general PPL stays intact.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_PATH = "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors"
KAN_BRIDGE_PATH = "/data/prime_quant_models/inkling2_kan_bridge_reasoning.pt"
DEFAULT_CURATED = "/data/prime_quant_models/benchmarks/inkling_swarm/stage2_curated_turns.jsonl"
DEFAULT_OUT_DELTA = "/data/prime_quant_models/inkling2_swarm_native_delta.pt"
DEFAULT_OUT_LOG = "/data/prime_quant_models/benchmarks/inkling_swarm/stage2_train_log.json"
import glob

def _find_wt_arrow(split_name: str) -> str:
    hits = sorted(glob.glob(f"/data/huggingface_cache/datasets/Salesforce___wikitext/wikitext-2-raw-v1/**/wikitext-{split_name}.arrow", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not find wikitext-{split_name}.arrow")
    return hits[0]



from collections.abc import Mapping


def compact_prefix_messages(
    prefix_messages: list[dict[str, Any]],
    keep_tail: int = 4,
    max_old_tool: int = 250,
) -> list[dict[str, Any]]:
    """Keep `[system, user]` + last `keep_tail` messages, trimming older tool outputs."""
    if len(prefix_messages) <= 2 + keep_tail:
        head, tail = prefix_messages[:2], prefix_messages[2:]
    else:
        head, tail = prefix_messages[:2], prefix_messages[-keep_tail:]
    while tail and tail[0].get("role") == "tool":
        tail = tail[1:]
    out = list(head)
    for i, m in enumerate(tail):
        if m.get("role") == "tool" and i < len(tail) - 1 and len(str(m.get("content", ""))) > max_old_tool:
            out.append({**m, "content": str(m["content"])[:max_old_tool] + "...[truncated]"})
        else:
            out.append(m)
    return out


def _to_id_list(obj: Any) -> list[int]:
    if isinstance(obj, Mapping):
        obj = obj["input_ids"]
    if isinstance(obj, torch.Tensor):
        return [int(x) for x in obj.view(-1).tolist()]
    if obj and isinstance(obj[0], list):
        return [int(x) for x in obj[0]]
    return [int(x) for x in obj]


def _normalize_msg_for_template(msg: dict[str, Any]) -> dict[str, Any]:
    """Ensure `tool_calls[].function.arguments` are dicts for HuggingFace Jinja templates."""
    tcs = msg.get("tool_calls")
    if not tcs:
        return msg
    norm_tcs = []
    for tc in tcs:
        fn = dict(tc.get("function") or {})
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                fn["arguments"] = json.loads(raw_args)
            except Exception:
                fn["arguments"] = {}
        norm_tcs.append({**tc, "function": fn})
    return {**msg, "tool_calls": norm_tcs}


def tokenize_turn_pair(
    tokenizer: Any,
    prefix_messages: list[dict[str, Any]],
    assistant_msg: dict[str, Any],
    tools_schema: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "minimal",
    max_seq_len: int = 1280,
) -> tuple[list[int], int] | None:
    """Format `(prefix_messages, assistant_msg)` with Inkling's exact chat+tools template.

    Returns `(full_ids, prompt_len)` when prefix alignment holds and lengths fit budgets,
    else `None`.
    """
    kw_base: dict[str, Any] = dict(
        tokenize=True,
        reasoning_effort=reasoning_effort,
        return_dict=True,
    )
    if tools_schema:
        kw_base["tools"] = tools_schema

    norm_prefix = [_normalize_msg_for_template(m) for m in prefix_messages]
    norm_asst = _normalize_msg_for_template(assistant_msg)
    try:
        prompt_out = tokenizer.apply_chat_template(
            norm_prefix,
            add_generation_prompt=True,
            **kw_base,
        )
        full_out = tokenizer.apply_chat_template(
            norm_prefix + [norm_asst],
            add_generation_prompt=False,
            **kw_base,
        )
    except Exception:
        return None

    p_ids = _to_id_list(prompt_out)
    f_ids = _to_id_list(full_out)
    if len(f_ids) > max_seq_len:
        return None
    if len(f_ids) - len(p_ids) < 4:
        return None
    # Exact prefix match (or trim 1-2 trailing special tokens if template diverges slightly).
    if f_ids[: len(p_ids)] != p_ids:
        # Find longest shared prefix up to len(p_ids)
        lcp = 0
        lim = min(len(p_ids), len(f_ids))
        while lcp < lim and p_ids[lcp] == f_ids[lcp]:
            lcp += 1
        if lcp < max(1, len(p_ids) - 4):
            return None
        p_len = lcp
        if len(f_ids) - p_len < 4:
            return None
        return f_ids, p_len
    return f_ids, len(p_ids)


def _compute_wt2_ppl(model: Any, tokenizer: Any, wt_val: list[str]) -> float:
    from inkling_native_tune import chunked_lm_head_forward, differentiable_native_logits

    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for txt in wt_val:
            ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192].to("cuda")
            if ids.shape[1] < 24:
                continue
            h_sub = differentiable_native_logits(
                model, ids, checkpoint_layers=False, logits_slice=slice(0, -1), return_hidden=True
            )
            tgt = ids[:, 1:]
            # Chunked exact NLL without materializing giant [T, V] tensor
            nll_sum = 0.0
            n_t = int(tgt.shape[1])
            for s in range(0, n_t, 64):
                e = min(n_t, s + 64)
                logits_c = model.logit_softcap(chunked_lm_head_forward(model.lm_head, h_sub[:, s:e, :]).float())
                loss_c = torch.nn.functional.cross_entropy(
                    logits_c.reshape(-1, logits_c.shape[-1]),
                    tgt[:, s:e].reshape(-1),
                    reduction="sum",
                )
                nll_sum += float(loss_c.item())
                del logits_c
            total_nll += nll_sum
            total_toks += n_t
            del h_sub
    if total_toks == 0:
        return float("inf")
    return float(math.exp(total_nll / total_toks))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 SmolSwarm native KL-anchored SFT for Inkling-2-Mini.")
    ap.add_argument("--curated-jsonl", default=DEFAULT_CURATED)
    ap.add_argument("--out-delta", default=DEFAULT_OUT_DELTA)
    ap.add_argument("--out-log", default=DEFAULT_OUT_LOG)
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--ckpt", default=CKPT_PATH)
    ap.add_argument("--kan-bridge", default=KAN_BRIDGE_PATH)
    ap.add_argument("--kan-scale", type=float, default=0.75)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--kl-beta", type=float, default=0.08)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--max-reasoning", type=int, default=65)
    ap.add_argument("--max-workspace", type=int, default=35)
    ap.add_argument("--max-reasoning-len", type=int, default=1150)
    ap.add_argument("--ref-cache", default="/data/prime_quant_models/benchmarks/inkling_swarm/stage2_ref_cache.pt")
    ap.add_argument("--vram-fraction", type=float, default=0.80)
    ap.add_argument("--max-workspace-per-tool", type=int, default=16)
    ap.add_argument("--train-max-len", type=int, default=0, help="Optional post-cache filter dropping sequences longer than this.")
    ap.add_argument("--dry-run-tokenize", action="store_true")
    ap.add_argument("--max-ppl-drift", type=float, default=0.20)
    ap.add_argument("--reasoning-effort", default="minimal")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Dynamic-shape FP32 backward GEMM safety on RDNA4 gfx1200 + hard desktop/DRM VRAM cap.
    if not args.dry_run_tokenize:
        torch.backends.cuda.preferred_blas_library("hipblas")
        if 0.0 < float(args.vram_fraction) < 1.0:
            torch.cuda.set_per_process_memory_fraction(float(args.vram_fraction))
            print(f"[Stage-2 SFT] Enforcing hard CUDA memory fraction cap: {float(args.vram_fraction):.2f}", flush=True)

    from datasets import Dataset
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )

    from chat_inkling2_p2 import install_inkling2_fast_ops
    from inkling_grad_utils import native_autograd_ops
    from inkling_kan_bridge import InklingKANRecurrenceBridge
    from inkling_native_tune import (
        BF16StateAdamW,
        chunked_ref_logprobs,
        compute_chunked_nll_kl_and_backward,
        differentiable_native_logits,
        restore_from_snapshot,
        save_native_delta,
        select_native_trainable_params,
        snapshot_params_cpu,
        sync_fused_native_weights,
    )
    from prime_quant.live_runtime import load_prime_safetensors

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    raw_turns = [
        json.loads(ln)
        for ln in Path(args.curated_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    print(f"[Stage-2 SFT] Loaded {len(raw_turns)} curated turns from {args.curated_jsonl}", flush=True)

    from collections import Counter

    tokenized_r: list[tuple[list[int], int, str]] = []
    tokenized_w: list[tuple[list[int], int, str]] = []
    ws_tool_counts: Counter[str] = Counter()
    rs_tool_counts: Counter[str] = Counter()
    skipped_align = 0
    _ws_strict_caps = {"read_file": 6, "run_bash": 8}

    def _try_tokenize_with_compaction(item: dict[str, Any], lim: int, tnames: list[str]) -> tuple[list[int], int] | None:
        pref = item["prefix_messages"]
        cand_prefs = [pref, compact_prefix_messages(pref, keep_tail=4, max_old_tool=250)]
        if any(t in ("write_file", "edit_file", "board_post", "board_done") for t in tnames):
            cand_prefs.append(compact_prefix_messages(pref, keep_tail=2, max_old_tool=200))
            cand_prefs.append(pref[:2])
        for cp in cand_prefs:
            pair = tokenize_turn_pair(
                tokenizer,
                cp,
                item["assistant_msg"],
                tools_schema=item.get("tools_schema"),
                reasoning_effort=args.reasoning_effort,
                max_seq_len=lim,
            )
            if pair is not None:
                return pair
        return None

    for item in raw_turns:
        dom = str(item.get("domain", "reasoning"))
        tnames = list(item.get("tool_names") or []) or ["<text>"]
        if dom == "workspace":
            if len(tokenized_w) >= args.max_workspace:
                continue
            primary_tool = tnames[0]
            # Always keep write_file/edit_file examples up to max_workspace_per_tool; apply stricter caps to read_file/run_bash.
            cap = _ws_strict_caps.get(primary_tool, int(args.max_workspace_per_tool))
            if ws_tool_counts[primary_tool] >= cap:
                continue
            lim = args.max_seq_len
        else:
            if len(tokenized_r) >= args.max_reasoning:
                continue
            lim = min(args.max_seq_len, args.max_reasoning_len)

        pair = _try_tokenize_with_compaction(item, lim, tnames)
        if pair is None:
            skipped_align += 1
            continue
        f_ids, p_len = pair
        if dom == "workspace":
            tokenized_w.append((f_ids, p_len, dom))
            for t in tnames:
                ws_tool_counts[t] += 1
        else:
            tokenized_r.append((f_ids, p_len, dom))
            for t in tnames:
                rs_tool_counts[t] += 1
        if len(tokenized_r) >= args.max_reasoning and len(tokenized_w) >= args.max_workspace:
            break

    tokenized = tokenized_r + tokenized_w
    print(
        f"[Stage-2 SFT] Tokenized {len(tokenized)} balanced turns "
        f"(reasoning={len(tokenized_r)}, workspace={len(tokenized_w)}, skipped={skipped_align}, max_seq_len={args.max_seq_len})",
        flush=True,
    )
    print(f"[Stage-2 SFT] workspace_tools={dict(ws_tool_counts.most_common())}", flush=True)
    print(f"[Stage-2 SFT] reasoning_tools={dict(rs_tool_counts.most_common())}", flush=True)
    if args.dry_run_tokenize:
        return
    if len(tokenized) < 8:
        raise RuntimeError(f"Too few aligned training turns ({len(tokenized)}) — aborting before GPU train.")

    wt_tr = [r["text"].strip() for r in Dataset.from_file(_find_wt_arrow("train")) if len(r["text"].strip()) >= 220][:16]
    wt_val = [r["text"].strip() for r in Dataset.from_file(_find_wt_arrow("validation")) if len(r["text"].strip()) >= 220][:12]

    install_inkling2_fast_ops()
    cfg = AutoConfig.from_pretrained(args.model_dir)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, args.ckpt, device="cuda", compute_dtype=torch.bfloat16)

    # Drop unused vision tower during text-only native training (~700-900 MB VRAM saved; avoids meta rotary_emb buffers).
    vram_before_vt = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    if hasattr(model.model, "vision_tower") and model.model.vision_tower is not None:
        model.model.vision_tower = None
    gc.collect()
    torch.cuda.empty_cache()
    vram_after_vt = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    print(f"[Stage-2 SFT] Dropped vision_tower (VRAM {vram_before_vt:.1f} -> {vram_after_vt:.1f} MiB, saved {vram_before_vt - vram_after_vt:.1f} MiB)", flush=True)

    # Note: differentiable_native_logits does not invoke _active_kan_bridge, matching train_inkling_smart_rft.py.
    torch.cuda.synchronize()
    trainable = select_native_trainable_params(model)
    n_trainable = sum(p.numel() for p in trainable.values())
    base_snap = snapshot_params_cpu(trainable)
    print(f"[Stage-2 SFT] Selected {len(trainable)} native tensors ({n_trainable/1e6:.2f}M params)", flush=True)

    cache_key = (
        os.path.basename(args.ckpt),
        len(tokenized),
        int(args.max_seq_len),
        tuple(tokenized[0][0][:8]) if tokenized else (),
        tuple(tokenized[-1][0][-8:]) if tokenized else (),
    )
    loaded_cache = False
    if args.ref_cache and os.path.exists(args.ref_cache):
        try:
            blob = torch.load(args.ref_cache, map_location="cpu", weights_only=False)
            if blob.get("cache_key") == cache_key:
                ref_cache = blob["ref_cache"]
                wt_cache = blob["wt_cache"]
                base_wt2_ppl = float(blob["base_wt2_ppl"])
                loaded_cache = True
                print(f"[Stage-2 SFT] Loaded cached ref logprobs from {args.ref_cache} (base_wt2_ppl={base_wt2_ppl:.4f})", flush=True)
        except Exception as exc:
            print(f"[Stage-2 SFT] Ref cache ignored ({exc}); recomputing.", flush=True)

    if not loaded_cache:
        base_wt2_ppl = _compute_wt2_ppl(model, tokenizer, wt_val)
        print(f"[Stage-2 SFT] Base WT2 PPL = {base_wt2_ppl:.4f}", flush=True)

        # Precompute base reference log-probs on CPU RAM
        print(f"[Stage-2 SFT] Precomputing base ref logprobs for {len(tokenized)} turns + {len(wt_tr)} WT2 passages...", flush=True)
        t_pre = time.time()
        ref_cache: list[tuple[torch.Tensor, int, torch.Tensor]] = []
        with torch.no_grad():
            for i_pre, (f_ids, p_len, _dom) in enumerate(tokenized, 1):
                seq = torch.tensor([f_ids], device="cuda", dtype=torch.long)
                h_sub = differentiable_native_logits(
                    model, seq, checkpoint_layers=False, logits_slice=slice(p_len - 1, -1), return_hidden=True
                )
                lp = chunked_ref_logprobs(model, h_sub, seq[:, p_len:], chunk_tokens=64, vocab_chunk=32768).detach().cpu()
                ref_cache.append((torch.tensor([f_ids], dtype=torch.long), p_len, lp))
                del h_sub
                if i_pre % 10 == 0 or i_pre == len(tokenized):
                    print(f"  [ref precompute {i_pre}/{len(tokenized)}] ({time.time()-t_pre:.1f}s)", flush=True)

        wt_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for txt in wt_tr:
                ids = tokenizer(txt, return_tensors="pt")["input_ids"][:, :192]
                if ids.shape[1] < 24:
                    continue
                h_sub = differentiable_native_logits(
                    model, ids.to("cuda"), checkpoint_layers=False, logits_slice=slice(0, -1), return_hidden=True
                )
                lp = chunked_ref_logprobs(model, h_sub, ids[:, 1:].to("cuda"), chunk_tokens=64, vocab_chunk=32768).detach().cpu()
                wt_cache.append((ids, lp))
                del h_sub

        if args.ref_cache:
            Path(args.ref_cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"cache_key": cache_key, "ref_cache": ref_cache, "wt_cache": wt_cache, "base_wt2_ppl": base_wt2_ppl},
                args.ref_cache,
            )
            print(f"[Stage-2 SFT] Saved ref cache -> {args.ref_cache}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

    if int(args.train_max_len) > 0:
        before_n = len(ref_cache)
        ref_cache = [x for x in ref_cache if x[0].shape[1] <= int(args.train_max_len)]
        print(
            f"[Stage-2 SFT] Filtered ref_cache by train_max_len={int(args.train_max_len)}: "
            f"{before_n} -> {len(ref_cache)} turns",
            flush=True,
        )

    def _run_training(cur_lr: float) -> tuple[float, list[dict[str, float]], bool]:
        restore_from_snapshot(model, trainable, base_snap)
        opt = BF16StateAdamW(trainable.values(), lr=cur_lr, weight_decay=1e-2)
        total_opt_steps = max(1, (len(ref_cache) * args.epochs + args.grad_accum - 1) // args.grad_accum)
        rng = random.Random(args.seed)
        t0 = time.time()
        step_cnt = 0
        nan_seen = False
        history: list[dict[str, float]] = []
        opt.zero_grad()
        accum_ce, accum_kl, micro = 0.0, 0.0, 0
        first_bwd_logged = False

        for ep in range(args.epochs):
            order = list(range(len(ref_cache)))
            rng.shuffle(order)
            for idx_i, r_idx in enumerate(order):
                seq_cpu, p_len, ref_lp_cpu = ref_cache[r_idx]
                seq_gpu = seq_cpu.to("cuda")
                targets = seq_gpu[:, p_len:]
                ref_lp = ref_lp_cpu.to("cuda")

                with native_autograd_ops():
                    h_sub = differentiable_native_logits(
                        model,
                        seq_gpu,
                        checkpoint_layers=True,
                        logits_slice=slice(p_len - 1, -1),
                        detach_pass2=True,
                        return_hidden=True,
                    )
                    ce_val, kl_val = compute_chunked_nll_kl_and_backward(
                        model,
                        h_sub,
                        targets,
                        ref_lp=ref_lp,
                        kl_beta=args.kl_beta,
                        loss_scale=1.0 / float(args.grad_accum),
                        chunk_tokens=16,
                        vocab_chunk=32768,
                    )
                    del h_sub
                    torch.cuda.empty_cache()

                if not first_bwd_logged:
                    first_bwd_logged = True
                    pk = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    print(f"  [first backward ok] seq_len={seq_gpu.shape[1]} peak_vram={pk:.1f} MiB", flush=True)

                if not (math.isfinite(ce_val) and math.isfinite(kl_val)):
                    nan_seen = True
                accum_ce += ce_val
                accum_kl += kl_val
                micro += 1

                if micro >= args.grad_accum or (idx_i + 1 == len(order) and ep + 1 == args.epochs):
                    if step_cnt % 4 == 0 and wt_cache:
                        w_seq_cpu, w_ref_cpu = wt_cache[(step_cnt // 4) % len(wt_cache)]
                        w_seq = w_seq_cpu.to("cuda")
                        with native_autograd_ops():
                            wh_sub = differentiable_native_logits(
                                model,
                                w_seq,
                                checkpoint_layers=True,
                                logits_slice=slice(0, -1),
                                detach_pass2=True,
                                return_hidden=True,
                            )
                            compute_chunked_nll_kl_and_backward(
                                model,
                                wh_sub,
                                w_seq[:, 1:],
                                ref_lp=w_ref_cpu.to("cuda"),
                                kl_beta=1.0,
                                loss_scale=0.15,
                                chunk_tokens=16,
                                vocab_chunk=32768,
                            )
                            del wh_sub
                            torch.cuda.empty_cache()

                    gn = float(opt.clip_grad_norm(1.0))
                    cos_lr = cur_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step_cnt / max(total_opt_steps, 1))))
                    if math.isfinite(gn):
                        opt.step(lr_override=cos_lr)
                    else:
                        nan_seen = True
                    opt.zero_grad()
                    step_cnt += 1
                    rec = {
                        "step": step_cnt,
                        "epoch": ep + 1,
                        "ce": round(accum_ce / max(micro, 1), 4),
                        "kl": round(accum_kl / max(micro, 1), 5),
                        "gn": round(gn, 4) if math.isfinite(gn) else -1.0,
                        "lr": round(cos_lr, 8),
                    }
                    history.append(rec)
                    if step_cnt % 5 == 0 or step_cnt == total_opt_steps:
                        print(
                            f"[Swarm SFT {step_cnt:3d}/{total_opt_steps}] lr={cur_lr:.1e} ce={rec['ce']:.3f} "
                            f"kl={rec['kl']:.4f} gn={rec['gn']:.3f} ({(time.time()-t0)/60:.1f}m)",
                            flush=True,
                        )
                    accum_ce, accum_kl, micro = 0.0, 0.0, 0

        sync_fused_native_weights(model)
        gc.collect()
        torch.cuda.empty_cache()
        post_ppl = _compute_wt2_ppl(model, tokenizer, wt_val)
        return post_ppl, history, nan_seen

    attempt_lrs = [args.lr, args.lr * 0.5]
    kept = False
    used_lr = args.lr
    final_ppl = base_wt2_ppl
    history: list[dict[str, float]] = []
    nan_seen = False

    for attempt_idx, cur_lr in enumerate(attempt_lrs, 1):
        print(f"\n[Stage-2 SFT] Attempt {attempt_idx}/{len(attempt_lrs)} with lr={cur_lr:.2e}", flush=True)
        final_ppl, history, nan_seen = _run_training(cur_lr)
        used_lr = cur_lr
        drift = final_ppl - base_wt2_ppl
        print(f"[Stage-2 SFT] Post WT2 PPL = {final_ppl:.4f} (drift={drift:+.4f}, nan={nan_seen})", flush=True)
        if (not nan_seen) and drift <= args.max_ppl_drift:
            kept = True
            save_native_delta(
                args.out_delta,
                trainable,
                base_snap,
                meta={
                    "stage": "smol_swarm_sft",
                    "lr": used_lr,
                    "epochs": args.epochs,
                    "kl_beta": args.kl_beta,
                    "n_examples": len(ref_cache),
                    "base_wt2_ppl": round(base_wt2_ppl, 4),
                    "post_wt2_ppl": round(final_ppl, 4),
                },
            )
            print(f"[Stage-2 SFT] SAVED delta -> {args.out_delta}", flush=True)
            break
        print(f"[Stage-2 SFT] Drift {drift:+.4f} > +{args.max_ppl_drift:.2f} (or NaN); retrying/aborting.", flush=True)

    log_obj = {
        "kept": kept,
        "out_delta": args.out_delta if kept else None,
        "curated_jsonl": args.curated_jsonl,
        "n_raw_turns": len(raw_turns),
        "n_tokenized_turns": len(tokenized),
        "skipped_align": skipped_align,
        "n_trainable_params": n_trainable,
        "used_lr": used_lr,
        "epochs": args.epochs,
        "kl_beta": args.kl_beta,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "base_wt2_ppl": round(base_wt2_ppl, 4),
        "post_wt2_ppl": round(final_ppl, 4),
        "wt2_ppl_drift": round(final_ppl - base_wt2_ppl, 4),
        "nan_seen": nan_seen,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1),
        "history": history,
    }
    Path(args.out_log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_log).write_text(json.dumps(log_obj, indent=2), encoding="utf-8")
    print(f"[Stage-2 SFT] Log saved -> {args.out_log} | kept={kept}", flush=True)
    if not kept:
        sys.exit(2)


if __name__ == "__main__":
    main()
