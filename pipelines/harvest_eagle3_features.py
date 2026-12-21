#!/usr/bin/env python3
"""
Harvest exact on-policy hidden states (`h_final`) and top-8 target logits from
frozen Inkling-2-Mini (`p3_loop12` + `KAN 0.75` + `v1 delta`) in pure `torch.no_grad()`
for training `InklingEagle3Drafter` (~20.8 MB lossless speculative draft head).

All corpora are strictly disjoint from BBW-Local and Verifiable-20.
All output shards stay on `/data/prime_quant_models/eagle3_cache/`.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
from datasets import Dataset
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration, StaticCache

from chat_inkling2_p2 import (
    _PREFILL_KV_LEN,
    fuse_inkling2_model_weights,
    install_inkling2_fast_ops,
)
from inkling_kan_bridge import InklingKANRecurrenceBridge
from inkling_native_tune import apply_native_delta
from prime_quant.live_runtime import load_prime_safetensors


def _norm_tool_args(msg: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(msg)
    tcs = out.get("tool_calls")
    if isinstance(tcs, list):
        ntcs = []
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            ntc = dict(tc)
            fn = dict(ntc.get("function") or {})
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args)
                except Exception:
                    fn["arguments"] = {"raw": args}
            ntc["function"] = fn
            ntcs.append(ntc)
        out["tool_calls"] = ntcs
    return out


def _build_corpus(
    tokenizer: Any,
    max_seq_len: int,
    n_swarm: int,
    n_py: int,
    n_gsm: int,
    n_chat: int,
    seed: int = 20261220,
) -> List[Tuple[str, List[int]]]:
    rng = random.Random(seed)
    items: List[Tuple[str, List[int]]] = []

    def _tok_msgs(msgs: List[Dict[str, Any]], tools: Any = None, effort: str = "low") -> List[int]:
        kw: Dict[str, Any] = dict(
            tokenize=True, add_generation_prompt=False, reasoning_effort=effort,
            return_dict=True,
        )
        if tools:
            kw["tools"] = tools
        res = tokenizer.apply_chat_template(msgs, **kw)
        ids = res["input_ids"] if hasattr(res, "__getitem__") and not isinstance(res, list) else res
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    # 1. Real Inkling on-policy swarm turns (thinking + tool calls + board posts)
    swarm_pool: List[Tuple[str, List[int]]] = []
    for jpath in (
        "/data/prime_quant_models/benchmarks/inkling_swarm/stage2_curated_turns.jsonl",
        "/data/prime_quant_models/benchmarks/inkling_swarm/stage2_v2_curated_turns.jsonl",
    ):
        if not os.path.isfile(jpath):
            continue
        with open(jpath, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    msgs = [_norm_tool_args(m) for m in (rec.get("prefix_messages") or [])]
                    amsg = rec.get("assistant_msg")
                    if not msgs or not isinstance(amsg, dict):
                        continue
                    msgs.append(_norm_tool_args(amsg))
                    ids = _tok_msgs(msgs, tools=rec.get("tools_schema"), effort="minimal")
                    # Take tail window so assistant completion & tool JSON are ALWAYS included!
                    if len(ids) > max_seq_len:
                        ids = ids[-max_seq_len:]
                    if len(ids) >= 64:
                        swarm_pool.append(("swarm", ids))
                except Exception:
                    continue
    rng.shuffle(swarm_pool)
    items.extend(swarm_pool[:n_swarm])

    # 2. Python code instructions
    py_files = sorted(glob.glob("/data/huggingface_cache/datasets/iamtarun___python_code_instructions_18k_alpaca/**/*train*.arrow", recursive=True))
    if py_files:
        ds = Dataset.from_file(py_files[0])
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= n_py:
                break
            row = ds[i]
            inst = str(row.get("instruction") or "").strip()
            inp_txt = str(row.get("input") or "").strip()
            out_txt = str(row.get("output") or "").strip()
            if not inst or not out_txt:
                continue
            user = f"{inst}\n{inp_txt}".strip() if inp_txt else inst
            ids = _tok_msgs([{"role": "user", "content": user}, {"role": "assistant", "content": out_txt}], effort="none")
            if 64 <= len(ids) <= max_seq_len + 128:
                items.append(("python", ids[:max_seq_len]))
                cnt += 1

    # 3. GSM8K math reasoning (train split only!)
    gsm_files = sorted(glob.glob("/data/huggingface_cache/datasets/openai___gsm8k/**/*train*.arrow", recursive=True))
    if gsm_files:
        ds = Dataset.from_file(gsm_files[0])
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        cnt = 0
        for i in idxs:
            if cnt >= n_gsm:
                break
            row = ds[i]
            q = str(row.get("question") or "").strip()
            a = str(row.get("answer") or "").strip()
            if not q or not a:
                continue
            ids = _tok_msgs([{"role": "user", "content": q}, {"role": "assistant", "content": a}], effort="low")
            if 64 <= len(ids) <= max_seq_len + 128:
                items.append(("gsm8k", ids[:max_seq_len]))
                cnt += 1

    # 4. SmolTalk chat + WikiText prose
    st_files = sorted(glob.glob("/data/huggingface_cache/datasets/HuggingFaceTB___smoltalk/**/*train*.arrow", recursive=True))
    chat_got = 0
    if st_files:
        ds = Dataset.from_file(st_files[0])
        idxs = list(range(min(len(ds), 10000)))
        rng.shuffle(idxs)
        for i in idxs:
            if chat_got >= n_chat:
                break
            row = ds[i]
            msgs = row.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            clean = [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs[:4] if m.get("role") in ("user", "assistant", "system") and m.get("content")]
            if len(clean) < 2:
                continue
            try:
                ids = _tok_msgs(clean, effort="none")
            except Exception:
                continue
            if 64 <= len(ids) <= max_seq_len + 256:
                items.append(("chat", ids[:max_seq_len]))
                chat_got += 1

    if chat_got < n_chat:
        wt_files = sorted(glob.glob("/data/huggingface_cache/datasets/Salesforce___wikitext/**/*train*.arrow", recursive=True))
        if wt_files:
            ds = Dataset.from_file(wt_files[0])
            buf: List[int] = []
            for row in ds:
                txt = str(row.get("text") or "").strip()
                if len(txt) < 80:
                    continue
                buf.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
                while len(buf) >= max_seq_len and chat_got < n_chat:
                    items.append(("prose", buf[:max_seq_len]))
                    buf = buf[max_seq_len:]
                    chat_got += 1
                if chat_got >= n_chat:
                    break

    rng.shuffle(items)
    return items


def _build_d2t_shortlist(
    corpus: List[Tuple[str, List[int]]],
    tokenizer: Any,
    lm_head_rows: int = 200058,
    shortlist_size: int = 32768,
) -> Tuple[torch.Tensor, float]:
    counts: collections.Counter[int] = collections.Counter()
    total_toks = 0
    for _, ids in corpus:
        for t in ids:
            if 0 <= t < lm_head_rows:
                counts[t] += 1
                total_toks += 1

    selected: List[int] = []
    seen = set()

    def _add(tid: int) -> None:
        if 0 <= tid < lm_head_rows and tid not in seen and len(selected) < shortlist_size:
            seen.add(tid)
            selected.append(tid)

    # Always include special tokens in lm_head range
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        _add(int(tid))
    for tid in range(min(200058, 200000), lm_head_rows):
        _add(tid)
    # Most frequent tokens in corpus
    for tid, _ in counts.most_common():
        _add(tid)
        if len(selected) >= shortlist_size:
            break
    # Backfill with low token IDs (ASCII/common BPE)
    for tid in range(lm_head_rows):
        _add(tid)
        if len(selected) >= shortlist_size:
            break

    covered = sum(c for tid, c in counts.items() if tid in seen)
    cov_pct = 100.0 * covered / max(total_toks, 1)
    selected.sort()
    return torch.tensor(selected, dtype=torch.long), cov_pct


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors")
    ap.add_argument("--src-model", default="/data/prime_quant_models/Inkling-2-Mini")
    ap.add_argument("--kan-bridge", default="/data/prime_quant_models/inkling2_kan_bridge_reasoning.pt")
    ap.add_argument("--kan-scale", type=float, default=0.75)
    ap.add_argument("--native-delta", default="/data/prime_quant_models/inkling2_swarm_native_delta.pt")
    ap.add_argument("--out-dir", default="/data/prime_quant_models/eagle3_cache")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--n-swarm", type=int, default=180)
    ap.add_argument("--n-py", type=int, default=120)
    ap.add_argument("--n-gsm", type=int, default=100)
    ap.add_argument("--n-chat", type=int, default=100)
    ap.add_argument("--val-count", type=int, default=28)
    ap.add_argument("--shard-size", type=int, default=64)
    ap.add_argument("--lm-chunk", type=int, default=128)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.pt"):
        old.unlink()

    tokenizer = AutoTokenizer.from_pretrained(args.src_model)
    print("[harvest] Building strictly disjoint multi-domain corpus...", flush=True)
    corpus = _build_corpus(
        tokenizer,
        max_seq_len=args.max_seq_len,
        n_swarm=args.n_swarm,
        n_py=args.n_py,
        n_gsm=args.n_gsm,
        n_chat=args.n_chat,
    )
    by_dom = collections.Counter(d for d, _ in corpus)
    total_toks = sum(len(ids) for _, ids in corpus)
    print(f"[harvest] Corpus: {len(corpus)} seqs, {total_toks:,} tokens | {dict(by_dom)}", flush=True)

    d2t_ids, cov_pct = _build_d2t_shortlist(tokenizer=tokenizer, corpus=corpus, lm_head_rows=200058, shortlist_size=32768)
    print(f"[harvest] Built d2t shortlist: {len(d2t_ids)} tokens | corpus coverage = {cov_pct:.2f}%", flush=True)
    torch.save(d2t_ids, out_dir / "d2t_ids.pt")

    # Load frozen p3_loop12 + KAN 0.75 + v1 delta in pure no_grad
    install_inkling2_fast_ops()
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(args.src_model)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, args.checkpoint, device="cuda", compute_dtype=torch.bfloat16)
    fuse_inkling2_model_weights(model)
    tcfg = cfg.text_config
    if args.kan_bridge and os.path.isfile(args.kan_bridge):
        kb = InklingKANRecurrenceBridge(int(tcfg.hidden_size), 256, 8, int(tcfg.loop_num_passes), dtype=torch.bfloat16)
        kb.load_state_dict(torch.load(args.kan_bridge, map_location="cuda", weights_only=True))
        kb = kb.to(device="cuda", dtype=torch.bfloat16).eval()
        kb.runtime_scale = float(args.kan_scale)
        model.model.language_model._active_kan_bridge = kb
    if args.native_delta and os.path.isfile(args.native_delta):
        apply_native_delta(args.native_delta, model, scale=1.0)
    model.eval()
    torch.cuda.synchronize()
    print(f"[harvest] Loaded frozen model in {time.time() - t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    # Split val (stratified across domains) vs train
    val_items: List[Tuple[str, List[int]]] = []
    train_items: List[Tuple[str, List[int]]] = []
    dom_val_seen: collections.Counter[str] = collections.Counter()
    per_dom_val = max(1, args.val_count // max(len(by_dom), 1))
    for dom, ids in corpus:
        if dom_val_seen[dom] < per_dom_val and len(val_items) < args.val_count:
            val_items.append((dom, ids))
            dom_val_seen[dom] += 1
        else:
            train_items.append((dom, ids))

    def _process_batch_list(items_list: List[Tuple[str, List[int]]], prefix: str) -> None:
        buf: List[Dict[str, Any]] = []
        shard_idx = 0
        t_start = time.time()
        sc = StaticCache(config=tcfg, max_cache_len=max(2048, args.max_seq_len + 64))
        for i, (dom, ids_list) in enumerate(items_list, 1):
            L = len(ids_list)
            inp = torch.tensor([ids_list], device="cuda", dtype=torch.long)
            # Reset cache cursors cleanly for independent sequence prefill
            for lyr in sc.layers:
                if hasattr(lyr, "cumulative_length") and isinstance(lyr.cumulative_length, torch.Tensor):
                    lyr.cumulative_length.zero_()
                elif hasattr(lyr, "cumulative_length"):
                    lyr.cumulative_length = 0
                if hasattr(lyr, "cumulative_length_int"):
                    lyr.cumulative_length_int = 0
                if hasattr(lyr, "has_previous_state"):
                    for k in list(lyr.has_previous_state.keys()):
                        lyr.has_previous_state[k] = False
                if hasattr(lyr, "is_conv_states_initialized") and isinstance(lyr.is_conv_states_initialized, dict):
                    for k in list(lyr.is_conv_states_initialized.keys()):
                        lyr.is_conv_states_initialized[k] = False
            _PREFILL_KV_LEN[0] = L
            try:
                h_out = model.model(input_ids=inp, cache=sc, use_cache=True).last_hidden_state[0]  # [L, H]
            finally:
                _PREFILL_KV_LEN[0] = None

            # Compute exact target top-8 ids & probs via chunked lm_head + softcap
            top8_ids_chunks = []
            top8_probs_chunks = []
            for c0 in range(0, L, args.lm_chunk):
                c1 = min(c0 + args.lm_chunk, L)
                logits = model.logit_softcap(model.lm_head(h_out[c0:c1]).float())
                probs = torch.softmax(logits, dim=-1)
                tp, ti = torch.topk(probs, k=8, dim=-1)
                top8_ids_chunks.append(ti.to(torch.int32).cpu())
                top8_probs_chunks.append(tp.to(torch.float16).cpu())
            buf.append(
                {
                    "domain": dom,
                    "input_ids": torch.tensor(ids_list, dtype=torch.int32),
                    "h_final": h_out.detach().to(torch.bfloat16).cpu().clone(),
                    "top8_ids": torch.cat(top8_ids_chunks, dim=0),
                    "top8_probs": torch.cat(top8_probs_chunks, dim=0),
                }
            )
            if len(buf) >= args.shard_size or i == len(items_list):
                if prefix == "val":
                    sp = out_dir / "val_shard.pt"
                else:
                    sp = out_dir / f"shard_{shard_idx:03d}.pt"
                    shard_idx += 1
                torch.save(buf, sp)
                el = time.time() - t_start
                print(f"  [{prefix}] saved {sp.name} ({len(buf)} seqs) | {i}/{len(items_list)} | {el:.1f}s", flush=True)
                buf.clear()
        del sc

    _process_batch_list(val_items, "val")
    _process_batch_list(train_items, "train")

    meta = {
        "n_train": len(train_items),
        "n_val": len(val_items),
        "total_tokens": total_toks,
        "by_domain": dict(by_dom),
        "d2t_size": len(d2t_ids),
        "d2t_coverage_pct": round(cov_pct, 3),
        "max_seq_len": args.max_seq_len,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[harvest] DONE! {meta}", flush=True)


if __name__ == "__main__":
    main()
