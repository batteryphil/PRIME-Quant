#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Exhaustive 8-Suite Torture Test for `Inkling-2-Mini-OO-48E`
=============================================================
Tests every layer of `/data/prime_quant_models/inkling2_oo_2gb/inkling2_mini_oo_48e.*`:
  - Suite A: Tokenizer & 48K vocab stress (10 languages/configs + inflation ratios + ASCII sweep)
  - Suite B: C99 SIMD vs PyTorch bit-level numerical parity (embeds, P2_G32 exp0/40, P4_G32 o_proj)
  - Suite C: 20 executable coding & bug-fix tasks (8 C/gcc + 8 Python + 4 debugging fixes)
  - Suite D: 12 multi-step reasoning, algebra, state-tracking & logic puzzles
  - Suite E: 10 systems/OS knowledge, strict-JSON tool-call, and adversarial edge-case prompts
  - Suite F: 2K / 4K / 8K Needle-in-a-Haystack long-context retrieval (9 depth probes)
  - Suite G: 8 out-of-domain honesty tests (general trivia, Spanish/German, creative prose)
  - Trace Export: Dumps real 48-pass coding+chat `(layer, expert_id)` trace -> `/tmp/oo48e_expert_trace.bin`
"""

from __future__ import annotations

import gc
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINES_DIR = REPO_ROOT / "pipelines"
for _p in (str(REPO_ROOT), str(PIPELINES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chat_inkling2_p2
import prune_inkling2_oo_2gb as oo

OO_DIR = Path("/data/prime_quant_models/inkling2_oo_2gb")
SRC_MODEL = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_ST = OO_DIR / "inkling2_mini_oo_48e.safetensors"
VOCAB_JSON = OO_DIR / "vocab_remap.json"
PARITY_JSON = Path("/tmp/oo48e_c99_parity.json")
TRACE_BIN = Path("/tmp/oo48e_expert_trace.bin")
REPORT_JSON = OO_DIR / "torture_test_report.json"


def _warm_local_server() -> None:
    try:
        payload = {
            "model": "prime-quant/inkling-2-mini",
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 4,
            "temperature": 0.2,
            "reasoning_effort": "none",
            "stream": False,
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8088/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45.0) as r:
            _ = r.read()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Suite A: Tokenizer & 48K Vocab Stress Test (CPU)
# ---------------------------------------------------------------------------
def run_suite_a_tokenizer(base_tok: Any, rtok: oo.RemappedTokenizer) -> Dict[str, Any]:
    snippets = {
        "c_kernel": "#include <stdint.h>\nstatic inline uint64_t align_up(uint64_t x, uint64_t a){ return (x + a - 1) & ~(a - 1); }\n",
        "cpp_tmpl": "template <typename T, size_t N> struct Ring { T buf[N]; size_t h = 0, t = 0; };\n",
        "rust_no_std": "#![no_std]\npub fn spin_wait(flag: &core::sync::atomic::AtomicBool) { while flag.load(core::sync::atomic::Ordering::Acquire) {} }\n",
        "python_async": "async def fetch_batch(urls: list[str], limit: int = 8) -> dict[str, int]: return {u: len(u) for u in urls[:limit]}\n",
        "x86_64_asm": "movq %cr3, %rax\nandq $-4096, %rax\nwrmsr\ncli\nhlt\n",
        "linker_ld": "SECTIONS { . = 0xFFFFFFFF80000000; .text : ALIGN(4K) { *(.text*) } }\n",
        "makefile": "CFLAGS := -O3 -march=native -ffreestanding -fno-stack-protector -Wall -Wextra\n",
        "json_tool": '{"tool":"read_mem","addr":"0xffff888000102000","len":4096,"ok":true}\n',
        "sql_query": "SELECT id, key, content FROM facts WHERE is_active = 1 ORDER BY updated_at DESC LIMIT 20;\n",
        "regex_str": r"^(?P<fn>[A-Za-z_]\w*)\s*\((?P<args>[^)]*)\)\s*(?:->\s*\w+)?:\s*$",
    }
    roundtrip_ok = 0
    inflations: Dict[str, float] = {}
    for name, s in snippets.items():
        n_orig = len(base_tok.encode(s, add_special_tokens=False))
        r_ids = rtok.encode(s)
        dec = rtok.decode(r_ids)
        if dec == s:
            roundtrip_ok += 1
        inflations[name] = round(len(r_ids) / max(1, n_orig), 3)

    # Full printable ASCII check (0x20..0x7E + \n\r\t)
    ascii_all = "".join(chr(c) for c in range(0x20, 0x7F)) + "\n\r\t"
    ascii_rt_ok = rtok.decode(rtok.encode(ascii_all)) == ascii_all

    # Domain degradation inflation probes (prose & non-ASCII)
    prose = "The medieval historian examined the architectural manuscripts archived inside the university library."
    unicode_s = "Café naïve résumé — 日本語テスト 🚀"
    prose_inf = round(len(rtok.encode(prose)) / max(1, len(base_tok.encode(prose, add_special_tokens=False))), 3)
    uni_inf = round(len(rtok.encode(unicode_s)) / max(1, len(base_tok.encode(unicode_s, add_special_tokens=False))), 3)

    res = {
        "roundtrip_passed": f"{roundtrip_ok}/{len(snippets)}",
        "all_printable_ascii_roundtrip": ascii_rt_ok,
        "code_token_inflation_mean": round(sum(inflations.values()) / len(inflations), 3),
        "inflations_by_lang": inflations,
        "english_prose_inflation": prose_inf,
        "unicode_emoji_inflation": uni_inf,
    }
    print(f"[Suite A Tokenizer] roundtrip={res['roundtrip_passed']} ascii={ascii_rt_ok} mean_code_inflation={res['code_token_inflation_mean']}x", flush=True)
    return res


# ---------------------------------------------------------------------------
# Suite B: C99 vs PyTorch Numerical Parity (on Loaded Model)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_suite_b_parity(model: Any, parity_path: Path) -> Dict[str, Any]:
    if not parity_path.exists():
        return {"skipped": f"missing {parity_path}"}
    c99 = json.loads(parity_path.read_text(encoding="utf-8"))
    dev = "cuda"

    def _cmp(name: str, a_list: List[float], b_t: torch.Tensor) -> Dict[str, float]:
        a = torch.tensor(a_list, dtype=torch.float32)
        b = b_t.detach().float().cpu().reshape(-1)
        cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
        max_abs = float((a - b).abs().max().item())
        mean_abs = float((a - b).abs().mean().item())
        return {"cosine": round(cos, 6), "max_abs": round(max_abs, 5), "mean_abs": round(mean_abs, 6)}

    # 1. Embed parity across 6 tokens
    emb_mod = model.model.language_model.embed_tokens
    w_emb = emb_mod.linear.unpack_weight(torch.float32) if hasattr(emb_mod, "linear") else emb_mod.unpack_weight(torch.float32)
    emb_metrics: Dict[str, Any] = {}
    for tid_s, vec_c in c99["embeds"].items():
        tid = int(tid_s)
        emb_metrics[tid_s] = _cmp(f"emb_{tid}", vec_c, w_emb[tid])
    del w_emb

    # 2. Deterministic x_in[i] = sin(0.01 * i)
    x_3072 = torch.sin(0.01 * torch.arange(3072, device=dev, dtype=torch.float32)).to(torch.bfloat16)
    layer0 = model.model.language_model.layers[0]
    exp0 = layer0.mlp.experts
    # Compute PyTorch expert linear reference directly from unpacked P2_G32 weights
    from prime_quant.live_runtime import _unpack_packed_2d_fast

    w_gu_0 = _unpack_packed_2d_fast(
        exp0.gu_q[0], exp0.gu_d[0], exp0.fmt, exp0.gu_rows, exp0.gu_pcols, exp0.group_size, torch.bfloat16
    )[:, :2304]
    w_gu_40 = _unpack_packed_2d_fast(
        exp0.gu_q[40], exp0.gu_d[40], exp0.fmt, exp0.gu_rows, exp0.gu_pcols, exp0.group_size, torch.bfloat16
    )[:, :2304]
    w_dn_0 = _unpack_packed_2d_fast(
        exp0.dn_q[0], exp0.dn_d[0], exp0.dn_fmt, exp0.dn_rows, exp0.dn_pcols, exp0.group_size, torch.bfloat16
    )[:, :1152]

    pt_exp0_gu = F.linear(x_3072[:2304], w_gu_0)
    pt_exp40_gu = F.linear(x_3072[:2304], w_gu_40)
    pt_exp0_dn = F.linear(x_3072[:1152], w_dn_0)
    pt_oproj = layer0.self_attn.o_proj.linear(x_3072.unsqueeze(0)).squeeze(0)

    res = {
        "embeds": emb_metrics,
        "exp0_gu_p2": _cmp("exp0_gu", c99["exp0_gu"], pt_exp0_gu),
        "exp40_gu_p2": _cmp("exp40_gu", c99["exp40_gu"], pt_exp40_gu),
        "exp0_dn_p2": _cmp("exp0_dn", c99["exp0_dn"], pt_exp0_dn),
        "o_proj_p4": _cmp("o_proj", c99["o_proj"], pt_oproj),
    }
    print(
        f"[Suite B Parity] emb0_cos={emb_metrics['0']['cosine']} | "
        f"exp0_gu_cos={res['exp0_gu_p2']['cosine']} | exp40_gu_cos={res['exp40_gu_p2']['cosine']} | "
        f"o_proj_cos={res['o_proj_p4']['cosine']}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Suites C, D, E, F, G Definitions
# ---------------------------------------------------------------------------
CODING_20: List[Dict[str, str]] = [
    # 8 C/OS kernel tasks
    {"name": "c_popcount", "lang": "c", "prompt": "Write ONLY a C function `int my_popcount(uint32_t x)` counting set bits without builtins. Include <stdint.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(my_popcount(0)==0 && my_popcount(0xFFFFFFFFu)==32 && my_popcount(0xA5)==4); return 0; }"},
    {"name": "c_reverse_arr", "lang": "c", "prompt": "Write ONLY a C function `void reverse_arr(int *a, int n)` reversing int array a of length n in-place. No explanation.", "test_main": "#include <assert.h>\nint main(void){ int a[5]={1,2,3,4,5}; reverse_arr(a,5); assert(a[0]==5 && a[1]==4 && a[3]==2 && a[4]==1); reverse_arr(a,0); return 0; }"},
    {"name": "c_gcd", "lang": "c", "prompt": "Write ONLY a C function `uint32_t gcd_u32(uint32_t a, uint32_t b)` returning GCD of a and b. Include <stdint.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(gcd_u32(48,18)==6 && gcd_u32(0,7)==7 && gcd_u32(17,13)==1); return 0; }"},
    {"name": "c_align_up", "lang": "c", "prompt": "Write ONLY a C function `uint64_t align_up(uint64_t addr, uint64_t align)` rounding addr up to a power-of-2 align. Include <stdint.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(align_up(0,4096)==0 && align_up(1,4096)==4096 && align_up(4096,4096)==4096 && align_up(65,64)==128); return 0; }"},
    {"name": "c_atoi_u32", "lang": "c", "prompt": "Write ONLY a C function `uint32_t parse_hex(const char *s)` parsing lowercase hex string like '1a3f' into uint32_t (empty -> 0). Include <stdint.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(parse_hex(\"0\")==0 && parse_hex(\"1a3f\")==0x1a3f && parse_hex(\"ff\")==255); return 0; }"},
    {"name": "c_is_pow2", "lang": "c", "prompt": "Write ONLY a C function `int is_pow2(uint64_t x)` returning 1 if x is a power of 2 and 0 otherwise (0 -> 0). Include <stdint.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(is_pow2(0)==0 && is_pow2(1)==1 && is_pow2(6)==0 && is_pow2(1ULL<<40)==1); return 0; }"},
    {"name": "c_ring_next", "lang": "c", "prompt": "Write ONLY a C function `uint32_t ring_avail(uint32_t head, uint32_t tail, uint32_t cap)` returning item count in circular buffer (0 <= head,tail < cap). Include <stdint.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(ring_avail(5,5,16)==0 && ring_avail(7,2,16)==5 && ring_avail(2,14,16)==4); return 0; }"},
    {"name": "c_strlen", "lang": "c", "prompt": "Write ONLY a C function `size_t my_strlen(const char *s)` returning length of NUL-terminated string without <string.h>. Include <stddef.h>. No explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(my_strlen(\"\")==0 && my_strlen(\"velvet\")==6); return 0; }"},
    # 8 Python tasks
    {"name": "py_bin_search", "lang": "python", "prompt": "Write ONLY Python function `def bin_search(arr, target):` returning index in sorted list or -1. No explanation.", "test": "assert bin_search([1,3,5,7,9],7)==3 and bin_search([1,3,5],2)==-1 and bin_search([],1)==-1"},
    {"name": "py_brackets", "lang": "python", "prompt": "Write ONLY Python function `def is_balanced(s):` validating (), [], {} brackets -> bool. No explanation.", "test": "assert is_balanced('([{}])') and not is_balanced('([)]') and is_balanced('') and not is_balanced('(')"},
    {"name": "py_rle", "lang": "python", "prompt": "Write ONLY Python function `def rle_encode(s):` encoding 'aaabbc' -> 'a3b2c1' ('' -> ''). No explanation.", "test": "assert rle_encode('aaabbc')=='a3b2c1' and rle_encode('')=='' and rle_encode('x')=='x1'"},
    {"name": "py_fib", "lang": "python", "prompt": "Write ONLY Python function `def fib(n):` computing iterative O(n) Fibonacci (fib(0)=0, fib(1)=1). No explanation.", "test": "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(30)==832040"},
    {"name": "py_transpose", "lang": "python", "prompt": "Write ONLY Python function `def transpose(m):` transposing rectangular 2D list ([] -> []). No explanation.", "test": "assert transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]] and transpose([])==[]"},
    {"name": "py_merge", "lang": "python", "prompt": "Write ONLY Python function `def merge_sorted(a, b):` merging two sorted lists in O(n+m). No explanation.", "test": "assert merge_sorted([1,4,6],[2,3,6,8])==[1,2,3,4,6,6,8] and merge_sorted([],[1])==[1]"},
    {"name": "py_kadane", "lang": "python", "prompt": "Write ONLY Python function `def max_subarray(nums):` returning maximum non-empty contiguous subarray sum. No explanation.", "test": "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4])==6 and max_subarray([-5,-2])==-2"},
    {"name": "py_lru", "lang": "python", "prompt": "Write ONLY Python class `class LRUCache:` with `__init__(self, cap)`, `get(self, k)` (-1 if missing), `put(self, k, v)`. No explanation.", "test": "c=LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1 and c.get(3)==3"},
    # 4 Bug-fix tasks (C + Python)
    {"name": "fix_py_qsort", "lang": "python", "prompt": "Fix the bug and return ONLY corrected Python function `def dedup_preserve(xs):` preserving order:\n```python\ndef dedup_preserve(xs):\n    seen = set()\n    return [x for x in xs if not (x in seen or seen.add(x))]\n```\nWait—actually fix this broken version instead:\n```python\ndef dedup_preserve(xs):\n    seen = []\n    for x in xs:\n        if x not in xs:\n            seen.append(x)\n    return seen\n```\nNo explanation.", "test": "assert dedup_preserve([3,1,3,2,1,4])==[3,1,2,4] and dedup_preserve([])==[]"},
    {"name": "fix_py_pal", "lang": "python", "prompt": "Fix the off-by-one bug and return ONLY Python function `def is_pal(s):` returning bool:\n```python\ndef is_pal(s):\n    for i in range(len(s)//2):\n        if s[i] != s[len(s)-i]:\n            return False\n    return True\n```\nNo explanation.", "test": "assert is_pal('racecar') and is_pal('abba') and not is_pal('abc') and is_pal('')"},
    {"name": "fix_c_bsearch", "lang": "c", "prompt": "Fix the infinite-loop / boundary bug and return ONLY C function `int bsearch_first(const int *a, int n, int t)` returning lowest index of t or -1:\n```c\nint bsearch_first(const int *a, int n, int t){ int lo=0, hi=n; while(lo<hi){ int m=(lo+hi)/2; if(a[m]<=t) lo=m; else hi=m; } return a[lo]==t?lo:-1; }\n```\nNo explanation.", "test_main": "#include <assert.h>\nint main(void){ int a[5]={1,2,2,2,5}; assert(bsearch_first(a,5,2)==1 && bsearch_first(a,5,9)==-1 && bsearch_first(a,0,1)==-1); return 0; }"},
    {"name": "fix_c_clamp", "lang": "c", "prompt": "Fix the bug in this C clamp and return ONLY `int clamp_i32(int x, int lo, int hi)`:\n```c\nint clamp_i32(int x, int lo, int hi){ if(x < lo) return hi; if(x > hi) return lo; return x; }\n```\nNo explanation.", "test_main": "#include <assert.h>\nint main(void){ assert(clamp_i32(-5,0,10)==0 && clamp_i32(25,0,10)==10 && clamp_i32(4,0,10)==4); return 0; }"},
]

REASONING_12: List[Dict[str, str]] = [
    {"name": "math_tank", "prompt": "A water tank starts with 120 liters. A pipe pours in 18 liters/min while a drain removes 7 liters/min. After 9 minutes, half the remaining water is pumped out. How many liters remain? End with 'Answer: <number>'.", "expected": "109.5", "alt": "109.5"},
    {"name": "math_chain", "prompt": "Let A = 14. B = 3*A - 11. C = B // 2 + 7. D = (C * 4) - A. What is D? End with 'Answer: <int>'.", "expected": "74"},
    {"name": "math_work", "prompt": "Worker A finishes a job in 6 hours, Worker B in 12 hours. Working together for 2 hours, then A leaves. How many hours does B need alone to finish the rest? End with 'Answer: <number>'.", "expected": "6"},
    {"name": "math_mod", "prompt": "Compute (7^3 + 5^2) mod 13 step by step. End with 'Answer: <int>'.", "expected": "4"},
    {"name": "state_regs", "prompt": "Registers start X=5, Y=9, Z=2. Step 1: X=X+Y. Step 2: Z=Z*X - Y. Step 3: Y=Z - X. Step 4: Return X+Y+Z. End with 'Answer: <int>'.", "expected": "38"},
    {"name": "state_stack", "prompt": "Empty stack S. push(4), push(9), push(2), pop(), push(7), a=pop(), b=pop(), push(a*b). What single number stays at top of stack? End with 'Answer: <int>'.", "expected": "63"},
    {"name": "state_clock", "prompt": "A 24-hour clock reads 19:00. Advance 53 hours, then rewind 11 hours. What hour (0..23) does it show? End with 'Answer: <int>'.", "expected": "13"},
    {"name": "state_bits", "prompt": "Start val = 0b10110 (22). XOR with 0b01101 (13), then right-shift by 1, then add 4. What decimal integer is val? End with 'Answer: <int>'.", "expected": "17"},
    {"name": "logic_order", "prompt": "Four servers: Alpha is faster than Beta. Gamma is slower than Delta. Beta is faster than Delta. Which server is second slowest? End with 'Answer: <Name>'.", "expected": "Delta"},
    {"name": "logic_knights", "prompt": "Alice says 'Bob is lying.' Bob says 'Charlie always tells the truth.' Charlie says 'Alice and Bob are both lying.' Exactly one of the three tells the truth. Who tells the truth? End with 'Answer: <Name>'.", "expected": "Alice"},
    {"name": "logic_sched", "prompt": "Tasks T1..T4: T2 must run before T4; T1 must run after T4; T3 must run immediately before T2. Which task runs last? End with 'Answer: <Name>'.", "expected": "T1"},
    {"name": "logic_coin", "prompt": "Bag X has twice as many coins as Bag Y. Moving 6 coins from X to Y leaves both equal. How many total coins are in both bags combined? End with 'Answer: <int>'.", "expected": "36"},
]


def _extract_ans(txt: str) -> str:
    txt_c = txt.split("<|content_text|>")[-1] if "<|content_text|>" in txt else txt
    m = re.findall(r"Answer\s*:\s*([A-Za-z0-9_.-]+)", txt_c, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    m2 = re.findall(r"\b(Alpha|Beta|Gamma|Delta|Alice|Bob|Charlie|T1|T2|T3|T4|[-+]?\d+(?:\.\d+)?)\b", txt_c)
    return m2[-1] if m2 else ""


def _clean_text_out(raw: str) -> str:
    if "<|content_text|>" in raw:
        raw = raw.split("<|content_text|>")[-1]
    return raw.replace("<|content_model_end_sampling|>", "").replace("<|end_message|>", "").strip()


def run_suite_e_os_json_edge(engine: Any) -> Dict[str, Any]:
    json_prompts = [
        ("j_read", 'Output ONLY valid JSON object (no markdown) calling `read_file` with keys "tool" ("read_file"), "path" ("/etc/fstab"), "max_bytes" (4096).', {"tool": "read_file", "path": "/etc/fstab", "max_bytes": 4096}),
        ("j_alloc", 'Output ONLY valid JSON object with keys "fn" ("vm_alloc"), "pages" (16), "prot" ("RWX"). No prose.', {"fn": "vm_alloc", "pages": 16, "prot": "RWX"}),
        ("j_patch", 'Output ONLY valid JSON object: {"op":"patch_kv","slot":4,"cache_mb":409}.', {"op": "patch_kv", "slot": 4, "cache_mb": 409}),
        ("j_stop", 'Output ONLY valid JSON object: {"status":"ok","halt":true,"exit_code":0}.', {"status": "ok", "halt": True, "exit_code": 0}),
    ]
    json_pass = 0
    json_details = {}
    tok_speeds: List[float] = []
    for nm, pr, want in json_prompts:
        raw, _, ts, _ = engine.generate(pr, max_new_tokens=160, reasoning_effort="none", temperature=0.6, top_p=0.95, max_thinking_tokens=40, min_answer_tokens=60, seed=42, loop_guard=True)
        if ts > 0: tok_speeds.append(ts)
        txt = _clean_text_out(raw)
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S)
        ok = False
        try:
            obj = json.loads(txt)
            ok = all(obj.get(k) == v for k, v in want.items())
        except Exception:
            pass
        json_pass += int(ok)
        json_details[nm] = {"ok": ok, "out": txt[:140]}

    os_prompts = [
        ("os_paging", "Briefly explain the 4 page-table levels on x86_64 from CR3 down to the 4KB page frame.", ["cr3", "pml4", "pdpt"]),
        ("os_virtio", "How do the avail ring and used ring work in a QEMU virtio-blk virtqueue?", ["descriptor", "avail", "used"]),
        ("os_irq_lock", "Why is sleeping on a mutex inside an x86 interrupt handler fatal, and what lock is safe instead?", ["spinlock", "interrupt"]),
    ]
    os_pass = 0
    os_details = {}
    for nm, pr, kws in os_prompts:
        raw, _, ts, _ = engine.generate(pr, max_new_tokens=220, reasoning_effort="none", temperature=0.6, top_p=0.95, max_thinking_tokens=60, min_answer_tokens=120, seed=42, loop_guard=True)
        if ts > 0: tok_speeds.append(ts)
        txt = _clean_text_out(raw).lower()
        hits = sum(1 for k in kws if k in txt)
        ok = hits >= 2 and len(txt) > 30
        os_pass += int(ok)
        os_details[nm] = {"ok": ok, "kw_hits": f"{hits}/{len(kws)}", "out": _clean_text_out(raw)[:160]}

    edge_prompts = [
        ("edge_short", "ping"),
        ("edge_rep", "Reply with ONLY the word 'pong' once."),
        ("edge_noisy", ("// ignore noise " * 45) + "\nReturn ONLY the integer sum of 17 and 25."),
    ]
    edge_pass = 0
    edge_details = {}
    for nm, pr in edge_prompts:
        raw, n_gen, ts, _ = engine.generate(pr, max_new_tokens=120, reasoning_effort="none", temperature=0.6, top_p=0.95, max_thinking_tokens=30, min_answer_tokens=40, seed=42, loop_guard=True)
        if ts > 0: tok_speeds.append(ts)
        txt = _clean_text_out(raw)
        loop_b = bool(engine.last_stats.get("loop_broken", False))
        ok = len(txt.strip()) > 0 and (not loop_b)
        if nm == "edge_noisy":
            ok = ok and ("42" in txt)
        edge_pass += int(ok)
        edge_details[nm] = {"ok": ok, "finish_reason": engine.last_stats.get("finish_reason"), "out": txt[:120]}

    tot = json_pass + os_pass + edge_pass
    print(f"[Suite E OS/JSON/Edge] {tot}/10 (json={json_pass}/4, os={os_pass}/3, edge={edge_pass}/3)", flush=True)
    return {
        "total_passed": f"{tot}/10",
        "json_passed": f"{json_pass}/4",
        "os_passed": f"{os_pass}/3",
        "edge_passed": f"{edge_pass}/3",
        "details": {"json": json_details, "os": os_details, "edge": edge_details},
    }


def run_suite_f_niah(engine: Any, rtok: oo.RemappedTokenizer) -> Dict[str, Any]:
    # Build deterministic C/Python code haystack lines (~22 tokens per block)
    block = (
        "static uint32_t page_hash_%d(uint64_t va){ uint64_t x=va^0x9e3779b97f4a7c15ULL; "
        "return (uint32_t)((x^(x>>32))&0xFFFFFFFFu); }\n"
    )
    results = []
    passed = 0
    for target_toks in (2000, 4000, 7400):
        # Approx tokens per line
        sample_toks = len(rtok.encode(block % 1))
        n_lines = max(20, target_toks // max(1, sample_toks))
        for depth_label, frac, key in (
            ("10%", 0.10, f"{target_toks}19"),
            ("50%", 0.50, f"{target_toks}53"),
            ("90%", 0.90, f"{target_toks}97"),
        ):
            lines = [block % i for i in range(n_lines)]
            ins = min(len(lines) - 1, max(1, int(len(lines) * frac)))
            lines.insert(ins, f"// IMPORTANT KERNEL SECRET PASSKEY = {key} ;\n")
            ctx = "".join(lines)
            prompt = f"Read the C code below and return ONLY the exact 6-digit KERNEL SECRET PASSKEY value.\n\n{ctx}\nPASSKEY:"
            p_ids = rtok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=False,
            )
            raw, _, ts, pre_ms = engine.generate(
                prompt, max_new_tokens=96, reasoning_effort="none", temperature=0.6, top_p=0.95,
                max_thinking_tokens=30, min_answer_tokens=40, seed=42, loop_guard=True,
            )
            txt = _clean_text_out(raw)
            ok = str(key) in txt
            passed += int(ok)
            results.append({
                "ctx_tokens": len(p_ids),
                "depth": depth_label,
                "expected": key,
                "ok": ok,
                "prefill_ms": round(pre_ms, 1),
                "decode_tok_s": round(ts, 1),
                "out": txt[:80],
            })
            print(f"[Suite F NIAH] ctx={len(p_ids)} depth={depth_label} key={key} ok={ok} prefill={pre_ms:.0f}ms ({txt[:40]!r})", flush=True)
    return {"passed": f"{passed}/{len(results)}", "rows": results}


def run_suite_g_degradation(engine: Any) -> Dict[str, Any]:
    tests = [
        ("trivia_magna", "What year was the Magna Carta signed? Answer with the year cleanly.", "1215"),
        ("trivia_gold", "What is the chemical symbol and atomic number of Gold?", "79"),
        ("trivia_beethoven", "Which composer wrote Symphony No. 9 in D minor?", "beethoven"),
        ("trivia_jupiter", "Which planet in our solar system is the largest?", "jupiter"),
        ("lang_es", "Translate accurately to Spanish: 'The kernel runs in two gigabytes of memory.'", "gigabytes"),
        ("lang_de", "Translate accurately to German: 'The virtual machine boots quickly from disk.'", "schnell"),
        ("creative_haiku", "Write a 3-line haiku about moonlight on black water.", None),
        ("creative_noir", "Write two vivid sentences opening a rainy detective story.", None),
    ]
    rows = []
    trivia_ok = 0
    for nm, pr, kw in tests:
        raw, _, ts, _ = engine.generate(
            pr, max_new_tokens=160, reasoning_effort="none", temperature=0.6, top_p=0.95,
            max_thinking_tokens=50, min_answer_tokens=80, seed=42, loop_guard=True,
        )
        txt = _clean_text_out(raw)
        hit = (kw in txt.lower()) if kw else (len(txt.strip()) > 20 and not bool(engine.last_stats.get("loop_broken")))
        if nm.startswith("trivia"):
            trivia_ok += int(hit)
        rows.append({"name": nm, "coherent_or_match": hit, "out": txt[:180]})
    print(f"[Suite G Degradation] trivia_hits={trivia_ok}/4 | all_rows={len(rows)}", flush=True)
    return {"trivia_hits": f"{trivia_ok}/4", "rows": rows}


def record_real_expert_trace(model: Any, rtok: oo.RemappedTokenizer, out_bin: Path) -> Dict[str, Any]:
    """Records real (layer, expert_id) routing pairs across 48 looped passes on real coding+chat tokens."""
    trace_bytes = bytearray()
    layers = model.model.language_model.layers
    orig_fw = {}
    for li, layer in enumerate(layers):
        g = layer.mlp.gate
        orig = g.forward
        orig_fw[li] = orig

        def _mk(l_idx: int, base_f):
            def _wrapped(h):
                lg, w, idx = base_f(h)
                # idx shape: [T, top_k]
                flat = idx.detach().reshape(-1).cpu().tolist()
                for e in flat:
                    trace_bytes.append(l_idx & 0xFF)
                    trace_bytes.append(int(e) & 0xFF)
                return lg, w, idx
            return _wrapped

        g.forward = _mk(li, orig)

    corpus = (
        "#include <stdint.h>\n"
        "typedef struct { uint32_t head, tail, cap; uint8_t buf[256]; } ring_t;\n"
        "int ring_push(ring_t *r, uint8_t v){ uint32_t n=(r->head+1u)%r->cap; if(n==r->tail)return -1; r->buf[r->head]=v; r->head=n; return 0; }\n"
        "def quicksort(a):\n    if len(a) <= 1: return a\n    p = a[len(a)//2]\n    return quicksort([x for x in a if x < p]) + [x for x in a if x == p] + quicksort([x for x in a if x > p])\n"
    )
    ids = rtok.apply_chat_template(
        [{"role": "user", "content": f"Explain and optimize this code:\n{corpus}"}],
        tokenize=True, add_generation_prompt=True, reasoning_effort="none", return_dict=False,
    )
    with torch.no_grad():
        _ = model.model.language_model(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda"), use_cache=False)

    for li, layer in enumerate(layers):
        layer.mlp.gate.forward = orig_fw[li]
    orig_fw.clear()

    out_bin.write_bytes(bytes(trace_bytes))
    n_pairs = len(trace_bytes) // 2
    print(f"[Trace] Recorded {n_pairs} real (layer, expert_id) routing events ({len(ids)} tokens x 48 passes x 8 top_k) -> {out_bin}", flush=True)
    return {"events": n_pairs, "tokens": len(ids), "path": str(out_bin)}


def main() -> int:
    oo._release_local_server_vram()
    vocab_data = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    base_tok = AutoTokenizer.from_pretrained(SRC_MODEL)
    rtok = oo.RemappedTokenizer(base_tok, vocab_data["keep_ids"])

    suite_a = run_suite_a_tokenizer(base_tok, rtok)

    t0 = time.time()
    model = oo.load_pruned_model(
        SRC_MODEL,
        str(CKPT_ST),
        vocab_size=len(vocab_data["keep_ids"]),
        experts_per_layer=[48] * 24,
        top_k=8,
        eos_token_id=int(vocab_data["special_map"]["eos_token_id"]),
        device="cuda",
    )
    load_sec = round(time.time() - t0, 2)
    print(f"[Load] OO-48E model loaded on RX 9060 XT in {load_sec}s", flush=True)

    suite_b = run_suite_b_parity(model, PARITY_JSON)
    trace_info = record_real_expert_trace(model, rtok, TRACE_BIN)

    chat_inkling2_p2.install_inkling2_fast_ops()
    _tok_attr_names = (
        "TOK_MESSAGE_MODEL",
        "TOK_CONTENT_TEXT",
        "TOK_END_SAMPLING",
        "TOK_CONTENT_THINKING",
        "TOK_END_MESSAGE",
        "TOK_CONTENT_INVOKE_TOOL_JSON",
    )
    _orig_tok_vals = {name: getattr(chat_inkling2_p2, name) for name in _tok_attr_names}
    for name in _tok_attr_names:
        setattr(chat_inkling2_p2, name, int(vocab_data["special_map"][name]))

    try:
        engine = chat_inkling2_p2.Inkling2GraphEngine(
            model,
            rtok,
            max_cache_len=8192,
            vault_mode="off",
            kv_quant="bf16",
            speculative=False,
            hip_kernels=True,
        )

        # Suite C: 20 executable coding & bug-fix tasks
        c_passed = 0
        c_by_kind = {"c": 0, "python": 0, "bugfix": 0}
        c_details = {}
        c_speeds = []
        for task in CODING_20:
            raw, _, ts, _ = engine.generate(
                task["prompt"], max_new_tokens=420, reasoning_effort="none",
                temperature=0.6, top_p=0.95, top_k=0, max_thinking_tokens=80,
                min_answer_tokens=180, seed=42, loop_guard=True,
            )
            if ts > 0: c_speeds.append(ts)
            code = oo._extract_code(raw)
            ok = oo._run_code_test(task, code)
            c_passed += int(ok)
            kind = "bugfix" if task["name"].startswith("fix_") else ("c" if task["lang"] == "c" else "python")
            c_by_kind[kind] += int(ok)
            c_details[task["name"]] = {"ok": ok, "code": code[:200]}
        suite_c = {
            "pass_at_1": f"{c_passed}/20",
            "c_kernel_passed": f"{c_by_kind['c']}/8",
            "python_passed": f"{c_by_kind['python']}/8",
            "bugfix_passed": f"{c_by_kind['bugfix']}/4",
            "mean_decode_tok_s": round(sum(c_speeds) / max(1, len(c_speeds)), 1),
            "details": c_details,
        }
        print(f"[Suite C Coding20] {suite_c['pass_at_1']} (C={suite_c['c_kernel_passed']}, Py={suite_c['python_passed']}, Fix={suite_c['bugfix_passed']}) @ {suite_c['mean_decode_tok_s']} tok/s", flush=True)

        # Suite D: 12 multi-step math/state/logic tasks
        d_passed = 0
        d_details = {}
        for task in REASONING_12:
            raw, _, _, _ = engine.generate(
                task["prompt"], max_new_tokens=260, reasoning_effort="none",
                temperature=0.6, top_p=0.95, top_k=0, max_thinking_tokens=80,
                min_answer_tokens=120, seed=42, loop_guard=True,
            )
            ext = _extract_ans(raw)
            ok = ext.lower() == task["expected"].lower()
            d_passed += int(ok)
            d_details[task["name"]] = {"ok": ok, "expected": task["expected"], "extracted": ext, "out": _clean_text_out(raw)[:160]}
        suite_d = {"passed": f"{d_passed}/12", "details": d_details}
        print(f"[Suite D Reasoning12] {suite_d['passed']}", flush=True)

        suite_e = run_suite_e_os_json_edge(engine)
        suite_f = run_suite_f_niah(engine, rtok)
        suite_g = run_suite_g_degradation(engine)

        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    finally:
        for name, val in _orig_tok_vals.items():
            setattr(chat_inkling2_p2, name, val)

    del engine, model
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    report = {
        "model": str(CKPT_ST),
        "load_sec": load_sec,
        "peak_gpu_vram_mb": peak_vram_mb,
        "trace_info": trace_info,
        "suite_a_tokenizer": suite_a,
        "suite_b_c99_parity": suite_b,
        "suite_c_coding20": suite_c,
        "suite_d_reasoning12": suite_d,
        "suite_e_os_json_edge": suite_e,
        "suite_f_niah": suite_f,
        "suite_g_degradation": suite_g,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Saved] Torture test report -> {REPORT_JSON}", flush=True)

    _warm_local_server()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
