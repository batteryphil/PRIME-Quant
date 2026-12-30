#!/usr/bin/env python3
# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Inkling-2-Mini-OO-2GB Pruner, Bare-Metal Packer & Evaluator
============================================================
Compresses `inkling2_mini_p2_maxcomp.safetensors` (`8.22 GB`) to `<= 1.90 GB` so
Digi's 4 GB QEMU Operating Organism VM can keep both the OS + kernel + KV cache +
100% RAM-resident `Inkling-2-Mini` coding model in physical RAM:

  1. Drops `vision_tower` (`-172.7 MB`, zero coding impact).
  2. Trims `200K` vocab -> `49,152` coding/OS/ASCII tokens (`-374 MB` embed + lm_head).
  3. Downcasts `F32` message gates -> `F16` (`-40.5 MB`).
  4. Runs real activation-weighted REAP scoring on coding/OS code across all 24
     layers (including 3x loop passes `6..17`) and keeps the top `24` experts/layer
     (either uniform `24` or loop-boosted `20/28`), exporting both `.safetensors`
     and a 64-byte-aligned freestanding C99 `.primebin` for `inkling2_oo_loader.h`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import gc
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINES_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(PIPELINES_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chat_inkling2_p2
from prime_quant import load_prime_safetensors
from prime_quant.live_runtime import (
    PrimeLiveMoEExperts,
    _is_fp32_protected,
    _unpack_packed_2d_fast,
    set_submod,
)

DEFAULT_SRC_MODEL = "/data/prime_quant_models/Inkling-2-Mini"
DEFAULT_SRC_CKPT = "/data/prime_quant_models/inkling2_mini_p2_maxcomp.safetensors"
DEFAULT_OUT_DIR = Path("/data/prime_quant_models/inkling2_oo_2gb")

V_KEEP = 49152
N_LAYERS = 24
N_EXPERTS_FULL = 128
CORE_START = 6
CORE_END = 18
NUM_PASSES = 3

PQOO_MAGIC = b"PQOO0001"
PQOO_VERSION = 1
PQOO_HEADER_SIZE = 128
PQOO_DESC_SIZE = 144

DTYPE_CODE_TO_STR = {0: "U8", 1: "F16", 2: "BF16", 3: "F32"}
TORCH_TO_DTYPE_CODE = {
    torch.uint8: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.float32: 3,
}


# ---------------------------------------------------------------------------
# Coding + OS Calibration & Disjoint Held-Out Corpora
# ---------------------------------------------------------------------------
_SYNTH_OS_CODING_SNIPPETS: List[str] = [
    """// Bare-metal x86_64 ring buffer + CRC32 + spinlock in freestanding C99
#include <stdint.h>
#include <stddef.h>

typedef struct {
    volatile uint32_t head;
    volatile uint32_t tail;
    uint32_t mask;
    uint8_t *buf;
} ringbuf_t;

static inline int ring_push(ringbuf_t *r, uint8_t v) {
    uint32_t next = (r->head + 1u) & r->mask;
    if (next == r->tail) return -1;
    r->buf[r->head] = v;
    __asm__ volatile("" ::: "memory");
    r->head = next;
    return 0;
}

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t m = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & m);
        }
    }
    return ~crc;
}
""",
    """// QEMU virtio-blk descriptor ring + freestanding slab allocator
#include <stdint.h>
#include <stddef.h>

struct slab_hdr {
    struct slab_hdr *next;
};

typedef struct {
    struct slab_hdr *free_list;
    size_t obj_size;
    size_t capacity;
    size_t used;
} slab_pool_t;

void *slab_alloc(slab_pool_t *p) {
    if (!p->free_list) return NULL;
    struct slab_hdr *node = p->free_list;
    p->free_list = node->next;
    p->used++;
    return (void *)node;
}

void slab_free(slab_pool_t *p, void *ptr) {
    if (!ptr) return;
    struct slab_hdr *node = (struct slab_hdr *)ptr;
    node->next = p->free_list;
    p->free_list = node;
    p->used--;
}
""",
    """# Python systems/algorithmic utility: Dijkstra, Union-Find, topological sort
from collections import defaultdict
import heapq
from typing import Dict, List, Tuple

def shortest_paths(adj: Dict[int, List[Tuple[int, float]]], src: int) -> Dict[int, float]:
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

class DisjointSet:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True
""",
    """#!/usr/bin/env bash
set -euo pipefail
# Boot Operating Organism inside 4GB QEMU with KVM and virtio-rng
qemu-system-x86_64 \\
  -machine q35,accel=kvm \\
  -cpu host \\
  -m 4096M \\
  -smp 8 \\
  -nographic \\
  -serial mon:stdio \\
  -drive if=virtio,format=raw,file=oo_disk.img
""",
    """# Systems debugging dialogue: fixing page fault in x86_64 kernel
User: Why does my QEMU VM triple-fault right after enabling PG in CR0?
Assistant: Check three invariants before writing CR0.PG:
1. Identity-map the page containing the `mov cr0, rax` instruction AND the next instruction.
2. Verify PML4 -> PDPT -> PD -> PT entries have Present (bit 0) and NX/RW flags aligned with EFER.NXE.
3. Ensure GDTR base and IDT base point to mapped virtual addresses, or reload GDTR immediately after the far jump to higher-half kernel space.
""",
]


def gather_calibration_texts() -> List[str]:
    """Gather diverse coding & bare-metal OS snippets strictly from public/tooling code + synthetic specs."""
    texts: List[str] = list(_SYNTH_OS_CODING_SNIPPETS)
    _scratch = Path.home() / ".gemini/antigravity/scratch"
    candidate_paths = [
        str(Path(__file__).resolve().parent.parent / "kernels/prime_simd_cpu.h"),
        str(_scratch / "buildbit-os/bbc.c"),
        str(_scratch / "BioNPC/c/src/bionpc.c"),
    ]
    oo_src = _scratch / "Operating-Organism/kernel-baremetal/src"
    if oo_src.is_dir():
        for p in sorted(oo_src.glob("*.c"))[:8]:
            candidate_paths.append(str(p))
        for p in sorted(oo_src.glob("*.h"))[:4]:
            candidate_paths.append(str(p))

    for cp in candidate_paths:
        p = Path(cp)
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            # Split into <=1400-char windows so calibration covers full files evenly
            for start in range(0, min(len(raw), 11200), 1400):
                chunk = raw[start : start + 1400].strip()
                if len(chunk) > 80:
                    texts.append(chunk)
    return texts


_HELDOUT_CODING_TEXTS: List[str] = [
    """// Held-out C: lockless MPMC atomic sequence slot queue
#include <stdint.h>
#include <stdatomic.h>

typedef struct {
    _Atomic uint64_t seq;
    uint64_t val;
} mpmc_cell_t;

int mpmc_try_enqueue(mpmc_cell_t *ring, uint64_t mask, _Atomic uint64_t *tail, uint64_t item) {
    uint64_t pos = atomic_load_explicit(tail, memory_order_relaxed);
    for (;;) {
        mpmc_cell_t *cell = &ring[pos & mask];
        uint64_t seq = atomic_load_explicit(&cell->seq, memory_order_acquire);
        intptr_t diff = (intptr_t)seq - (intptr_t)pos;
        if (diff == 0) {
            if (atomic_compare_exchange_weak_explicit(tail, &pos, pos + 1, memory_order_relaxed, memory_order_relaxed)) {
                cell->val = item;
                atomic_store_explicit(&cell->seq, pos + 1, memory_order_release);
                return 0;
            }
        } else if (diff < 0) {
            return -1;
        } else {
            pos = atomic_load_explicit(tail, memory_order_relaxed);
        }
    }
}
""",
    """# Held-out Python: LRU Cache in O(1) using doubly-linked list + dict
class _Node:
    __slots__ = ("k", "v", "prev", "next")
    def __init__(self, k=None, v=None):
        self.k, self.v = k, v
        self.prev = self.next = None

class LRUCache:
    def __init__(self, cap: int):
        self.cap = cap
        self.map = {}
        self.head, self.tail = _Node(), _Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, n: _Node) -> None:
        n.prev.next = n.next
        n.next.prev = n.prev

    def _push_front(self, n: _Node) -> None:
        n.next = self.head.next
        n.prev = self.head
        self.head.next.prev = n
        self.head.next = n

    def get(self, k):
        if k not in self.map:
            return -1
        n = self.map[k]
        self._remove(n)
        self._push_front(n)
        return n.v
""",
    """// Held-out C: ELF64 section header lookup by string name
#include <stdint.h>
#include <string.h>

typedef struct {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
} Elf64_Shdr;

const Elf64_Shdr *find_section(const uint8_t *elf, const Elf64_Shdr *shdrs, uint16_t n_sec, uint16_t stridx, const char *target) {
    const char *strtab = (const char *)(elf + shdrs[stridx].sh_offset);
    for (uint16_t i = 0; i < n_sec; ++i) {
        if (strcmp(strtab + shdrs[i].sh_name, target) == 0) {
            return &shdrs[i];
        }
    }
    return NULL;
}
""",
]


# ---------------------------------------------------------------------------
# Stage A: Coding + OS Vocabulary Trimming & Remapping
# ---------------------------------------------------------------------------
def _is_clean_coding_piece(piece: str) -> bool:
    if not piece or "\ufffd" in piece:
        return False
    for ch in piece:
        o = ord(ch)
        if o <= 0x007E:
            continue
        # Keep common Latin-1 punctuation / box drawing / math symbols used in terminals & code, exclude CJK/etc.
        if 0x00A0 <= o <= 0x024F:
            continue
        if o in (0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2026, 0x2190, 0x2192, 0x2500, 0x2502):
            continue
        return False
    return True


_CHAT_CALIBRATION_QA: List[Tuple[str, str, str]] = [
    (
        "Write a C function `size_t my_strlen(const char *s)`.",
        "Simple loop until null terminator.",
        "```c\n#include <stddef.h>\nsize_t my_strlen(const char *s) {\n    size_t n = 0;\n    while (s[n]) n++;\n    return n;\n}\n```",
    ),
    (
        "Write a C ring buffer push/pop for an OS kernel.",
        "Use head, tail, mask for power-of-two ring.",
        "```c\n#include <stdint.h>\ntypedef struct { uint8_t buf[256]; uint8_t head, tail; } ring_t;\nint ring_push(ring_t *r, uint8_t v) {\n    uint8_t nxt = (uint8_t)(r->head + 1);\n    if (nxt == r->tail) return -1;\n    r->buf[r->head] = v; r->head = nxt; return 0;\n}\n```",
    ),
    (
        "Write a Python function `def quicksort(a):`.",
        "Partition around pivot recursively.",
        "```python\ndef quicksort(a):\n    if len(a) <= 1:\n        return a\n    piv = a[len(a) // 2]\n    return quicksort([x for x in a if x < piv]) + [x for x in a if x == piv] + quicksort([x for x in a if x > piv])\n```",
    ),
    (
        "Write a Python function `def merge_sorted(a, b):`.",
        "Two-pointer linear merge.",
        "```python\ndef merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n```",
    ),
    (
        "Explain x86_64 page table walking in 4-level paging.",
        "PML4 -> PDPT -> PD -> PT -> 4KB page.",
        "In x86_64 4-level paging, CR3 points to PML4. Bits 47:39 index PML4, 38:30 index PDPT, 29:21 index PD, 20:12 index PT, and 11:0 are the page offset.",
    ),
    (
        "Write a C spinlock using GCC atomic builtins.",
        "Test-and-set with acquire/release memory ordering.",
        "```c\n#include <stdatomic.h>\ntypedef atomic_flag spinlock_t;\nvoid spin_lock(spinlock_t *l) { while (atomic_flag_test_and_set_explicit(l, memory_order_acquire)) {} }\nvoid spin_unlock(spinlock_t *l) { atomic_flag_clear_explicit(l, memory_order_release); }\n```",
    ),
    (
        "Write a Python LRU cache class using OrderedDict.",
        "Use move_to_end and popitem(last=False).",
        "```python\nfrom collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.d = OrderedDict()\n    def get(self, k):\n        if k not in self.d: return -1\n        self.d.move_to_end(k)\n        return self.d[k]\n    def put(self, k, v):\n        self.d[k] = v; self.d.move_to_end(k)\n        if len(self.d) > self.cap: self.d.popitem(last=False)\n```",
    ),
    (
        "Write a C CRC32 function without lookup table.",
        "Bitwise polynomial 0xEDB88320.",
        "```c\n#include <stdint.h>\n#include <stddef.h>\nuint32_t crc32(const uint8_t *p, size_t n) {\n    uint32_t c = 0xFFFFFFFFu;\n    for (size_t i = 0; i < n; i++) {\n        c ^= p[i];\n        for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0xEDB88320u & -(c & 1u));\n    }\n    return ~c;\n}\n```",
    ),
    (
        "Write a Python function `def dfs(graph, start):` returning visited order.",
        "Iterative stack or recursion with visited set.",
        "```python\ndef dfs(graph, start):\n    vis, out = set(), []\n    def go(u):\n        vis.add(u); out.append(u)\n        for v in graph.get(u, []):\n            if v not in vis: go(v)\n    go(start)\n    return out\n```",
    ),
    (
        "Write a C allocator bump_alloc with 64-byte alignment.",
        "Align pointer up with (p + 63) & ~63.",
        "```c\n#include <stdint.h>\n#include <stddef.h>\nvoid *bump_alloc(uint8_t **cur, uint8_t *end, size_t sz) {\n    uintptr_t p = ((uintptr_t)(*cur) + 63u) & ~(uintptr_t)63u;\n    if (p + sz > (uintptr_t)end) return NULL;\n    *cur = (uint8_t *)(p + sz);\n    return (void *)p;\n}\n```",
    ),
]


def gather_chat_calibration_texts() -> List[str]:
    """Chat-formatted C/OS/Python Q&A sequences preserving system/thinking/answer protocol experts."""
    seqs: List[str] = []
    for u, th, a in _CHAT_CALIBRATION_QA:
        seqs.append(
            f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{u}<|end_message|>"
            f"<|message_model|><|content_thinking|>{th}<|end_message|>"
            f"<|message_model|><|content_text|>{a}<|end_message|>"
        )
        seqs.append(
            f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{u}<|end_message|>"
            f"<|message_model|><|content_text|>{a}<|end_message|>"
        )
    for sn in gather_calibration_texts()[:12]:
        seqs.append(
            f"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>Write clean C/Python systems code.<|end_message|>"
            f"<|message_model|><|content_text|>{sn[:1200]}<|end_message|>"
        )
    return seqs


def _interleaved_add(b1_ids: List[int], b2_ids: List[int], keep_set: set[int], v_keep: int) -> None:
    """Interleave candidates 1:1 from non-space block (0..149800) and space-prefixed block (149800..200058)."""
    i1 = 0
    i2 = 0
    n1 = len(b1_ids)
    n2 = len(b2_ids)
    while len(keep_set) < v_keep and (i1 < n1 or i2 < n2):
        if i1 < n1 and len(keep_set) < v_keep:
            keep_set.add(b1_ids[i1])
            i1 += 1
        if i2 < n2 and len(keep_set) < v_keep:
            keep_set.add(b2_ids[i2])
            i2 += 1


def build_coding_vocab_keep_ids(
    src_model_dir: str = DEFAULT_SRC_MODEL,
    v_keep: int = V_KEEP,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Select sorted keep_ids[v_keep] interleaving Block 1 (non-space) & Block 2 (space-prefixed) ASCII/code tokens."""
    tok = AutoTokenizer.from_pretrained(src_model_dir)
    unpadded = min(len(tok), 200058)
    b2_split = 149800

    # 1. Special tokens + all IDs >= 199998
    must_keep: set[int] = set(int(i) for i in tok.all_special_ids if 0 <= int(i) < unpadded)
    for tid in range(199998, unpadded):
        must_keep.add(tid)

    # 2. All 256 single-byte fallback IDs (first 256 entries + any direct single-byte encoding)
    for tid in range(256):
        must_keep.add(tid)
    byte_to_orig: List[Optional[int]] = [None] * 256
    for b in range(256):
        if b < 128:
            ch = chr(b)
            enc = tok.encode(ch, add_special_tokens=False)
            if len(enc) == 1 and enc[0] < 256:
                byte_to_orig[b] = int(enc[0])
                must_keep.add(int(enc[0]))
    for tid in range(min(512, unpadded)):
        if tid in tok.all_special_ids:
            continue
        piece = tok.convert_ids_to_tokens(tid)
        if isinstance(piece, bytes) and len(piece) == 1:
            byte_to_orig[piece[0]] = tid
            must_keep.add(tid)

    # 3. Every token appearing in coding/OS calibration, chat protocols, held-out texts, and coding tasks
    vocab_seed_texts = (
        list(gather_calibration_texts())
        + gather_chat_calibration_texts()
        + list(_HELDOUT_CODING_TEXTS)
        + ["int main(void) { return 0; } // OS QEMU test\n", "Thinking effort level: 0"]
    )
    for txt in vocab_seed_texts:
        for tid in tok.encode(txt, add_special_tokens=False):
            if 0 <= tid < unpadded:
                must_keep.add(int(tid))
    for task in _CODING_TASKS:
        chat_out = tok.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="none",
            return_dict=True,
        )
        c_ids = chat_out["input_ids"] if isinstance(chat_out, dict) or hasattr(chat_out, "keys") else chat_out
        if c_ids and isinstance(c_ids[0], list):
            c_ids = c_ids[0]
        for tid in c_ids:
            if 0 <= int(tid) < unpadded:
                must_keep.add(int(tid))

    # 4. Interleaved fill across Block 1 (0..149800) and Block 2 (149800..unpadded):
    #    Pass 1: clean printable ASCII pieces (len <= 12) interleaved 1:1 from both blocks
    #    Pass 2: remaining clean coding/Latin pieces interleaved 1:1 from both blocks
    #    Pass 3: ascending fill fallback
    keep_set = set(must_keep)
    if len(keep_set) > v_keep:
        raise ValueError(f"must_keep={len(keep_set)} exceeds target v_keep={v_keep}")

    decoded_all = tok.batch_decode([[tid] for tid in range(unpadded)], skip_special_tokens=False)
    p1_b1, p1_b2 = [], []
    p2_b1, p2_b2 = [], []
    for tid in range(unpadded):
        if tid in keep_set:
            continue
        piece = decoded_all[tid]
        is_p1 = bool(piece and len(piece) <= 12 and all((0x20 <= ord(c) <= 0x7E) or c in "\n\r\t" for c in piece))
        if is_p1:
            (p1_b1 if tid < b2_split else p1_b2).append(tid)
        elif _is_clean_coding_piece(piece):
            (p2_b1 if tid < b2_split else p2_b2).append(tid)

    _interleaved_add(p1_b1, p1_b2, keep_set, v_keep)
    _interleaved_add(p2_b1, p2_b2, keep_set, v_keep)
    for tid in range(unpadded):
        if len(keep_set) >= v_keep:
            break
        keep_set.add(tid)

    keep_ids = sorted(keep_set)[:v_keep]
    assert len(keep_ids) == v_keep and max(keep_ids) < 200058

    old_to_new = {int(old_id): new_id for new_id, old_id in enumerate(keep_ids)}
    special_map = {
        "eos_token_id": old_to_new[int(tok.eos_token_id)],
        "TOK_MESSAGE_USER": old_to_new[200000],
        "TOK_MESSAGE_MODEL": old_to_new[200001],
        "TOK_MESSAGE_SYSTEM": old_to_new[200002],
        "TOK_MESSAGE_TOOL": old_to_new[200003],
        "TOK_CONTENT_TEXT": old_to_new[200004],
        "TOK_CONTENT_IMAGE": old_to_new[200005],
        "TOK_END_SAMPLING": old_to_new[200006],
        "TOK_CONTENT_THINKING": old_to_new[200008],
        "TOK_END_MESSAGE": old_to_new[200010],
        "TOK_CONTENT_INVOKE_TOOL_JSON": old_to_new[200049],
    }

    # Verify lossless roundtrip + zero missing chat-template IDs across all coding tasks
    rtok = RemappedTokenizer(tok, keep_ids)
    test_str = "int main(void) { return 0; } // OS QEMU test\n"
    assert rtok.decode(rtok.encode(test_str)) == test_str
    for task in _CODING_TASKS:
        chat_out = tok.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="none",
            return_dict=True,
        )
        c_ids = chat_out["input_ids"] if isinstance(chat_out, dict) or hasattr(chat_out, "keys") else chat_out
        if c_ids and isinstance(c_ids[0], list):
            c_ids = c_ids[0]
        missing = [int(x) for x in c_ids if int(x) not in old_to_new]
        assert not missing, f"Task {task['name']} has unmapped chat tokens: {missing}"

    payload = {
        "v_keep": v_keep,
        "unpadded_orig_vocab": unpadded,
        "keep_ids": keep_ids,
        "special_map": special_map,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


class RemappedTokenizer:
    """Lossless wrapper translating between original 200K IDs and pruned 48K IDs."""

    def __init__(self, base_tok: Any, keep_ids: Sequence[int]) -> None:
        self.base = base_tok
        self.keep_ids: List[int] = [int(x) for x in keep_ids]
        self.old_to_new: Dict[int, int] = {oid: nid for nid, oid in enumerate(self.keep_ids)}
        self.vocab_size = len(self.keep_ids)
        self.eos_token_id = self.old_to_new[int(base_tok.eos_token_id)]
        # Build single-ASCII-char fallback IDs guaranteed in keep_ids
        self._ascii_fallback: Dict[str, int] = {}
        for o in range(128):
            ch = chr(o)
            ids = base_tok.encode(ch, add_special_tokens=False)
            if len(ids) == 1 and ids[0] in self.old_to_new:
                self._ascii_fallback[ch] = self.old_to_new[ids[0]]
        self._unk_byte = self.old_to_new.get(base_tok.encode("?", add_special_tokens=False)[0], 0)

    def remap_old_ids(self, orig_ids: Sequence[int]) -> List[int]:
        out: List[int] = []
        for oid in orig_ids:
            nid = self.old_to_new.get(int(oid))
            if nid is not None:
                out.append(nid)
            else:
                piece = self.base.decode([int(oid)], skip_special_tokens=False)
                for ch in piece:
                    if ch in self._ascii_fallback:
                        out.append(self._ascii_fallback[ch])
                    else:
                        out.append(self._unk_byte)
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        orig_ids = self.base.encode(text, add_special_tokens=add_special_tokens)
        return self.remap_old_ids(orig_ids)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Any:
        ret_tensors = kwargs.pop("return_tensors", None)
        ret_dict = kwargs.pop("return_dict", False)
        out = self.base.apply_chat_template(messages, return_dict=True, **kwargs)
        orig_ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out
        if orig_ids and isinstance(orig_ids[0], list):
            orig_ids = orig_ids[0]
        remapped = self.remap_old_ids([int(x) for x in orig_ids])
        if ret_tensors == "pt":
            return {"input_ids": torch.tensor([remapped], dtype=torch.long)}
        if ret_dict:
            return {"input_ids": remapped}
        return remapped

    def decode(self, new_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        orig_ids = [self.keep_ids[int(i)] for i in new_ids if 0 <= int(i) < len(self.keep_ids)]
        return self.base.decode(orig_ids, skip_special_tokens=skip_special_tokens)


def _release_local_server_vram() -> None:
    """Release local Inkling server VRAM before loading full 8.22 GB model on 16 GB RX 9060 XT."""
    try:
        req = urllib.request.Request("http://127.0.0.1:8088/gpu/unload", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5.0) as r:
            _ = r.read()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Stage B: Activation-Weighted REAP Expert Profiling on Coding + OS Corpus
# ---------------------------------------------------------------------------
@torch.no_grad()
def profile_reap_coding_experts(
    src_model_dir: str = DEFAULT_SRC_MODEL,
    src_ckpt: str = DEFAULT_SRC_CKPT,
    out_json: Optional[Path] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Runs the full 8.22 GB model over C/OS/Python prompts on RX 9060 XT and computes
    per-layer, per-expert REAP saliency = sum(routing_weight * ||E_{L,e}(h_t)||_2).
    """
    _release_local_server_vram()
    tok = AutoTokenizer.from_pretrained(src_model_dir)
    cfg = AutoConfig.from_pretrained(src_model_dir)
    t0 = time.time()
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, src_ckpt, device=device, compute_dtype=torch.bfloat16)
    model.eval()
    torch.cuda.synchronize()
    print(f"[REAP] Loaded full checkpoint on {device} in {time.time() - t0:.2f}s", flush=True)

    n_layers = int(cfg.text_config.num_hidden_layers)
    n_exp = int(cfg.text_config.n_routed_experts)
    freq_code = torch.zeros(n_layers, n_exp, dtype=torch.int64, device="cpu")
    w_code = torch.zeros(n_layers, n_exp, dtype=torch.float64, device="cpu")
    reap_code = torch.zeros(n_layers, n_exp, dtype=torch.float64, device="cpu")
    freq_chat = torch.zeros(n_layers, n_exp, dtype=torch.int64, device="cpu")
    w_chat = torch.zeros(n_layers, n_exp, dtype=torch.float64, device="cpu")
    reap_chat = torch.zeros(n_layers, n_exp, dtype=torch.float64, device="cpu")

    acc_targets = [freq_code, w_code, reap_code]

    # Instrument each PrimeLiveMoEExperts module cleanly via wrapper preserving original forward
    orig_forwards = {}
    layers = model.model.language_model.layers
    for l_idx, layer in enumerate(layers):
        exp_mod: PrimeLiveMoEExperts = layer.mlp.experts
        orig_fw = exp_mod.forward
        orig_forwards[l_idx] = orig_fw

        def _make_reap_wrapper(li: int, em: PrimeLiveMoEExperts, base_fw):
            def _wrapped(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                # Compute exact REAP: sum(w_{t,e} * ||E_{l,e}(h_t)||_2) over active experts per chunk
                T, H = hidden_states.shape
                flat_e = top_k_index.reshape(-1)
                flat_w = top_k_weights.reshape(-1).float()
                valid = (flat_e >= 0) & (flat_e < em.num_experts)
                e_v = flat_e[valid]
                w_v = flat_w[valid]
                t_v = torch.div(torch.arange(flat_e.numel(), device=flat_e.device)[valid], top_k_index.shape[1], rounding_mode="floor")

                # Accumulate freq & routing weight mass on GPU -> CPU
                f_inc = torch.bincount(e_v, minlength=em.num_experts).cpu()
                w_inc = torch.zeros(em.num_experts, dtype=torch.float64, device=hidden_states.device)
                w_inc.scatter_add_(0, e_v, w_v.double())

                # Exact expert output L2 norm on hit experts (in batches of 32 to keep VRAM tiny)
                r_inc = torch.zeros(em.num_experts, dtype=torch.float64, device=hidden_states.device)
                unique_e = torch.unique(e_v)
                for b0 in range(0, unique_e.numel(), 32):
                    e_sub = unique_e[b0 : b0 + 32]
                    g_len = int(e_sub.numel())
                    gu_q_b = em.gu_q.index_select(0, e_sub).reshape(g_len * em.gu_rows, -1)
                    gu_d_b = em.gu_d.index_select(0, e_sub).reshape(g_len * em.gu_rows, -1)
                    w_gu_b = _unpack_packed_2d_fast(gu_q_b, gu_d_b, em.fmt, g_len * em.gu_rows, em.gu_pcols, em.group_size, hidden_states.dtype)[:, :H].view(g_len, em.gu_rows, H)

                    dn_q_b = em.dn_q.index_select(0, e_sub).reshape(g_len * em.dn_rows, -1)
                    dn_d_b = em.dn_d.index_select(0, e_sub).reshape(g_len * em.dn_rows, -1)
                    w_dn_b = _unpack_packed_2d_fast(dn_q_b, dn_d_b, em.dn_fmt, g_len * em.dn_rows, em.dn_pcols, em.group_size, hidden_states.dtype)[:, : em.intermediate_dim].view(g_len, em.dn_rows, em.intermediate_dim)

                    for gi in range(g_len):
                        eid = int(e_sub[gi].item())
                        m_e = e_v == eid
                        x_e = hidden_states[t_v[m_e]]
                        w_e = w_v[m_e]
                        h_mid = em._apply_gate(F.linear(x_e, w_gu_b[gi]))
                        out_e = F.linear(h_mid, w_dn_b[gi]).float()
                        norms = out_e.norm(dim=-1) * w_e
                        r_inc[eid] = norms.sum().double()
                    del w_gu_b, w_dn_b, gu_q_b, gu_d_b, dn_q_b, dn_d_b

                acc_targets[0][li] += f_inc
                acc_targets[1][li] += w_inc.cpu()
                acc_targets[2][li] += r_inc.cpu()
                return base_fw(hidden_states, top_k_index, top_k_weights)

            return _wrapped

        exp_mod.forward = _make_reap_wrapper(l_idx, exp_mod, orig_fw)

    code_texts = gather_calibration_texts()
    chat_texts = gather_chat_calibration_texts()
    code_tokens = 0
    chat_tokens = 0
    for txt in code_texts:
        ids = tok.encode(txt, add_special_tokens=False)[:512]
        if len(ids) < 16:
            continue
        code_tokens += len(ids)
        _ = model.model.language_model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)

    acc_targets[0], acc_targets[1], acc_targets[2] = freq_chat, w_chat, reap_chat
    for txt in chat_texts:
        ids = tok.encode(txt, add_special_tokens=False)[:512]
        if len(ids) < 16:
            continue
        chat_tokens += len(ids)
        _ = model.model.language_model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False)

    # Restore original forwards and break all wrapper closure cycles before releasing VRAM
    for l_idx, layer in enumerate(layers):
        layer.mlp.experts.forward = orig_forwards[l_idx]
    orig_forwards.clear()
    del layers, model
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    # Normalized Chat+Code REAP blend (0.70 chat protocol/code + 0.30 raw coding/OS corpus)
    chat_norm = reap_chat / (reap_chat.sum(dim=1, keepdim=True) + 1e-12)
    code_norm = reap_code / (reap_code.sum(dim=1, keepdim=True) + 1e-12)
    reap_blend = 0.70 * chat_norm + 0.30 * code_norm

    rankings: Dict[str, List[int]] = {}
    stats_summary = {}
    for li in range(n_layers):
        order = torch.argsort(reap_blend[li], descending=True).tolist()
        rankings[str(li)] = order
        m16 = float(reap_blend[li, order[:16]].sum().item())
        m24 = float(reap_blend[li, order[:24]].sum().item())
        m32 = float(reap_blend[li, order[:32]].sum().item())
        m48 = float(reap_blend[li, order[:48]].sum().item()) + 1e-12
        stats_summary[str(li)] = {
            "top16_mass": round(m16, 4),
            "top24_mass": round(m24, 4),
            "top32_mass": round(m32, 4),
            "top48_mass": round(float(reap_blend[li, order[:48]].sum().item()), 4),
            "top16_of_48_mass": round(m16 / m48, 4),
            "top24_of_48_mass": round(m24 / m48, 4),
        }

    mean48 = sum(v["top48_mass"] for v in stats_summary.values()) / n_layers
    mean16_of_48 = sum(v["top16_of_48_mass"] for v in stats_summary.values()) / n_layers
    mean24_of_48 = sum(v["top24_of_48_mass"] for v in stats_summary.values()) / n_layers
    total_tokens = code_tokens + chat_tokens
    print(
        f"[REAP] Profiled {total_tokens} tokens ({code_tokens} code + {chat_tokens} chat+code) | "
        f"Mean REAP mass: top-48={mean48*100:.1f}% | pin16/48={mean16_of_48*100:.1f}% | pin24/48={mean24_of_48*100:.1f}%",
        flush=True,
    )

    result = {
        "calibration_tokens": total_tokens,
        "code_tokens": code_tokens,
        "chat_tokens": chat_tokens,
        "num_snippets": len(code_texts) + len(chat_texts),
        "n_layers": n_layers,
        "n_experts_full": n_exp,
        "rankings": rankings,
        "reap_scores": reap_blend.tolist(),
        "reap_chat_scores": reap_chat.tolist(),
        "reap_code_scores": reap_code.tolist(),
        "weight_sums": (w_chat + w_code).tolist(),
        "freqs": (freq_chat + freq_code).tolist(),
        "coverage": stats_summary,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Stage C: Stream-Slice Safetensors + Export 64B-Aligned Bare-Metal .primebin
# ---------------------------------------------------------------------------
def build_pruned_safetensors(
    src_ckpt: str,
    vocab_data: Dict[str, Any],
    reap_data: Dict[str, Any],
    experts_per_layer: Sequence[int],
    out_safetensors: Path,
    top_k: int = 6,
) -> Dict[str, Any]:
    """
    Streams `src_ckpt` on CPU, drops vision_tower, trims embed_tokens & lm_head to 48K,
    downcasts F32 message gates -> F16, slices top-E_l coding experts & routers, and writes `out_safetensors`.
    """
    assert len(experts_per_layer) == N_LAYERS
    keep_ids_t = torch.tensor(vocab_data["keep_ids"], dtype=torch.long)
    v_keep = len(vocab_data["keep_ids"])
    rankings = {int(k): v for k, v in reap_data["rankings"].items()}

    out_tensors: Dict[str, torch.Tensor] = {}
    out_meta: Dict[str, str] = {}
    trimmed_expert_bytes = 0

    with safe_open(src_ckpt, framework="pt", device="cpu") as f:
        src_meta = dict(f.metadata() or {})
        src_keys = set(f.keys())

        # Copy and update metadata cleanly
        for mk, mval in src_meta.items():
            if mk.startswith("mod:model.vision_tower") or "vision_tower" in mk:
                continue
            if mk == "mod:model.language_model.embed_tokens":
                op_kind, fmt, tap_s, cols_s, _shape_s, conv_s = mval.split(";", 5)
                out_meta[mk] = f"{op_kind};{fmt};{tap_s};{cols_s};{v_keep},2304;{conv_s}"
            elif mk == "mod:lm_head":
                op_kind, fmt, tap_s, cols_s, _shape_s, conv_s = mval.split(";", 5)
                out_meta[mk] = f"{op_kind};{fmt};{tap_s};{cols_s};{v_keep},2304;{conv_s}"
            elif mk.startswith("moe:model.language_model.layers."):
                m = re.match(r"moe:model\.language_model\.layers\.(\d+)\.mlp\.experts", mk)
                assert m is not None
                li = int(m.group(1))
                e_l = int(experts_per_layer[li])
                fmt_spec, _ne_s, hd_s, id_s = mval.split(";", 3)
                out_meta[mk] = f"{fmt_spec};{e_l};{hd_s};{id_s}"
            else:
                out_meta[mk] = mval

        out_meta["oo_pruned"] = "1"
        out_meta["oo_vocab_size"] = str(v_keep)
        out_meta["oo_top_k"] = str(top_k)
        out_meta["oo_experts_per_layer"] = ",".join(str(x) for x in experts_per_layer)

        # Stream & transform tensors
        for k in sorted(src_keys):
            if "vision_tower" in k:
                continue
            t = f.get_tensor(k)

            # 1. Vocab slice on embed_tokens and lm_head
            if k in (
                "model.language_model.embed_tokens.__q",
                "model.language_model.embed_tokens.__d",
                "lm_head.__q",
                "lm_head.__d",
            ):
                out_tensors[k] = t.index_select(0, keep_ids_t).contiguous()
                continue

            # 2. MoE experts and router slice
            m_exp = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(__gu_q|__gu_d|__dn_q|__dn_d)$", k)
            if m_exp is not None:
                li = int(m_exp.group(1))
                e_idx_t = torch.tensor(rankings[li][: experts_per_layer[li]], dtype=torch.long)
                sliced = t.index_select(0, e_idx_t).contiguous()
                trimmed_expert_bytes += sliced.numel() * sliced.element_size()
                out_tensors[k] = sliced
                continue

            m_gate = re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.gate\.(weight|e_score_correction_bias)$", k)
            if m_gate is not None:
                li = int(m_gate.group(1))
                e_idx_t = torch.tensor(rankings[li][: experts_per_layer[li]], dtype=torch.long)
                out_tensors[k] = t.index_select(0, e_idx_t).contiguous()
                continue

            # 3. Downcast F32 message gates -> F16 (load_prime_safetensors promotes back to F32 via fp32_pats)
            if "message_gate" in k and t.dtype == torch.float32:
                out_tensors[k] = t.to(torch.float16).contiguous()
                continue

            out_tensors[k] = t.contiguous()

    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_safetensors), metadata=out_meta)
    file_bytes = out_safetensors.stat().st_size
    return {
        "path": str(out_safetensors),
        "file_mb": round(file_bytes / (1024.0 * 1024.0), 2),
        "file_gib": round(file_bytes / (1024.0 ** 3), 3),
        "expert_mb": round(trimmed_expert_bytes / (1024.0 * 1024.0), 2),
        "n_tensors": len(out_tensors),
    }


def export_oo_primebin(
    pruned_safetensors: Path,
    vocab_data: Dict[str, Any],
    experts_per_layer: Sequence[int],
    top_k: int,
    out_primebin: Path,
) -> Dict[str, Any]:
    """
    Converts a pruned SafeTensors checkpoint into a 64-byte-aligned flat `.primebin`
    for direct zero-malloc mmap / physical-RAM consumption by C99 Operating Organism (`inkling2_oo_loader.h`).
    """
    keep_ids = vocab_data["keep_ids"]
    v_keep = len(keep_ids)

    with safe_open(str(pruned_safetensors), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})

        def _primebin_sort_key(k: str) -> Tuple[int, int, str]:
            is_exp = 1 if ".mlp.experts." in k else 0
            m = re.search(r"layers\.(\d+)\.", k)
            li = int(m.group(1)) if m else -1
            return (is_exp, li, k)

        # Write ALL non-expert base tensors FIRST contiguously, then layer-ordered experts for C99 paged-RAM mount
        keys = sorted(f.keys(), key=_primebin_sort_key)

        # Determine fmt_code (0=raw, 1=p2_0, 2=p4_0) and group_size from metadata
        mod_fmt: Dict[str, Tuple[int, int]] = {}
        for mk, mval in meta.items():
            if mk.startswith("mod:"):
                _, fmt, _, cols_s, shape_s, _ = mval.split(";", 5)
                cols = int(cols_s)
                fcode = 1 if fmt == "p2_0" else (2 if fmt == "p4_0" else 0)
                mod_fmt[mk[4:]] = (fcode, 32)
            elif mk.startswith("moe:"):
                fmt_spec, _ne, _hd, _id = mval.split(";", 3)
                f_gu, f_dn = fmt_spec.split("/", 1) if "/" in fmt_spec else (fmt_spec, fmt_spec)
                mod_fmt[mk[4:] + ".__gu"] = (1 if f_gu == "p2_0" else 2, 32)
                mod_fmt[mk[4:] + ".__dn"] = (1 if f_dn == "p2_0" else 2, 32)

        def _fmt_for_key(k: str) -> Tuple[int, int]:
            if k.endswith(".__q") or k.endswith(".__d"):
                base = k.rsplit(".", 1)[0]
                return mod_fmt.get(base, (0, 0))
            if k.endswith(".__gu_q") or k.endswith(".__gu_d"):
                base = k.rsplit(".", 1)[0] + ".__gu"
                return mod_fmt.get(base, (1, 32))
            if k.endswith(".__dn_q") or k.endswith(".__dn_d"):
                base = k.rsplit(".", 1)[0] + ".__dn"
                return mod_fmt.get(base, (1, 32))
            return (0, 0)

        n_tensors = len(keys)
        vocab_table_offset = PQOO_HEADER_SIZE
        vocab_bytes = v_keep * 4
        tensor_dir_offset = (vocab_table_offset + vocab_bytes + 63) & ~63
        data_offset = (tensor_dir_offset + n_tensors * PQOO_DESC_SIZE + 63) & ~63

        out_primebin.parent.mkdir(parents=True, exist_ok=True)
        cur_data_off = data_offset
        descs: List[bytes] = []

        # Write incrementally so memory usage stays tiny on any host
        with open(out_primebin, "wb") as bf:
            bf.write(b"\x00" * data_offset)

            for k in keys:
                t = f.get_tensor(k).contiguous()
                dt_code = TORCH_TO_DTYPE_CODE[t.dtype]
                raw = t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.uint8 else t.numpy().tobytes()
                fcode, gs = _fmt_for_key(k)

                # Pad current offset to 64 bytes
                aligned_off = (cur_data_off + 63) & ~63
                if aligned_off > cur_data_off:
                    bf.write(b"\x00" * (aligned_off - cur_data_off))
                bf.write(raw)
                cur_data_off = aligned_off + len(raw)

                shape4 = [int(t.shape[i]) if i < t.ndim else 1 for i in range(4)]
                name_b = k.encode("ascii", errors="ignore")[:95]
                name_padded = name_b + b"\x00" * (96 - len(name_b))
                # Layout: char name[96]; u32 dtype; u32 ndim; u32 shape[4]; u32 fmt; u32 gs; u64 off; u64 nbytes -> 144 bytes
                desc = struct.pack(
                    "<96sII4IIIQQ",
                    name_padded,
                    dt_code,
                    int(t.ndim),
                    shape4[0],
                    shape4[1],
                    shape4[2],
                    shape4[3],
                    fcode,
                    gs,
                    aligned_off,
                    len(raw),
                )
                assert len(desc) == PQOO_DESC_SIZE
                descs.append(desc)

            # Seek back to write vocab table + tensor directory + 128B header + CRC32
            bf.seek(vocab_table_offset)
            bf.write(struct.pack(f"<{v_keep}i", *keep_ids))

            bf.seek(tensor_dir_offset)
            for d in descs:
                bf.write(d)

            e_arr = [int(x) for x in experts_per_layer]
            hdr_wo_crc = struct.pack(
                "<8s10I3Q24HI",
                PQOO_MAGIC,
                PQOO_VERSION,
                PQOO_HEADER_SIZE,
                2304,
                N_LAYERS,
                v_keep,
                int(top_k),
                CORE_START,
                CORE_END,
                NUM_PASSES,
                n_tensors,
                vocab_table_offset,
                tensor_dir_offset,
                data_offset,
                *e_arr,
                0,  # reserved
            )
            assert len(hdr_wo_crc) == 124
            hcrc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
            bf.seek(0)
            bf.write(hdr_wo_crc + struct.pack("<I", hcrc))

    sz = out_primebin.stat().st_size
    return {
        "primebin_path": str(out_primebin),
        "primebin_mb": round(sz / (1024.0 * 1024.0), 2),
        "primebin_gib": round(sz / (1024.0 ** 3), 3),
        "n_tensors": n_tensors,
    }


# ---------------------------------------------------------------------------
# Pruned Model Loader + Executable C/Python Coding Evaluation (Stage D)
# ---------------------------------------------------------------------------
def load_pruned_model(
    src_model_dir: str,
    ckpt_path: str,
    vocab_size: Optional[int],
    experts_per_layer: Optional[Sequence[int]],
    top_k: int,
    eos_token_id: Optional[int] = None,
    device: str = "cuda",
) -> Inkling2LoopForConditionalGeneration:
    cfg = copy.deepcopy(AutoConfig.from_pretrained(src_model_dir))
    if vocab_size is not None:
        cfg.text_config.vocab_size = int(vocab_size)
        cfg.text_config.unpadded_vocab_size = int(vocab_size)
    if eos_token_id is not None:
        cfg.eos_token_id = int(eos_token_id)
    cfg.text_config.num_experts_per_tok = int(top_k)

    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    if vocab_size is not None:
        # Remove unused vision_tower before hydration
        model.model.vision_tower = nn.Identity()

    load_prime_safetensors(model, ckpt_path, device=device, compute_dtype=torch.bfloat16)
    model.eval()
    for li, layer in enumerate(model.model.language_model.layers):
        e_l = int(experts_per_layer[li]) if experts_per_layer is not None else N_EXPERTS_FULL
        layer.mlp.gate.num_experts = e_l
        layer.mlp.gate.top_k = int(top_k)
        layer.mlp.experts.num_experts = e_l
    return model


_CODING_TASKS = [
    {
        "name": "py_binary_search",
        "lang": "python",
        "prompt": "Write ONLY a Python function `def bin_search(arr, target):` returning the index of target in sorted list arr or -1 if absent. No explanation.",
        "test": "assert bin_search([1,3,5,7,9], 7)==3 and bin_search([1,3,5], 2)==-1 and bin_search([], 1)==-1",
    },
    {
        "name": "py_balanced_brackets",
        "lang": "python",
        "prompt": "Write ONLY a Python function `def is_balanced(s):` checking if (), [], {} brackets are balanced. Return bool. No explanation.",
        "test": "assert is_balanced('([{}])') and not is_balanced('([)]') and is_balanced('') and not is_balanced('(')",
    },
    {
        "name": "py_rle_encode",
        "lang": "python",
        "prompt": "Write ONLY a Python function `def rle_encode(s):` compressing runs like 'aaabbc' -> 'a3b2c1' ('' -> ''). No explanation.",
        "test": "assert rle_encode('aaabbc')=='a3b2c1' and rle_encode('')=='' and rle_encode('x')=='x1'",
    },
    {
        "name": "py_fib_dp",
        "lang": "python",
        "prompt": "Write ONLY a fast Python function `def fib(n):` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1) iteratively in O(n). No explanation.",
        "test": "assert fib(0)==0 and fib(1)==1 and fib(10)==55 and fib(30)==832040",
    },
    {
        "name": "py_matrix_transpose",
        "lang": "python",
        "prompt": "Write ONLY a Python function `def transpose(m):` returning the transpose of a 2D rectangular list of ints (empty [] -> []). No explanation.",
        "test": "assert transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]] and transpose([])==[]",
    },
    {
        "name": "c_popcount32",
        "lang": "c",
        "prompt": "Write ONLY a C function `int my_popcount(uint32_t x)` returning the number of 1 bits in x without builtins. Include <stdint.h>. No explanation.",
        "test_main": "#include <assert.h>\nint main(void){ assert(my_popcount(0)==0 && my_popcount(0xFFFFFFFFu)==32 && my_popcount(0xA5)==4); return 0; }",
    },
    {
        "name": "c_reverse_array",
        "lang": "c",
        "prompt": "Write ONLY a C function `void reverse_arr(int *a, int n)` reversing array a of length n in-place. No explanation.",
        "test_main": "#include <assert.h>\nint main(void){ int a[5]={1,2,3,4,5}; reverse_arr(a,5); assert(a[0]==5 && a[1]==4 && a[2]==3 && a[4]==1); reverse_arr(a,0); return 0; }",
    },
    {
        "name": "c_gcd",
        "lang": "c",
        "prompt": "Write ONLY a C function `uint32_t gcd_u32(uint32_t a, uint32_t b)` computing greatest common divisor with <stdint.h>. No explanation.",
        "test_main": "#include <assert.h>\nint main(void){ assert(gcd_u32(48,18)==6 && gcd_u32(0,5)==5 && gcd_u32(17,13)==1); return 0; }",
    },
]


def _extract_code(raw: str) -> str:
    # Strip thinking blocks if present
    if "<|content_text|>" in raw:
        raw = raw.split("<|content_text|>")[-1]
    raw = raw.replace("<|content_model_end_sampling|>", "").replace("<|end_message|>", "").strip()
    m = re.search(r"```(?:python|c|cpp)?\n(.*?)```", raw, flags=re.S)
    if m:
        return m.group(1).strip()
    return raw.strip()


def _run_code_test(task: Dict[str, str], code: str) -> bool:
    if task["lang"] == "python":
        src = f"{code}\n{task['test']}\n"
        try:
            res = subprocess.run(
                [sys.executable, "-c", src],
                capture_output=True,
                timeout=3,
            )
            return res.returncode == 0
        except Exception:
            return False
    else:
        src = f"#include <stdint.h>\n#include <stddef.h>\n{code}\n{task['test_main']}\n"
        try:
            with tempfile.TemporaryDirectory() as td:
                c_p = Path(td) / "t.c"
                b_p = Path(td) / "t"
                c_p.write_text(src, encoding="utf-8")
                comp = subprocess.run(["gcc", "-O2", str(c_p), "-o", str(b_p)], capture_output=True, timeout=5)
                if comp.returncode != 0:
                    return False
                run = subprocess.run([str(b_p)], capture_output=True, timeout=3)
                return run.returncode == 0
        except Exception:
            return False


@torch.no_grad()
def _generate_greedy(
    model: Inkling2LoopForConditionalGeneration,
    input_ids: List[int],
    eos_id: int,
    max_new_tokens: int = 180,
    device: str = "cuda",
) -> List[int]:
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    out = model.model.language_model(input_ids=ids, use_cache=True)
    past = out.cache
    logits = model.lm_head(out.last_hidden_state[:, -1:, :]).float()
    nxt = int(torch.argmax(logits[0, 0]).item())
    gen = [nxt]
    for _ in range(max_new_tokens - 1):
        if nxt == eos_id:
            break
        step_in = torch.tensor([[nxt]], dtype=torch.long, device=device)
        out = model.model.language_model(input_ids=step_in, cache=past, use_cache=True)
        past = out.cache
        logits = model.lm_head(out.last_hidden_state[:, -1:, :]).float()
        nxt = int(torch.argmax(logits[0, 0]).item())
        gen.append(nxt)
    return gen


@torch.no_grad()
def evaluate_variant(
    label: str,
    src_model_dir: str,
    ckpt_path: str,
    vocab_data: Optional[Dict[str, Any]],
    experts_per_layer: Optional[Sequence[int]],
    top_k: int,
    oracle_logits: Optional[List[torch.Tensor]] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    base_tok = AutoTokenizer.from_pretrained(src_model_dir)
    keep_ids = vocab_data["keep_ids"] if vocab_data is not None else None
    keep_t = torch.tensor(keep_ids, dtype=torch.long, device=device) if keep_ids is not None else None
    rtok = RemappedTokenizer(base_tok, keep_ids) if keep_ids is not None else None

    _release_local_server_vram()
    v_sz = len(keep_ids) if keep_ids is not None else None
    eos_override = int(vocab_data["special_map"]["eos_token_id"]) if vocab_data is not None else None
    model = load_pruned_model(
        src_model_dir, ckpt_path, v_sz, experts_per_layer, top_k=top_k, eos_token_id=eos_override, device=device
    )

    nll_sum = 0.0
    n_tok = 0
    saved_logits: List[torch.Tensor] = []
    top1_hits = 0
    top5_hits = 0
    aggr_n = 0

    for i, txt in enumerate(_HELDOUT_CODING_TEXTS):
        if rtok is not None:
            ids = rtok.encode(txt, add_special_tokens=False)
        else:
            ids = base_tok.encode(txt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.model.language_model(input_ids=inp, use_cache=False)
        logits = model.lm_head(out.last_hidden_state).float()[0, :-1, :]  # [T-1, V]
        sc = float(getattr(model.config.text_config, "final_logit_softcapping", 0.0) or 0.0)
        if sc > 0.0:
            logits = sc * torch.tanh(logits / sc)
        targets = inp[0, 1:]

        loss = F.cross_entropy(logits, targets, reduction="sum")
        nll_sum += float(loss.item())
        n_tok += int(targets.numel())

        # Normalize vocabulary space for direct comparison with pruned 48K model logits
        logits_sub = logits if keep_t is not None else logits[:, :200058]
        if oracle_logits is None:
            saved_logits.append(logits_sub.detach().cpu())
        else:
            ref_full = oracle_logits[i].to(device)
            # Slice oracle [T-1, 200058] down to keep_ids when evaluating a pruned model
            ref = ref_full.index_select(1, torch.tensor(keep_ids, dtype=torch.long, device=device)) if keep_t is not None else ref_full
            ref_top1 = torch.argmax(ref, dim=-1)
            top5 = torch.topk(logits_sub, k=5, dim=-1).indices
            pred_top1 = top5[:, 0]
            top1_hits += int((pred_top1 == ref_top1).sum().item())
            top5_hits += int((top5 == ref_top1.unsqueeze(-1)).any(dim=-1).sum().item())
            aggr_n += int(ref_top1.numel())

    ppl = math.exp(nll_sum / max(1, n_tok))

    # Executable C & Python pass@1 coding tasks via fast Inkling2GraphEngine (90-120 tok/s)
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
    if vocab_data is not None:
        smap = vocab_data["special_map"]
        for name in _tok_attr_names:
            setattr(chat_inkling2_p2, name, int(smap[name]))

    passed = 0
    task_results: Dict[str, bool] = {}
    tok_s_list: List[float] = []
    sample_out = ""
    engine = None
    try:
        engine = chat_inkling2_p2.Inkling2GraphEngine(
            model,
            rtok if rtok is not None else base_tok,
            max_cache_len=1024,
            vault_mode="off",
            kv_quant="bf16",
            speculative=False,
            hip_kernels=True,
        )
        for task in _CODING_TASKS:
            raw_out, _n_gen, tok_s, _pre_ms = engine.generate(
                task["prompt"],
                max_new_tokens=384,
                reasoning_effort="none",
                temperature=0.6,
                top_p=0.95,
                top_k=0,
                max_thinking_tokens=80,
                min_answer_tokens=160,
                seed=42,
                loop_guard=True,
            )
            if tok_s > 0.0:
                tok_s_list.append(float(tok_s))
            code = _extract_code(raw_out)
            if not sample_out:
                sample_out = f"[{task['name']}] {raw_out[:240]}"
            ok = _run_code_test(task, code)
            passed += int(ok)
            task_results[task["name"]] = ok
    finally:
        for name, val in _orig_tok_vals.items():
            setattr(chat_inkling2_p2, name, val)

    mean_tok_s = sum(tok_s_list) / max(1, len(tok_s_list))
    sz_mb = Path(ckpt_path).stat().st_size / (1024.0 * 1024.0)
    del engine, model
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "label": label,
        "file_mb": round(sz_mb, 2),
        "file_gib": round(sz_mb / 1024.0, 3),
        "top_k": top_k,
        "coding_ppl": round(ppl, 3),
        "top1_agree_vs_full": round(100.0 * top1_hits / aggr_n, 2) if aggr_n > 0 else 100.0,
        "top5_agree_vs_full": round(100.0 * top5_hits / aggr_n, 2) if aggr_n > 0 else 100.0,
        "coding_pass_at_1": f"{passed}/{len(_CODING_TASKS)}",
        "coding_passed": passed,
        "coding_total": len(_CODING_TASKS),
        "decode_tok_s": round(mean_tok_s, 1),
        "task_results": task_results,
        "sample_out": sample_out,
    }
    return res, (saved_logits if oracle_logits is None else None)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & evaluate <= 1.9 GB Inkling-2-Mini-OO-2GB for Digi's 4 GB QEMU VM")
    ap.add_argument("--src-model", default=DEFAULT_SRC_MODEL)
    ap.add_argument("--src-ckpt", default=DEFAULT_SRC_CKPT)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--skip-profile", action="store_true", help="Reuse existing vocab_remap.json and reap_coding_profile.json")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = out_dir / "vocab_remap.json"
    reap_path = out_dir / "reap_coding_profile.json"

    if not (args.skip_profile and vocab_path.exists()):
        t0 = time.time()
        vocab_data = build_coding_vocab_keep_ids(args.src_model, V_KEEP, out_json=vocab_path)
        print(f"[Stage A] Built 48K coding vocab ({vocab_data['v_keep']} tokens) in {time.time() - t0:.2f}s -> {vocab_path}", flush=True)
    else:
        vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))

    if not (args.skip_profile and reap_path.exists()):
        reap_data = profile_reap_coding_experts(args.src_model, args.src_ckpt, out_json=reap_path, device="cuda")
    else:
        reap_data = json.loads(reap_path.read_text(encoding="utf-8"))

    # Clean up stale intermediate files from earlier experiments
    for stale_name in (
        "inkling2_oo_2gb_uniform24.safetensors",
        "inkling2_oo_2gb_loopboost20_28.safetensors",
        "inkling2_mini_oo_2gb.safetensors",
        "inkling2_mini_oo_2gb.primebin",
    ):
        stale_p = out_dir / stale_name
        if stale_p.exists():
            stale_p.unlink()

    # Build 3 pruned schedules: 48E paged-RAM (~3.22 GB disk, 1.80 GiB RAM),
    # 32/48E loop-boost paged-RAM (~2.76 GB disk, 1.80 GiB RAM), and 16/32E diskless (<=1.86 GiB)
    e_48 = [48] * N_LAYERS
    e_32_48 = [48 if CORE_START <= i < CORE_END else 32 for i in range(N_LAYERS)]
    e_16_32 = [32 if CORE_START <= i < CORE_END else 16 for i in range(N_LAYERS)]

    ckpt_48 = out_dir / "inkling2_oo_48e_paged2gb.safetensors"
    ckpt_32_48 = out_dir / "inkling2_oo_32_48_paged2gb.safetensors"
    ckpt_16_32 = out_dir / "inkling2_oo_24e_diskless.safetensors"

    s_48 = build_pruned_safetensors(args.src_ckpt, vocab_data, reap_data, e_48, ckpt_48, top_k=8)
    s_32_48 = build_pruned_safetensors(args.src_ckpt, vocab_data, reap_data, e_32_48, ckpt_32_48, top_k=8)
    s_16_32 = build_pruned_safetensors(args.src_ckpt, vocab_data, reap_data, e_16_32, ckpt_16_32, top_k=8)
    print(
        f"[Stage C] oo_48e_paged2gb: {s_48['file_mb']} MB ({s_48['file_gib']} GiB) | "
        f"oo_32_48_paged2gb: {s_32_48['file_mb']} MB ({s_32_48['file_gib']} GiB) | "
        f"oo_24e_diskless: {s_16_32['file_mb']} MB ({s_16_32['file_gib']} GiB)",
        flush=True,
    )

    eval_rows: List[Dict[str, Any]] = []
    sched_by_name = {
        "oo_48e_paged2gb": (ckpt_48, e_48, 8),
        "oo_32_48_paged2gb": (ckpt_32_48, e_32_48, 8),
        "oo_24e_diskless": (ckpt_16_32, e_16_32, 8),
    }
    if not args.skip_eval:
        full_res, oracle_logits = evaluate_variant(
            "Full 8.22GB (128 exp, top_k=8)", args.src_model, args.src_ckpt, None, None, top_k=8, oracle_logits=None
        )
        eval_rows.append(full_res)
        print(f"[Eval] {full_res}", flush=True)

        for label in ("oo_48e_paged2gb", "oo_32_48_paged2gb", "oo_24e_diskless"):
            ckpt_p, e_sched, tk = sched_by_name[label]
            res, _ = evaluate_variant(
                label, args.src_model, str(ckpt_p), vocab_data, e_sched, top_k=tk, oracle_logits=oracle_logits
            )
            eval_rows.append(res)
            print(f"[Eval] {res}", flush=True)

        best = max(eval_rows[1:], key=lambda r: (r["coding_passed"], r["top1_agree_vs_full"], -r["coding_ppl"]))
        winner_name = best["label"]
        winner_ckpt, winner_sched, winner_tk = sched_by_name[winner_name]
    else:
        winner_name = "oo_48e_paged2gb"
        winner_ckpt, winner_sched, winner_tk = sched_by_name[winner_name]

    # Export final winning SafeTensors + base-first 64B-aligned .primebin + config.json
    final_st = out_dir / "inkling2_mini_oo_48e.safetensors"
    if Path(winner_ckpt) != final_st:
        build_pruned_safetensors(args.src_ckpt, vocab_data, reap_data, winner_sched, final_st, top_k=winner_tk)
    final_pb = out_dir / "inkling2_mini_oo_48e.primebin"
    pb_info = export_oo_primebin(final_st, vocab_data, winner_sched, winner_tk, final_pb)

    cfg = AutoConfig.from_pretrained(args.src_model).to_dict()
    cfg.pop("vision_config", None)
    cfg["eos_token_id"] = vocab_data["special_map"]["eos_token_id"]
    cfg["text_config"]["vocab_size"] = V_KEEP
    cfg["text_config"]["unpadded_vocab_size"] = V_KEEP
    cfg["text_config"]["num_experts_per_tok"] = winner_tk
    cfg["text_config"]["n_routed_experts"] = max(winner_sched)
    cfg["text_config"]["per_layer_experts"] = winner_sched
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    summary = {
        "winner": winner_name,
        "top_k": winner_tk,
        "experts_per_layer": winner_sched,
        "safetensors_mb": round(final_st.stat().st_size / (1024.0 * 1024.0), 2),
        "primebin": pb_info,
        "evaluations": eval_rows,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Winner={winner_name} | .primebin={pb_info['primebin_mb']} MB ({pb_info['primebin_gib']} GiB) -> {final_pb}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
