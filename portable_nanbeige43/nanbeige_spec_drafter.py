#!/usr/bin/env python3
"""
Zero-VRAM Cursor-Guided Prompt-Lookup Suffix Drafter & Exact Lossless Verifier
for Nanbeige4.3-3B-PRIME-VAULT speculative decoding (`T = 5`).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class PromptLookupSuffixDrafter:
    """
    Zero-VRAM cursor-guided multi-occurrence Prompt Lookup Drafter (`n = 5, 4, 3, 2`).
    Tracks up to 16 occurrences per n-gram in O(1) amortized time per token, walks
    sequentially via `cursor_pos`, and gates `n = 2` adaptively with cooldown so
    novel prose incurs zero slowdown while code, JSON, math CoT, and RAG lock on.
    """

    def __init__(
        self,
        prompt_ids: List[int],
        max_draft: int = 4,
        min_ngram: int = 2,
        max_ngram: int = 5,
    ):
        self.max_draft = int(max_draft)
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.tokens: List[int] = []
        self._index: Dict[int, Dict[Tuple[int, ...], List[int]]] = {
            n: {} for n in range(self.min_ngram, self.max_ngram + 1)
        }
        self.cursor_pos: int = -1
        self._last_match_start: int = -1
        self.ema_accept: float = 0.60
        self.n2_cooldown: int = 0
        self.extend(prompt_ids)

    def extend(self, new_tokens: List[int]) -> None:
        n_new = len(new_tokens)
        if n_new > 0:
            self.n2_cooldown = max(0, self.n2_cooldown - n_new)
        for tok in new_tokens:
            pos = len(self.tokens)
            self.tokens.append(int(tok))
            if pos >= self.min_ngram:
                for n in range(self.min_ngram, self.max_ngram + 1):
                    if pos >= n:
                        key = tuple(self.tokens[pos - n : pos])
                        idx_map = self._index[n]
                        lst = idx_map.get(key)
                        if lst is None:
                            idx_map[key] = [pos]
                        else:
                            lst.append(pos)
                            if len(lst) > 16:
                                lst.pop(0)

    def _pick_best_pos(self, positions: Optional[List[int]], total: int) -> Optional[int]:
        if not positions:
            return None
        if self.cursor_pos >= 0:
            best_s: Optional[int] = None
            best_dist = 1 << 30
            lo = self.cursor_pos - 4
            hi = self.cursor_pos + 160
            for s in positions:
                if s >= total - 1:
                    continue
                if lo <= s <= hi:
                    d = abs(s - self.cursor_pos)
                    if d < best_dist:
                        best_dist = d
                        best_s = s
            if best_s is not None:
                return best_s
        for s in reversed(positions):
            if s < total - 1:
                return s
        return None

    def draft(self) -> Optional[Tuple[List[int], int]]:
        total = len(self.tokens)
        if total < self.min_ngram + 2:
            return None
        for n in range(self.max_ngram, self.min_ngram - 1, -1):
            if total < n + 2:
                continue
            if n == 2 and (self.n2_cooldown > 0 or self.ema_accept < 0.40):
                continue
            key = tuple(self.tokens[total - n : total])
            start = self._pick_best_pos(self._index[n].get(key), total)
            if start is None:
                continue
            self._last_match_start = start
            avail = total - start
            return [self.tokens[start + (i % avail)] for i in range(self.max_draft)], n
        return None

    def record_outcome(self, matched_n: int, n_draft_accepted: int) -> None:
        rate = float(n_draft_accepted) / max(float(self.max_draft), 1.0)
        self.ema_accept = 0.80 * self.ema_accept + 0.20 * rate
        if n_draft_accepted >= 1 and self._last_match_start >= 0:
            self.cursor_pos = self._last_match_start + n_draft_accepted + 1
        if matched_n == 2:
            if n_draft_accepted == 0:
                self.n2_cooldown = 16 if self.ema_accept < 0.45 else 5
            else:
                self.n2_cooldown = 0


@torch.no_grad()
def verify_speculative_logits(
    logits_kv: torch.Tensor,
    draft_ids: List[int],
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], int]:
    """
    Exact lossless verification of `K = len(draft_ids) + 1` logits `[K, V]`.
    Returns `(accepted_new_tokens, n_draft_accepted)` where `len(accepted_new_tokens) = n_draft_accepted + 1`.
    """
    D = len(draft_ids)
    assert logits_kv.shape[0] == D + 1

    if temperature is None or temperature <= 0.0:
        preds = logits_kv.argmax(dim=-1).tolist()
        accepted: List[int] = []
        n_draft_ok = 0
        for j in range(D):
            if preds[j] == draft_ids[j]:
                accepted.append(draft_ids[j])
                n_draft_ok += 1
            else:
                accepted.append(int(preds[j]))
                return accepted, n_draft_ok
        accepted.append(int(preds[D]))
        return accepted, n_draft_ok

    def _filter_1d(logits: torch.Tensor) -> torch.Tensor:
        scaled = logits.float() / max(float(temperature), 1e-5)
        if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
            vals, _ = torch.topk(scaled, int(top_k))
            scaled = scaled.masked_fill(scaled < vals[-1], float("-inf"))
        if top_p is not None and 0.0 < float(top_p) < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove = (cum_probs - probs) > float(top_p)
            remove[0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            out = torch.full_like(scaled, float("-inf"))
            out.scatter_(0, sorted_idx, sorted_logits)
            return out
        return scaled

    accepted = []
    n_draft_ok = 0
    for j in range(D):
        flt = _filter_1d(logits_kv[j])
        probs = F.softmax(flt, dim=-1)
        d_tok = draft_ids[j]
        p_d = float(probs[d_tok].item())
        u = float(torch.rand((), device=probs.device, generator=generator).item())
        if u < p_d:
            accepted.append(d_tok)
            n_draft_ok += 1
        else:
            probs[d_tok] = 0.0
            rem = probs.sum()
            if float(rem.item()) <= 1e-12:
                nxt = int(flt.argmax().item())
            else:
                probs = probs / rem
                nxt = int(torch.multinomial(probs, 1, generator=generator).item())
            accepted.append(nxt)
            return accepted, n_draft_ok

    flt_b = _filter_1d(logits_kv[D])
    probs_b = F.softmax(flt_b, dim=-1)
    accepted.append(int(torch.multinomial(probs_b, 1, generator=generator).item()))
    return accepted, n_draft_ok
