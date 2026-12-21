#!/usr/bin/env python3
"""Offline CPU-masked unit tests for InklingEagle3Drafter & InklingEagle3Runtime."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "pipelines"))

from inkling_eagle3 import (
    InklingEagle3Drafter,
    InklingEagle3Runtime,
    ShortlistLMHead,
    save_eagle3_checkpoint,
)


def test_drafter_param_count_and_backward() -> None:
    d = InklingEagle3Drafter()
    n_params = sum(p.numel() for p in d.parameters())
    assert 9_500_000 < n_params < 11_500_000, f"Unexpected param count: {n_params}"

    h = torch.randn(2, 16, 2304)
    e = torch.randn(2, 16, 2304)
    out = d.forward_train(h, e)
    assert out.shape == (2, 16, 2304)
    loss = out.pow(2).mean()
    loss.backward()
    assert d.fc_in.weight.grad is not None
    assert d.fc_out.weight.grad is not None
    assert torch.isfinite(d.fc_in.weight.grad).all()


def test_causal_masking_and_step_decode_parity() -> None:
    torch.manual_seed(0)
    d = InklingEagle3Drafter(hidden_size=128, d_draft=64, num_q_heads=4, num_kv_heads=2, head_dim=16, d_ff=128, max_window=32)
    d.eval()
    h = torch.randn(1, 12, 128)
    e = torch.randn(1, 12, 128)
    y_full = d.forward_train(h, e)

    # Modifying future token must not affect earlier outputs
    h2 = h.clone()
    h2[:, 8:, :] += 5.0
    y_mod = d.forward_train(h2, e)
    assert torch.allclose(y_full[:, :8, :], y_mod[:, :8, :], atol=1e-5)

    # step_decode must match forward_train identically
    kv_k = torch.zeros(1, 2, 32, 16)
    kv_v = torch.zeros(1, 2, 32, 16)
    outs = []
    for t in range(12):
        yt = d.step_decode(h[:, t : t + 1, :], e[:, t : t + 1, :], kv_k, kv_v, t)
        outs.append(yt)
    y_step = torch.cat(outs, dim=1)
    assert torch.allclose(y_full, y_step, atol=1e-5), f"max_diff={(y_full - y_step).abs().max().item()}"


def test_runtime_draft_k4_rollback_and_d2t() -> None:
    torch.manual_seed(42)
    d = InklingEagle3Drafter(hidden_size=64, d_draft=32, num_q_heads=2, num_kv_heads=1, head_dim=16, d_ff=64, max_window=16)
    d2t = torch.tensor([100, 200, 300, 400, 500, 600, 700, 800], dtype=torch.long)

    class FakeHead:
        def argmax_token(self, h: torch.Tensor) -> int:
            idx = int((h.sum()).abs().item() * 100) % len(d2t)
            return int(d2t[idx].item())

    emb_tbl = torch.randn(1000, 64)
    rt = InklingEagle3Runtime(d, FakeHead(), lambda ids: emb_tbl[ids], device="cpu", dtype=torch.float32)

    # Warm with 5 steps
    for i in range(5):
        rt.commit_step(torch.randn(1, 64), 10 + i)
    k_before = rt.kv_k.clone()
    v_before = rt.kv_v.clone()
    pos_before = rt.pos

    drafts = rt.draft_k4(torch.randn(1, 64), 99)
    assert drafts is not None and len(drafts) == 4
    assert all(tok in set(d2t.tolist()) for tok in drafts)
    # KV cache and pos must be restored byte-identically after draft_k4
    assert rt.pos == pos_before
    assert torch.equal(rt.kv_k, k_before)
    assert torch.equal(rt.kv_v, v_before)

    # Adaptive EMA cooldown triggers after repeated poor acceptance
    for _ in range(8):
        rt.record_outcome(0, 1)
    assert rt.draft_k4(torch.randn(1, 64), 99) is None
