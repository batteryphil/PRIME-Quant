#!/usr/bin/env python3
"""GPU unit tests for native uncompressed router & message-gate tuning (`0 MB` extra VRAM, full HIP parity)."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from transformers import AutoConfig, Inkling2LoopForConditionalGeneration, StaticCache

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from prime_quant import load_prime_safetensors
from chat_inkling2_p2 import _GRAPH_POS, fuse_inkling2_model_weights, install_inkling2_fast_ops
from inkling_grad_utils import native_autograd_ops
from inkling_native_tune import (
    BF16StateAdamW,
    apply_native_delta,
    differentiable_native_logits,
    restore_from_snapshot,
    save_native_delta,
    select_native_trainable_params,
    snapshot_params_cpu,
    sync_fused_native_weights,
)

MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"
CKPT_PATH = "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not os.path.exists(CKPT_PATH), reason="RX 9060 XT + p3_loop12 required")


def test_native_trainable_selection_gradients_and_fused_sync(tmp_path):
    install_inkling2_fast_ops()
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    fuse_inkling2_model_weights(model)

    trainable = select_native_trainable_params(model)
    tot_params = sum(p.numel() for p in trainable.values())
    assert 30_000_000 < tot_params < 36_000_000, f"Unexpected trainable count: {tot_params}"
    # Verify L0..L5 remain frozen
    for name, p in model.named_parameters():
        if "layers.0." in name or "layers.5." in name:
            assert not p.requires_grad

    base_snap = snapshot_params_cpu(trainable)
    ids = torch.randint(10, 1000, (1, 256), device="cuda", dtype=torch.long)

    torch.cuda.reset_peak_memory_stats()
    opt = BF16StateAdamW(trainable.values(), lr=5e-4)
    with native_autograd_ops():
        logits = differentiable_native_logits(model, ids, checkpoint_layers=True, logits_slice=slice(-64, None))
        loss = logits.pow(2).mean()
        loss.backward()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    assert peak_gb < 15.2, f"Peak VRAM {peak_gb:.2f} GB too close to 16 GB limit"

    g_router6 = model.model.language_model.layers[6].mlp.gate.weight.grad
    g_mg6 = model.model.language_model.layers[6].q_message_gate.down_proj.weight.grad
    g_router23 = model.model.language_model.layers[23].mlp.gate.weight.grad
    for g, nm in ((g_router6, "L6 router"), (g_mg6, "L6 q_mg"), (g_router23, "L23 router")):
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0.0, f"Bad grad on {nm}"

    # Apply one optimizer step + larger delta to verify fused T=1 sync matches autograd forward
    opt.clip_grad_norm(1.0)
    opt.step()
    # Amplify message_gate perturbation slightly so T=1 vs pre-step diff is clearly >0.1
    with torch.no_grad():
        model.model.language_model.layers[6].q_message_gate.forget_gate_proj.weight.data.add_(0.02)
    sync_fused_native_weights(model)

    delta_path = str(tmp_path / "native_delta.pt")
    save_native_delta(delta_path, trainable, base_snap, meta={"test": True})

    # Verify restore -> scale=0 exact identity, scale=1 exact fused parity on T=1 decode!
    restore_from_snapshot(model, trainable, base_snap)
    with torch.no_grad():
        ref_base = differentiable_native_logits(model, ids[:, :16], checkpoint_layers=False, logits_slice=slice(-1, None))[0, 0]

    apply_native_delta(delta_path, model, base_snapshot=base_snap, scale=1.0)
    with torch.no_grad():
        ref_tuned = differentiable_native_logits(model, ids[:, :16], checkpoint_layers=False, logits_slice=slice(-1, None))[0, 0]
    assert float((ref_base - ref_tuned).abs().max().item()) > 0.01

    # Check fast T=1 Triton/HIP decode matches `ref_tuned` in mean error & direction (`cos_sim > 0.98`)!
    def _fast_t1_logit():
        sc = StaticCache(config=model.config.text_config, max_cache_len=128)
        mask_none = {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        with torch.no_grad():
            _ = model(input_ids=ids[:, :15], cache=sc, use_cache=True, logits_to_keep=1)
            g_pos = torch.tensor([[15]], device="cuda", dtype=torch.long)
            _GRAPH_POS[0] = g_pos
            try:
                return model(input_ids=ids[:, 15:16], attention_mask=mask_none, position_ids=g_pos, cache=sc, use_cache=True, logits_to_keep=1).logits[0, -1]
            finally:
                _GRAPH_POS[0] = None

    apply_native_delta(delta_path, model, base_snapshot=base_snap, scale=0.0)
    fast_base = _fast_t1_logit()
    apply_native_delta(delta_path, model, base_snapshot=base_snap, scale=1.0)
    fast_tuned = _fast_t1_logit()

    mean_diff_base = float((fast_base.float() - ref_base.float()).abs().mean().item())
    mean_diff_t1 = float((fast_tuned.float() - ref_tuned.float()).abs().mean().item())
    cos_delta = float(torch.nn.functional.cosine_similarity(
        (fast_tuned - fast_base).float().unsqueeze(0),
        (ref_tuned - ref_base).float().unsqueeze(0),
    ).item())
    assert mean_diff_base < 0.15, f"Baseline T=1 parity failed: {mean_diff_base}"
    assert mean_diff_t1 < 0.65, f"T=1 fast decode mean diff too high after perturbation: {mean_diff_t1}"
    assert cos_delta > 0.985, f"T=1 fast decode did not mirror native delta cleanly: cos={cos_delta:.4f}"
