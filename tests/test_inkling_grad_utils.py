#!/usr/bin/env python3
"""GPU unit test verifying `differentiable_inkling_logits` parity and bounded VRAM gradients on frozen Inkling-2-Mini."""

from __future__ import annotations

import os
import sys

import pytest
import torch
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from prime_quant import load_prime_safetensors
from chat_inkling2_p2 import install_inkling2_fast_ops
from inkling_engram import CpuEngramTable, EngramInjectionModule
from inkling_grad_utils import capture_original_inkling_ops, differentiable_inkling_logits, native_autograd_ops
from inkling_kan_bridge import InklingKANRecurrenceBridge

CKPT_PATH = "/data/prime_quant_models/inkling2_mini_p3_loop12.safetensors"
MODEL_DIR = "/data/prime_quant_models/Inkling-2-Mini"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not os.path.exists(CKPT_PATH), reason="RX 9060 XT + p3_loop12 required")


def test_differentiable_logits_and_frozen_backbone_gradients():
    capture_original_inkling_ops()
    install_inkling2_fast_ops()
    cfg = AutoConfig.from_pretrained(MODEL_DIR)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration(cfg)
    load_prime_safetensors(model, CKPT_PATH, device="cuda", compute_dtype=torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)

    ids = torch.randint(10, 1000, (1, 128), device="cuda", dtype=torch.long)

    # 1. Exact forward parity (identity bridge vs None)
    bridge = InklingKANRecurrenceBridge(hidden_size=2304, bottleneck_rank=256, grid_size=8, dtype=torch.bfloat16).to("cuda")
    with torch.no_grad():
        l_ref, _ = differentiable_inkling_logits(model, ids, kan_bridge=None, checkpoint_layers=False, logits_slice=slice(-16, None))
        l_id, _ = differentiable_inkling_logits(model, ids, kan_bridge=bridge, checkpoint_layers=False, logits_slice=slice(-16, None))
    assert float((l_ref - l_id).abs().max().item()) == 0.0

    # 2. Gradient through KAN bridge only (detach_before_loop=True) within 16 GB VRAM
    torch.cuda.reset_peak_memory_stats()
    with native_autograd_ops():
        logits, _ = differentiable_inkling_logits(
            model, ids, kan_bridge=bridge, checkpoint_layers=True, detach_before_loop=True, logits_slice=slice(-16, None)
        )
        loss = logits.pow(2).mean()
        loss.backward()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    assert peak_gb < 15.2, f"Peak VRAM exceeded budget: {peak_gb:.2f} GB"
    assert bridge.up_proj.weight.grad is not None and torch.isfinite(bridge.up_proj.weight.grad).all()
    assert float(bridge.up_proj.weight.grad.abs().sum().item()) > 0.0

    # 3. Gradient through CPU Engram + GPU EngramInjectionModule (L0..L2 under no_grad)
    bridge.zero_grad(set_to_none=True)
    tbl = CpuEngramTable(num_buckets=8192, d_engram=256, dtype=torch.bfloat16)
    eng = EngramInjectionModule(hidden_size=2304, d_engram=256, dtype=torch.bfloat16).to("cuda")
    e_cpu, _ = tbl.lookup(ids)
    e_gpu = e_cpu.to("cuda").detach().requires_grad_(True)
    with native_autograd_ops():
        logits_e, gate_v = differentiable_inkling_logits(
            model, ids, engram_mod=eng, engram_vec=e_gpu, engram_layer_idx=2,
            checkpoint_layers=True, detach_before_loop=False, logits_slice=slice(-16, None), track_engram_gate=True,
        )
        assert gate_v is not None and gate_v.shape == (1, 128)
        logits_e.pow(2).mean().backward()
    assert eng.up_proj.weight.grad is not None and torch.isfinite(eng.up_proj.weight.grad).all()
    assert float(eng.up_proj.weight.grad.abs().sum().item()) > 0.0
    assert e_gpu.grad is not None and torch.isfinite(e_gpu.grad).all()
