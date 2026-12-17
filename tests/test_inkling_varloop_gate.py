#!/usr/bin/env python3
"""CPU unit tests for `RLFVarLoopGate`, gradient flow, checkpoint roundtrip, and halting thresholds."""

from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.nn as nn
import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_varloop_gate import (
    RLFVarLoopGate,
    VarLoopGenerateWrapper,
    _copy_cache_step,
    forward_varloop_training,
    load_varloop_gate,
    save_varloop_gate,
)


def _make_tiny_varloop_model(monkeypatch):
    cfg = mik.Inkling2LoopTextConfig(
        vocab_size=128,
        unpadded_vocab_size=128,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        d_rel=4,
        rel_extent=32,
        sliding_window_size=16,
        local_layer_ids=[0, 1, 2, 3, 4],
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        loop_config={"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
    )
    cfg._attn_implementation = "eager"

    # Patch tiny Inkling2LoopTextModel config into minimal mock wrapper compatible with Inkling2LoopForConditionalGeneration
    model = mik.Inkling2LoopForConditionalGeneration(
        mik.Inkling2LoopConfig(
            text_config=cfg.to_dict(),
            vision_config={"text_hidden_size": 32, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2},
            mtp_config={"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 32},
            tie_word_embeddings=False,
        )
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_zero_init_identity_and_save_load_roundtrip():
    torch.manual_seed(0)
    gate = RLFVarLoopGate(hidden_size=32, bottleneck=8, extra_passes=2)
    h_prev = torch.randn(1, 5, 32)
    bs_prev = torch.randn(1, 5, 2, 32)
    h_core = torch.randn(1, 5, 32)
    bs_core = torch.randn(1, 5, 2, 32)

    for k in range(2):
        h_n, bs_n = gate.apply_step(k, h_prev, bs_prev, h_core, bs_core)
        assert torch.allclose(h_n, h_prev, atol=0.0, rtol=0.0)
        assert torch.allclose(bs_n, bs_prev, atol=0.0, rtol=0.0)
        assert torch.allclose(gate.adapt_msg(k, h_prev), h_prev, atol=0.0, rtol=0.0)
    assert torch.allclose(gate.apply_p2_exit(h_prev), h_prev, atol=0.0, rtol=0.0)

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        save_varloop_gate(tmp.name, gate, meta={"epoch": 1})
        loaded, meta = load_varloop_gate(tmp.name, device="cpu", dtype=torch.float32)
        assert meta["epoch"] == 1
        assert loaded.use_msg_proj and loaded.enable_p2_exit
        h_l, _ = loaded.apply_step(0, h_prev, bs_prev, h_core, bs_core)
        assert torch.allclose(h_l, h_prev, atol=1e-6)

    # Backwards-compatibility check: v1 checkpoint missing use_msg_proj / enable_p2_exit
    gate_v1 = RLFVarLoopGate(hidden_size=32, bottleneck=8, extra_passes=2, use_msg_proj=False, enable_p2_exit=False)
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp_v1:
        torch.save(
            {
                "config": {"hidden_size": 32, "bottleneck": 8, "extra_passes": 2},
                "state_dict": {k: v.detach().cpu().to(torch.bfloat16) for k, v in gate_v1.state_dict().items()},
                "meta": {"v": 1},
            },
            tmp_v1.name,
        )
        loaded_v1, meta_v1 = load_varloop_gate(tmp_v1.name, device="cpu", dtype=torch.float32)
        assert meta_v1["v"] == 1
        assert (not loaded_v1.use_msg_proj) and (not loaded_v1.enable_p2_exit)


def test_forward_varloop_training_gradients_with_frozen_backbone(monkeypatch):
    torch.manual_seed(42)
    model = _make_tiny_varloop_model(monkeypatch)
    gate = RLFVarLoopGate(hidden_size=32, bottleneck=8, extra_passes=2, use_msg_proj=True, enable_p2_exit=True).float()

    x = torch.randint(0, 128, (1, 10))
    # First check strict bit-exact identity at init on end-to-end forward
    with torch.no_grad():
        h_p3, extra_h, halt_logits = forward_varloop_training(model, gate, x, checkpoint_extra=False)
    assert len(extra_h) == 2 and len(halt_logits) == 2
    assert torch.allclose(extra_h[0], h_p3, atol=1e-5)
    assert torch.allclose(extra_h[1], h_p3, atol=1e-5)

    # Nudge alphas slightly away from zero and exercise return_p2=True (both p2_exit + msg_proj + extra passes)
    gate.alphas[0].data.fill_(0.25)
    gate.alphas[1].data.fill_(0.25)
    h_p2, h_p3_b, extra_h, p2_halt, halt_logits = forward_varloop_training(
        model, gate, x, checkpoint_extra=True, return_p2=True
    )
    assert h_p2.shape == h_p3_b.shape
    assert p2_halt.shape == halt_logits[0].shape
    loss = (
        h_p2.pow(2).mean()
        + extra_h[0].pow(2).mean()
        + extra_h[1].pow(2).mean()
        + p2_halt.pow(2).mean()
        + halt_logits[0].pow(2).mean()
        + halt_logits[1].pow(2).mean()
    )
    loss.backward()

    for name, p in gate.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
    assert gate.ups[0].weight.grad.abs().sum().item() > 0
    assert gate.ups[1].weight.grad.abs().sum().item() > 0
    assert gate.msg_ups[0].weight.grad.abs().sum().item() > 0
    assert gate.p2_up.weight.grad.abs().sum().item() > 0
    assert gate.p2_halt_proj.weight.grad.abs().sum().item() > 0
    assert gate.halt_projs[0].weight.grad.abs().sum().item() > 0
    assert gate.halt_projs[1].weight.grad.abs().sum().item() > 0
    for p in model.parameters():
        assert p.grad is None


def test_adaptive_halt_threshold_routing_and_kv_copy(monkeypatch):
    torch.manual_seed(7)
    model = _make_tiny_varloop_model(monkeypatch)
    gate = RLFVarLoopGate(hidden_size=32, bottleneck=8, extra_passes=2).float()
    wrapper = VarLoopGenerateWrapper(model, tokenizer=None, gate=gate, max_cache_len=32)

    from transformers import DynamicCache

    # Copy KV slot test
    class _FakeLayer:
        def __init__(self):
            self.keys = torch.zeros(1, 2, 8, 8)
            self.values = torch.zeros(1, 2, 8, 8)

    class _FakeCache:
        def __init__(self):
            self.layers = [_FakeLayer(), _FakeLayer()]

    fc = _FakeCache()
    fc.layers[0].keys[..., 3:4, :] = 1.5
    fc.layers[0].values[..., 3:4, :] = -2.0
    _copy_cache_step(fc, 0, 1, pos=3)
    assert torch.allclose(fc.layers[1].keys[..., 3:4, :], fc.layers[0].keys[..., 3:4, :])
    assert torch.allclose(fc.layers[1].values[..., 3:4, :], fc.layers[0].values[..., 3:4, :])

    # Test adaptive pass-count bounds via halt_threshold=0.0 (always P=3) vs 1.01 (always P=5)
    t_in = torch.tensor([[5]])
    _, used_p3 = wrapper._forward_step(t_in, cache=None, pos_start=0, mode="adaptive", halt_threshold=0.0)
    assert used_p3 == 3

    _, used_p5 = wrapper._forward_step(t_in, cache=None, pos_start=0, mode="adaptive", halt_threshold=1.01)
    assert used_p5 == 5


def test_prefill_p2_exit_matches_training_p2(monkeypatch):
    from transformers import DynamicCache
    from inkling_varloop_gate import prefill_with_varloop_gate
    torch.manual_seed(11)
    model = _make_tiny_varloop_model(monkeypatch)
    gate = RLFVarLoopGate(hidden_size=32, bottleneck=8, extra_passes=1, use_msg_proj=True, enable_p2_exit=True).float()
    nn.init.normal_(gate.p2_up.weight, std=0.05)

    x = torch.randint(0, 128, (1, 6))
    dc = DynamicCache(config=model.config.text_config)
    with torch.no_grad():
        h_p2_tr, _, _, _, _ = forward_varloop_training(model, gate, x, checkpoint_extra=False, return_p2=True)
        out_pre = prefill_with_varloop_gate(model.model.language_model, gate, mode="p2_exit", input_ids=x, cache=dc)
    cfg_t = model.config.text_config
    assert len(dc.layers) == int(cfg_t.num_hidden_layers) + (int(cfg_t.loop_layer_index_end) - int(cfg_t.loop_layer_index_start))
    assert torch.allclose(out_pre.last_hidden_state, h_p2_tr, atol=1e-5)
