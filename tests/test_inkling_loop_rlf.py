#!/usr/bin/env python3
"""Unit tests for ExternalLoopRLF inter-loop bridge (Loops 1 -> 2 -> 3 -> Coda)."""

import os
import sys
import tempfile

import torch
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_grad_utils import differentiable_inkling_logits
from inkling_loop_rlf import ExternalLoopRLF, load_loop_rlf, save_loop_rlf


def _make_tiny_model(monkeypatch):
    import transformers.models.inkling2_loop.modeling_inkling2_loop as mik

    monkeypatch.setattr(mik, "_INKLING2_FLASH_KDA_AVAILABLE", False, raising=False)
    monkeypatch.setattr(mik, "_INKLING2_FLASH_SCONV_AVAILABLE", False, raising=False)

    model = Inkling2LoopForConditionalGeneration(
        Inkling2LoopConfig(
            vocab_size=256,
            text_config={
                "vocab_size": 256,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "routed_scaling_factor": 1.0,
                "layer_types": [
                    "linear_attention",
                    "sliding_attention",
                    "linear_attention",
                    "sliding_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "sliding_window": 16,
                "sliding_window_size": 16,
                "loop_layer_index_start": 2,
                "loop_layer_index_end": 4,
                "loop_num_passes": 3,
                "n_layers_per_attn_res_block": 2,
                "max_position_embeddings": 64,
            },
            vision_config={"text_hidden_size": 32, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2},
            mtp_config={"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 32},
            tie_word_embeddings=False,
        )
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_zero_init_identity_2d_3d_parity_and_save_load(monkeypatch):
    torch.manual_seed(0)
    rlf = ExternalLoopRLF(hidden_size=32, d_rlf=16, grid_size=4, num_passes=3).float()

    pre_3d = torch.randn(1, 5, 32)
    h1_3d = torch.randn(1, 5, 32)
    z0_3d = rlf.init_state(pre_3d)
    assert z0_3d.shape == (1, 5, 16)
    h_out, z1 = rlf.step(0, h1_3d, pre_3d, z0_3d)
    assert torch.allclose(h_out, h1_3d, atol=0.0, rtol=0.0)
    assert z1.shape == (1, 5, 16)

    # Check 2D ([1, H]) vs 3D ([1, 1, H]) parity after perturbing up_projs
    with torch.no_grad():
        for k in range(3):
            rlf.up_projs[k].weight.normal_(std=0.05)
    pre_s = pre_3d[0, :1, :].clone()
    h1_s = h1_3d[0, :1, :].clone()
    out_2d, z_2d = rlf.step(0, h1_s, pre_s, rlf.init_state(pre_s))
    out_3d, z_3d = rlf.step(0, h1_s.unsqueeze(1), pre_s.unsqueeze(1), rlf.init_state(pre_s.unsqueeze(1)))
    assert out_2d.shape == (1, 32) and out_3d.shape == (1, 1, 32)
    assert torch.allclose(out_2d, out_3d.squeeze(1), atol=1e-6)
    assert torch.allclose(z_2d, z_3d.squeeze(1), atol=1e-6)

    # Save / load roundtrip
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        save_loop_rlf(tmp.name, rlf, meta={"stage": "test"})
        loaded, meta = load_loop_rlf(tmp.name, device="cpu", dtype=torch.float32)
        assert meta["stage"] == "test"
        out_l, _ = loaded.step(0, h1_s, pre_s, loaded.init_state(pre_s))
        assert torch.allclose(out_l, out_2d, atol=1e-3)

    # End-to-end exact identity at zero-init against base model
    model = _make_tiny_model(monkeypatch)
    rlf_id = ExternalLoopRLF(hidden_size=32, d_rlf=16, grid_size=4, num_passes=3).float()
    x = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        base_lg, _ = differentiable_inkling_logits(model, x, checkpoint_layers=False, detach_before_loop=False)
        rlf_lg, _ = differentiable_inkling_logits(
            model, x, loop_rlf=rlf_id, checkpoint_layers=False, detach_before_loop=True
        )
    assert torch.allclose(rlf_lg, base_lg, atol=1e-5)


def test_end_to_end_gradient_flow_no_saddle_point(monkeypatch):
    torch.manual_seed(42)
    model = _make_tiny_model(monkeypatch)
    rlf = ExternalLoopRLF(hidden_size=32, d_rlf=16, grid_size=4, num_passes=3).float()
    opt = torch.optim.AdamW(rlf.parameters(), lr=1e-2)
    x = torch.randint(0, 256, (1, 8))

    # Step 0: up_projs are 0.0, yet live_scale_buf=1.0 prevents any saddle point on up_projs
    opt.zero_grad()
    lg0, _ = differentiable_inkling_logits(model, x, loop_rlf=rlf, checkpoint_layers=True, detach_before_loop=True)
    lg0.pow(2).mean().backward()
    for k in range(3):
        g_up = rlf.up_projs[k].weight.grad
        assert g_up is not None and torch.isfinite(g_up).all() and float(g_up.abs().sum()) > 0.0
    opt.step()

    # Step 1: gradients must now propagate through EVERY trainable tensor in ExternalLoopRLF
    opt.zero_grad()
    lg1, _ = differentiable_inkling_logits(model, x, loop_rlf=rlf, checkpoint_layers=True, detach_before_loop=True)
    lg1.pow(2).mean().backward()
    for name, p in rlf.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"
    for p in model.parameters():
        assert p.grad is None
