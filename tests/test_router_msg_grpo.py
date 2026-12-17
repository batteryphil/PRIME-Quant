#!/usr/bin/env python3
"""Unit tests for Track B: Native Router + Message-Input GRPO differentiability & O(1) restore."""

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

from inkling_grad_utils import native_autograd_ops
from train_router_msg_grpo import (
    apply_router_msg_delta,
    forward_native_core_hidden,
    restore_router_msg_params,
    save_router_msg_delta,
    select_router_msg_params,
    snapshot_selected_params,
    sync_router_bf16,
)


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
                "num_hidden_layers": 12,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "num_experts": 4,
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "routed_scaling_factor": 1.0,
                "layer_types": [
                    "linear_attention", "sliding_attention",
                    "linear_attention", "sliding_attention",
                    "linear_attention", "sliding_attention",
                    "linear_attention", "sliding_attention",
                    "linear_attention", "sliding_attention",
                    "linear_attention", "full_attention",
                ],
                "sliding_window": 16,
                "sliding_window_size": 16,
                "loop_layer_index_start": 4,
                "loop_layer_index_end": 8,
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
    return model


def test_router_and_msg_query_gradients_and_delta_restore(monkeypatch):
    torch.manual_seed(7)
    model = _make_tiny_model(monkeypatch)
    lm = model.model.language_model
    for l in lm.layers:
        l.mlp.gate._w_bf16 = l.mlp.gate.weight.data.to(torch.bfloat16).clone()

    selected = select_router_msg_params(model)
    sel_names = {n for n, _ in selected}
    assert sel_names == {
        "layers.4.mlp.gate.weight",
        "layers.5.mlp.gate.weight",
        "layers.6.mlp.gate.weight",
        "layers.7.mlp.gate.weight",
        "message_input.query",
        "final_input.query",
    }
    base_snap = snapshot_selected_params(selected)

    x = torch.randint(0, 256, (1, 8))
    with native_autograd_ops():
        h = forward_native_core_hidden(model, x, checkpoint_layers=True)
        lg = model.lm_head(h)
        lg.pow(2).mean().backward()

    for name, p in selected:
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {name}"

    for name, p in model.named_parameters():
        if not any(name.endswith(sn) for sn in sel_names):
            assert p.grad is None, f"Unexpected grad on frozen {name}"

    # Verify optimizer step + _w_bf16 sync + save/apply/restore roundtrip
    with torch.no_grad():
        for _, p in selected:
            p.data.add_(-0.05 * p.grad)
    sync_router_bf16(lm)
    for l_idx in (4, 5, 6, 7):
        g = lm.layers[l_idx].mlp.gate
        assert torch.allclose(g._w_bf16, g.weight.detach().to(torch.bfloat16), atol=0.0, rtol=0.0)

    with torch.no_grad(), native_autograd_ops():
        h_tuned = forward_native_core_hidden(model, x, checkpoint_layers=False)

    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        save_router_msg_delta(tmp.name, selected, base_snap, meta={"dev_ok": 14})
        restore_router_msg_params(model, base_snap)
        with torch.no_grad(), native_autograd_ops():
            h_base = forward_native_core_hidden(model, x, checkpoint_layers=False)
        assert not torch.allclose(h_tuned, h_base, atol=1e-6)

        snap2 = apply_router_msg_delta(model, tmp.name, scale=1.0)
        with torch.no_grad(), native_autograd_ops():
            h_applied = forward_native_core_hidden(model, x, checkpoint_layers=False)
        assert torch.allclose(h_applied, h_tuned, atol=1e-5)

        restore_router_msg_params(model, snap2)
        with torch.no_grad(), native_autograd_ops():
            h_restored = forward_native_core_hidden(model, x, checkpoint_layers=False)
        assert torch.allclose(h_restored, h_base, atol=0.0, rtol=0.0)
