#!/usr/bin/env python3
"""Unit tests for Track A: SteerMoE + ALS bias steering & restoration."""

import os
import sys

import torch
from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_grad_utils import differentiable_inkling_logits
from inkling_steermoe_als import apply_steermoe, mask_topk_expert_delta, restore_steermoe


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
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "routed_scaling_factor": 1.0,
                "layer_types": ["linear_attention", "sliding_attention", "linear_attention", "sliding_attention", "linear_attention", "full_attention"],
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
    return model


def test_topk_mask_and_exact_restore_and_zero_identity(monkeypatch):
    torch.manual_seed(0)
    model = _make_tiny_model(monkeypatch)
    lm = model.model.language_model
    L = len(lm.layers)
    E = int(lm.layers[0].mlp.gate.e_score_correction_bias.shape[-1])

    z_exp = torch.randn((L, E))
    masked = mask_topk_expert_delta(z_exp, top_k_experts=2)
    for l_idx in range(L):
        assert int((masked[l_idx] != 0).sum().item()) == 2

    v_als = torch.randn(32)
    x = torch.randint(0, 256, (1, 6))
    with torch.no_grad():
        base_lg, _ = differentiable_inkling_logits(model, x, checkpoint_layers=False)

    # alpha_moe = 0, alpha_als = 0 must be bit-exact identity
    orig0 = apply_steermoe(model, z_exp, alpha_moe=0.0, top_k_experts=2, als_vec=v_als, alpha_als=0.0)
    with torch.no_grad():
        id_lg, _ = differentiable_inkling_logits(model, x, checkpoint_layers=False, als_vec=lm._active_als_vec)
    assert torch.allclose(id_lg, base_lg, atol=0.0, rtol=0.0)
    restore_steermoe(model, orig0)

    # Non-zero steering mutates biases & logits, then restore returns bit-exactly to base
    orig1 = apply_steermoe(model, z_exp, alpha_moe=0.5, top_k_experts=2, als_vec=v_als, alpha_als=0.25)
    assert lm._active_als_vec is not None
    with torch.no_grad():
        steered_lg, _ = differentiable_inkling_logits(model, x, checkpoint_layers=False, als_vec=lm._active_als_vec)
    assert not torch.allclose(steered_lg, base_lg, atol=1e-5)

    restore_steermoe(model, orig1)
    assert lm._active_als_vec is None
    for l_idx in range(L):
        assert torch.allclose(lm.layers[l_idx].mlp.gate.e_score_correction_bias, orig1[l_idx], atol=0.0, rtol=0.0)
    with torch.no_grad():
        restored_lg, _ = differentiable_inkling_logits(model, x, checkpoint_layers=False)
    assert torch.allclose(restored_lg, base_lg, atol=0.0, rtol=0.0)
