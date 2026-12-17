#!/usr/bin/env python3
"""GPU unit tests for CSA2 E2M1 FP4 KV cache, Triton kernels, and cross-layer top-K tile reuse."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINES_DIR = os.path.join(REPO_ROOT, "pipelines")
for p in (REPO_ROOT, PIPELINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling2_kernels import (
    csa_select_topk_tiles_gpu,
    inkling2_decode_attn_gqa_splitkv_triton,
    inkling2_qkv_prep_full_triton,
    inkling2_qkv_prep_sliding_triton,
)
from vault_inkling_cache import (
    VaultInklingCache,
    _dequantize_kv_fp4,
    _quantize_kv_fp4,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm/CUDA GPU required")


def _dummy_text_config():
    # Exact Inkling-2-Mini topology: 24 layers (L3, L11, L17, L23 -> L5/L11/L17/L23 full), 3 passes over L6..L17
    layer_types = [
        "hybrid_sliding" if (i not in (5, 11, 17, 23)) else "full_attention"
        for i in range(24)
    ]
    return SimpleNamespace(
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        layer_types=layer_types,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=2304,
    )


def test_fp4_e2m1_roundtrip_exact():
    torch.manual_seed(0)
    x = torch.randn(1, 8, 64, 128, device="cuda", dtype=torch.bfloat16) * 2.0
    q, s = _quantize_kv_fp4(x)
    assert q.dtype == torch.uint8 and q.shape == (1, 8, 64, 64)
    assert s.dtype == torch.float16 and s.shape == (1, 8, 64, 8)
    xr = _dequantize_kv_fp4(q, s, torch.bfloat16)
    assert xr.shape == x.shape and xr.dtype == torch.bfloat16
    rel_err = (x.float() - xr.float()).norm() / x.float().norm()
    assert float(rel_err) < 0.14


def test_triton_fp4_qkv_prep_sliding_and_full_match_pytorch():
    torch.manual_seed(7)
    H = 2304
    L = 128
    q_raw = torch.randn(24, 128, device="cuda", dtype=torch.bfloat16)
    rel_raw = torch.randn(24, 16, device="cuda", dtype=torch.bfloat16)
    k_raw = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    v_raw = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    q_h = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    k_h = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    v_h = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    sink_w = torch.randn(24, H, device="cuda", dtype=torch.bfloat16) * 0.05
    q_scale = torch.ones(24, 128, device="cuda", dtype=torch.bfloat16)
    rel_scale = torch.ones(24, 16, device="cuda", dtype=torch.bfloat16)
    k_st_bf = torch.randn(1024, 4, device="cuda", dtype=torch.float32) * 0.2
    k_st_tr = k_st_bf.clone()
    v_st_bf = torch.randn(1024, 4, device="cuda", dtype=torch.float32) * 0.2
    v_st_tr = v_st_bf.clone()
    k_cw = torch.randn(1024, 4, device="cuda", dtype=torch.float32) * 0.2
    v_cw = torch.randn(1024, 4, device="cuda", dtype=torch.float32) * 0.2

    k_cache_bf = torch.zeros(1, 8, L, 128, device="cuda", dtype=torch.float32)
    v_cache_bf = torch.zeros(1, 8, L, 128, device="cuda", dtype=torch.float32)
    k_cache_fp4 = torch.zeros(1, 8, L, 64, device="cuda", dtype=torch.uint8)
    v_cache_fp4 = torch.zeros(1, 8, L, 64, device="cuda", dtype=torch.uint8)
    k_s4 = torch.zeros(1, 8, L, 8, device="cuda", dtype=torch.float16)
    v_s4 = torch.zeros(1, 8, L, 8, device="cuda", dtype=torch.float16)
    cur_pos = torch.tensor([17], device="cuda", dtype=torch.int64)

    inkling2_qkv_prep_sliding_triton(
        q_raw, rel_raw, k_raw, v_raw, q_h, sink_w, q_scale, rel_scale,
        k_st_bf, k_cw, v_st_bf, v_cw, k_cache_bf, v_cache_bf, cur_pos,
        q_thr=8.0, rel_thr=4.0, v_eps=1e-6, sliding_window=L,
    )
    inkling2_qkv_prep_sliding_triton(
        q_raw, rel_raw, k_raw, v_raw, q_h, sink_w, q_scale, rel_scale,
        k_st_tr, k_cw, v_st_tr, v_cw, k_cache_fp4, v_cache_fp4, cur_pos,
        q_thr=8.0, rel_thr=4.0, v_eps=1e-6, sliding_window=L, k_scale=k_s4, v_scale=v_s4,
    )

    ref_kq, ref_ks = _quantize_kv_fp4(k_cache_bf[:, :, 17:18, :])
    ref_vq, ref_vs = _quantize_kv_fp4(v_cache_bf[:, :, 17:18, :])
    k_deq_tr = _dequantize_kv_fp4(k_cache_fp4[:, :, 17:18, :], k_s4[:, :, 17:18, :], torch.float32)
    v_deq_tr = _dequantize_kv_fp4(v_cache_fp4[:, :, 17:18, :], v_s4[:, :, 17:18, :], torch.float32)
    k_deq_ref = _dequantize_kv_fp4(ref_kq, ref_ks, torch.float32)
    v_deq_ref = _dequantize_kv_fp4(ref_vq, ref_vs, torch.float32)
    assert (k_deq_tr - k_deq_ref).abs().max().item() < 1e-3
    assert (v_deq_tr - v_deq_ref).abs().max().item() < 1e-3

    # Full prep check with VAULT slot
    k_wp = torch.randn(32, H, device="cuda", dtype=torch.bfloat16) * 0.02
    v_wp = torch.randn(32, H, device="cuda", dtype=torch.bfloat16) * 0.02
    k_sw = torch.randn(4, 1024, device="cuda", dtype=torch.float32) * 0.2
    v_sw = torch.randn(4, 1024, device="cuda", dtype=torch.float32) * 0.2
    ws = torch.tensor([5], device="cuda", dtype=torch.int32)
    sp = torch.zeros(L, device="cuda", dtype=torch.int32)
    k_st2 = torch.zeros(1024, 4, device="cuda", dtype=torch.float32)
    v_st2 = torch.zeros(1024, 4, device="cuda", dtype=torch.float32)
    k_st3 = k_st2.clone()
    v_st3 = v_st2.clone()
    inkling2_qkv_prep_full_triton(
        q_raw, rel_raw, k_raw, v_raw, q_h, k_h, v_h, sink_w, k_wp, v_wp, q_scale, rel_scale,
        k_st2, k_sw, v_st2, v_sw, k_cache_bf, v_cache_bf, cur_pos,
        8.0, 4.0, 1e-6, 0.2, 64.0, write_slot=ws, slot_pos=sp,
    )
    inkling2_qkv_prep_full_triton(
        q_raw, rel_raw, k_raw, v_raw, q_h, k_h, v_h, sink_w, k_wp, v_wp, q_scale, rel_scale,
        k_st3, k_sw, v_st3, v_sw, k_cache_fp4, v_cache_fp4, cur_pos,
        8.0, 4.0, 1e-6, 0.2, 64.0, write_slot=ws, slot_pos=sp, k_scale=k_s4, v_scale=v_s4,
    )
    fk_ref_q, fk_ref_s = _quantize_kv_fp4(k_cache_bf[:, :, 5:6, :])
    fv_ref_q, fv_ref_s = _quantize_kv_fp4(v_cache_bf[:, :, 5:6, :])
    assert (_dequantize_kv_fp4(k_cache_fp4[:, :, 5:6, :], k_s4[:, :, 5:6, :], torch.float32) - _dequantize_kv_fp4(fk_ref_q, fk_ref_s, torch.float32)).abs().max().item() < 1e-3
    assert (_dequantize_kv_fp4(v_cache_fp4[:, :, 5:6, :], v_s4[:, :, 5:6, :], torch.float32) - _dequantize_kv_fp4(fv_ref_q, fv_ref_s, torch.float32)).abs().max().item() < 1e-3


def test_triton_fp4_splitkv_attn_and_csa2_selection():
    torch.manual_seed(42)
    L = 512
    n_tok = 384  # 6 tiles of 64
    q = torch.randn(24, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k_bf = torch.randn(1, 8, L, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    v_bf = torch.randn(1, 8, L, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    # Plant a strong matching needle inside tile 3 (positions 192..255, slot 210)
    k_bf[0, :, 210, :] = q.view(8, 3, 128)[:, 0, :] * 3.0
    v_bf[0, :, 210, :] = 1.5

    kq, ks = _quantize_kv_fp4(k_bf)
    vq, vs = _quantize_kv_fp4(v_bf)
    k_deq = _dequantize_kv_fp4(kq, ks, torch.bfloat16)
    v_deq = _dequantize_kv_fp4(vq, vs, torch.bfloat16)

    rel_s = torch.randn(24, 16, device="cuda", dtype=torch.bfloat16) * 0.1
    rel_p = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16) * 0.05
    sinks = torch.zeros(24, device="cuda", dtype=torch.bfloat16)
    o_gate = torch.randn(24, 128, device="cuda", dtype=torch.bfloat16)
    cur_pos = torch.tensor([n_tok - 1], device="cuda", dtype=torch.int64)
    n_valid = torch.tensor([n_tok], device="cuda", dtype=torch.int32)
    slot_pos = torch.arange(L, device="cuda", dtype=torch.int32)

    out_ref = inkling2_decode_attn_gqa_splitkv_triton(
        q, k_deq, v_deq, rel_s, rel_p, sinks, cur_pos, 1.0 / (128 ** 0.5),
        is_sliding=False, sliding_window=1024, rel_extent=1024,
        n_valid=n_valid, slot_pos=slot_pos, o_gate=o_gate,
    )

    tile_max = torch.full((16,), -0x7F000000, device="cuda", dtype=torch.int32)
    out_fp4 = inkling2_decode_attn_gqa_splitkv_triton(
        q, kq, vq, rel_s, rel_p, sinks, cur_pos, 1.0 / (128 ** 0.5),
        is_sliding=False, sliding_window=1024, rel_extent=1024,
        n_valid=n_valid, slot_pos=slot_pos, o_gate=o_gate,
        k_scale=ks, v_scale=vs, tile_max=tile_max,
    )
    max_diff = float((out_ref.float() - out_fp4.float()).abs().max())
    assert max_diff < 2e-2, f"SplitKV FP4 vs dequant BF16 diff too large: {max_diff}"

    # Verify CSA2 selector picks pinned (0), needle (3), and recent (5)
    active_tiles = torch.empty((16,), device="cuda", dtype=torch.int32)
    n_active = torch.zeros((1,), device="cuda", dtype=torch.int32)
    csa_select_topk_tiles_gpu(tile_max, n_valid, active_tiles, n_active, topk_tiles=3, pin_tiles=1, recent_tiles=1)
    chosen = active_tiles[: int(n_active.item())].cpu().tolist()
    assert chosen == [0, 3, 5], f"Expected [0, 3, 5] including needle tile 3, got {chosen}"

    # Follower pass with CSA tiles runs cleanly & matches dense when all 6 tiles active
    all_tiles = torch.arange(16, device="cuda", dtype=torch.int32)
    n_all = torch.tensor([6], device="cuda", dtype=torch.int32)
    out_csa_all = inkling2_decode_attn_gqa_splitkv_triton(
        q, kq, vq, rel_s, rel_p, sinks, cur_pos, 1.0 / (128 ** 0.5),
        is_sliding=False, sliding_window=1024, rel_extent=1024,
        n_valid=n_valid, slot_pos=slot_pos, o_gate=o_gate,
        k_scale=ks, v_scale=vs, csa_tiles=all_tiles, csa_n_tiles=n_all,
    )
    assert float((out_fp4.float() - out_csa_all.float()).abs().max()) < 1e-4

    # HIP Graph capture check for anchor + select + follower
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        tile_max.fill_(-0x7F000000)
        _ = inkling2_decode_attn_gqa_splitkv_triton(
            q, kq, vq, rel_s, rel_p, sinks, cur_pos, 1.0 / (128 ** 0.5),
            is_sliding=False, sliding_window=1024, rel_extent=1024,
            n_valid=n_valid, slot_pos=slot_pos, o_gate=o_gate,
            k_scale=ks, v_scale=vs, tile_max=tile_max,
        )
        csa_select_topk_tiles_gpu(tile_max, n_valid, active_tiles, n_active, topk_tiles=3, pin_tiles=1, recent_tiles=1)
        out_g = inkling2_decode_attn_gqa_splitkv_triton(
            q, kq, vq, rel_s, rel_p, sinks, cur_pos, 1.0 / (128 ** 0.5),
            is_sliding=False, sliding_window=1024, rel_extent=1024,
            n_valid=n_valid, slot_pos=slot_pos, o_gate=o_gate,
            k_scale=ks, v_scale=vs, csa_tiles=active_tiles, csa_n_tiles=n_active,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out_g).all()


def test_vault_cache_fp4_vram_ratio():
    cfg = _dummy_text_config()
    c_bf = VaultInklingCache(cfg, global_budget=8192, decode_reserve=1024, kv_quant="bf16", device="cuda")
    c_i8 = VaultInklingCache(cfg, global_budget=8192, decode_reserve=1024, kv_quant="int8", device="cuda")
    c_f4 = VaultInklingCache(cfg, global_budget=8192, decode_reserve=1024, kv_quant="fp4", csa_topk_tiles=32, device="cuda")
    v_bf, v_i8, v_f4 = c_bf.vram_mb(), c_i8.vram_mb(), c_f4.vram_mb()
    assert v_bf / v_f4 > 3.05, f"Expected >3.05x VRAM savings vs BF16, got {v_bf / v_f4:.2f}x"
    assert v_i8 / v_f4 > 1.55, f"Expected >1.55x VRAM savings vs INT8, got {v_i8 / v_f4:.2f}x"
    assert c_f4.is_csa_anchor(5) and c_f4.is_csa_follower(11)
    assert c_f4.is_csa_anchor(17) and c_f4.is_csa_follower(23)
