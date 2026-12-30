# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Comprehensive Test Suite for PRIME-Quant (Codebooks, Transforms, GPTQ, PRIMAL, Triton, SafeTensors, C99 AVX2)."""

from __future__ import annotations

import ctypes
import math
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (
    DT_P2_G32,
    DT_P4_G64,
    FastKroneckerP4Module,
    P2_LUT_LIST,
    P2_OPENCL_BFE_HEX,
    P4_LUT_LIST,
    P4_OPENCL_BFE_HEX,
    PrimeLiveModule,
    PrimalLUTLinear,
    apply_mha_vo_hadamard,
    apply_swiglu_up_down_balance,
    build_hadamard_f64,
    dequant_p4_i8_fast,
    encode_q2_g32_fast,
    gptq_quantize_prime,
    load_prime_safetensors,
    pack_p2_u8,
    pack_p4_u8,
    pack_q2_g32,
    reconstruct_from_2d,
    save_prime_safetensors,
    topk_tail_kl_loss,
    unpack_p2_u8,
    unpack_p4_u8,
    unpack_q2_g32,
    weight_to_2d_tap_separated,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _s8_from_u32_byte(word: int, byte_idx: int) -> int:
    b = (word >> (8 * byte_idx)) & 0xFF
    return b - 256 if b >= 128 else b


def test_codebook_pack_unpack_and_opencl_constants():
    torch.manual_seed(42)
    q_p2 = torch.randint(0, 4, (17, 64), dtype=torch.uint8)
    assert torch.equal(unpack_p2_u8(pack_p2_u8(q_p2)), q_p2)

    q_q2 = torch.randint(-2, 2, (19, 96), dtype=torch.int8)
    assert torch.equal(unpack_q2_g32(pack_q2_g32(q_q2)), q_q2)

    q_p4 = torch.randint(0, 16, (23, 128), dtype=torch.int8)
    assert torch.equal(unpack_p4_u8(pack_p4_u8(q_p4)), q_p4)

    # Verify OpenCL Wave32 `amd_bfe` immediate constants decode bit-identically to Python LUTs
    p2_decoded = [float(_s8_from_u32_byte(P2_OPENCL_BFE_HEX, i)) for i in range(4)]
    assert p2_decoded == P2_LUT_LIST

    p4_decoded = [float(_s8_from_u32_byte(P4_OPENCL_BFE_HEX[i // 4], i % 4)) for i in range(16)]
    assert p4_decoded == P4_LUT_LIST


def test_prime_p4_beats_uniform_int4_snr():
    torch.manual_seed(2026)
    # Heavy-tailed Laplace/Gaussian mixture mimicking real Transformer weights
    g = torch.randn(512, 256)
    lap = torch.distributions.Laplace(0.0, 0.85).sample((512, 256))
    w = 0.5 * g + 0.5 * lap

    _, _, w_p4 = gptq_quantize_prime(w, 256, fmt="p4_0", group_size=32, H_in=None, device="cpu")
    err_p4 = (w - w_p4.cpu()).pow(2).sum().item()
    snr_p4 = 10.0 * math.log10(w.pow(2).sum().item() / err_p4)

    # Uniform symmetric 4-bit INT4 (G=32, FP16 scale)
    wb = w.view(-1, 32)
    d_u = (wb.abs().amax(dim=1, keepdim=True) / 7.5).to(torch.float16).float()
    q_u = torch.clamp(torch.round(wb / d_u.clamp(min=1e-8)), -8.0, 7.0)
    w_u = (q_u * d_u).view_as(w)
    snr_u = 10.0 * math.log10(w.pow(2).sum().item() / (w - w_u).pow(2).sum().item())

    assert snr_p4 - snr_u > 1.4, f"Expected >1.4 dB gain over uniform INT4, got {snr_p4:.2f} vs {snr_u:.2f}"


def test_hadamard_and_swiglu_exact_invariance():
    torch.manual_seed(7)
    h128 = build_hadamard_f64(128)
    eye_err = (h128 @ h128.T - torch.eye(128, dtype=torch.float64)).abs().max().item()
    assert eye_err < 1e-14

    # 1. GQA (32 Q/O heads, 8 KV heads, head_dim=64) exact forward invariance
    n_h, n_kv, hd = 16, 4, 64
    dim = n_h * hd
    q_proj = nn.Linear(dim, dim, bias=False)
    k_proj = nn.Linear(dim, n_kv * hd, bias=False)
    v_proj = nn.Linear(dim, n_kv * hd, bias=True)
    o_proj = nn.Linear(dim, dim, bias=False)
    x = torch.randn(2, 12, dim)

    def _run_gqa():
        q = q_proj(x).view(2, 12, n_h, hd).transpose(1, 2)
        k = k_proj(x).view(2, 12, n_kv, hd).transpose(1, 2).repeat_interleave(n_h // n_kv, dim=1)
        v = v_proj(x).view(2, 12, n_kv, hd).transpose(1, 2).repeat_interleave(n_h // n_kv, dim=1)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return o_proj(att.transpose(1, 2).contiguous().view(2, 12, dim))

    with torch.no_grad():
        y_before = _run_gqa()
        apply_mha_vo_hadamard(v_proj, o_proj, num_heads=n_h, head_dim=hd, num_kv_heads=n_kv)
        y_after = _run_gqa()
    assert (y_before - y_after).abs().max().item() < 1e-5

    # 2. SwiGLU up <-> down balance exact forward invariance (both default l2_col and amax_geom modes)
    for sw_mode in ("l2_col", "amax_geom"):
        gate = nn.Linear(128, 256, bias=False)
        up = nn.Linear(128, 256, bias=True)
        down = nn.Linear(256, 128, bias=False)
        with torch.no_grad():
            down.weight.data[:, 7] *= 15.0  # Inject strong column outlier
            z = torch.randn(4, 16, 128)
            s_before = down(F.silu(gate(z)) * up(z))
            apply_swiglu_up_down_balance(up, down, mode=sw_mode)
            s_after = down(F.silu(gate(z)) * up(z))
        assert (s_before - s_after).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_gptq_quantize_prime_and_vocab_streaming(device: str):
    torch.manual_seed(99)
    # Correlated, ill-conditioned activation covariance so Cholesky-GPTQ demonstrably beats isotropic RTN
    x_cal = (
        torch.randn(512, 32, device=device) @ torch.randn(32, 128, device=device) * 0.35
        + torch.randn(512, 128, device=device) * 0.25
    ) * torch.linspace(0.2, 4.0, 128, device=device)
    H = (x_cal.T @ x_cal) / float(x_cal.shape[0])
    w = torch.randn(64, 128, device=device)

    for fmt, grp in [("p4_0", 32), ("p4_0", 64), ("p2_0", 32), ("q2_0", 32)]:
        _, _, w_rtn = gptq_quantize_prime(w, 128, fmt=fmt, group_size=grp, H_in=None, device=device)
        q_g, d_g, w_gptq = gptq_quantize_prime(
            w, 128, fmt=fmt, group_size=grp, H_in=H, device=device
        )
        assert q_g.device.type == "cpu" and d_g.device.type == "cpu"
        if fmt == "q2_0":
            assert q_g.dtype == torch.int8 and int(q_g.min().item()) >= -2 and int(q_g.max().item()) <= 1
        out_err_rtn = ((w - w_rtn.to(device)) @ x_cal.T).pow(2).mean().item()
        out_err_gptq = ((w - w_gptq.to(device)) @ x_cal.T).pow(2).mean().item()
        # Every format (including q2_0!) must strictly improve activation-weighted error over RTN
        assert out_err_gptq < out_err_rtn * 0.90, f"{fmt} G={grp} failed to beat RTN: {out_err_gptq} vs {out_err_rtn}"

    # Verify G_ts asymmetric drift correction improves Teacher-Student MSE and respects explicit max_frob_ratio
    x_t = torch.randn(512, 128, device=device)
    x_s = 0.85 * x_t + 0.15 * torch.randn_like(x_t)
    H_s = (x_s.T @ x_s) / float(x_s.shape[0])
    G_ts = (x_t.T @ x_s) / float(x_s.shape[0])
    _, _, w_rtn_ts = gptq_quantize_prime(w, 128, fmt="p2_0", group_size=32, H_in=None, device=device)
    _, _, w_a0_ts = gptq_quantize_prime(w, 128, fmt="p2_0", group_size=32, H_in=H_s, device=device, alpha_asym=0.0)
    _, _, w_a55_ts = gptq_quantize_prime(w, 128, fmt="p2_0", group_size=32, H_in=H_s, device=device, G_ts=G_ts, alpha_asym=0.55)
    yt = w @ x_t.T
    ts_mse_rtn = (yt - w_rtn_ts.to(device) @ x_s.T).pow(2).mean().item()
    ts_mse_a0 = (yt - w_a0_ts.to(device) @ x_s.T).pow(2).mean().item()
    ts_mse_a55 = (yt - w_a55_ts.to(device) @ x_s.T).pow(2).mean().item()
    assert ts_mse_a55 < ts_mse_a0 < ts_mse_rtn

    # Explicit Frobenius cap bounds per-row Frobenius ratio relative to RTN
    _, _, w_cap = gptq_quantize_prime(w, 128, fmt="p2_0", group_size=32, H_in=H, device=device, max_frob_ratio=1.35)
    _, _, w_rtn_c = gptq_quantize_prime(w, 128, fmt="p2_0", group_size=32, H_in=None, device=device)
    fg = (w - w_cap.to(device)).pow(2).sum(dim=1)
    fr = (w - w_rtn_c.to(device)).pow(2).sum(dim=1)
    assert bool((fg <= 1.35 * fr + 1e-5).all().item())

    # Padded non-multiple-of-32 columns (cols_real=48 -> pcols=64) for both p4_0 and p2_0
    w_pad = F.pad(torch.randn(32, 48, device=device), (0, 16))
    h48 = torch.eye(48, device=device)
    for fmt_p in ("p4_0", "p2_0"):
        _, _, w_p_deq = gptq_quantize_prime(w_pad, 48, fmt=fmt_p, group_size=32, H_in=h48, device=device)
        assert float(w_p_deq[:, 48:].abs().max().item()) == 0.0
    # Verify p2_0 RTN scale on padded last group [32:48] is NOT corrupted by dummy zeros [48:64]
    w_p2_pad = F.pad(torch.full((4, 48), 0.5, device=device), (0, 16))
    _, d_p2_pad, w_p2_pad_deq = gptq_quantize_prime(w_p2_pad, 48, fmt="p2_0", group_size=32, H_in=None, device=device)
    assert (w_p2_pad_deq[:, 32:48] - 0.5).abs().max().item() < 0.02

    # Large-row (>32768) 16K-row streaming vocabulary path
    w_vocab = torch.randn(33000, 64)
    qv, dv, w_empty = gptq_quantize_prime(w_vocab, 64, fmt="p4_0", group_size=32, H_in=None, device=device)
    assert qv.shape == (33000, 64) and dv.shape == (33000, 2) and w_empty.numel() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_prime_live_module_apply_precision_and_p4_g64(device: str):
    torch.manual_seed(2026)
    # 1. Verify _apply preserves bit-exact FP16 d_f16 and FP32 bias across .to(bfloat16) / .to(float16)
    q = torch.randint(0, 16, (8, 64), dtype=torch.int8)
    d = torch.tensor([[0.12345, -0.05678]] * 8, dtype=torch.float16)
    b = torch.linspace(-0.314159, 0.271828, 8, dtype=torch.float32)
    mod = PrimeLiveModule(
        "linear", "p4_0", (8, 64), 64, False, pack_p4_u8(q), d.clone(), bias=b.clone(), compute_dtype=torch.float32
    ).to(device)
    d_orig = mod.d_f16.clone()
    b_orig = mod.bias.clone()
    mod.to(torch.bfloat16)
    assert mod.d_f16.dtype == torch.float16 and torch.equal(mod.d_f16, d_orig)
    assert mod.bias.dtype == torch.float32 and torch.equal(mod.bias, b_orig)
    mod.to(torch.float16)
    assert mod.d_f16.dtype == torch.float16 and torch.equal(mod.d_f16, d_orig)
    assert mod.bias.dtype == torch.float32 and torch.equal(mod.bias, b_orig)

    # 2. Verify P4_G64 (group_size=64) works natively in PrimeLiveModule (Linear and Embedding)
    w64 = torch.randn(16, 128, device=device)
    q64, d64, w64_ref = gptq_quantize_prime(w64, 128, fmt="p4_0", group_size=64, H_in=None, device=device)
    m64 = PrimeLiveModule(
        "linear", "p4_0", (16, 128), 128, False, pack_p4_u8(q64), d64, compute_dtype=torch.float32
    ).to(device)
    assert m64.group_size == 64
    assert torch.allclose(m64.unpack_weight(torch.float32), w64_ref.to(device), atol=1e-6)
    e64 = PrimeLiveModule(
        "embedding", "p4_0", (16, 128), 128, False, pack_p4_u8(q64), d64, compute_dtype=torch.float32
    ).to(device)
    ids = torch.tensor([[0, 5, 15]], device=device)
    assert torch.allclose(e64(ids), w64_ref.to(device)[ids], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm required for Triton parity test")
def test_triton_gpu_unpack_exact_parity():
    torch.manual_seed(1234)
    q_i8 = torch.randint(0, 16, (64, 128), dtype=torch.int8)
    d_f16 = (torch.randn(64, 4) * 0.05).to(torch.float16)

    for dt in (torch.float32, torch.bfloat16, torch.float16):
        cpu_deq = dequant_p4_i8_fast(q_i8, d_f16.float(), dt)
        gpu_deq = dequant_p4_i8_fast(q_i8.cuda(), d_f16.cuda().float(), dt).cpu()
        assert torch.equal(cpu_deq, gpu_deq)

        mod_cpu = PrimeLiveModule("linear", "p4_0", (64, 128), 128, False, pack_p4_u8(q_i8), d_f16, compute_dtype=dt)
        mod_gpu = PrimeLiveModule("linear", "p4_0", (64, 128), 128, False, pack_p4_u8(q_i8).cuda(), d_f16.cuda(), compute_dtype=dt).cuda()
        assert torch.equal(mod_cpu.unpack_weight(dt), mod_gpu.unpack_weight(dt).cpu())

        q2_i8, d2_f16 = encode_q2_g32_fast(torch.randn(64, 128), device="cpu")
        m2_cpu = PrimeLiveModule("linear", "q2_0", (64, 128), 128, False, pack_q2_g32(q2_i8), d2_f16, compute_dtype=dt)
        m2_gpu = PrimeLiveModule("linear", "q2_0", (64, 128), 128, False, pack_q2_g32(q2_i8).cuda(), d2_f16.cuda(), compute_dtype=dt).cuda()
        assert torch.equal(m2_cpu.unpack_weight(dt), m2_gpu.unpack_weight(dt).cpu())


class _DummyEncoder(nn.Module):
    def __init__(self, emb: nn.Module):
        super().__init__()
        self.embed_tokens = emb


class _DummyCompositeModel(nn.Module):
    _keep_in_fp32_modules = ["wo"]

    def __init__(self):
        super().__init__()
        self.shared = nn.Embedding(128, 64)
        self.encoder = _DummyEncoder(self.shared)
        self.wo = nn.Linear(64, 64, bias=False)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv3d(32, 16, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.scale_shift = nn.Parameter(torch.randn(4, 16))


@pytest.mark.parametrize("device", DEVICES)
def test_safetensors_meta_skeleton_roundtrip(device: str):
    torch.manual_seed(314)
    m_src = _DummyCompositeModel().eval()
    m_src.wo = m_src.wo.float()

    q_specs = {}
    for name in ("shared", "wo", "conv2", "conv3"):
        sub = getattr(m_src, name)
        w2, _, cols, _, tap = weight_to_2d_tap_separated(sub)
        fmt = "q2_0" if name == "conv2" else "p4_0"
        qc, dc, _ = gptq_quantize_prime(w2, cols, fmt=fmt, group_size=32, H_in=None, device=device)
        q_specs[name] = (fmt, tap, qc, dc)

    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "test_prime.safetensors")
        save_prime_safetensors(m_src, st_path, q_specs=q_specs, extra_meta={"suite": "pytest"})

        with torch.device("meta"):
            m_dst = _DummyCompositeModel()
        stats = load_prime_safetensors(m_dst, st_path, device=device, compute_dtype=torch.bfloat16)
        assert stats["modules_2bit"] == 1 and stats["modules_4bit"] == 3
        assert m_dst.encoder.embed_tokens is m_dst.shared
        assert m_dst.wo.compute_dtype == torch.float32
        assert m_dst.wo.weight.dtype == torch.float32
        assert all(not p.is_meta for p in m_dst.parameters())
        assert all(not b.is_meta for b in m_dst.buffers())

        ids = torch.randint(0, 128, (2, 8), device=device)
        emb_out = m_dst.shared(ids)
        assert emb_out.shape == (2, 8, 64) and emb_out.dtype == torch.bfloat16
        wo_out = m_dst.wo(emb_out.float())
        assert wo_out.dtype == torch.float32
        c2_out = m_dst.conv2(torch.randn(2, 64, 8, 8, device=device, dtype=torch.bfloat16))
        c3_out = m_dst.conv3(c2_out.unsqueeze(2).repeat(1, 1, 2, 1, 1))
        assert c3_out.shape == (2, 16, 2, 4, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_primal_healing_and_exact_topk_tail_kl(device: str):
    torch.manual_seed(777)
    # 1. Verify Top-K + Tail KL matches exact full-vocab KL when K == vocab_size, and stays non-negative for K < V
    s_lg = torch.randn(4, 16, 64, device=device, requires_grad=True)
    t_lg = torch.randn(4, 16, 64, device=device)
    t_logp_full = F.log_softmax(t_lg / 2.0, dim=-1)
    tv_all, ti_all = torch.topk(t_logp_full, k=64, dim=-1)
    kl_full_ref = F.kl_div(F.log_softmax(s_lg / 2.0, dim=-1), t_logp_full.exp(), reduction="batchmean") * (4.0 / 16.0)
    kl_topk_64 = topk_tail_kl_loss(s_lg, tv_all, ti_all, temperature=2.0)
    assert abs(float(kl_full_ref.item()) - float(kl_topk_64.item())) < 1e-5

    tv_8, ti_8 = torch.topk(t_logp_full, k=8, dim=-1)
    kl_topk_8 = topk_tail_kl_loss(s_lg, tv_8, ti_8, temperature=2.0)
    kl_topk_8.backward()
    assert float(kl_topk_8.item()) >= 0.0 and s_lg.grad is not None

    # 2. Verify PrimalLUTLinear reduces MSE and commits discrete LUT flips
    w_true = torch.randn(32, 64, device=device) * 0.25
    q_init, d_init, _ = gptq_quantize_prime(w_true * 0.75, 64, fmt="p2_0", group_size=32, H_in=None, device=device)
    pl = PrimalLUTLinear(q_init.to(device), d_init.to(device), DT_P2_G32, grad_accum=1, simulate_int8_act=False).to(device)
    pl.vote_gain = 1.5
    pl.tau_dead = 0.2
    opt = torch.optim.AdamW([pl.log_mul], lr=2e-2)
    x = torch.randn(64, 64, device=device)
    y_ref = F.linear(x, w_true)
    with torch.no_grad():
        loss0 = float(F.mse_loss(pl(x), y_ref).item())
    flips = 0
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(pl(x), y_ref)
        loss.backward()
        opt.step()
        flips += pl.apply_lut_step_capped(threshold=3, max_flips=16)
    with torch.no_grad():
        loss1 = float(F.mse_loss(pl(x), y_ref).item())
    assert loss1 < loss0 and flips > 0

    # 3. Verify FastKroneckerP4Module on Conv2d (q2_0) and Conv3d (p4_0)
    c3 = nn.Conv3d(32, 16, kernel_size=(1, 2, 2), stride=(1, 2, 2)).to(device)
    w2, _, cols, _, tap = weight_to_2d_tap_separated(c3)
    qc, dc, _ = gptq_quantize_prime(w2 * 0.8, cols, fmt="p4_0", group_size=32, H_in=None, device=device)
    fk = FastKroneckerP4Module(c3, qc.to(device), dc.to(device), tap_perm=tap, compute_dtype=torch.float32, fmt="p4_0").to(device)
    fk.vote_gain = 1.5
    fk.tau_dead = 0.2
    opt_fk = torch.optim.AdamW([fk.log_mul], lr=2e-2)
    x3 = torch.randn(2, 32, 2, 4, 4, device=device)
    with torch.no_grad():
        y3_ref = c3(x3)
        l3_0 = float(F.mse_loss(fk(x3), y3_ref).item())
    flips_fk = 0
    for _ in range(15):
        opt_fk.zero_grad(set_to_none=True)
        lf = F.mse_loss(fk(x3), y3_ref)
        lf.backward()
        opt_fk.step()
        flips_fk += fk.apply_flips(threshold=3, max_flips=16)
    _, _, live_c3 = fk.to_live_module(device=device)
    with torch.no_grad():
        y3_fk = fk(x3)
        y3_live = live_c3(x3)
        l3_1 = float(F.mse_loss(y3_fk, y3_ref).item())
    assert l3_1 < l3_0 and flips_fk > 0
    assert (y3_fk - y3_live).abs().max().item() < 1e-5


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc required for C99 SIMD parity test")
def test_c99_avx2_and_scalar_cpu_simd_parity():
    hdr_path = os.path.join(REPO_ROOT, "kernels", "prime_simd_cpu.h")
    c_wrapper = f"""
    #include "{hdr_path}"
    float call_p4(const uint8_t *qp, const uint16_t *df, const float *x, uint32_t cols) {{
        return pq_dot_p4_g32_f32(qp, df, x, cols);
    }}
    float call_p2(const uint8_t *qp, const uint16_t *df, const float *x, uint32_t cols) {{
        return pq_dot_p2_g32_f32(qp, df, x, cols);
    }}
    float call_q2(const uint8_t *qp, const uint16_t *df, const float *x, uint32_t cols) {{
        return pq_dot_q2_g32_f32(qp, df, x, cols);
    }}
    """
    torch.manual_seed(20261124)
    cols = 128
    x = torch.randn(1, cols, dtype=torch.float32)
    d_f16 = (torch.randn(1, cols // 32) * 0.08).to(torch.float16)  # includes both +d and -d

    q_p4 = torch.randint(0, 16, (1, cols), dtype=torch.int8)
    qp_p4 = pack_p4_u8(q_p4).contiguous()
    ref_p4 = float(PrimeLiveModule("linear", "p4_0", (1, cols), cols, False, qp_p4, d_f16, compute_dtype=torch.float32)(x).item())

    q_p2 = torch.randint(0, 4, (1, cols), dtype=torch.uint8)
    qp_p2 = pack_p2_u8(q_p2).contiguous()
    ref_p2 = float(PrimeLiveModule("linear", "p2_0", (1, cols), cols, False, qp_p2, d_f16, compute_dtype=torch.float32)(x).item())

    q_q2 = torch.randint(-2, 2, (1, cols), dtype=torch.int8)
    qp_q2 = pack_q2_g32(q_q2).contiguous()
    ref_q2 = float(PrimeLiveModule("linear", "q2_0", (1, cols), cols, False, qp_q2, d_f16, compute_dtype=torch.float32)(x).item())

    with tempfile.TemporaryDirectory() as td:
        c_file = os.path.join(td, "wrap.c")
        with open(c_file, "w", encoding="utf-8") as f:
            f.write(c_wrapper)

        for tag, flags in [("scalar", ["-O2"]), ("avx2_nofma", ["-O3", "-mavx2"]), ("avx2_fma", ["-O3", "-mavx2", "-mfma"])]:
            so_file = os.path.join(td, f"libpq_{tag}.so")
            subprocess.run(["gcc", *flags, "-shared", "-fPIC", c_file, "-o", so_file], check=True)
            lib = ctypes.CDLL(so_file)
            for fn_name in ("call_p4", "call_p2", "call_q2"):
                fn = getattr(lib, fn_name)
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
                fn.restype = ctypes.c_float

            d_u16 = d_f16.view(torch.uint16).contiguous()
            got_p4 = lib.call_p4(qp_p4.data_ptr(), d_u16.data_ptr(), x.data_ptr(), cols)
            got_p2 = lib.call_p2(qp_p2.data_ptr(), d_u16.data_ptr(), x.data_ptr(), cols)
            got_q2 = lib.call_q2(qp_q2.data_ptr(), d_u16.data_ptr(), x.data_ptr(), cols)

            assert abs(got_p4 - ref_p4) < 1e-4, f"{tag} P4 mismatch: {got_p4} vs {ref_p4}"
            assert abs(got_p2 - ref_p2) < 1e-4, f"{tag} P2 mismatch: {got_p2} vs {ref_p2}"
            assert abs(got_q2 - ref_q2) < 1e-4, f"{tag} Q2 mismatch: {got_q2} vs {ref_q2}"


def test_opencl_rocm_wave32_kernel_parity():
    """Verifies kernels/prime_swar_opencl.cl on live AMD ROCm OpenCL (P2_G32, P4_G64, P4_G32, non-mult-of-4 rows)."""
    from prime_quant import DT_P4_G32, sim_x_int8_group128

    try:
        cl = ctypes.CDLL("libOpenCL.so.1")
    except OSError:
        pytest.skip("libOpenCL.so.1 not available")

    cl.clGetPlatformIDs.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    cl.clGetPlatformInfo.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    cl.clGetDeviceIDs.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    cl.clCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cl.clCreateContext.restype = ctypes.c_void_p
    cl.clCreateCommandQueue.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p]
    cl.clCreateCommandQueue.restype = ctypes.c_void_p
    cl.clCreateProgramWithSource.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cl.clCreateProgramWithSource.restype = ctypes.c_void_p
    cl.clBuildProgram.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
    cl.clCreateKernel.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    cl.clCreateKernel.restype = ctypes.c_void_p
    cl.clCreateBuffer.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    cl.clCreateBuffer.restype = ctypes.c_void_p
    cl.clSetKernelArg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
    cl.clEnqueueNDRangeKernel.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    cl.clEnqueueReadBuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
    cl.clFinish.argtypes = [ctypes.c_void_p]

    n_plat = ctypes.c_uint(0)
    cl.clGetPlatformIDs(0, None, ctypes.byref(n_plat))
    if n_plat.value == 0:
        pytest.skip("No OpenCL platforms available")
    plats = (ctypes.c_void_p * n_plat.value)()
    cl.clGetPlatformIDs(n_plat.value, plats, None)

    dev_id = None
    for p in plats:
        pbuf = ctypes.create_string_buffer(256)
        cl.clGetPlatformInfo(p, 0x0902, 256, pbuf, None)
        if "AMD" not in pbuf.value.decode():
            continue
        nd = ctypes.c_uint(0)
        if cl.clGetDeviceIDs(p, 4, 0, None, ctypes.byref(nd)) == 0 and nd.value > 0:
            devs = (ctypes.c_void_p * nd.value)()
            cl.clGetDeviceIDs(p, 4, nd.value, devs, None)
            dev_id = devs[0]
            break
    if dev_id is None:
        pytest.skip("AMD ROCm OpenCL GPU platform not available")

    err = ctypes.c_int(0)
    devs_arr = (ctypes.c_void_p * 1)(dev_id)
    ctx = cl.clCreateContext(None, 1, devs_arr, None, None, ctypes.byref(err))
    q = cl.clCreateCommandQueue(ctx, dev_id, 0, ctypes.byref(err))
    with open(os.path.join(REPO_ROOT, "kernels", "prime_swar_opencl.cl"), "rb") as f:
        src = f.read()
    src_ptr, src_len = ctypes.c_char_p(src), ctypes.c_size_t(len(src))
    prog = cl.clCreateProgramWithSource(ctx, 1, ctypes.byref(src_ptr), ctypes.byref(src_len), ctypes.byref(err))
    assert cl.clBuildProgram(prog, 1, devs_arr, b"-cl-std=CL2.0", None, None) == 0

    k_quant = cl.clCreateKernel(prog, b"k_quant_g128", ctypes.byref(err))
    k_gemv = cl.clCreateKernel(prog, b"k_prime_gemv_4r", ctypes.byref(err))

    torch.manual_seed(2026)
    rows, cols = 61, 512  # Non-multiple of 4 rows tests guarded row-clamping!
    x = torch.randn(cols, dtype=torch.float32).numpy()
    x_q_ref = sim_x_int8_group128(torch.from_numpy(x)).numpy()
    d_in = cl.clCreateBuffer(ctx, (1 << 2) | (1 << 5), x.nbytes, x.ctypes.data, ctypes.byref(err))
    d_xq = cl.clCreateBuffer(ctx, 1 << 0, cols, None, ctypes.byref(err))
    d_xsc = cl.clCreateBuffer(ctx, 1 << 0, (cols // 128) * 4, None, ctypes.byref(err))
    n_grp = ctypes.c_int(cols // 128)
    for idx, val in enumerate([ctypes.c_void_p(d_in), ctypes.c_void_p(d_xq), ctypes.c_void_p(d_xsc)]):
        cl.clSetKernelArg(k_quant, idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(val))
    cl.clSetKernelArg(k_quant, 3, 4, ctypes.byref(n_grp))
    gsz_q, lsz_q = ctypes.c_size_t(((cols // 128 + 1) // 2) * 64), ctypes.c_size_t(64)
    assert cl.clEnqueueNDRangeKernel(q, k_quant, 1, None, ctypes.byref(gsz_q), ctypes.byref(lsz_q), 0, None, None) == 0
    cl.clFinish(q)

    for dt_code, G in [(DT_P2_G32, 32), (DT_P4_G64, 64), (DT_P4_G32, 32)]:
        if dt_code == DT_P2_G32:
            qi = torch.randint(0, 4, (rows, cols), dtype=torch.uint8)
            pk = pack_p2_u8(qi).numpy()
            lut = torch.tensor(P2_LUT_LIST)
        else:
            qi = torch.randint(0, 16, (rows, cols), dtype=torch.int8)
            pk = pack_p4_u8(qi).numpy()
            lut = torch.tensor(P4_LUT_LIST)
        df16 = (torch.randn(rows, cols // G) * 0.05).to(torch.float16)
        w_ref = (lut[qi.long()].view(rows, cols // G, G) * df16.float().unsqueeze(-1)).view(rows, cols).numpy()
        y_ref = w_ref @ x_q_ref

        df_np = df16.numpy().astype("<f2")
        d_w = cl.clCreateBuffer(ctx, (1 << 2) | (1 << 5), pk.nbytes, pk.ctypes.data, ctypes.byref(err))
        d_ws = cl.clCreateBuffer(ctx, (1 << 2) | (1 << 5), df_np.nbytes, df_np.ctypes.data, ctypes.byref(err))
        d_y = cl.clCreateBuffer(ctx, 1 << 1, rows * 4, None, ctypes.byref(err))
        for idx, val in enumerate([
            ctypes.c_void_p(d_w), ctypes.c_void_p(d_ws), ctypes.c_void_p(d_xq),
            ctypes.c_void_p(d_xsc), ctypes.c_void_p(d_y),
        ]):
            cl.clSetKernelArg(k_gemv, idx, ctypes.sizeof(ctypes.c_void_p), ctypes.byref(val))
        cl.clSetKernelArg(k_gemv, 5, 4, ctypes.byref(ctypes.c_int(rows)))
        cl.clSetKernelArg(k_gemv, 6, 4, ctypes.byref(ctypes.c_int(cols)))
        cl.clSetKernelArg(k_gemv, 7, 4, ctypes.byref(ctypes.c_uint(dt_code)))
        gsz_g, lsz_g = ctypes.c_size_t(((rows + 31) // 32) * 256), ctypes.c_size_t(256)
        assert cl.clEnqueueNDRangeKernel(q, k_gemv, 1, None, ctypes.byref(gsz_g), ctypes.byref(lsz_g), 0, None, None) == 0
        y_got = np.zeros(rows, dtype=np.float32)
        cl.clEnqueueReadBuffer(q, d_y, 1, 0, y_got.nbytes, y_got.ctypes.data, 0, None, None)
        assert float(np.max(np.abs(y_got - y_ref))) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_scratch_train_p4_p2_and_qat(device):
    """Verifies shadowless PrimeScratchLinear (P4/P2/Q2, with bias & rebalance) and PrimeQATLinear."""
    from prime_quant import PrimeQATLinear, PrimeScratchLinear

    torch.manual_seed(2026)
    x = torch.randn(16, 64, device=device)
    w_tgt = torch.randn(32, 64, device=device) * 0.08
    b_tgt = torch.randn(32, device=device) * 0.05
    y_ref = F.linear(x, w_tgt, b_tgt)

    for fmt in ("p4_0", "p2_0", "q2_0"):
        layer = PrimeScratchLinear(64, 32, fmt=fmt, group_size=32, bias=True, init_std=0.04).to(device)
        opt = torch.optim.AdamW(layer.parameters(), lr=3e-2)
        with torch.no_grad():
            loss0 = float(F.mse_loss(layer(x), y_ref).item())
        flips = 0
        for step in range(40):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(layer(x), y_ref)
            loss.backward()
            assert layer.bias.grad is not None and float(layer.bias.grad.abs().sum().item()) > 0.0
            opt.step()
            flips += layer.commit_votes(threshold=4, max_frac=0.15)
            if step == 20:
                layer.rebalance_rails(rail_frac_thresh=0.10)
        with torch.no_grad():
            y_tr = layer(x)
            loss1 = float(F.mse_loss(y_tr, y_ref).item())
            live = layer.to_live_module(device=device, compute_dtype=torch.float32)
            y_live = live(x)
        assert loss1 < loss0 * 0.6, f"PrimeScratchLinear({fmt}) failed to converge: {loss0:.4f} -> {loss1:.4f}"
        assert flips > 0, f"PrimeScratchLinear({fmt}) committed 0 discrete flips"
        assert float((y_tr - y_live).abs().max().item()) < 1e-4, f"PrimeScratchLinear({fmt}) live export mismatch"

    for fmt in ("p4_0", "p2_0"):
        ql = PrimeQATLinear(64, 32, fmt=fmt, group_size=32, bias=True, init_std=0.04).to(device)
        opt_q = torch.optim.AdamW(ql.parameters(), lr=2e-2)
        with torch.no_grad():
            q_loss0 = float(F.mse_loss(ql(x), y_ref).item())
        for _ in range(30):
            opt_q.zero_grad(set_to_none=True)
            F.mse_loss(ql(x), y_ref).backward()
            opt_q.step()
        with torch.no_grad():
            q_loss1 = float(F.mse_loss(ql(x), y_ref).item())
            live_q = ql.to_live_module(device=device, compute_dtype=torch.float32)
            y_qlive = live_q(x)
        assert q_loss1 < q_loss0 * 0.5, f"PrimeQATLinear({fmt}) failed to converge: {q_loss0:.4f} -> {q_loss1:.4f}"
        assert torch.isfinite(y_qlive).all()


@pytest.mark.parametrize("device", DEVICES)
def test_prime_live_moe_and_strict_fp32_buffer_roundtrip(device):
    """Verifies PrimeLiveMoEExperts (T=1 batched Triton decode + T>1 prefill), normed embedding, strict FP32 & buffers."""
    from prime_quant import PrimeLiveMoEExperts

    class _SoftSwiGLU(nn.Module):
        def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            return F.silu(gate) * up

    class _NormedEmb(nn.Embedding):
        def __init__(self, v: int, d: int):
            super().__init__(v, d)
            self.embed_norm = nn.LayerNorm(d)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.embed_norm(super().forward(idx))

    class _DummyExperts(nn.Module):
        def __init__(self, E: int, H: int, I: int):
            super().__init__()
            self.num_experts = E
            self.hidden_dim = H
            self.intermediate_dim = I
            self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H) * 0.04)
            self.down_proj = nn.Parameter(torch.randn(E, H, I) * 0.04)
            self.act_fn = _SoftSwiGLU()

    class _DummyRouter(nn.Module):
        def __init__(self, E: int, H: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(E, H, dtype=torch.float32) * 0.02)
            self.register_buffer("e_score_correction_bias", torch.linspace(-0.2, 0.2, E, dtype=torch.float32))

    class _TinyMoEModel(nn.Module):
        _keep_in_fp32_modules_strict = ["e_score_correction_bias", "mlp.gate.weight"]

        def __init__(self):
            super().__init__()
            self.embed_tokens = _NormedEmb(64, 64)
            self.mlp = nn.Module()
            self.mlp.gate = _DummyRouter(8, 64)
            self.mlp.experts = _DummyExperts(8, 64, 32)

    torch.manual_seed(2026)
    m = _TinyMoEModel().to(device)
    # Quantize embed_tokens -> P4_G32 (preserving embed_norm) and experts -> P2_G32
    qe, de, _ = gptq_quantize_prime(m.embed_tokens.weight.detach().float(), 64, fmt="p4_0", group_size=32, device=device)
    live_emb = PrimeLiveModule("embedding", "p4_0", (64, 64), 64, False, pack_p4_u8(qe).to(device), de.to(device), compute_dtype=torch.bfloat16).to(device)
    live_emb.embed_norm = m.embed_tokens.embed_norm
    m.embed_tokens = live_emb

    E, H, I = 8, 64, 32
    q_gu, d_gu, _ = gptq_quantize_prime(m.mlp.experts.gate_up_proj.detach().float().view(E * 2 * I, H), H, fmt="p2_0", group_size=32, device=device)
    q_dn, d_dn, _ = gptq_quantize_prime(m.mlp.experts.down_proj.detach().float().view(E * H, I), I, fmt="p2_0", group_size=32, device=device)
    m.mlp.experts = PrimeLiveMoEExperts(
        fmt="p2_0",
        num_experts=E,
        hidden_dim=H,
        intermediate_dim=I,
        gu_q=pack_p2_u8(q_gu).view(E, 2 * I, H // 4).to(device),
        gu_d=d_gu.view(E, 2 * I, H // 32).to(device),
        dn_q=pack_p2_u8(q_dn).view(E, H, I // 4).to(device),
        dn_d=d_dn.view(E, H, I // 32).to(device),
        act_fn=m.mlp.experts.act_fn,
        compute_dtype=torch.bfloat16,
    ).to(device)

    with tempfile.TemporaryDirectory() as td:
        st_path = os.path.join(td, "moe_test.safetensors")
        save_prime_safetensors(m, st_path)
        with torch.device("meta"):
            skel = _TinyMoEModel()
        load_prime_safetensors(skel, st_path, device=device, compute_dtype=torch.bfloat16)

    # Verify strict FP32 router weight + persistent e_score_correction_bias buffer restored accurately
    assert skel.mlp.gate.weight.dtype == torch.float32
    assert skel.mlp.gate.e_score_correction_bias.dtype == torch.float32
    assert torch.allclose(skel.mlp.gate.e_score_correction_bias, m.mlp.gate.e_score_correction_bias)
    assert isinstance(skel.mlp.experts, PrimeLiveMoEExperts)
    assert hasattr(skel.embed_tokens, "embed_norm")

    # Verify exact parity between T=1 fast decode path and T>1 prefill path on loaded MoE
    idx = torch.tensor([[1, 5, 9]], device=device)
    x_seq = skel.embed_tokens(idx).squeeze(0)  # [3, 64]
    top_k_idx = torch.tensor([[0, 3, 5], [1, 2, 7], [0, 4, 6]], device=device)
    top_k_w = torch.tensor([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.6, 0.2, 0.2]], device=device, dtype=torch.float32)
    with torch.no_grad():
        y_prefill = skel.mlp.experts(x_seq, top_k_idx, top_k_w)
        y_decode0 = skel.mlp.experts(x_seq[:1], top_k_idx[:1], top_k_w[:1])
    assert torch.allclose(y_prefill[:1].float(), y_decode0.float(), atol=2e-2, rtol=2e-2)

    # Also verify asymmetric mixed-precision MoE (gate_up=p2_0, down=p4_0) roundtrip & parity
    q_dn4, d_dn4, _ = gptq_quantize_prime(torch.randn(E * H, I, device=device) * 0.04, I, fmt="p4_0", group_size=32, device=device)
    skel.mlp.experts = PrimeLiveMoEExperts(
        fmt="p2_0",
        dn_fmt="p4_0",
        num_experts=E,
        hidden_dim=H,
        intermediate_dim=I,
        gu_q=pack_p2_u8(q_gu).view(E, 2 * I, H // 4).to(device),
        gu_d=d_gu.view(E, 2 * I, H // 32).to(device),
        dn_q=pack_p4_u8(q_dn4).view(E, H, I // 2).to(device),
        dn_d=d_dn4.view(E, H, I // 32).to(device),
        act_fn=m.mlp.experts.act_fn,
        compute_dtype=torch.bfloat16,
    ).to(device)
    with tempfile.TemporaryDirectory() as td2:
        st_path2 = os.path.join(td2, "moe_asym.safetensors")
        save_prime_safetensors(skel, st_path2)
        with torch.device("meta"):
            skel2 = _TinyMoEModel()
        load_prime_safetensors(skel2, st_path2, device=device, compute_dtype=torch.bfloat16)
    assert skel2.mlp.experts.fmt == "p2_0" and skel2.mlp.experts.dn_fmt == "p4_0"
    with torch.no_grad():
        ya_pre = skel2.mlp.experts(x_seq, top_k_idx, top_k_w)
        ya_dec = skel2.mlp.experts(x_seq[:1], top_k_idx[:1], top_k_w[:1])
    assert torch.allclose(ya_pre[:1].float(), ya_dec.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for fused Triton GEMV test")
def test_triton_fused_gemv_exact_parity():
    """Verifies fused-register Triton GEMV (P4_G32, P2_G32, Q2_G32, bias, non-mult-of-32 cols) vs unpack+F.linear."""
    torch.manual_seed(2026)
    for fmt in ("p4_0", "p2_0", "q2_0"):
        for rows, cols in [(256, 256), (137, 140)]:  # includes non-mult-of-32 cols & non-mult-of-8 rows
            lin = nn.Linear(cols, rows, bias=True).to("cuda")
            w2, _, c_real, orig_shape, tap = weight_to_2d_tap_separated(lin, G=32)
            qc, dc, _ = gptq_quantize_prime(w2, c_real, fmt=fmt, group_size=32, device="cuda")
            qp = pack_p4_u8(qc) if fmt == "p4_0" else (pack_p2_u8(qc) if fmt == "p2_0" else pack_q2_g32(qc))
            mod = PrimeLiveModule(
                "linear", fmt, orig_shape, c_real, tap,
                qp.to("cuda"), dc.to("cuda"), bias=lin.bias.detach().to("cuda"), compute_dtype=torch.float32,
            ).to("cuda")
            x = torch.randn(1, 1, cols, device="cuda", dtype=torch.float32)
            with torch.no_grad():
                y_fused = mod(x)
                y_ref = F.linear(x, mod.unpack_weight(torch.float32), mod.bias.float())
            max_err = float((y_fused - y_ref).abs().max().item())
            assert max_err < 1e-4, f"Fused Triton GEMV ({fmt}, {rows}x{cols}) mismatch: {max_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for fused MoE Triton test")
def test_triton_fused_moe_decode_parity():
    """Verifies fused MoE gate_up+act and down+reduce Triton kernels across P2/Q2/P4, SoftcappedSwiGLU, SiLU, & masked IDs."""
    from prime_quant import PrimeLiveMoEExperts

    class _Softcap(nn.Module):
        def __init__(self, cap: float):
            super().__init__()
            self.softcap = cap

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tanh(x / self.softcap) * self.softcap

    class _SoftcappedSwiGLU(nn.Module):
        def __init__(self, g_cap: float = 7.0, u_cap: float = 7.0):
            super().__init__()
            self.gate_softcap = _Softcap(g_cap)
            self.up_softcap = _Softcap(u_cap)

        def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            dt = gate.dtype
            g, u = gate.float(), up.float()
            return (self.gate_softcap(g) * torch.sigmoid(g) * self.up_softcap(u)).to(dt)

    torch.manual_seed(2026)
    E, H, I = 12, 256, 128
    x2 = torch.randn(2, H, device="cuda", dtype=torch.bfloat16)
    # Include sentinel expert index `E` (out-of-range) to verify in-kernel masking
    idx = torch.tensor([[0, 3, 7, E], [1, 2, 5, 9]], device="cuda", dtype=torch.long)
    wts = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]], device="cuda", dtype=torch.float32)

    w_gu_f = torch.randn(E * 2 * I, H, device="cuda") * 0.08
    w_dn_f = torch.randn(E * H, I, device="cuda") * 0.08

    for gu_fmt, dn_fmt, act in [
        ("p2_0", "p2_0", _SoftcappedSwiGLU(7.0, 7.0)),
        ("p4_0", "p4_0", _SoftcappedSwiGLU(7.0, 7.0)),
        ("p2_0", "p4_0", _SoftcappedSwiGLU(7.0, 7.0)),
        ("q2_0", "q2_0", nn.SiLU()),
    ]:
        q_gu, d_gu, _ = gptq_quantize_prime(w_gu_f, H, fmt=gu_fmt, group_size=32, device="cuda")
        q_dn, d_dn, _ = gptq_quantize_prime(w_dn_f, I, fmt=dn_fmt, group_size=32, device="cuda")
        p_gu = pack_p4_u8(q_gu) if gu_fmt == "p4_0" else (pack_p2_u8(q_gu) if gu_fmt == "p2_0" else pack_q2_g32(q_gu))
        p_dn = pack_p4_u8(q_dn) if dn_fmt == "p4_0" else (pack_p2_u8(q_dn) if dn_fmt == "p2_0" else pack_q2_g32(q_dn))
        moe = PrimeLiveMoEExperts(
            fmt=gu_fmt,
            dn_fmt=dn_fmt,
            num_experts=E,
            hidden_dim=H,
            intermediate_dim=I,
            gu_q=p_gu.view(E, 2 * I, -1).to("cuda"),
            gu_d=d_gu.view(E, 2 * I, H // 32).to("cuda"),
            dn_q=p_dn.view(E, H, -1).to("cuda"),
            dn_d=d_dn.view(E, H, I // 32).to("cuda"),
            act_fn=act,
            compute_dtype=torch.bfloat16,
        ).to("cuda")
        assert moe._fused_act is not None
        with torch.no_grad():
            y_prefill = moe(x2, idx, wts)
            y_decode0 = moe(x2[:1], idx[:1], wts[:1])
        max_err = float((y_prefill[:1].float() - y_decode0.float()).abs().max().item())
        assert max_err < 3e-2, f"Fused MoE ({gu_fmt}/{dn_fmt}, {type(act).__name__}) mismatch: {max_err}"


def test_inkling2_reasoning_parser_and_loop_guard():
    """Verifies Inkling-2 reasoning parser and CoT repetition-loop detector."""
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    if pipe_dir not in sys.path:
        sys.path.insert(0, pipe_dir)
    from chat_inkling2_p2 import _detect_token_loop, parse_inkling_output

    raw = (
        "<|message_model|><|content_thinking|>Step 1: check edge cases.<|end_message|>"
        "<|message_model|><|content_text|>def f(x): return x + 1<|end_message|><|content_model_end_sampling|>"
    )
    th, ans = parse_inkling_output(raw)
    assert th == "Step 1: check edge cases."
    assert ans == "def f(x): return x + 1"

    assert not _detect_token_loop(list(range(80)))
    cycle = list(range(100, 116))
    assert _detect_token_loop([1, 2, 3] + cycle * 3)
    # Answer-side severe loop check (min_period=24, max_period=64, min_repeats=5)
    ans_cycle = list(range(500, 528))
    assert not _detect_token_loop(ans_cycle * 3, min_period=24, max_period=64, min_repeats=5)
    assert _detect_token_loop([9, 8, 7] + ans_cycle * 5, min_period=24, max_period=64, min_repeats=5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for Inkling-2 Triton decode kernels")
def test_inkling2_fused_triton_decode_kernels():
    """Verifies exact numerical parity of Inkling-2 ShortConv, MessageGate, AttnRes(Q=1/3/4), and Ring-Buffer DecodeAttn."""
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    if pipe_dir not in sys.path:
        sys.path.insert(0, pipe_dir)
    from inkling2_kernels import (
        attn_res_step_triton,
        inkling2_decode_attn_triton,
        message_gate_triton,
        router_topk_triton,
        short_conv1d_step_res_triton,
        unweighted_rmsnorm_triton,
    )

    torch.manual_seed(2026)
    # 1. ShortConv1d
    x = torch.randn(1, 1, 512, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(512, 4, device="cuda", dtype=torch.float32) * 0.2
    st1 = torch.randn(1, 512, 4, device="cuda", dtype=torch.float32)
    st2 = st1.clone()
    hs_new = torch.cat([st1[:, :, 1:], x.float().transpose(1, 2)], dim=-1)
    st1.copy_(hs_new)
    ref_sc = (((hs_new * w.unsqueeze(0)).sum(-1, keepdim=True).transpose(1, 2) + x.float()) / math.sqrt(5.0)).to(torch.bfloat16)
    tri_sc = short_conv1d_step_res_triton(x, st2, w)
    assert torch.equal(ref_sc, tri_sc) and torch.equal(st1, st2)

    # 2. AttnRes (Q=3 non-power-of-2, single-pass stage 1)
    bs = torch.randn(1, 1, 4, 512, device="cuda", dtype=torch.bfloat16)
    pt = torch.randn(1, 1, 512, device="cuda", dtype=torch.float32)
    q = torch.randn(3, 512, device="cuda", dtype=torch.float32)
    st = torch.cat([bs.float(), pt.float().unsqueeze(-2)], dim=-2)
    st_n = st * torch.rsqrt(st.square().mean(-1, keepdim=True) + 1e-6)
    sc = torch.einsum("qh,btsh->btqs", q, st_n) * (512 ** -0.5)
    ref_ar = torch.einsum("btqs,btsh->btqh", torch.softmax(sc, dim=-1), st_n)
    tri_ar = attn_res_step_triton(bs, pt, q)
    assert float((ref_ar - tri_ar).abs().max().item()) < 1e-5

    # 3. MessageGate
    h = torch.randn(1, 1, 512, device="cuda", dtype=torch.float32)
    m = torch.randn(1, 1, 512, device="cuda", dtype=torch.float32)
    w_dn = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16) * 0.05
    w_fg = torch.randn(512, 64, device="cuda", dtype=torch.float32) * 0.05
    w_mg = torch.randn(512, 64, device="cuda", dtype=torch.float32) * 0.05
    hn = (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    mn = (m * torch.rsqrt(m.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    g = F.linear(torch.cat([hn, mn], dim=-1), w_dn).float()
    ref_mg = (1.0 - torch.tanh(F.linear(g, w_fg))) * h + torch.tanh(F.linear(g, w_mg)) * m
    tri_mg = message_gate_triton(h, m, w_dn, w_fg, w_mg, 1e-6)
    assert float((ref_mg - tri_mg).abs().max().item()) < 1e-2

    # 4. Ring-buffer sliding decode attention past window (pos=1100 > 1024)
    pos = 1100
    q_s = torch.randn(1, 24, 1, 128, device="cuda", dtype=torch.bfloat16)
    k_hist = torch.randn(1, 8, pos + 1, 128, device="cuda", dtype=torch.bfloat16)
    v_hist = torch.randn(1, 8, pos + 1, 128, device="cuda", dtype=torch.bfloat16)
    rel_s = torch.randn(1, 1, 24, 16, device="cuda", dtype=torch.bfloat16)
    rel_p = torch.randn(16, 1024, device="cuda", dtype=torch.bfloat16) * 0.1
    sinks = torch.randn(1, 24, 1, 1, device="cuda", dtype=torch.bfloat16)
    k_win, v_win = k_hist[:, :, -1024:, :], v_hist[:, :, -1024:, :]
    rel_d = (1023 - torch.arange(1024, device="cuda")).view(1, 1024)
    pb = (rel_s @ rel_p).transpose(1, 2).gather(-1, rel_d.expand(1, 24, 1, 1024))
    k_rep = k_win[:, :, None, :, :].expand(1, 8, 3, 1024, 128).reshape(1, 24, 1024, 128)
    v_rep = v_win[:, :, None, :, :].expand(1, 8, 3, 1024, 128).reshape(1, 24, 1024, 128)
    aw = torch.matmul(q_s, k_rep.transpose(2, 3)) * (128 ** -0.5) + pb
    aw = F.softmax(torch.cat([aw, sinks], dim=-1).float(), dim=-1)[..., :-1].to(torch.bfloat16)
    ref_a = torch.matmul(aw, v_rep).transpose(1, 2).contiguous()

    k_cache = torch.zeros(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.zeros(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
    for t in range(pos - 1023, pos):
        k_cache[:, :, t & 1023, :] = k_hist[:, :, t, :]
        v_cache[:, :, t & 1023, :] = v_hist[:, :, t, :]
    tri_a = inkling2_decode_attn_triton(
        q_s, k_hist[:, :, pos : pos + 1, :], v_hist[:, :, pos : pos + 1, :],
        k_cache, v_cache, rel_s, rel_p, sinks, torch.tensor([pos], device="cuda", dtype=torch.long),
        128 ** -0.5, is_sliding=True,
    )
    assert float((ref_a - tri_a).abs().max().item()) < 2e-2

    # 5. Fused TopKRouter select (E=128, top_k=8)
    r_logits = torch.randn(1, 128, device="cuda", dtype=torch.float32)
    r_bias = torch.randn(128, device="cuda", dtype=torch.float32) * 0.2
    r_scores = torch.sigmoid(r_logits)
    r_idx_ref = torch.topk(r_scores + r_bias, 8, dim=-1, sorted=False).indices
    r_w_ref = r_scores.gather(1, r_idx_ref)
    r_w_ref = (r_w_ref / (r_w_ref.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
    r_w_tri, r_idx_tri = router_topk_triton(r_logits, r_bias, 8, 2.5)
    assert torch.equal(torch.sort(r_idx_ref[0]).values, torch.sort(r_idx_tri[0]).values)
    assert float((torch.sort(r_w_ref[0]).values - torch.sort(r_w_tri[0]).values).abs().max().item()) < 1e-5

    # 6. Fused UnweightedRMSNorm ([1, 1, 8, 128])
    x_unw = torch.randn(1, 1, 8, 128, device="cuda", dtype=torch.bfloat16)
    xf_u = x_unw.float()
    ref_unw = (xf_u * torch.rsqrt(xf_u.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    tri_unw = unweighted_rmsnorm_triton(x_unw, 1e-6)
    assert torch.equal(ref_unw, tri_unw)


def test_prompt_lookup_drafter_and_speculative_verification():
    """Verifies cursor-guided PromptLookupDrafter and exact greedy + stochastic Leviathan et al. verification."""
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    if pipe_dir not in sys.path:
        sys.path.insert(0, pipe_dir)
    from speculative_inkling2 import PromptLookupDrafter, verify_speculative_logits

    # 1. Multi-occurrence cursor-guided sequential walk: `def`=[10, 20] appears twice with different bodies!
    prompt = [10, 20, 101, 102, 103, 104, 105, 99, 10, 20, 201, 202, 203, 204, 205]
    drafter = PromptLookupDrafter(prompt, max_draft=4)
    # Without cursor, falls back to most recent occurrence ([201..204])
    drafter.extend([10, 20])
    d0 = drafter.draft()
    assert d0 is not None and d0[0] == [201, 202, 203, 204] and d0[1] == 2
    # Lock cursor near start of prompt (pos=1) -> next [10, 20] picks occurrence 1 ([101..104])!
    drafter.cursor_pos = 1
    d1 = drafter.draft()
    assert d1 is not None and d1[0] == [101, 102, 103, 104]
    # Cooldown activates after n=2 miss and recovers cleanly
    drafter.record_outcome(matched_n=2, n_draft_accepted=0)
    assert drafter.n2_cooldown > 0
    assert drafter.draft() is None

    # 2. Exact greedy verification (0, 2, and 4 draft hits -> emits 1, 3, and 5 tokens!)
    logits = torch.full((5, 16), -10.0)
    for m, tok in enumerate([3, 7, 11, 5, 9]):
        logits[m, tok] = 10.0
    acc_all, ok_all = verify_speculative_logits(logits, [3, 7, 11, 5], [], temperature=0.0)
    assert acc_all == [3, 7, 11, 5, 9] and ok_all == 4
    acc_mid, ok_mid = verify_speculative_logits(logits, [3, 7, 99, 5], [], temperature=0.0)
    assert acc_mid == [3, 7, 11] and ok_mid == 2
    acc_0, ok_0 = verify_speculative_logits(logits, [0, 7, 11, 5], [], temperature=0.0)
    assert acc_0 == [3] and ok_0 == 0

    # 3. Exact stochastic Leviathan et al. residual sampling: empirical P(emit x) == target p(x)!
    target_p = torch.tensor([0.10, 0.25, 0.45, 0.20], dtype=torch.float32)
    lg_st = torch.log(target_p).unsqueeze(0).expand(2, 4).contiguous()
    counts = torch.zeros(4, dtype=torch.long)
    gen = torch.Generator().manual_seed(12345)
    N = 4000
    for _ in range(N):
        emitted, _ = verify_speculative_logits(lg_st, [1], [], temperature=1.0, generator=gen)
        counts[emitted[0]] += 1
    emp_p = counts.float() / float(N)
    assert float((emp_p - target_p).abs().max().item()) < 0.025, f"Stochastic mismatch: {emp_p} vs {target_p}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for RDNA4 HIP kernel tests")
def test_hip_rdna4_kernels_exact_parity():
    """Verifies native RDNA4 HIP C++ T=1 fused MoE Down+Conv+Res and T=5 sudot4 GEMM/dedup MoE parity."""
    from prime_quant.hip_rdna4 import get_hip_rdna4_ext

    hip_ext = get_hip_rdna4_ext()
    if hip_ext is None:
        pytest.skip("Native RDNA4 HIP extension unavailable on this host")

    torch.manual_seed(2026)
    dev = "cuda"

    # 1. T=1 Fused MoE Down (P2 & P4) + Weighted Reduce + ShortConv + Residual
    E, H, I = 16, 256, 128
    x_kh = torch.randn(8, I, device=dev, dtype=torch.bfloat16)
    e_ids = torch.tensor([0, 3, 5, 7, 2, 11, 14, 1], device=dev, dtype=torch.long)
    w_tok = torch.softmax(torch.randn(8, device=dev, dtype=torch.float32), dim=0)
    conv_w = torch.randn(H, 4, device=dev, dtype=torch.float32) * 0.2
    res_fp32 = torch.randn(H, device=dev, dtype=torch.float32)
    w_dn_f = torch.randn(E * H, I, device=dev) * 0.08

    for fmt in ("p2_0", "p4_0"):
        q_dn, d_dn, w_dn_deq = gptq_quantize_prime(w_dn_f, I, fmt=fmt, group_size=32, device=dev)
        p_dn = (pack_p4_u8(q_dn) if fmt == "p4_0" else pack_p2_u8(q_dn)).view(E, H, -1).to(dev)
        d_dn_g = d_dn.view(E, H, I // 32).to(dev)
        w_deq = w_dn_deq.view(E, H, I).to(dev)

        st_ref = torch.randn(1, H, 4, device=dev, dtype=torch.bfloat16)
        st_hip = st_ref.clone()
        # Exact reference
        acc = torch.zeros(H, device=dev, dtype=torch.float32)
        for k in range(8):
            acc += w_tok[k] * (w_deq[e_ids[k]].float() @ x_kh[k].float())
        xf = acc.to(torch.bfloat16).float()
        hs = torch.cat([st_ref[0, :, 1:].float(), xf.unsqueeze(-1)], dim=-1)
        st_ref[0].copy_(hs.to(torch.bfloat16))
        conv_ref = (((hs * conv_w).sum(-1) + xf) / math.sqrt(5.0)).to(torch.bfloat16).float()
        out_ref = (conv_ref + res_fp32).to(torch.bfloat16).view(1, 1, H)

        out_hip = hip_ext.moe_dn_fused_t1_hip(x_kh, p_dn, d_dn_g, e_ids, w_tok, st_hip, conv_w, res_fp32, fmt == "p4_0")
        assert float((out_ref.float() - out_hip.float()).abs().max().item()) < 2e-2
        assert float((st_ref.float() - st_hip.float()).abs().max().item()) < 2e-2

    # 2. T=5 sudot4 P4 GEMM (+ softcap -> FP32) and Batched KV GEMM
    x5 = torch.randn(5, 256, device=dev, dtype=torch.bfloat16)
    w_p4 = torch.randn(128, 256, device=dev) * 0.08
    qp4, dp4, w_p4_deq = gptq_quantize_prime(w_p4, 256, fmt="p4_0", group_size=32, device=dev)
    p4_pk = pack_p4_u8(qp4).to(dev)
    d4_g = dp4.to(dev)
    y_ref = (x5.float() @ w_p4_deq.to(dev).float().T)
    y_hip = hip_ext.gemm_p4_t5_sd4(x5, p4_pk, d4_g, None, 0.0, False).float()
    assert float(F.cosine_similarity(y_ref.reshape(1, -1), y_hip.reshape(1, -1)).item()) > 0.999
    y_sc_ref = torch.tanh(y_ref / 30.0) * 30.0
    y_sc_hip = hip_ext.gemm_p4_t5_sd4(x5, p4_pk, d4_g, None, 30.0, True)
    assert y_sc_hip.dtype == torch.float32
    assert float(F.cosine_similarity(y_sc_ref.reshape(1, -1), y_sc_hip.reshape(1, -1)).item()) > 0.999

    yk_hip, yv_hip = hip_ext.gemm_p4_kv_batched_t5_sd4(x5, x5 * 0.5, p4_pk, d4_g, p4_pk, d4_g)
    assert float(F.cosine_similarity(y_ref.reshape(1, -1), yk_hip.float().reshape(1, -1)).item()) > 0.999
    assert float(F.cosine_similarity((0.5 * y_ref).reshape(1, -1), yv_hip.float().reshape(1, -1)).item()) > 0.999

    # 3. T=5 Zero-Sync Deduplicated MoE (with intentional duplicate experts across the 5 tokens!)
    e_ids5 = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 8, 9, 10, 11, 12],
            [0, 3, 5, 8, 9, 13, 14, 15],
            [1, 2, 4, 6, 10, 11, 14, 15],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        device=dev,
        dtype=torch.long,
    )
    w_gu_f = torch.randn(E * 2 * I, H, device=dev) * 0.08
    for gu_f, dn_f in (("p2_0", "p2_0"), ("p4_0", "p4_0")):
        q_gu, d_gu, w_gu_deq = gptq_quantize_prime(w_gu_f, H, fmt=gu_f, group_size=32, device=dev)
        q_dn, d_dn, w_dn_deq = gptq_quantize_prime(w_dn_f, I, fmt=dn_f, group_size=32, device=dev)
        p_gu = (pack_p4_u8(q_gu) if gu_f == "p4_0" else pack_p2_u8(q_gu)).view(E, 2 * I, -1).to(dev)
        p_dn = (pack_p4_u8(q_dn) if dn_f == "p4_0" else pack_p2_u8(q_dn)).view(E, H, -1).to(dev)
        out_hip5 = hip_ext.moe_t5_dedup_sd4(
            x5, p_gu, d_gu.view(E, 2 * I, H // 32).to(dev), p_dn, d_dn.view(E, H, I // 32).to(dev),
            e_ids5, I, 4.0, 25.0, gu_f == "p4_0", dn_f == "p4_0",
        )
        w_gu_e = w_gu_deq.view(E, 2 * I, H).to(dev).float()
        w_dn_e = w_dn_deq.view(E, H, I).to(dev).float()
        out_ref5 = torch.empty((5, 8, H), device=dev, dtype=torch.float32)
        for m in range(5):
            for k in range(8):
                ee = int(e_ids5[m, k].item())
                gu = w_gu_e[ee] @ x5[m].float()
                g_v, u_v = gu[:I], gu[I:]
                mid = (torch.tanh(g_v / 4.0) * 4.0 * torch.sigmoid(g_v) * torch.tanh(u_v / 25.0) * 25.0).to(torch.bfloat16).float()
                out_ref5[m, k] = w_dn_e[ee] @ mid
        assert float(F.cosine_similarity(out_ref5.reshape(1, -1), out_hip5.reshape(1, -1)).item()) > 0.998


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for T=5 verify kernel tests")
def test_inkling2_verify_kernels_and_commit_rollback():
    """Verifies T=5 WMMA 15-query verify attention across W=1024 ring wrap + exact partial commit rollback."""
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    if pipe_dir not in sys.path:
        sys.path.insert(0, pipe_dir)
    from inkling2_verify_kernels import (
        commit_4convs_ptr_triton,
        commit_kv_slots_ptr_triton,
        inkling2_verify_attn_gqa_splitkv_triton,
    )

    torch.manual_seed(2026)
    dev = "cuda"
    start_pos = 1022  # Crosses W=1024 sliding ring boundary at m=2!
    M = 5
    q = torch.randn(M, 24, 128, device=dev, dtype=torch.bfloat16)
    k_all = torch.randn(1, 8, start_pos + M, 128, device=dev, dtype=torch.bfloat16)
    v_all = torch.randn(1, 8, start_pos + M, 128, device=dev, dtype=torch.bfloat16)
    rel_s = torch.randn(M, 24, 16, device=dev, dtype=torch.bfloat16)
    rel_p = torch.randn(16, 1024, device=dev, dtype=torch.bfloat16) * 0.1
    sinks = torch.randn(M, 24, device=dev, dtype=torch.bfloat16)
    o_gate = torch.randn(M, 3072, device=dev, dtype=torch.bfloat16)

    # Populate untouched prior sliding ring (`0 .. start_pos - 1`)
    k_ring = torch.zeros(1, 8, 1024, 128, device=dev, dtype=torch.bfloat16)
    v_ring = torch.zeros(1, 8, 1024, 128, device=dev, dtype=torch.bfloat16)
    for t in range(start_pos):
        k_ring[:, :, t & 1023, :] = k_all[:, :, t, :]
        v_ring[:, :, t & 1023, :] = v_all[:, :, t, :]
    k_new = k_all[0, :, start_pos:, :].transpose(0, 1).contiguous()  # [5, 8, 128]
    v_new = v_all[0, :, start_pos:, :].transpose(0, 1).contiguous()

    # Exact reference for each token m in 0..4 (window [max(0, p-1023) .. p])
    ref_out = torch.empty((M, 3072), device=dev, dtype=torch.bfloat16)
    for m in range(M):
        p = start_pos + m
        lo = max(0, p - 1023)
        kw = k_all[:, :, lo : p + 1, :].repeat_interleave(3, dim=1)  # [1, 24, win, 128]
        vw = v_all[:, :, lo : p + 1, :].repeat_interleave(3, dim=1)
        dists = (p - torch.arange(lo, p + 1, device=dev)).long()
        pb = (rel_s[m].float() @ rel_p[:, dists].float()).unsqueeze(0)  # [1, 24, win]
        aw = torch.einsum("hd,bhsd->bhs", q[m].float(), kw.float()) * (128 ** -0.5) + pb
        comb = torch.cat([aw, sinks[m].float().view(1, 24, 1)], dim=-1)
        probs = F.softmax(comb, dim=-1)[..., :-1]
        ao = torch.einsum("bhs,bhsd->bhd", probs, vw.float()).to(torch.bfloat16).reshape(3072)
        ref_out[m] = (ao.float() * torch.sigmoid(o_gate[m].float())).to(torch.bfloat16)

    tri_out = inkling2_verify_attn_gqa_splitkv_triton(
        q, k_ring, v_ring, k_new, v_new, rel_s, rel_p, sinks,
        torch.tensor([start_pos], device=dev, dtype=torch.long),
        128 ** -0.5, is_sliding=True, o_gate=o_gate, sliding_window=1024, rel_extent=1024, num_splits=8,
    )
    assert float((ref_out.float() - tri_out.float()).abs().max().item()) < 2e-2

    # Verify exact partial rollback commit (`n_acc = 3` commits ONLY 1022, 1023, 1024->slot0, leaves slot1/slot2 untouched!)
    k_ring_before = k_ring.clone()
    sp_gpu = torch.tensor([start_pos], device=dev, dtype=torch.long)
    ws_gpu = torch.tensor([0], device=dev, dtype=torch.int32)
    na_gpu = torch.tensor([3], device=dev, dtype=torch.int32)
    commit_kv_slots_ptr_triton(k_new, v_new, k_ring, v_ring, None, None, None, sp_gpu, ws_gpu, na_gpu, is_sliding=True, sliding_window=1024)
    assert torch.equal(k_ring[0, :, 1022, :], k_new[0])
    assert torch.equal(k_ring[0, :, 1023, :], k_new[1])
    assert torch.equal(k_ring[0, :, 0, :], k_new[2])
    assert torch.equal(k_ring[0, :, 1, :], k_ring_before[0, :, 1, :])  # Rejected m=3 MUST NOT overwrite slot 1!
    assert torch.equal(k_ring[0, :, 2, :], k_ring_before[0, :, 2, :])  # Rejected m=4 MUST NOT overwrite slot 2!

    # Verify 4-conv single-launch commit at n_acc = 3 copies exact [3:7] window
    kh = torch.randn(1024, 9, device=dev, dtype=torch.bfloat16)
    vh = torch.randn(1024, 9, device=dev, dtype=torch.bfloat16)
    c2h = torch.randn(2304, 9, device=dev, dtype=torch.bfloat16)
    c3h = torch.randn(2304, 9, device=dev, dtype=torch.bfloat16)
    kst = torch.zeros(1, 1024, 4, device=dev, dtype=torch.bfloat16)
    vst = torch.zeros(1, 1024, 4, device=dev, dtype=torch.bfloat16)
    c2st = torch.zeros(1, 2304, 4, device=dev, dtype=torch.bfloat16)
    c3st = torch.zeros(1, 2304, 4, device=dev, dtype=torch.bfloat16)
    commit_4convs_ptr_triton(kh, kst, vh, vst, c2h, c2st, c3h, c3st, na_gpu)
    assert torch.equal(kst[0], kh[:, 3:7])
    assert torch.equal(vst[0], vh[:, 3:7])
    assert torch.equal(c2st[0], c2h[:, 3:7])
    assert torch.equal(c3st[0], c3h[:, 3:7])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm GPU required for HIP v6 kernel tests")
def test_hip_rdna4_v6_fused_kernels_parity():
    """Verifies exact numerical parity for all native RDNA4 HIP v6 T=1 & T=5 fused kernels."""
    from prime_quant.hip_rdna4 import get_hip_rdna4_ext

    ext = get_hip_rdna4_ext()
    if ext is None:
        pytest.skip("Native ROCm HIP extension not available")

    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    if pipe_dir not in sys.path:
        sys.path.insert(0, pipe_dir)
    from inkling2_kernels import message_gate_qkv_batched_triton, router_gemv_topk_triton, short_conv1d_res_add_fp32_triton
    from inkling2_verify_kernels import message_gate_verify_triton, short_conv1d_res_add_verify_triton

    torch.manual_seed(2026)
    dev = "cuda"

    # 1. T=1 fused QKV3 + K + V vs separate HIP calls (bit-exact!)
    H, rq, rkv = 2304, 6528, 1024
    ng = H // 32
    xq = torch.randn(H, device=dev, dtype=torch.bfloat16)
    xk = torch.randn(H, device=dev, dtype=torch.bfloat16)
    xv = torch.randn(H, device=dev, dtype=torch.bfloat16)
    qpq = torch.randint(0, 256, (rq, ng * 16), device=dev, dtype=torch.uint8)
    dfq = torch.randn(rq, ng, device=dev, dtype=torch.float16) * 0.02
    qpk = torch.randint(0, 256, (rkv, ng * 16), device=dev, dtype=torch.uint8)
    dfk = torch.randn(rkv, ng, device=dev, dtype=torch.float16) * 0.02
    qpv = torch.randint(0, 256, (rkv, ng * 16), device=dev, dtype=torch.uint8)
    dfv = torch.randn(rkv, ng, device=dev, dtype=torch.float16) * 0.02

    oq, ok, ov = ext.gemv_p4_qkv3_kv_fused_t1_hip(xq, xk, xv, qpq, dfq, qpk, dfk, qpv, dfv)
    oq_ref = ext.gemv_t1_hip(xq, qpq, dfq, None, True, 0.0, False, True)
    ok_ref, ov_ref = ext.gemv_p4_kv_batched_t1_hip(xk, xv, qpk, dfk, qpv, dfv)
    assert float((oq.float() - oq_ref.float()).abs().max().item()) == 0.0
    assert float((ok.float() - ok_ref.float()).abs().max().item()) == 0.0
    assert float((ov.float() - ov_ref.float()).abs().max().item()) == 0.0

    # 2. T=1 O_proj + ShortConv (both FP32 and BF16 conv_st!) + residual/bs_slot
    C_o = 3072
    xo = torch.randn(C_o, device=dev, dtype=torch.bfloat16)
    qpo = torch.randint(0, 256, (H, (C_o // 32) * 16), device=dev, dtype=torch.uint8)
    dfo = torch.randn(H, C_o // 32, device=dev, dtype=torch.float16) * 0.02
    cw = torch.randn(H, 4, device=dev, dtype=torch.float32) * 0.2
    bres = torch.randn(1, 1, H, device=dev, dtype=torch.bfloat16)
    for st_dt in (torch.float32, torch.bfloat16):
        cst1 = torch.randn(1, H, 4, device=dev, dtype=st_dt)
        cst2 = cst1.clone()
        bs1 = torch.zeros(H, device=dev, dtype=torch.bfloat16)
        bs2 = torch.zeros(H, device=dev, dtype=torch.bfloat16)
        r_hip = ext.o_proj_conv_res_t1_hip(xo, qpo, dfo, cst1, cw, bres, bs1)
        o_ref = ext.gemv_t1_hip(xo, qpo, dfo, None, True, 0.0, False, True)
        r_ref = short_conv1d_res_add_fp32_triton(o_ref, cst2, cw, block_residual=bres, bs_dst_slot=bs2)
        assert float((r_hip - r_ref).abs().max().item()) < 1e-4
        assert torch.equal(bs1, bs2)
        assert float((cst1.float() - cst2.float()).abs().max().item()) < 1e-4

    # 3. T=1 Router-fused Q8 + W32 gate_up (ng=72) + R=2 down (ng=36) P2 MoE parity
    E, I = 16, 1152
    w_gate = torch.randn(128, H, device=dev, dtype=torch.bfloat16) * 0.05
    b_gate = torch.randn(128, device=dev, dtype=torch.float32) * 0.01
    tw, ti, xq_r, xs_r = router_gemv_topk_triton(xq, w_gate, b_gate, 8, 1.0, return_q8=True)
    ti = ti % E
    gu_q = torch.randint(0, 256, (E, 2 * I, (H // 32) * 8), device=dev, dtype=torch.uint8)
    gu_d = torch.randn(E, 2 * I, H // 32, device=dev, dtype=torch.float16) * 0.01
    dn_q = torch.randint(0, 256, (E, H, (I // 32) * 8), device=dev, dtype=torch.uint8)
    dn_d = torch.randn(E, H, I // 32, device=dev, dtype=torch.float16) * 0.01
    res32 = torch.randn(1, 1, H, device=dev, dtype=torch.float32)
    c3a = torch.randn(1, H, 4, device=dev, dtype=torch.float32)
    c3b = c3a.clone()
    out_preq = ext.moe_gu_dn_fused_t1_sd4_preq_hip(xq_r, xs_r, gu_q, gu_d, dn_q, dn_d, ti, tw, c3a, cw, res32, I, 4.0, 25.0, False, False)
    out_raw = ext.moe_gu_dn_fused_t1_sd4_hip(xq, gu_q, gu_d, dn_q, dn_d, ti, tw, c3b, cw, res32, I, 4.0, 25.0, False, False)
    assert float(F.cosine_similarity(out_preq.float().view(1, -1), out_raw.float().view(1, -1)).item()) > 0.9999

    # 4. B=1 batched Triton MessageGate (fixed for MLP B=1!) & T=5 HIP 1-pass MessageGate
    R_mg = 64
    wdn1 = torch.randn(1, R_mg, 2 * H, device=dev, dtype=torch.bfloat16) * 0.05
    wfg1 = torch.randn(1, H, R_mg, device=dev, dtype=torch.bfloat16) * 0.05
    wmg1 = torch.randn(1, H, R_mg, device=dev, dtype=torch.bfloat16) * 0.05
    lnw = torch.ones(H, device=dev, dtype=torch.float32)
    h1 = torch.randn(1, H, device=dev, dtype=torch.float32)
    m1 = torch.randn(1, H, device=dev, dtype=torch.float32)
    y_mg1 = message_gate_qkv_batched_triton(h1, m1, wdn1, wfg1, wmg1, lnw, 1e-6, 1e-6, shared_h=True, shared_ln_w=True)
    assert y_mg1.shape == (1, H) and torch.isfinite(y_mg1).all()

    h5 = torch.randn(5, H, device=dev, dtype=torch.float32)
    m5 = torch.randn(1, 5, H, device=dev, dtype=torch.float32)
    mg_hip = ext.msg_gate_hip(h5, m5, wdn1, wfg1, wmg1, lnw, 1e-6, 1e-6, True, True, 5)
    mg_tri = message_gate_verify_triton(h5, m5, wdn1, wfg1, wmg1, lnw, 1e-6, 1e-6, shared_h=True, shared_ln_w=True)
    assert float(F.cosine_similarity(mg_hip.float().reshape(1, -1), mg_tri.float().reshape(1, -1)).item()) > 0.9999

    # 5. T=5 fused QKV3+KV and fused O_proj+ShortConv vs separate calls
    xq5 = torch.randn(5, H, device=dev, dtype=torch.bfloat16)
    xk5 = torch.randn(5, H, device=dev, dtype=torch.bfloat16)
    xv5 = torch.randn(5, H, device=dev, dtype=torch.bfloat16)
    oq5, ok5, ov5 = ext.gemm_p4_qkv3_kv_fused_t5_sd4(xq5, xk5, xv5, qpq, dfq, qpk, dfk, qpv, dfv)
    oq5_ref = ext.gemm_p4_t5_sd4(xq5, qpq, dfq, None, 0.0, False)
    ok5_ref, ov5_ref = ext.gemm_p4_kv_batched_t5_sd4(xk5, xv5, qpk, dfk, qpv, dfv)
    assert torch.equal(oq5, oq5_ref) and torch.equal(ok5, ok5_ref) and torch.equal(ov5, ov5_ref)

    xo5 = torch.randn(5, C_o, device=dev, dtype=torch.bfloat16)
    bres5 = torch.randn(5, H, device=dev, dtype=torch.bfloat16)
    cst5 = torch.randn(1, H, 4, device=dev, dtype=torch.float32)
    ch1 = torch.empty(H, 9, device=dev, dtype=torch.bfloat16)
    ch2 = torch.empty(H, 9, device=dev, dtype=torch.bfloat16)
    bs5_1 = torch.zeros(5, 12, H, device=dev, dtype=torch.bfloat16)
    bs5_2 = torch.zeros(5, 12, H, device=dev, dtype=torch.bfloat16)
    r5_hip = ext.o_proj_conv_res_t5_sd4(xo5, qpo, dfo, cst5, ch1, cw, bres5, bs5_1, 3)
    o5_ref = ext.gemm_p4_t5_sd4(xo5, qpo, dfo, None, 0.0, False)
    r5_ref = short_conv1d_res_add_verify_triton(o5_ref, cst5, ch2, cw, block_residual=bres5, bs_dst_buf=bs5_2, s_dst=3)
    assert float((r5_hip - r5_ref).abs().max().item()) < 1e-4
    assert torch.equal(ch1, ch2) and torch.equal(bs5_1, bs5_2)


def test_c99_simd_q8_g32_parity():
    """Compiles kernels/prime_simd_cpu.h (AVX-512BW/AVX2/F16C) and verifies Q8_G32 P2 & P4 parity vs FP32 ref."""
    import shutil
    import subprocess
    import tempfile

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available")
    c_src = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "prime_simd_cpu.h"

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = ((int32_t)((x >> 23) & 0xFFu)) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

int main(void) {
    const int R = 29, C = 512, NG = C / 32;
    uint8_t* qp2 = (uint8_t*)malloc((size_t)R * NG * 8);
    uint8_t* qp4 = (uint8_t*)malloc((size_t)R * NG * 16);
    uint16_t* df = (uint16_t*)malloc((size_t)R * NG * 2);
    float* x = (float*)malloc((size_t)C * 4);
    float* y2_ref = (float*)malloc((size_t)R * 4);
    float* y2_q8  = (float*)malloc((size_t)R * 4);
    float* y4_ref = (float*)malloc((size_t)R * 4);
    float* y4_q8  = (float*)malloc((size_t)R * 4);
    uint32_t st = 1234567u;
    for (int i = 0; i < R * NG * 8; ++i) { st = st * 1664525u + 1013904223u; qp2[i] = (uint8_t)(st >> 24); }
    for (int i = 0; i < R * NG * 16; ++i) { st = st * 1664525u + 1013904223u; qp4[i] = (uint8_t)(st >> 24); }
    for (int i = 0; i < R * NG; ++i) { st = st * 1664525u + 1013904223u; df[i] = f32_to_f16((((int)(st >> 16) % 2001) - 1000) * 1e-4f); }
    for (int i = 0; i < C; ++i) { st = st * 1664525u + 1013904223u; x[i] = (((int)(st >> 16) % 2001) - 1000) * 1e-3f; }

    pq_q8_g32_t xq;
    xq.xp2     = (int8_t*)aligned_alloc(64, (size_t)C);
    xq.xp4     = (int8_t*)aligned_alloc(64, (size_t)C);
    xq.x_sc    = (float*)aligned_alloc(64, (size_t)NG * sizeof(float));
    xq.x_sum23 = (int32_t*)aligned_alloc(64, (size_t)NG * sizeof(int32_t));
    pq_quant_x_q8_g32(x, (uint32_t)C, &xq);
    for (int r = 0; r < R; ++r) {
        y2_ref[r] = pq_dot_p2_g32_f32(qp2 + (size_t)r * (C >> 2), df + (size_t)r * NG, x, (uint32_t)C);
        y4_ref[r] = pq_dot_p4_g32_f32(qp4 + (size_t)r * (C >> 1), df + (size_t)r * NG, x, (uint32_t)C);
    }
    pq_gemv_p2_g32_q8(qp2, df, &xq, y2_q8, (uint32_t)R);
    pq_gemv_p4_g32_q8(qp4, df, &xq, y4_q8, (uint32_t)R);

    double e2 = 0, n2 = 0, e4 = 0, n4 = 0;
    for (int r = 0; r < R; ++r) {
        double d2 = y2_ref[r] - y2_q8[r]; e2 += d2 * d2; n2 += (double)y2_ref[r] * y2_ref[r];
        double d4 = y4_ref[r] - y4_q8[r]; e4 += d4 * d4; n4 += (double)y4_ref[r] * y4_ref[r];
    }
    double r2 = sqrt(e2 / (n2 + 1e-12)), r4 = sqrt(e4 / (n4 + 1e-12));
    printf("P2_REL=%.6f P4_REL=%.6f\n", r2, r4);
    free(qp2); free(qp4); free(df); free(x); free(y2_ref); free(y2_q8); free(y4_ref); free(y4_q8);
    free(xq.xp2); free(xq.xp4); free(xq.x_sc); free(xq.x_sum23);
    return (r2 < 0.01 && r4 < 0.01) ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "test_simd.c")
        bin_p = os.path.join(td, "test_simd")
        with open(src_p, "w") as f:
            f.write(c_src)
        inc = os.path.join(REPO_ROOT, "kernels")
        subprocess.run([gcc, "-O3", "-march=native", f"-I{inc}", src_p, "-lm", "-o", bin_p], check=True)
        res = subprocess.run([bin_p], capture_output=True, text=True, check=True)
        assert "P2_REL=" in res.stdout and "P4_REL=" in res.stdout


def test_all_pipelines_compile_cleanly():
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    for fname in (
        "quantize_wan22_full_p4.py",
        "quantize_llama3_p2_primal.py",
        "quantize_sdxl_q2_p4_primal.py",
        "quantize_inkling2_p2.py",
        "inkling2_kernels.py",
        "inkling2_verify_kernels.py",
        "speculative_inkling2.py",
        "vault_inkling_cache.py",
        "chat_inkling2_p2.py",
        "prime_quant_server.py",
        "train_tinystories_10m_scratch.py",
    ):
        py_compile.compile(os.path.join(pipe_dir, fname), doraise=True)
    py_compile.compile(os.path.join(REPO_ROOT, "prime_quant", "hip_rdna4.py"), doraise=True)


def test_inkling2_tool_call_parser_and_openai_normalization():
    import json as _json
    import sys as _sys

    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    if pipe_dir not in _sys.path:
        _sys.path.insert(0, pipe_dir)

    from chat_inkling2_p2 import parse_inkling_response
    from prime_quant_server import ChatMessage, _normalize_messages

    # 1. Thinking + text + multiple native tool calls
    raw = (
        "<|content_thinking|>Need to inspect hostname and date."
        "<|content_text|>Checking now."
        '<|content_invoke_tool_json|>{"name": "read_file", "args": {"path": "/etc/hostname"}}'
        '<|content_invoke_tool_json|>{"name": "run_cmd", "arguments": {"cmd": "date"}}'
        "<|end_message|>"
    )
    thinking, answer, tool_calls = parse_inkling_response(raw)
    assert thinking == "Need to inspect hostname and date."
    assert answer == "Checking now."
    assert len(tool_calls) == 2
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "read_file"
    assert _json.loads(tool_calls[0]["function"]["arguments"]) == {"path": "/etc/hostname"}
    assert tool_calls[1]["function"]["name"] == "run_cmd"
    assert _json.loads(tool_calls[1]["function"]["arguments"]) == {"cmd": "date"}

    # 2. Malformed tool JSON does not crash and plain text passes through
    t2, a2, tc2 = parse_inkling_response("<|content_invoke_tool_json|>{bad json")
    assert tc2 == [] and t2 == ""
    t3, a3, tc3 = parse_inkling_response("plain answer")
    assert (t3, a3, tc3) == ("", "plain answer", [])

    # 3. OpenAI message normalization for coding agents (developer, assistant tool_calls, tool reply)
    msgs = [
        ChatMessage(role="developer", content=[{"type": "text", "text": "Be concise."}]),
        ChatMessage(role="user", content="Read /etc/hostname"),
        ChatMessage(
            role="assistant",
            content=None,
            reasoning_content="Calling read_file",
            tool_calls=[
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "/etc/hostname"}'},
                }
            ],
        ),
        ChatMessage(role="tool", tool_call_id="call_abc", name="read_file", content="precision-7920"),
    ]
    norm = _normalize_messages(msgs)
    assert norm[0] == {"role": "system", "content": "Be concise."}
    assert norm[2]["role"] == "assistant"
    assert norm[2]["reasoning_content"] == "Calling read_file"
    # Inkling's chat_template.jinja requires dict arguments (not raw JSON string)
    assert norm[2]["tool_calls"][0]["function"]["arguments"] == {"path": "/etc/hostname"}
    assert norm[3] == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "name": "read_file",
        "content": "precision-7920",
    }

