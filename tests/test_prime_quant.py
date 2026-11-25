# Copyright (c) 2026 Philip Bartsch (batteryphil). All Rights Reserved.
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


def test_all_pipelines_compile_cleanly():
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    for fname in (
        "quantize_wan22_full_p4.py",
        "quantize_llama3_p2_primal.py",
        "quantize_sdxl_q2_p4_primal.py",
        "quantize_inkling2_p2.py",
        "inkling2_kernels.py",
        "chat_inkling2_p2.py",
        "train_tinystories_10m_scratch.py",
    ):
        py_compile.compile(os.path.join(pipe_dir, fname), doraise=True)
