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


def test_all_pipelines_compile_cleanly():
    pipe_dir = os.path.join(REPO_ROOT, "pipelines")
    for fname in (
        "quantize_wan22_full_p4.py",
        "quantize_llama3_p2_primal.py",
        "quantize_sdxl_q2_p4_primal.py",
        "train_tinystories_10m_scratch.py",
    ):
        py_compile.compile(os.path.join(pipe_dir, fname), doraise=True)
