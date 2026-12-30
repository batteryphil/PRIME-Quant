# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Parity & Integration Tests for Native ROCm HIP Quantization Accelerator (`prime_quant/hip_quant.py`)."""

from __future__ import annotations

import os
import py_compile
import sys

import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from prime_quant import (
    PrimeQATLinear,
    gptq_quantize_prime,
    has_hip_quant,
    pack_p2_u8,
    pack_p4_u8,
    pack_q2_g32,
    prepare_gptq_hessian,
    quantize_pack_prime_fast,
    sim_x_int8_group128,
)
from prime_quant.hip_quant import FMT_TO_ID, get_hip_quant_ext


def test_hip_quant_module_compiles():
    py_compile.compile(os.path.join(REPO_ROOT, "prime_quant", "hip_quant.py"), doraise=True)


def test_hip_quant_parity_rtn_pack_diag_gptq_qat_and_int8():
    if not has_hip_quant():
        pytest.skip("Native ROCm HIP quantization accelerator not available on this host")

    ext = get_hip_quant_ext()
    assert ext is not None
    torch.manual_seed(2026)
    dev = "cuda"

    # 1. Exact RTN + direct pack + SNR parity across all formats, group sizes, zero rows, and padded columns
    for fmt, grp, cols_real, pcols in [
        ("p2_0", 32, 256, 256),
        ("p2_0", 32, 241, 256),
        ("p4_0", 32, 256, 256),
        ("p4_0", 32, 243, 256),
        ("p4_0", 64, 256, 256),
        ("p4_0", 64, 230, 256),
        ("q2_0", 32, 256, 256),
        ("q2_0", 32, 241, 256),
    ]:
        w = torch.randn(64, pcols, dtype=torch.float32) * 0.05
        w[0].zero_()
        w[:, cols_real:] = 0.0
        q_cpu, d_cpu, wd_cpu = gptq_quantize_prime(w, cols_real, fmt=fmt, group_size=grp, H_in=None, device="cpu")
        q_gpu, d_gpu, wd_gpu = gptq_quantize_prime(w, cols_real, fmt=fmt, group_size=grp, H_in=None, device=dev)
        assert torch.equal(q_cpu, q_gpu), f"RTN index mismatch for {fmt} G={grp} {cols_real}/{pcols}"
        assert (d_cpu.float() - d_gpu.float()).abs().max().item() < 1e-5
        assert (wd_cpu.float() - wd_gpu.cpu().float()).abs().max().item() < 2e-4

        qp_ref = pack_p2_u8(q_cpu) if fmt == "p2_0" else (pack_q2_g32(q_cpu) if fmt == "q2_0" else pack_p4_u8(q_cpu))
        qp_gpu, dp_gpu, sig_g, err_g = quantize_pack_prime_fast(w, cols_real, fmt=fmt, group_size=grp, device=dev)
        assert torch.equal(qp_ref, qp_gpu)
        assert (d_cpu.float() - dp_gpu.float()).abs().max().item() < 1e-5
        sig_r = float(w[:, :cols_real].pow(2).sum().item())
        err_r = float((w[:, :cols_real] - wd_cpu[:, :cols_real]).pow(2).sum().item())
        assert abs(sig_r - sig_g) / max(sig_r, 1e-12) < 1e-5
        assert abs(err_r - err_g) / max(err_r, 1e-12) < 1e-4

        w_bf16 = w.to(torch.bfloat16)
        qp_b, dp_b, _, _ = quantize_pack_prime_fast(w_bf16, cols_real, fmt=fmt, group_size=grp, device=dev)
        qp_bf, dp_bf, _, _ = quantize_pack_prime_fast(w_bf16.float(), cols_real, fmt=fmt, group_size=grp, device=dev)
        assert torch.equal(qp_b, qp_bf) and torch.equal(dp_b, dp_bf)

    # 2. Verify GPU bit-packers match CPU bit-packers identically
    q_p2 = torch.randint(0, 4, (33, 128), dtype=torch.uint8)
    assert torch.equal(pack_p2_u8(q_p2), pack_p2_u8(q_p2.to(dev)).cpu())
    q_q2 = torch.randint(-2, 2, (33, 128), dtype=torch.int8)
    assert torch.equal(pack_q2_g32(q_q2), pack_q2_g32(q_q2.to(dev)).cpu())
    q_p4 = torch.randint(0, 16, (33, 128), dtype=torch.int8)
    assert torch.equal(pack_p4_u8(q_p4), pack_p4_u8(q_p4.to(dev)).cpu())

    # 3. Verify Diagonal-Hessian weighted HIP kernel beats unweighted RTN under weighted metric
    w_e = torch.randn(4, 32, 128, dtype=torch.float32) * 0.05
    h_e = torch.linspace(0.05, 25.0, 128).unsqueeze(0).expand(4, 128).contiguous()
    _, _, wd_unw = ext.prime_rtn_quant_unpacked_hip(w_e.reshape(-1, 128).to(dev), 128, FMT_TO_ID["p2_0"], 32, True, False, None, 1)
    _, _, wd_w = ext.prime_rtn_quant_unpacked_hip(w_e.reshape(-1, 128).to(dev), 128, FMT_TO_ID["p2_0"], 32, True, False, h_e.to(dev), 32)
    h_full = h_e.unsqueeze(1).expand(4, 32, 128).reshape(-1, 128).to(dev)
    w_flat = w_e.reshape(-1, 128).to(dev)
    assert ((w_flat - wd_w).pow(2) * h_full).sum().item() < ((w_flat - wd_unw).pow(2) * h_full).sum().item()

    # 4. Verify Schur-Metric Asymmetric Cholesky-GPTQ HIP sweep & precomputed Hessian cache match CPU reference
    for fmt, grp, cols_real, pcols in [
        ("p2_0", 32, 128, 128),
        ("p2_0", 32, 117, 128),
        ("p4_0", 32, 128, 128),
        ("p4_0", 64, 128, 128),
        ("p4_0", 64, 115, 128),
        ("q2_0", 32, 128, 128),
    ]:
        w = torch.randn(48, pcols, dtype=torch.float32) * 0.05
        w[:, cols_real:] = 0.0
        x = torch.randn(192, cols_real, dtype=torch.float32)
        H = (x.T @ x) / 192.0
        x_t = x + 0.1 * torch.randn_like(x)
        G_ts = (x_t.T @ x) / 192.0
        _, _, w_cpu = gptq_quantize_prime(w, cols_real, fmt=fmt, group_size=grp, H_in=H, G_ts=G_ts, alpha_asym=0.55, device="cpu")
        prep = prepare_gptq_hessian(H.to(dev), cols_real, pcols, group_size=grp, device=dev)
        _, _, w_gpu = gptq_quantize_prime(
            w, cols_real, fmt=fmt, group_size=grp, H_in=H.to(dev), G_ts=G_ts.to(dev), alpha_asym=0.55, device=dev, precomputed_hessian=prep
        )
        err_c = (((w[:, :cols_real] - w_cpu[:, :cols_real]) @ H) * (w[:, :cols_real] - w_cpu[:, :cols_real])).sum().item()
        err_g = (((w[:, :cols_real] - w_gpu.cpu()[:, :cols_real]) @ H) * (w[:, :cols_real] - w_gpu.cpu()[:, :cols_real])).sum().item()
        assert abs(err_c - err_g) / max(err_c, 1e-12) < 5e-3, f"GPTQ parity drift for {fmt} G={grp}: {err_c} vs {err_g}"

    # 5. Verify fused QAT-STE (including live STE gradient flow!) and Group-128 INT8 sim match CPU reference
    for fmt, grp in [("p2_0", 32), ("p4_0", 32), ("p4_0", 64), ("q2_0", 32)]:
        qat_cpu = PrimeQATLinear(128, 64, fmt=fmt, group_size=grp)
        qat_gpu = PrimeQATLinear(128, 64, fmt=fmt, group_size=grp).to(dev)
        with torch.no_grad():
            qat_gpu.weight.copy_(qat_cpu.weight.to(dev))
        wq_c = qat_cpu._quant_ste(qat_cpu.weight)
        wq_g = qat_gpu._quant_ste(qat_gpu.weight)
        assert wq_g.requires_grad, f"QAT-STE lost gradient graph for {fmt} G={grp}"
        assert (wq_c.detach() - wq_g.detach().cpu()).abs().max().item() < 1e-5, f"QAT-STE parity drift for {fmt} G={grp}"

    x_act = torch.randn(16, 256, dtype=torch.float32) * 3.0
    x_act[0].zero_()
    assert (sim_x_int8_group128(x_act) - sim_x_int8_group128(x_act.to(dev)).cpu()).abs().max().item() < 1e-5
