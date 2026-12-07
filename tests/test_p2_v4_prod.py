import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_quant import (
    PrimeLiveMoEExperts,
    PrimeLiveModule,
    apply_block_ortho,
    block_gptq_p2_v4,
    build_hadamard_f64,
    load_prime_safetensors,
    prepare_p2_v4_block_gptq,
    quantize_p2_v4_weighted,
    quantize_pack_prime_fast,
    save_prime_safetensors,
)
from prime_quant.hip_rdna4 import get_hip_rdna4_ext
from prime_quant.live_runtime import _unpack_packed_2d_fast


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _quant_x_q8_ref(x: torch.Tensor, g: int = 32):
    xf = x.float().view(-1, g)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sc = (amax / 127.0).clamp(min=1e-8).to(torch.float16)
    xq = torch.clamp(torch.round(xf / sc.float()), -127.0, 127.0).to(torch.int8)
    return xq.view(x.shape), sc.view(*x.shape[:-1], -1)


def test_p2_v4_quantizer_snr_rocm_chunk_and_gate():
    torch.manual_seed(11)
    w = torch.randn(4096, 2304, device="cuda", dtype=torch.float32) * 0.04
    qp, df, w_deq = quantize_p2_v4_weighted(w, h_diag=None, group_size=32, device="cuda")
    assert qp.shape == (4096, 2304 // 4) and qp.dtype == torch.uint8
    assert df.shape == (4096, 2304 // 32) and df.dtype == torch.float16
    assert (qp.long().sum(dim=1) > 0).all(), "ROCm M>=524288 zero-row bug detected!"
    snr = 10.0 * math.log10(float(w.pow(2).sum().item()) / float((w - w_deq).pow(2).sum().item()))
    assert snr >= 10.0, f"Unexpectedly low Gaussian P2_V4 SNR: {snr:.2f} dB"

    # Weighted + pathological spike gate check + double-quant
    w_small = w[:256]
    h_spike = torch.ones(2304, device="cuda", dtype=torch.float32)
    h_spike[:32] = 1e6
    _, _, w_w = quantize_p2_v4_weighted(w_small, h_diag=h_spike, max_frob_ratio=1.35, device="cuda")
    _, _, w_u = quantize_p2_v4_weighted(w_small, h_diag=None, device="cuda")
    ratio = torch.sqrt((w_small - w_w).pow(2).sum(dim=1) / (w_small - w_u).pow(2).sum(dim=1).clamp(min=1e-12))
    assert float(ratio.max().item()) <= 1.351

    _, df_dq, w_dq = quantize_p2_v4_weighted(w_small, double_quant=True, device="cuda")
    snr_dq = 10.0 * math.log10(float(w_small.pow(2).sum().item()) / float((w_small - w_dq).pow(2).sum().item()))
    assert snr_dq >= 9.9, f"Unexpectedly low P2_V4 double-quant SNR: {snr_dq:.2f} dB"

    # Block-Schur-GPTQ check: must strictly beat unweighted P2_V4 on Hessian output SNR
    x_act = torch.randn(4096, 2304, device="cuda", dtype=torch.float32) * torch.linspace(0.5, 3.0, 2304, device="cuda")
    h_mat = (x_act.t() @ x_act) / 4096.0
    pre = prepare_p2_v4_block_gptq(h_mat, group_size=32, device="cuda")
    qp_g, df_g, wd_g = block_gptq_p2_v4(w_small, pre, group_size=32, max_frob_ratio=1.35, device="cuda")
    assert qp_g.shape == (256, 2304 // 4) and df_g.shape == (256, 2304 // 32)
    snr_g = 10.0 * math.log10(float(w_small.pow(2).sum().item()) / float((w_small - wd_g).pow(2).sum().item()))
    assert snr_g >= 9.5, f"raw SNR={snr_g:.2f}"
    h_sig = float(((w_small @ h_mat) * w_small).sum().item())
    h_err_g = float((((w_small - wd_g) @ h_mat) * (w_small - wd_g)).sum().item())
    h_err_u = float((((w_small - w_u) @ h_mat) * (w_small - w_u)).sum().item())
    assert h_err_g < h_err_u and (10.0 * math.log10(h_sig / h_err_g)) > 10.5


def test_apply_block_ortho_rocm_safe():
    torch.manual_seed(3)
    w = torch.randn(16384, 2304, device="cuda", dtype=torch.bfloat16) * 0.05
    q_blk = build_hadamard_f64(64, device="cuda")
    w_rot = apply_block_ortho(w, q_blk, m_chunk=131072)
    assert w_rot.shape == w.shape and w_rot.dtype == w.dtype
    n0 = float(w.float().norm().item())
    n1 = float(w_rot.float().norm().item())
    assert abs(n1 - n0) / n0 < 1e-3


@pytest.mark.parametrize("fmt", ["p2_0", "p2_v4"])
@pytest.mark.parametrize("shape", [(2304, 2304), (512, 1280)])
def test_gemv_t1_hip_parity(fmt, shape):
    ext = get_hip_rdna4_ext()
    assert ext is not None
    rows, cols = shape
    torch.manual_seed(17 + rows)
    w = torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 0.04
    if fmt == "p2_v4":
        qp, df, _ = quantize_p2_v4_weighted(w, device="cuda")
    else:
        qp, df, _, _ = quantize_pack_prime_fast(w, cols, fmt="p2_0", group_size=32, device="cuda")
        qp, df = qp.cuda(), df.cuda()

    x = torch.randn(cols, device="cuda", dtype=torch.bfloat16) * 0.3
    xq, xs = _quant_x_q8_ref(x)
    xdq = (xq.float().view(-1, 32) * xs.float().unsqueeze(-1)).view(1, cols)
    w_deq = _unpack_packed_2d_fast(qp, df, fmt, rows, cols, 32, torch.float32)
    ref = F.linear(xdq, w_deq).view(-1)

    y_hip = ext.gemv_t1_hip(x, qp, df, None, False, 0.0, False, True, fmt == "p2_v4")
    assert _cos(y_hip, ref) > 0.9995, f"cos={_cos(y_hip, ref):.6f}"

    # Verify live PrimeLiveModule.forward calls HIP cleanly too
    mod = PrimeLiveModule("linear", fmt, (rows, cols), cols, False, qp, df, compute_dtype=torch.bfloat16).cuda()
    y_mod = mod(x.view(1, cols)).view(-1)
    assert _cos(y_mod, ref) > 0.9995


@pytest.mark.parametrize("fmt", ["p2_0", "p2_v4"])
@pytest.mark.parametrize("dims", [(2304, 1152), (1024, 512)])  # Inkling-2 (w32+r2) + generic (sd4)
def test_moe_t1_and_cudagraph_parity(fmt, dims):
    ext = get_hip_rdna4_ext()
    assert ext is not None
    H, I = dims
    E, K = 16, 8
    g_cap, u_cap = 7.0, 7.0
    torch.manual_seed(23 + H)

    w_gu = torch.randn(E * 2 * I, H, device="cuda", dtype=torch.float32) * 0.04
    w_dn = torch.randn(E * H, I, device="cuda", dtype=torch.float32) * 0.04
    if fmt == "p2_v4":
        gu_q, gu_d, _ = quantize_p2_v4_weighted(w_gu, device="cuda")
        dn_q, dn_d, _ = quantize_p2_v4_weighted(w_dn, device="cuda")
    else:
        gu_q, gu_d, _, _ = quantize_pack_prime_fast(w_gu, H, fmt="p2_0", group_size=32, device="cuda")
        dn_q, dn_d, _, _ = quantize_pack_prime_fast(w_dn, I, fmt="p2_0", group_size=32, device="cuda")
    gu_q, gu_d = gu_q.view(E, 2 * I, -1).cuda(), gu_d.view(E, 2 * I, -1).cuda()
    dn_q, dn_d = dn_q.view(E, H, -1).cuda(), dn_d.view(E, H, -1).cuda()

    x = torch.randn(H, device="cuda", dtype=torch.bfloat16) * 0.25
    xq, xs = _quant_x_q8_ref(x)
    e_ids = torch.tensor([0, 2, 5, 7, 9, 11, 13, 15], device="cuda", dtype=torch.int64)
    w_tok = F.softmax(torch.randn(K, device="cuda", dtype=torch.float32), dim=0)
    conv_st0 = torch.randn(H, 4, device="cuda", dtype=torch.float32) * 0.1
    conv_w = torch.randn(H, 4, device="cuda", dtype=torch.float32) * 0.2
    res_fp32 = torch.randn(H, device="cuda", dtype=torch.float32) * 0.2

    # Reference using exact unpacked weights + Q8 act emulation
    xdq = (xq.float().view(-1, 32) * xs.float().unsqueeze(-1)).view(1, H)
    w_gu_k = _unpack_packed_2d_fast(gu_q[e_ids].reshape(K * 2 * I, -1), gu_d[e_ids].reshape(K * 2 * I, -1), fmt, K * 2 * I, H, 32, torch.float32).view(K, 2 * I, H)
    gu_ref = torch.bmm(xdq.expand(K, H).unsqueeze(1), w_gu_k.transpose(1, 2)).squeeze(1)
    vg, vu = gu_ref.chunk(2, dim=-1)
    h_act = (g_cap * torch.tanh(vg / g_cap)) * torch.sigmoid(vg) * (u_cap * torch.tanh(vu / u_cap))
    hq_ref, hs_ref = _quant_x_q8_ref(h_act)
    hdq = (hq_ref.float().view(K, -1, 32) * hs_ref.float().unsqueeze(-1)).view(K, 1, I)
    w_dn_k = _unpack_packed_2d_fast(dn_q[e_ids].reshape(K * H, -1), dn_d[e_ids].reshape(K * H, -1), fmt, K * H, I, 32, torch.float32).view(K, H, I)
    dn_ref = torch.bmm(hdq, w_dn_k.transpose(1, 2)).squeeze(1)
    x_f = (dn_ref * w_tok.unsqueeze(-1)).sum(dim=0)
    s0, s1, s2 = conv_st0[:, 1], conv_st0[:, 2], conv_st0[:, 3]
    dot_c = s0 * conv_w[:, 0] + s1 * conv_w[:, 1] + s2 * conv_w[:, 2] + x_f * conv_w[:, 3]
    y_ref = ((dot_c + x_f) * (1.0 / math.sqrt(5.0)) + res_fp32).view(1, 1, H)

    cst1 = conv_st0.clone()
    y_hip = ext.moe_gu_dn_fused_t1_sd4_hip(
        x, gu_q, gu_d, dn_q, dn_d, e_ids, w_tok, cst1, conv_w, res_fp32,
        I, g_cap, u_cap, False, False, fmt == "p2_v4", fmt == "p2_v4",
    )
    assert _cos(y_hip, y_ref) > 0.9995, f"hip cos={_cos(y_hip, y_ref):.6f}"

    cst2 = conv_st0.clone()
    y_preq = ext.moe_gu_dn_fused_t1_sd4_preq_hip(
        xq, xs, gu_q, gu_d, dn_q, dn_d, e_ids, w_tok, cst2, conv_w, res_fp32,
        I, g_cap, u_cap, False, False, fmt == "p2_v4", fmt == "p2_v4",
    )
    assert _cos(y_preq, y_ref) > 0.9995, f"preq cos={_cos(y_preq, y_ref):.6f}"

    # CUDAGraph capture & replay check for Inkling-2 shape
    if H == 2304:
        cst_g = conv_st0.clone()
        # warmup
        for _ in range(2):
            cst_g.copy_(conv_st0)
            _ = ext.moe_gu_dn_fused_t1_sd4_preq_hip(
                xq, xs, gu_q, gu_d, dn_q, dn_d, e_ids, w_tok, cst_g, conv_w, res_fp32,
                I, g_cap, u_cap, False, False, fmt == "p2_v4", fmt == "p2_v4",
            )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_cap = ext.moe_gu_dn_fused_t1_sd4_preq_hip(
                xq, xs, gu_q, gu_d, dn_q, dn_d, e_ids, w_tok, cst_g, conv_w, res_fp32,
                I, g_cap, u_cap, False, False, fmt == "p2_v4", fmt == "p2_v4",
            )
        cst_g.copy_(conv_st0)
        g.replay()
        out1 = y_cap.clone()
        cst_g.copy_(conv_st0)
        g.replay()
        assert torch.equal(out1, y_cap), "HIP graph replay was non-deterministic!"
        assert _cos(out1, y_ref) > 0.9995


@pytest.mark.parametrize("fmt", ["p2_0", "p2_v4"])
def test_moe_t5_dedup_sd4_parity(fmt):
    ext = get_hip_rdna4_ext()
    assert ext is not None
    M, K, H, I, E = 5, 8, 2304, 1152, 16
    g_cap, u_cap = 7.0, 7.0
    torch.manual_seed(31)

    w_gu = torch.randn(E * 2 * I, H, device="cuda", dtype=torch.float32) * 0.04
    w_dn = torch.randn(E * H, I, device="cuda", dtype=torch.float32) * 0.04
    if fmt == "p2_v4":
        gu_q, gu_d, _ = quantize_p2_v4_weighted(w_gu, device="cuda")
        dn_q, dn_d, _ = quantize_p2_v4_weighted(w_dn, device="cuda")
    else:
        gu_q, gu_d, _, _ = quantize_pack_prime_fast(w_gu, H, fmt="p2_0", group_size=32, device="cuda")
        dn_q, dn_d, _, _ = quantize_pack_prime_fast(w_dn, I, fmt="p2_0", group_size=32, device="cuda")
    gu_q, gu_d = gu_q.view(E, 2 * I, -1).cuda(), gu_d.view(E, 2 * I, -1).cuda()
    dn_q, dn_d = dn_q.view(E, H, -1).cuda(), dn_d.view(E, H, -1).cuda()

    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.25
    # Overlapping expert IDs across the 5 tokens to test dedup routing!
    e_ids = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 2, 4, 6, 8, 9, 10, 11],
            [1, 2, 3, 8, 12, 13, 14, 15],
            [0, 1, 5, 9, 12, 13, 14, 15],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        device="cuda",
        dtype=torch.int64,
    )

    out_hip = ext.moe_t5_dedup_sd4(
        x, gu_q, gu_d, dn_q, dn_d, e_ids, I, g_cap, u_cap, False, False, fmt == "p2_v4", fmt == "p2_v4"
    )
    assert out_hip.shape == (M, K, H) and out_hip.dtype == torch.float32

    xq, xs = _quant_x_q8_ref(x)
    xdq = (xq.float().view(M, -1, 32) * xs.float().unsqueeze(-1)).view(M, H)
    out_ref = torch.empty((M, K, H), device="cuda", dtype=torch.float32)
    for m in range(M):
        ek = e_ids[m]
        w_gu_k = _unpack_packed_2d_fast(gu_q[ek].reshape(K * 2 * I, -1), gu_d[ek].reshape(K * 2 * I, -1), fmt, K * 2 * I, H, 32, torch.float32).view(K, 2 * I, H)
        gu_m = torch.bmm(xdq[m : m + 1].expand(K, H).unsqueeze(1), w_gu_k.transpose(1, 2)).squeeze(1)
        vg, vu = gu_m.chunk(2, dim=-1)
        h_m = (g_cap * torch.tanh(vg / g_cap)) * torch.sigmoid(vg) * (u_cap * torch.tanh(vu / u_cap))
        hq_m, hs_m = _quant_x_q8_ref(h_m)
        hdq_m = (hq_m.float().view(K, -1, 32) * hs_m.float().unsqueeze(-1)).view(K, 1, I)
        w_dn_k = _unpack_packed_2d_fast(dn_q[ek].reshape(K * H, -1), dn_d[ek].reshape(K * H, -1), fmt, K * H, I, 32, torch.float32).view(K, H, I)
        out_ref[m] = torch.bmm(hdq_m, w_dn_k.transpose(1, 2)).squeeze(1)

    assert _cos(out_hip, out_ref) > 0.9995, f"T5 dedup cos={_cos(out_hip, out_ref):.6f}"


def test_safetensors_roundtrip_p2_v4(tmp_path):
    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = None
            self.experts = None

    m = TinyBlock()
    qp_l, df_l, _ = quantize_p2_v4_weighted(torch.randn(128, 128, device="cuda") * 0.04, device="cuda")
    m.lin = PrimeLiveModule("linear", "p2_v4", (128, 128), 128, False, qp_l, df_l)

    E, H, I = 4, 128, 64
    gu_q, gu_d, _ = quantize_p2_v4_weighted(torch.randn(E * 2 * I, H, device="cuda") * 0.04, device="cuda")
    dn_q, dn_d, _ = quantize_p2_v4_weighted(torch.randn(E * H, I, device="cuda") * 0.04, device="cuda")
    m.experts = PrimeLiveMoEExperts(
        fmt="p2_v4",
        dn_fmt="p2_v4",
        num_experts=E,
        hidden_dim=H,
        intermediate_dim=I,
        gu_q=gu_q.view(E, 2 * I, -1),
        gu_d=gu_d.view(E, 2 * I, -1),
        dn_q=dn_q.view(E, H, -1),
        dn_d=dn_d.view(E, H, -1),
        act_fn=nn.SiLU(),
    )

    out_file = str(tmp_path / "p2_v4_test.safetensors")
    save_prime_safetensors(m, out_file)

    skel = TinyBlock()
    skel.lin = nn.Linear(128, 128, bias=False, device="meta")
    skel.experts = nn.Module()
    skel.experts.act_fn = nn.SiLU()
    stats = load_prime_safetensors(skel, out_file, device="cuda")
    assert stats["modules_2bit"] == 2
    assert skel.lin.fmt == "p2_v4" and torch.equal(skel.lin.q_pack, qp_l) and torch.equal(skel.lin.d_f16, df_l)
    assert skel.experts.fmt == "p2_v4" and skel.experts.dn_fmt == "p2_v4"
    assert torch.equal(skel.experts.gu_q, m.experts.gu_q) and torch.equal(skel.experts.dn_q, m.experts.dn_q)

    # T=1 and T=5 forward through loaded modules
    x1 = torch.randn(1, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    y1 = skel.lin(x1)
    assert y1.shape == (1, 128) and torch.isfinite(y1).all()
    x5 = torch.randn(5, H, device="cuda", dtype=torch.bfloat16) * 0.2
    idx5 = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3], [1, 3]], device="cuda", dtype=torch.int64)
    w5 = torch.full((5, 2), 0.5, device="cuda", dtype=torch.float32)
    ym5 = skel.experts(x5, idx5, w5)
    assert ym5.shape == (5, H) and torch.isfinite(ym5).all()


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
def test_triton_unpack_p2_v4_parity(dt):
    from prime_quant.live_runtime import _get_byte_lut

    torch.manual_seed(77)
    rows, cols = 512, 2304
    qp, df, _ = quantize_p2_v4_weighted(torch.randn(rows, cols, device="cuda") * 0.04, device="cuda")
    w_tri = _unpack_packed_2d_fast(qp, df, "p2_v4", rows, cols, 32, dt)
    lut = _get_byte_lut(qp.device, torch.float32, "p2_v4")
    w_ref = (F.embedding(qp.to(torch.long), lut).view(rows, cols // 32, 32) * df.float().unsqueeze(-1)).to(dt).view(rows, cols)
    tol = 1e-5 if dt == torch.float32 else 1e-2
    assert float((w_tri.float() - w_ref.float()).abs().max().item()) <= tol
