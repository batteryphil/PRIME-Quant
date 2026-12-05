import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_quant.hip_quant import quantize_pack_prime_fast
from prime_quant.hip_rdna4 import get_hip_rdna4_ext


_QUANT_CACHE = {}


def _get_quantized_weight(rows: int, cols: int):
    key = (rows, cols)
    if key not in _QUANT_CACHE:
        torch.manual_seed(42 + rows)
        w = torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 0.04
        qp, df, _, _ = quantize_pack_prime_fast(w, cols, fmt="p2_0", group_size=32, device="cuda")
        _QUANT_CACHE[key] = (qp.cuda(), df.cuda())
    return _QUANT_CACHE[key]


def _reference_unfused(ext, x_bf16, qp, df, conv_st, conv_w, bres, bs_dst):
    H = qp.shape[0]
    y = ext.gemv_t1_hip(x_bf16.view(-1), qp, df, None, False, 0.0, False, False)
    x_f = y.float()
    st_ref = conv_st.clone()
    st_f = st_ref.float()
    s0, s1, s2 = st_f[:, 1].clone(), st_f[:, 2].clone(), st_f[:, 3].clone()
    st_new = torch.stack([s0, s1, s2, x_f], dim=1)
    if conv_st.dtype == torch.bfloat16:
        st_ref.copy_(st_new.to(torch.bfloat16))
        s0, s1, s2 = st_f[:, 1], st_f[:, 2], st_f[:, 3]
    else:
        st_ref.copy_(st_new)
    dot_c = s0 * conv_w[:, 0] + s1 * conv_w[:, 1] + s2 * conv_w[:, 2] + x_f * conv_w[:, 3]
    conv_out = ((dot_c + x_f) * (1.0 / math.sqrt(5.0))).to(torch.bfloat16).float()
    if bs_dst is not None and bres is not None:
        bs_dst_ref = bres.to(torch.bfloat16)
    else:
        bs_dst_ref = None
        if bres is not None:
            conv_out = conv_out + bres.float().view(H)
    return conv_out.view(1, 1, H), st_ref, bs_dst_ref


@pytest.mark.parametrize("shape", [(2304, 3072), (1024, 1536)])
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bres_mode", ["none", "fp32", "bf16", "write_bs_bf16", "write_bs_fp32"])
def test_o_proj_conv_res_t1_p2_hip_parity(shape, conv_dtype, bres_mode):
    ext = get_hip_rdna4_ext()
    assert ext is not None
    rows, cols = shape
    qp, df = _get_quantized_weight(rows, cols)

    torch.manual_seed(7)
    x_bf16 = torch.randn(1, 1, cols, device="cuda", dtype=torch.bfloat16) * 0.3
    conv_st0 = (torch.randn(rows, 4, device="cuda", dtype=torch.float32) * 0.2).to(conv_dtype)
    conv_w = torch.randn(rows, 4, device="cuda", dtype=torch.float32) * 0.2

    bres = None
    bs_dst = None
    if bres_mode == "fp32":
        bres = torch.randn(1, 1, rows, device="cuda", dtype=torch.float32)
    elif bres_mode == "bf16":
        bres = torch.randn(1, 1, rows, device="cuda", dtype=torch.bfloat16)
    elif bres_mode == "write_bs_bf16":
        bres = torch.randn(rows, device="cuda", dtype=torch.bfloat16)
        bs_dst = torch.empty(rows, device="cuda", dtype=torch.bfloat16)
    elif bres_mode == "write_bs_fp32":
        bres = torch.randn(rows, device="cuda", dtype=torch.float32)
        bs_dst = torch.empty(rows, device="cuda", dtype=torch.bfloat16)

    out_ref, st_ref, bs_ref = _reference_unfused(ext, x_bf16, qp, df, conv_st0, conv_w, bres, bs_dst)

    conv_st_hip = conv_st0.clone()
    bs_dst_hip = torch.empty_like(bs_dst) if bs_dst is not None else None
    out_hip = ext.o_proj_conv_res_t1_p2_hip(x_bf16, qp, df, conv_st_hip, conv_w, bres, bs_dst_hip)

    max_err = (out_hip - out_ref).abs().max().item()
    st_err = (conv_st_hip.float() - st_ref.float()).abs().max().item()
    assert max_err < 2e-2, f"Output mismatch shape={shape} conv={conv_dtype} bres={bres_mode}: {max_err}"
    assert st_err < 1e-2, f"Conv state mismatch shape={shape} conv={conv_dtype}: {st_err}"
    if bs_ref is not None:
        assert torch.equal(bs_dst_hip, bs_ref), "bs_dst_slot must match block_residual.to(bf16) bit-exact"


def test_o_proj_conv_res_t1_p2_hip_wg8_branch():
    ext = get_hip_rdna4_ext()
    assert ext is not None
    rows, cols = 512, 1280  # ng = 40 -> (ng & 15) != 0 -> exercises W_G=8
    qp, df = _get_quantized_weight(rows, cols)
    torch.manual_seed(9)
    x_bf16 = torch.randn(cols, device="cuda", dtype=torch.bfloat16) * 0.3
    conv_st0 = torch.randn(rows, 4, device="cuda", dtype=torch.float32) * 0.2
    conv_w = torch.randn(rows, 4, device="cuda", dtype=torch.float32) * 0.2
    bres = torch.randn(rows, device="cuda", dtype=torch.bfloat16)

    out_ref, st_ref, _ = _reference_unfused(ext, x_bf16, qp, df, conv_st0, conv_w, bres, None)
    conv_st_hip = conv_st0.clone()
    out_hip = ext.o_proj_conv_res_t1_p2_hip(x_bf16, qp, df, conv_st_hip, conv_w, bres, None)
    assert (out_hip - out_ref).abs().max().item() < 2e-2
    assert (conv_st_hip - st_ref).abs().max().item() < 1e-2
