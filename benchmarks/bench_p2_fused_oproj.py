import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_quant.hip_quant import quantize_pack_prime_fast
from prime_quant.hip_rdna4 import get_hip_rdna4_ext


def _unfused_step(ext, x_bf16, qp, df, conv_st, conv_w, bres, inv_s5: float):
    y = ext.gemv_t1_hip(x_bf16.view(-1), qp, df, None, False, 0.0, False, False).float()
    s0 = conv_st[:, 1]
    s1 = conv_st[:, 2]
    s2 = conv_st[:, 3]
    conv_st[:, :3].copy_(conv_st[:, 1:].clone())
    conv_st[:, 3].copy_(y)
    dot_c = s0 * conv_w[:, 0] + s1 * conv_w[:, 1] + s2 * conv_w[:, 2] + y * conv_w[:, 3]
    out = ((dot_c + y) * inv_s5).to(torch.bfloat16).float()
    return (out + bres.view(-1)).view(1, 1, -1)


def _bench_shape(ext, rows: int, cols: int, warmup: int = 50, iters: int = 500):
    torch.manual_seed(0)
    w = torch.randn(rows, cols, device="cuda", dtype=torch.float32) * 0.04
    qp, df, _, _ = quantize_pack_prime_fast(w, cols, fmt="p2_0", group_size=32, device="cuda")
    qp, df = qp.cuda(), df.cuda()
    x_bf16 = torch.randn(1, 1, cols, device="cuda", dtype=torch.bfloat16)
    conv_st_u = torch.zeros(rows, 4, device="cuda", dtype=torch.float32)
    conv_st_f = torch.zeros(rows, 4, device="cuda", dtype=torch.float32)
    conv_w = torch.randn(rows, 4, device="cuda", dtype=torch.float32) * 0.2
    bres = torch.randn(1, 1, rows, device="cuda", dtype=torch.bfloat16)
    inv_s5 = 1.0 / math.sqrt(5.0)

    # Warmup
    for _ in range(warmup):
        _unfused_step(ext, x_bf16, qp, df, conv_st_u, conv_w, bres, inv_s5)
        ext.o_proj_conv_res_t1_p2_hip(x_bf16, qp, df, conv_st_f, conv_w, bres, None)
    torch.cuda.synchronize()

    times_unfused = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = _unfused_step(ext, x_bf16, qp, df, conv_st_u, conv_w, bres, inv_s5)
        e.record()
        torch.cuda.synchronize()
        times_unfused.append(s.elapsed_time(e) * 1000.0)

    times_fused = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = ext.o_proj_conv_res_t1_p2_hip(x_bf16, qp, df, conv_st_f, conv_w, bres, None)
        e.record()
        torch.cuda.synchronize()
        times_fused.append(s.elapsed_time(e) * 1000.0)

    # Total bytes touched once in fused pass: qp + df + x + conv_w + conv_st(rw) + bres + out
    n_bytes = (
        qp.numel() * qp.element_size()
        + df.numel() * df.element_size()
        + x_bf16.numel() * x_bf16.element_size()
        + conv_w.numel() * conv_w.element_size()
        + 2 * conv_st_f.numel() * conv_st_f.element_size()
        + bres.numel() * bres.element_size()
        + rows * 4
    )
    med_u = statistics.median(times_unfused)
    mean_u = statistics.mean(times_unfused)
    med_f = statistics.median(times_fused)
    mean_f = statistics.mean(times_fused)
    bw_u = (n_bytes / (med_u * 1e-6)) / 1e9
    bw_f = (n_bytes / (med_f * 1e-6)) / 1e9

    print(f"Shape [{rows}, {cols}] (P2_G32 + ShortConv1d + Residual, 1-token T=1):")
    print(f"  Unfused (gemv_t1 + PyTorch conv/res): med={med_u:7.2f} us | mean={mean_u:7.2f} us | eff_BW={bw_u:6.1f} GB/s")
    print(f"  Fused o_proj_conv_res_t1_p2_hip     : med={med_f:7.2f} us | mean={mean_f:7.2f} us | eff_BW={bw_f:6.1f} GB/s | speedup={med_u/med_f:.2f}x")


def main():
    ext = get_hip_rdna4_ext()
    assert ext is not None
    print("=== PRIME-Quant Fused P2_G32 O_proj + ShortConv1d + Residual RX 9060 XT ===")
    _bench_shape(ext, 2304, 3072)
    _bench_shape(ext, 4096, 4096)


if __name__ == "__main__":
    main()
