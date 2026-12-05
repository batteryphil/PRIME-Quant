import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_quant.hip_quant import quantize_pack_prime_fast
from prime_quant.transforms import build_hadamard_f64, find_greedy_hadamard_alignment


def snr_db(sig_sq: float, err_sq: float) -> float:
    return 10.0 * math.log10(max(sig_sq, 1e-12) / max(err_sq, 1e-12))


def rotate_blocks(w: torch.Tensor, q_f32: torch.Tensor) -> torch.Tensor:
    b = q_f32.shape[0]
    rows, cols = w.shape
    return (w.reshape(rows, cols // b, b) @ q_f32).reshape(rows, cols)


def eval_weight_matrix(name: str, w: torch.Tensor, block_size: int = 64):
    w_gpu = w.cuda().float().contiguous()
    rows, cols = w_gpu.shape

    # 1. Raw P2_G32
    _qp, _df, s0, e0 = quantize_pack_prime_fast(w_gpu, cols, fmt="p2_0", group_size=32, device="cuda")
    db_raw = snr_db(s0, e0)

    # 2. Standard Sylvester Hadamard H_d
    h_d = build_hadamard_f64(block_size, device="cuda").float()
    w_h = rotate_blocks(w_gpu, h_d)
    _qp, _df, s1, e1 = quantize_pack_prime_fast(w_h, cols, fmt="p2_0", group_size=32, device="cuda")
    db_h = snr_db(s1, e1)

    # 3. Random pre-Hadamard sign-flip
    g = torch.Generator(device="cpu").manual_seed(42)
    rs = (torch.randint(0, 2, (block_size,), generator=g) * 2 - 1).to("cuda", dtype=torch.float32)
    q_rand = rs.unsqueeze(1) * h_d
    w_rand = rotate_blocks(w_gpu, q_rand)
    _qp, _df, s2, e2 = quantize_pack_prime_fast(w_rand, cols, fmt="p2_0", group_size=32, device="cuda")
    db_rand = snr_db(s2, e2)

    # 4. Greedy Hadamard Alignment (GHA)
    t0 = time.perf_counter()
    q_gha, _s, _p = find_greedy_hadamard_alignment(w_gpu, block_size=block_size, group_size=32, n_restarts=3, max_sweeps=2)
    torch.cuda.synchronize()
    dt_gha = (time.perf_counter() - t0) * 1000.0
    w_gha = rotate_blocks(w_gpu, q_gha.float())
    _qp, _df, s3, e3 = quantize_pack_prime_fast(w_gha, cols, fmt="p2_0", group_size=32, device="cuda")
    db_gha = snr_db(s3, e3)

    print(f"Matrix [{name}] shape=({rows}, {cols}), H_block={block_size}, fmt=P2_G32:")
    print(f"  Raw P2_G32         : {db_raw:6.2f} dB (err_sq={e0:.3f})")
    print(f"  Sylvester Hadamard : {db_h:6.2f} dB (err_sq={e1:.3f}, delta={db_h - db_raw:+.2f} dB)")
    print(f"  Random Sign Had    : {db_rand:6.2f} dB (err_sq={e2:.3f}, delta={db_rand - db_raw:+.2f} dB)")
    print(f"  GHA (arXiv:2612)   : {db_gha:6.2f} dB (err_sq={e3:.3f}, delta={db_gha - db_raw:+.2f} dB vs Raw, {db_gha - db_h:+.2f} dB vs H_d | search={dt_gha:.1f} ms)")


def main():
    torch.manual_seed(0)
    print("=== PRIME-Quant Greedy Hadamard Alignment (GHA) P2_G32 RX 9060 XT A/B ===")
    # A. Coherent Low-Rank + Spiked O_proj [2304, 3072]: same-sign correlated spikes across Walsh rows
    w_coher = torch.randn(2304, 3072, dtype=torch.float32) * 0.02
    u = torch.randn(2304, 1, dtype=torch.float32)
    for b in range(0, 3072, 64):
        # Coherent channels along positive Sylvester Walsh-4 pattern (constructive interference under plain H_64!)
        w_coher[:, b + 0] += (u[:, 0] * 0.35)
        w_coher[:, b + 1] += (u[:, 0] * 0.35)
        w_coher[:, b + 2] += (u[:, 0] * 0.35)
        w_coher[:, b + 3] += (u[:, 0] * 0.35)
    eval_weight_matrix("Coherent Spiked O_proj [2304, 3072]", w_coher, block_size=64)

    # B. Independent Heavy-Tailed Outlier O_proj [2304, 3072]
    w_outl = torch.randn(2304, 3072, dtype=torch.float32) * 0.02
    for c in range(0, 3072, 32):
        w_outl[:, c + 1] *= 16.0
        w_outl[:, c + 7] *= 9.0
    eval_weight_matrix("Independent Outlier O_proj [2304, 3072]", w_outl, block_size=64)

    # C. Smooth Gaussian MLP matrix [4096, 4096]
    w_gauss = torch.randn(4096, 4096, dtype=torch.float32) * 0.02
    eval_weight_matrix("Smooth Gaussian [4096, 4096]", w_gauss, block_size=64)


if __name__ == "__main__":
    main()
