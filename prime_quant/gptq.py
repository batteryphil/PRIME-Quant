# Copyright (c) 2026 Philip Bartsch (batteryphil).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""
Scale-Invariant Schur-Metric Asymmetric Cholesky-GPTQ (`gptq_quantize_prime`)
=============================================================================
Implements unified Hessian-aware and isotropic multi-ratio quantization across:
  - `p4_0` (`[-127, -101, -80, -62, -46, -33, -21, -10, 0, +10, +21, +33, +46, +62, +80, +101]`, `G=32` or `G=64`)
  - `p2_0` (`[-23, -7, +5, +17]`, `G=32`)
  - `q2_0` (`[-2, -1, 0, +1]`, `G=32`)

Key Algorithmic Properties:
  1. Scale-Invariant Levenberg-Marquardt Hessian Damping + Exact Reverse-Cholesky Identity:
     `U = flip(solve_triangular(cholesky(flip(H + lambda * diag(H), [0,1])), I), [0,1])`,
     satisfying `U^T U = H_damped^{-1}`.
  2. Optional Teacher-Student Asymmetric Cross-Covariance Drift Correction (`G_ts`):
     `W_work = W + alpha_asym * W (G_ts - H) (H + lambda_a D)^{-1}`.
  3. Exact Group Schur-Complement Metric `P_g = (U_gg^T U_gg)^{-1} = U_gg^{-1} U_gg^{-T}`:
     Selects optimal signed `FP16` scale across candidate ratios before the Cholesky column sweep,
     followed by single-matmul `U_gg^{-1}` closed-form Pass-2 scale polish gated strictly by `loss2 < loss1`.
  4. `<260 MB` VRAM 16K-row streaming path for massive vocabulary tables (`[128256, 4096]`, `[256384, 4096]`).
  5. Per-Row Monotonic Hessian (+ optional Frobenius) Safety Gate against optimal multi-ratio RTN (`keep_gptq`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import torch

from .codebooks import P2_LUT_LIST, P2_MIDS_LIST, P4_LUT_LIST, Q2_LUT_LIST, encode_q2_g32_fast
from .hip_quant import FMT_TO_ID, get_hip_quant_ext
from .live_runtime import dequant_p4_i8_fast


@torch.no_grad()
def prepare_gptq_hessian(
    H_in: torch.Tensor,
    cols_real: int,
    pcols: int,
    group_size: int = 32,
    device: str = "cuda",
    lam_gptq: float = 0.025,
) -> Optional[Dict[str, Any]]:
    """
    Precomputes LM-damped `H_pad`, Reverse-Cholesky inverse factor `u_chol`, and per-group
    `u_inv_all` ONCE so callers quantizing multiple chunks or shared-input projections
    (`Q/K/V`, `gate/up`, MoE expert chunks, `lm_head` row chunks) skip redundant `O(C^3)`
    Cholesky + `solve_triangular` work.
    """
    if H_in is None or H_in.shape[0] != cols_real:
        return None
    G = group_size
    n_groups = pcols // G
    H_gpu = H_in.to(device, dtype=torch.float32).clone()
    H_gpu = 0.5 * (H_gpu + H_gpu.t())
    diag_raw = torch.diagonal(H_gpu).clone()
    dead = diag_raw <= 0.0
    pos = diag_raw[~dead]
    h_med = float(pos.median().item()) if pos.numel() > 0 else 1.0
    H_gpu.diagonal().clamp_(min=max(1e-8, 0.02 * h_med))
    d_lm = torch.diagonal(H_gpu).clone()

    if pcols > cols_real:
        H_pad = torch.eye(pcols, device=device, dtype=torch.float32) * h_med
        H_pad[:cols_real, :cols_real] = H_gpu
    else:
        H_pad = H_gpu
    d_lm_pad = torch.diagonal(H_pad).clone()

    use_cpu_chol = (
        str(device).startswith("cuda")
        and getattr(torch.version, "hip", None) is not None
        and pcols >= 2048
        and torch.get_num_threads() >= 8
    )

    l_rev = None
    if use_cpu_chol:
        H_pad_cpu = H_pad.cpu()
        d_lm_cpu = torch.diagonal(H_pad_cpu).clone()
        for attempt in range(4):
            try:
                h_try = H_pad_cpu.clone()
                h_try.diagonal().add_((lam_gptq * (3.0 ** attempt)) * d_lm_cpu)
                l_rev = torch.linalg.cholesky(torch.flip(h_try, [0, 1]))
                del h_try
                break
            except Exception:
                if attempt == 3:
                    return None
        assert l_rev is not None
        u_chol = torch.flip(
            torch.linalg.solve_triangular(l_rev, torch.eye(pcols, dtype=torch.float32), upper=False),
            [0, 1],
        ).to(device=device, non_blocking=False).contiguous()
        del l_rev, d_lm_cpu, H_pad_cpu
    else:
        for attempt in range(4):
            try:
                h_try = H_pad.clone()
                h_try.diagonal().add_((lam_gptq * (3.0 ** attempt)) * d_lm_pad)
                l_rev = torch.linalg.cholesky(torch.flip(h_try, [0, 1]))
                del h_try
                break
            except Exception:
                if attempt == 3:
                    return None
        assert l_rev is not None
        u_chol = torch.flip(
            torch.linalg.solve_triangular(l_rev, torch.eye(pcols, device=device, dtype=torch.float32), upper=False),
            [0, 1],
        ).contiguous()
        del l_rev
    del d_lm_pad

    idx_g = torch.arange(G, device=device)
    g_starts = torch.arange(n_groups, device=device).unsqueeze(1) * G
    u_all = u_chol[g_starts.unsqueeze(2) + idx_g.view(1, G, 1), g_starts.unsqueeze(1) + idx_g.view(1, 1, G)]
    u_inv_all = torch.linalg.solve_triangular(
        u_all, torch.eye(G, device=device, dtype=torch.float32).expand(n_groups, G, G), upper=True
    ).contiguous()
    del u_all
    return {
        "H_gpu": H_gpu,
        "H_pad": H_pad,
        "dead": dead,
        "d_lm": d_lm,
        "u_chol": u_chol,
        "u_inv_all": u_inv_all,
        "cols_real": int(cols_real),
        "pcols": int(pcols),
        "group_size": int(G),
    }


@torch.no_grad()
def gptq_quantize_prime(
    w2_pad: torch.Tensor,
    cols_real: int,
    fmt: str = "p4_0",
    group_size: int = 32,
    H_in: Optional[torch.Tensor] = None,
    device: str = "cuda",
    G_ts: Optional[torch.Tensor] = None,
    alpha_asym: float = 0.0,
    lam_gptq: float = 0.025,
    max_frob_ratio: Optional[float] = None,
    precomputed_hessian: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantizes `[rows, pcols]` (`pcols % group_size == 0`) into `(q_cpu, d_fp16_cpu, w_deq_device)`.
      - For `fmt == 'p4_0'`: `q_cpu` is `int8` in `[0..15]`.
      - For `fmt == 'p2_0'`: `q_cpu` is `uint8` in `[0..3]`.
      - For `fmt == 'q2_0'`: `q_cpu` is `int8` in `[-2..+1]`.

    Note on `max_frob_ratio`:
      - Defaults to `None` (monotonic Hessian error gate only), which is required for 2-bit LLMs where
        ill-conditioned activation Hessians legitimately trade Frobenius norm (>1.35x) for huge output-MSE wins.
      - For iterative multi-step Diffusion ODEs / UNets, pass an explicit cap (e.g. `max_frob_ratio=1.35`)
        or `H_in=None` (isotropic multi-ratio quantization) to bound off-manifold Frobenius drift.
    """
    assert fmt in ("p4_0", "p2_0", "q2_0")
    rows, pcols = w2_pad.shape
    G = group_size
    assert pcols % G == 0
    n_groups = pcols // G

    is_p2 = fmt == "p2_0"
    is_q2 = fmt == "q2_0"
    out_q_dtype = torch.uint8 if is_p2 else torch.int8
    fmt_id = FMT_TO_ID[fmt]

    use_hip = (
        torch.cuda.is_available()
        and str(device).startswith("cuda")
        and (G == 32 or (G == 64 and fmt == "p4_0"))
    )
    hip_ext = get_hip_quant_ext() if use_hip else None

    has_hessian = (precomputed_hessian is not None) or (H_in is not None and H_in.shape[0] == cols_real)

    if (not has_hessian) and rows > 32768:
        q_cpu = torch.empty((rows, pcols), dtype=out_q_dtype, device="cpu")
        d_cpu = torch.empty((rows, n_groups), dtype=torch.float16, device="cpu")
        if hip_ext is not None:
            src_dt = w2_pad.dtype if w2_pad.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
            for r0 in range(0, rows, 16384):
                r1 = min(r0 + 16384, rows)
                w_dev = w2_pad[r0:r1].to(device=device, dtype=src_dt)
                qc_dev, dc_dev, _ = hip_ext.prime_rtn_quant_unpacked_hip(
                    w_dev, int(cols_real), int(fmt_id), int(G), False, bool(is_q2), None, 1
                )
                q_cpu[r0:r1].copy_(qc_dev.cpu())
                d_cpu[r0:r1].copy_(dc_dev.cpu())
                del w_dev, qc_dev, dc_dev
        else:
            for r0 in range(0, rows, 16384):
                r1 = min(r0 + 16384, rows)
                qc, dc, _ = gptq_quantize_prime(
                    w2_pad[r0:r1], cols_real, fmt=fmt, group_size=G, H_in=None, device=device
                )
                q_cpu[r0:r1].copy_(qc)
                d_cpu[r0:r1].copy_(dc)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        return q_cpu, d_cpu, torch.empty(0)

    # Fast fused Wave32 HIP RTN path when H_in is not provided (no full-matrix FP32 copy needed!)
    if hip_ext is not None and not has_hessian:
        src_dt = w2_pad.dtype if w2_pad.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
        w_dev = w2_pad if (w2_pad.is_cuda and w2_pad.dtype == src_dt) else w2_pad.to(device=device, dtype=src_dt)
        q_rtn, d_rtn, w_rtn = hip_ext.prime_rtn_quant_unpacked_hip(
            w_dev, int(cols_real), int(fmt_id), int(G), True, bool(is_q2), None, 1
        )
        return q_rtn.cpu(), d_rtn.cpu(), w_rtn

    w_pad_orig = w2_pad.to(device, dtype=torch.float32).clone()
    if pcols > cols_real:
        w_pad_orig[:, cols_real:] = 0.0

    # 1. Multi-ratio clean RTN baseline (fused HIP Wave32 on ROCm, chunked PyTorch fallback on CPU/non-ROCm)
    if hip_ext is not None:
        q_rtn, d_rtn, w_rtn = hip_ext.prime_rtn_quant_unpacked_hip(
            w_pad_orig, int(cols_real), int(fmt_id), int(G), True, False, None, 1
        )
    else:
        if is_q2:
            lut = torch.tensor(Q2_LUT_LIST, device=device, dtype=torch.float32)
            mids = torch.tensor([-1.5, -0.5, 0.5], device=device, dtype=torch.float32)
            zero_idx = 2
            ratios = [0.68, 0.76, 0.84, 0.92, 1.00, 1.08]
            alphas = [r / 2.0 for r in ratios] + [-r for r in ratios]
        elif is_p2:
            lut = torch.tensor(P2_LUT_LIST, device=device, dtype=torch.float32)
            mids = torch.tensor(P2_MIDS_LIST, device=device, dtype=torch.float32)
            zero_idx = 2
            ratios = [0.62, 0.72, 0.81, 0.89, 0.96, 1.03, 1.10]
            alphas = (
                [r / 23.0 for r in ratios]
                + [-r / 23.0 for r in ratios]
                + [r / 17.0 for r in ratios]
                + [-r / 17.0 for r in ratios]
            )
        else:
            lut = torch.tensor(P4_LUT_LIST, device=device, dtype=torch.float32)
            mids = 0.5 * (lut[:-1] + lut[1:])
            zero_idx = 8
            ratios = [0.76, 0.83, 0.89, 0.94, 0.98, 1.02, 1.06]
            alphas = (
                [r / 127.0 for r in ratios]
                + [-r / 127.0 for r in ratios]
                + [r / 101.0 for r in ratios]
                + [-r / 101.0 for r in ratios]
            )

        signed_alphas = torch.tensor(alphas, device=device, dtype=torch.float32).view(1, len(alphas), 1)
        s_cand = torch.sign(signed_alphas)

        if is_q2 and G == 32:
            q_rtn_val, d_rtn = encode_q2_g32_fast(w_pad_orig, device=device)
            q_rtn = (q_rtn_val.to(torch.int16) + 2).clamp(0, 3).to(out_q_dtype)
            w_rtn = (q_rtn_val.float().view(rows, n_groups, G) * d_rtn.float().unsqueeze(-1)).reshape(rows, pcols)
            if pcols > cols_real:
                w_rtn[:, cols_real:] = 0.0
        else:
            xb_all = w_pad_orig.view(-1, G)
            n_blk = xb_all.shape[0]
            d_rtn_f = torch.empty((n_blk,), dtype=torch.float16, device=device)
            q_rtn_f = torch.empty((n_blk, G), dtype=out_q_dtype, device=device)
            # For codebooks without an exact 0.0 (such as `p2_0`), mask padded dummy columns (>= cols_real)
            # out of the RTN scale refinement and MSE selection so padding cannot distort the final group.
            has_pad_mask = pcols > cols_real
            if has_pad_mask:
                col_valid_blk = (torch.arange(pcols, device=device) < cols_real).view(n_groups, G).float()
            for s0 in range(0, n_blk, 65536):
                s1 = min(s0 + 65536, n_blk)
                xb = xb_all[s0:s1]
                mx0 = xb.abs().amax(dim=1, keepdim=True).unsqueeze(1)
                nz0 = mx0.squeeze(-1).squeeze(-1) > 0.0
                dc0 = (mx0.clamp(min=1e-8) * signed_alphas).to(torch.float16).float()
                xbe = xb.unsqueeze(1)
                vm = col_valid_blk[torch.arange(s0, s1, device=device) % n_groups].unsqueeze(1) if has_pad_mask else None
                for _ in range(3):
                    inv0 = torch.where(dc0.abs() > 1e-8, 1.0 / torch.where(dc0.abs() > 1e-8, dc0, torch.ones_like(dc0)), torch.zeros_like(dc0))
                    ic0 = torch.searchsorted(mids, xbe * inv0)
                    qc0 = lut[ic0]
                    if vm is not None:
                        qc0 = qc0 * vm
                    nm0 = (xbe * qc0).sum(dim=2, keepdim=True)
                    dn0 = (qc0 * qc0).sum(dim=2, keepdim=True).clamp(min=1e-8)
                    dc0 = (s_cand * ((nm0 / dn0) * s_cand).clamp(min=1e-7)).to(torch.float16).float()
                inv0 = torch.where(dc0.abs() > 1e-8, 1.0 / torch.where(dc0.abs() > 1e-8, dc0, torch.ones_like(dc0)), torch.zeros_like(dc0))
                ic0 = torch.searchsorted(mids, xbe * inv0)
                qc0 = lut[ic0]
                if vm is not None:
                    qc0 = qc0 * vm
                err0 = (xbe - dc0 * qc0).pow(2).sum(dim=2)
                bi0 = err0.argmin(dim=1, keepdim=True)
                d_rtn_f[s0:s1] = torch.where(nz0, dc0.squeeze(2).gather(1, bi0).squeeze(1), torch.zeros_like(xb[:, 0])).to(torch.float16)
                q_sel = ic0.gather(1, bi0.unsqueeze(2).expand(-1, 1, G)).squeeze(1)
                if vm is not None:
                    q_sel = torch.where(vm.squeeze(1) > 0.5, q_sel, torch.full_like(q_sel, zero_idx))
                q_rtn_f[s0:s1] = torch.where(
                    nz0.unsqueeze(1),
                    q_sel,
                    torch.full_like(xb, zero_idx, dtype=torch.long),
                ).to(out_q_dtype)

            d_rtn = d_rtn_f.view(rows, n_groups)
            q_rtn = q_rtn_f.view(rows, pcols)
            if not is_p2 and not is_q2 and G == 32:
                w_rtn = dequant_p4_i8_fast(q_rtn, d_rtn.float(), torch.float32)
            else:
                w_rtn = (lut[q_rtn.long()].view(rows, n_groups, G) * d_rtn.float().unsqueeze(-1)).view(rows, pcols)
            if pcols > cols_real:
                w_rtn[:, cols_real:] = 0.0

    if not has_hessian:
        q_ret = (q_rtn.to(torch.int8) - 2) if is_q2 else q_rtn
        return q_ret.cpu(), d_rtn.cpu(), w_rtn

    # 2. LM-Damped Hessian + Exact Reverse-Cholesky U = flip(L_rev^{-1}), U^T U = H_damped^{-1}
    if precomputed_hessian is not None:
        H_gpu = precomputed_hessian["H_gpu"]
        H_pad = precomputed_hessian["H_pad"]
        dead = precomputed_hessian["dead"]
        d_lm = precomputed_hessian["d_lm"]
        u_chol = precomputed_hessian["u_chol"]
        u_inv_all = precomputed_hessian["u_inv_all"]
    else:
        prep = prepare_gptq_hessian(H_in, cols_real, pcols, group_size=G, device=device, lam_gptq=lam_gptq)
        if prep is None:
            q_ret = (q_rtn.to(torch.int8) - 2) if is_q2 else q_rtn
            return q_ret.cpu(), d_rtn.cpu(), w_rtn
        H_gpu = prep["H_gpu"]
        H_pad = prep["H_pad"]
        dead = prep["dead"]
        d_lm = prep["d_lm"]
        u_chol = prep["u_chol"]
        u_inv_all = prep["u_inv_all"]

    w_work = w_pad_orig.clone()
    if G_ts is not None and alpha_asym > 0.0 and H_in is not None and G_ts.shape == H_in.shape:
        delta_g = G_ts.to(device, dtype=torch.float32) - H_in.to(device, dtype=torch.float32)
        if dead.any():
            delta_g[dead, :] = 0.0
            delta_g[:, dead] = 0.0
        h_asym = H_gpu.clone()
        h_asym.diagonal().add_(0.06 * d_lm)
        try:
            l_a = torch.linalg.cholesky(h_asym)
            z_t = torch.cholesky_solve(delta_g.t(), l_a)
            w_work[:, :cols_real].add_(w_pad_orig[:, :cols_real] @ z_t.t(), alpha=alpha_asym)
            del l_a, z_t
        except Exception:
            pass
        del h_asym, delta_g

    # Gate target matches the drift-corrected objective (`w_work` when `alpha_asym > 0`, else `w_pad_orig`).
    w_target = w_work.clone()

    if dead.any():
        w_work[:, :cols_real][:, dead] = 0.0

    if hip_ext is not None:
        # Fused C++ + HIP superblock/group sweep: 0 Python loop iterations!
        q_out, d_out = hip_ext.prime_gptq_sweep_hip(w_work, u_chol, u_inv_all, int(cols_real), int(fmt_id), int(G))
        w_gptq = hip_ext.prime_dequant_unpacked_hip(q_out, d_out, int(cols_real), int(fmt_id), int(G), False)
    else:
        p_all = torch.bmm(u_inv_all, u_inv_all.transpose(1, 2))

        q_out = torch.empty((rows, pcols), dtype=out_q_dtype, device=device)
        d_out = torch.empty((rows, n_groups), dtype=torch.float16, device=device)
        z_fill = torch.full((rows,), zero_idx, dtype=torch.long, device=device)

        sb = max(G, (512 // G) * G)
        for b1 in range(0, pcols, sb):
            b2 = min(b1 + sb, pcols)
            w_sb = w_work[:, b1:b2].clone()
            err_sb = torch.zeros_like(w_sb)
            u_sb = u_chol[b1:b2, b1:b2]

            for g0 in range(0, b2 - b1, G):
                g1 = g0 + G
                ga = b1 + g0
                gi = ga // G
                w_g0 = w_sb[:, g0:g1]
                u_gg = u_sb[g0:g1, g0:g1]
                u_gg_inv = u_inv_all[gi]
                p_g = p_all[gi]

                mx = w_g0.abs().amax(dim=1, keepdim=True).unsqueeze(1)
                nz_row = mx.squeeze(2).squeeze(1) > 0.0
                d_cand = (mx.clamp(min=1e-8) * signed_alphas).to(torch.float16).float()
                wg_exp = w_g0.unsqueeze(1)
                wg_pg = wg_exp @ p_g
                g_pad = (ga + G) > cols_real
                g_vm = (torch.arange(ga, ga + G, device=device) < cols_real).float().view(1, 1, G) if g_pad else None

                for _ in range(3):
                    inv_c = torch.where(d_cand.abs() > 1e-8, 1.0 / torch.where(d_cand.abs() > 1e-8, d_cand, torch.ones_like(d_cand)), torch.zeros_like(d_cand))
                    idx_c = torch.searchsorted(mids, wg_exp * inv_c)
                    qc = lut[idx_c]
                    if g_vm is not None:
                        qc = qc * g_vm
                    num = (wg_pg * qc).sum(dim=2, keepdim=True)
                    den = ((qc @ p_g) * qc).sum(dim=2, keepdim=True).clamp(min=1e-8)
                    d_cand = (s_cand * ((num / den) * s_cand).clamp(min=1e-7)).to(torch.float16).float()

                inv_c = torch.where(d_cand.abs() > 1e-8, 1.0 / torch.where(d_cand.abs() > 1e-8, d_cand, torch.ones_like(d_cand)), torch.zeros_like(d_cand))
                idx_c = torch.searchsorted(mids, wg_exp * inv_c)
                qc = lut[idx_c]
                if g_vm is not None:
                    qc = qc * g_vm
                diff = wg_exp - d_cand * qc
                err_c = (diff @ u_gg_inv).pow(2).sum(dim=2)
                best_idx = err_c.argmin(dim=1, keepdim=True)
                d1_f = torch.where(nz_row, d_cand.squeeze(2).gather(1, best_idx).squeeze(1), torch.zeros_like(w_g0[:, 0])).to(torch.float16).float()

                w_g1 = w_g0.clone()
                idx_g1 = torch.empty((rows, G), dtype=torch.long, device=device)
                q_g1 = torch.empty((rows, G), dtype=torch.float32, device=device)
                inv_d1 = torch.where(d1_f.abs() > 1e-8, 1.0 / torch.where(d1_f.abs() > 1e-8, d1_f, torch.ones_like(d1_f)), torch.zeros_like(d1_f))
                for j in range(G):
                    col = w_g1[:, j]
                    if ga + j >= cols_real:
                        ij = z_fill
                        qj = torch.zeros_like(col)
                    else:
                        ij = torch.where(nz_row, torch.searchsorted(mids, col * inv_d1), z_fill)
                        qj = torch.where(nz_row, lut[ij], torch.zeros_like(col))
                    idx_g1[:, j] = ij
                    q_g1[:, j] = qj
                    if j + 1 < G:
                        ej = (col - d1_f * qj) / u_gg[j, j].clamp(min=1e-7)
                        w_g1[:, j + 1 :] -= ej.unsqueeze(1) * u_gg[j, j + 1 :].unsqueeze(0)

                w_pg1 = w_g0 @ p_g
                num_p = (w_pg1 * q_g1).sum(dim=1)
                den_p = ((q_g1 @ p_g) * q_g1).sum(dim=1)
                d_prop = torch.where(den_p > 1e-8, num_p / torch.where(den_p > 1e-8, den_p, torch.ones_like(den_p)), d1_f)
                ratio_ok = (den_p > 1e-8) & ((d_prop * d1_f) > 0.0)
                ratio_clamped = torch.clamp(d_prop / torch.where(d1_f.abs() > 1e-8, d1_f, torch.ones_like(d1_f)), 0.70, 1.40)
                d2_f = torch.where(ratio_ok, (d1_f * ratio_clamped).to(torch.float16).float(), d1_f)

                err1 = (w_g0 - d1_f.unsqueeze(1) * q_g1) @ u_gg_inv
                err2 = (w_g0 - d2_f.unsqueeze(1) * q_g1) @ u_gg_inv
                use2 = err2.pow(2).sum(dim=1) < err1.pow(2).sum(dim=1)

                d_best = torch.where(use2, d2_f, d1_f)
                err_best = torch.where(use2.unsqueeze(1), err2, err1)

                q_out[:, ga : ga + G] = idx_g1.to(out_q_dtype)
                d_out[:, gi] = d_best.to(torch.float16)
                err_sb[:, g0:g1] = err_best
                if g1 < (b2 - b1):
                    w_sb[:, g1:] -= err_best @ u_sb[g0:g1, g1:]

            if b2 < pcols:
                w_work[:, b2:] -= err_sb @ u_chol[b1:b2, b2:]
        del u_inv_all, p_all

        if not is_p2 and not is_q2 and G == 32:
            w_gptq = dequant_p4_i8_fast(q_out, d_out.float(), torch.float32)
        else:
            w_gptq = (lut[q_out.long()].view(rows, n_groups, G) * d_out.float().unsqueeze(-1)).view(rows, pcols)
        if pcols > cols_real:
            w_gptq[:, cols_real:] = 0.0

    # 3. Per-row monotonic Hessian (+ optional Frobenius) gate against clean multi-ratio RTN!
    dw_g = w_target - w_gptq
    dw_r = w_target - w_rtn
    hg_err = ((dw_g @ H_pad) * dw_g).sum(dim=1)
    hr_err = ((dw_r @ H_pad) * dw_r).sum(dim=1)
    keep_gptq = hg_err < hr_err
    if max_frob_ratio is not None:
        fg_err = dw_g.pow(2).sum(dim=1)
        fr_err = dw_r.pow(2).sum(dim=1)
        keep_gptq = keep_gptq & (fg_err <= float(max_frob_ratio) * fr_err)

    q_fin = torch.where(keep_gptq.unsqueeze(1), q_out, q_rtn)
    d_fin = torch.where(keep_gptq.unsqueeze(1), d_out, d_rtn)
    w_fin = torch.where(keep_gptq.unsqueeze(1), w_gptq, w_rtn)
    if pcols > cols_real:
        w_fin[:, cols_real:] = 0.0
    q_ret = (q_fin.to(torch.int8) - 2) if is_q2 else q_fin
    del u_chol, H_pad, w_work, w_target
    return q_ret.cpu(), d_fin.cpu(), w_fin
