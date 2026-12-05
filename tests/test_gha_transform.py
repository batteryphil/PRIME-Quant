import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prime_quant.transforms import (
    apply_mha_vo_gha,
    build_signed_perm_hadamard_f64,
    find_greedy_hadamard_alignment,
)


def test_signed_perm_hadamard_is_exact_orthogonal():
    torch.manual_seed(0)
    for d in (32, 64, 128):
        signs = (torch.randint(0, 2, (d,)) * 2 - 1).float()
        perm = torch.randperm(d)
        q = build_signed_perm_hadamard_f64(d, signs, perm)
        err = (q @ q.t() - torch.eye(d, dtype=torch.float64)).abs().max().item()
        assert err < 1e-12, f"Orthogonality error too high for d={d}: {err}"


def test_apply_mha_vo_gha_preserves_function_exactly_and_reduces_crest():
    torch.manual_seed(7)
    d_in, n_h, n_kv, d_head, d_out = 256, 8, 2, 64, 256
    v = nn.Linear(d_in, n_kv * d_head, bias=True).cuda().to(torch.float32)
    o = nn.Linear(n_h * d_head, d_out, bias=False).cuda().to(torch.float32)

    # Inject channel outlier spikes along specific columns within each head
    with torch.no_grad():
        for h in range(n_h):
            o.weight[:, h * d_head + 3] *= 18.0
            o.weight[:, h * d_head + 19] *= 12.0

    x = torch.randn(4, d_in, device="cuda")
    attn_w = torch.softmax(torch.randn(4, n_h, 4, device="cuda"), dim=-1)  # dummy mixing

    def forward_vo(v_mod, o_mod):
        vx = v_mod(x).view(4, n_kv, d_head).repeat_interleave(n_h // n_kv, dim=1)
        return o_mod(vx.reshape(4, -1))

    y_ref = forward_vo(v, o).clone()
    stats = apply_mha_vo_gha(v, o, num_heads=n_h, head_dim=d_head, num_kv_heads=n_kv, n_restarts=3, max_sweeps=2)
    y_gha = forward_vo(v, o)

    max_fn_diff = (y_ref - y_gha).abs().max().item()
    assert max_fn_diff < 1e-4, f"Function preservation violated: {max_fn_diff}"
    assert stats["crest_after"] < stats["crest_before"]


def test_find_greedy_hadamard_alignment_gpu():
    torch.manual_seed(11)
    w = torch.randn(256, 512, device="cuda")
    w[:, ::32] *= 15.0
    q, signs, perm = find_greedy_hadamard_alignment(w, block_size=64, group_size=32, n_restarts=2, max_sweeps=2)
    assert q.shape == (64, 64)
    assert (q @ q.t() - torch.eye(64, dtype=torch.float64, device="cuda")).abs().max().item() < 1e-12
