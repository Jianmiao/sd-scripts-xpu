# -*- coding: utf-8 -*-
"""Op-level microbench of the hand-written elementwise chains (Phase 2, R2 headroom).

Replicates exact op patterns from library/anima_models.py:
- RoPE apply chain (_apply_rotary_pos_emb_base, anima_models.py:217-247, NeoX style)
- RMSNorm chain (anima_models.py:303-320, with x.float() upcast)
- AdaLN modulation apply: x * (1 + scale) + shift
- attention q/k norm: RMSNorm over head_dim=64

Shapes: tokens=16384 (1024x1024 -> latent 128x128), hidden=2048, heads=32, head_dim=64.
Run: PYTHONUTF8=1 venv/Scripts/python.exe benchmarks/profile_ops.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from bench_lib import DEV, append_result, bench, p, single_process_guard

torch.manual_seed(0)

TOKENS = 16384
HIDDEN = 2048
HEADS = 32
HEAD_DIM = 64


def rotate_half(x):
    # anima_models.py:207-210 (interleaved=False)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def rope_chain(t, freqs):
    """Exact replication of _apply_rotary_pos_emb_base core (bshd, freqs post-transpose (1,S,1,D))."""
    freqs = freqs[:, : t.shape[1]]
    cos_ = torch.cos(freqs).to(t.dtype)
    sin_ = torch.sin(freqs).to(t.dtype)
    rot_dim = freqs.shape[-1]
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    t_out = (t_rot * cos_) + (rotate_half(t_rot) * sin_)
    return torch.cat((t_out, t_pass), dim=-1)


def rmsnorm_chain(x, weight, eps=1e-5):
    """Exact replication of RMSNorm.forward (anima_models.py:318-320)."""
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return normed.type_as(x) * weight


def adaln_apply(x, scale, shift):
    return x * (1 + scale) + shift


def main():
    single_process_guard()
    p(f"torch {torch.__version__} / {torch.xpu.get_device_name(0)}")
    rows = []
    D2 = HEAD_DIM // 2  # freqs per half

    # RoPE inputs: q,k in bshd (1, S, H, D); freqs [S, 1, 1, D] (3D RoPE, broadcast over b/h)
    q = torch.randn(1, TOKENS, HEADS, HEAD_DIM, device=DEV, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    half = torch.randn(TOKENS, D2, device=DEV)
    freqs = torch.cat((half, half), dim=-1).reshape(1, TOKENS, 1, HEAD_DIM)
    r = bench(lambda: rope_chain(q, freqs), n=10)
    p(f"rope(q) [1,{TOKENS},{HEADS},{HEAD_DIM}] bf16 : mean={r['mean_ms']:.2f}ms median={r['median_ms']:.2f}ms")
    rows.append({"op": "rope_q", "dtype": "bf16", **r})
    r = bench(lambda: rope_chain(k, freqs), n=10)
    p(f"rope(k) same shape                          : mean={r['mean_ms']:.2f}ms median={r['median_ms']:.2f}ms")
    rows.append({"op": "rope_k", "dtype": "bf16", **r})
    del q, k, half, freqs
    torch.xpu.empty_cache()

    # RMSNorm on hidden: (S, D) bf16, weight fp32
    x = torch.randn(TOKENS, HIDDEN, device=DEV, dtype=torch.bfloat16)
    w = torch.ones(HIDDEN, device=DEV)
    r = bench(lambda: rmsnorm_chain(x, w), n=10)
    p(f"rmsnorm [{TOKENS},{HIDDEN}] bf16           : mean={r['mean_ms']:.2f}ms median={r['median_ms']:.2f}ms")
    rows.append({"op": "rmsnorm_hidden", "dtype": "bf16", **r})
    del x
    torch.xpu.empty_cache()

    # q/k norm inside attention: (1, S, H, D) bf16, weight (D,) fp32
    x = torch.randn(1, TOKENS, HEADS, HEAD_DIM, device=DEV, dtype=torch.bfloat16)
    w = torch.ones(HEAD_DIM, device=DEV)
    r = bench(lambda: rmsnorm_chain(x, w), n=10)
    p(f"rmsnorm q/k [1,{TOKENS},{HEADS},{HEAD_DIM}] : mean={r['mean_ms']:.2f}ms median={r['median_ms']:.2f}ms")
    rows.append({"op": "rmsnorm_qk", "dtype": "bf16", **r})
    del x
    torch.xpu.empty_cache()

    # AdaLN apply: x * (1 + scale) + shift, scale/shift broadcast (1,1,D)
    x = torch.randn(1, TOKENS, HIDDEN, device=DEV, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, HIDDEN, device=DEV, dtype=torch.bfloat16)
    shift = torch.randn(1, 1, HIDDEN, device=DEV, dtype=torch.bfloat16)
    r = bench(lambda: adaln_apply(x, scale, shift), n=10)
    p(f"adaln apply [1,{TOKENS},{HIDDEN}] bf16      : mean={r['mean_ms']:.2f}ms median={r['median_ms']:.2f}ms")
    rows.append({"op": "adaln_apply", "dtype": "bf16", **r})
    del x, scale, shift
    torch.xpu.empty_cache()

    # fp16 cross-check for dtype invariance on the heaviest chain
    q = torch.randn(1, TOKENS, HEADS, HEAD_DIM, device=DEV, dtype=torch.float16)
    half = torch.randn(TOKENS, D2, device=DEV)
    freqs = torch.cat((half, half), dim=-1).reshape(1, TOKENS, 1, HEAD_DIM)
    r = bench(lambda: rope_chain(q, freqs), n=10)
    p(f"rope(q) fp16 (dtype invariance check)       : mean={r['mean_ms']:.2f}ms")
    rows.append({"op": "rope_q", "dtype": "fp16", **r})
    del q, half, freqs
    torch.xpu.empty_cache()

    append_result({"experiment": "profile_ops", "rows": rows})


if __name__ == "__main__":
    main()
