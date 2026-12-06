# -*- coding: utf-8 -*-
"""R1 decisive dtype shootout: SDPA / GEMM throughput, fp16 vs bf16 (fp32 as reference).

Rule: median fp16 speedup over bf16 on big shapes (SDPA S>=4096, GEMM >=50 GFLOP)
must be >= 1.3x for R1 (bf16 -> fp16 mixed precision) to be GO.

Run: PYTHONUTF8=1 venv/Scripts/python.exe benchmarks/bench_dtype_shootout.py
"""

import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from bench_lib import DEV, append_result, bench, p, single_process_guard

torch.manual_seed(0)

SDPA_SHAPES = [1024, 4096, 8192, 16384]
GEMM_SHAPES = [
    (4096, 2560, 10240),  # DiT MLP-like big linear
    (4096, 2560, 2560),   # qkv/proj-like linear
    (4096, 4096, 4096),   # square
    (4096, 2560, 16),     # LoRA down (memory-bound)
    (4096, 16, 2560),     # LoRA up (memory-bound)
]
DTYPES = [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]


def flops_gemm(m, n, k):
    return 2.0 * m * n * k


def flops_sdpa(S, B=1, H=8, D=64):
    return 4.0 * B * H * S * S * D


def main():
    single_process_guard()
    p(f"torch {torch.__version__} / {torch.xpu.get_device_name(0)}")
    rows = []

    p("\n== SDPA B=1 H=8 D=64 ==")
    for S in SDPA_SHAPES:
        for name, dt in DTYPES:
            if dt is torch.float32 and S > 4096:
                continue  # fp32 math backend too slow/heavy, small shapes only
            q = torch.randn(1, 8, S, 64, device=DEV, dtype=dt)
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            n = 5 if S >= 8192 else 10
            try:
                r = bench(lambda: F.scaled_dot_product_attention(q, k, v), n=n)
                tf = flops_sdpa(S) / (r["mean_ms"] / 1000) / 1e12
                rows.append({"op": "sdpa", "shape": f"S={S}", "dtype": name,
                             "big": S >= 4096, **r, "tflops": round(tf, 2)})
                p(f"S={S:>6} {name:>4}: mean={r['mean_ms']:>9.2f}ms "
                  f"median={r['median_ms']:>9.2f}ms  {tf:>6.2f} TFLOP/s")
            except RuntimeError as e:
                p(f"S={S:>6} {name:>4}: FAIL {str(e)[:70]}")
            del q, k, v
            torch.xpu.empty_cache()

    p("\n== GEMM (M,N,K) ==")
    for m, n_dim, k_dim in GEMM_SHAPES:
        for name, dt in DTYPES:
            a = torch.randn(m, k_dim, device=DEV, dtype=dt)
            b = torch.randn(k_dim, n_dim, device=DEV, dtype=dt)
            r = bench(lambda: a @ b, n=10)
            fl = flops_gemm(m, n_dim, k_dim)
            tf = fl / (r["mean_ms"] / 1000) / 1e12
            big = fl >= 5e10
            rows.append({"op": "gemm", "shape": f"{m}x{n_dim}x{k_dim}", "dtype": name,
                         "big": big, **r, "tflops": round(tf, 2)})
            p(f"{m}x{n_dim}x{k_dim} {name:>4}: mean={r['mean_ms']:>9.2f}ms "
              f"median={r['median_ms']:>9.2f}ms  {tf:>6.2f} TFLOP/s")
            del a, b
            torch.xpu.empty_cache()

    p("\n== elementwise y = x + x (4096x10240) ==")
    for name, dt in DTYPES[1:]:
        x = torch.randn(4096, 10240, device=DEV, dtype=dt)
        r = bench(lambda: x + x, n=20)
        bw = 3.0 * x.numel() * x.element_size() / (r["mean_ms"] / 1000) / 1e9
        p(f"{name}: mean={r['mean_ms']:.3f}ms  ~{bw:.0f} GB/s")
        rows.append({"op": "elementwise", "shape": "4096x10240", "dtype": name,
                     "big": False, **r, "gbps": round(bw)})
        del x
        torch.xpu.empty_cache()

    # verdict: median fp16/bf16 speedup on big rows
    ratios = []
    for r in rows:
        if r["dtype"] != "fp16" or not r["big"]:
            continue
        bf = next((x for x in rows
                   if x["op"] == r["op"] and x["shape"] == r["shape"] and x["dtype"] == "bf16"), None)
        if bf is not None:
            ratios.append(bf["median_ms"] / r["median_ms"])
    if ratios:
        med = statistics.median(ratios)
        verdict = ("R1 GO" if med >= 1.3 else "R1 NO-GO") + f" (median fp16 speedup {med:.2f}x)"
        p(f"\nVERDICT: {verdict}")
        append_result({"experiment": "dtype_shootout", "verdict": verdict, "ratios": [round(x, 3) for x in ratios], "rows": rows})
    else:
        p("\nVERDICT: incomplete (missing bf16 rows)")


if __name__ == "__main__":
    main()
