# -*- coding: utf-8 -*-
"""VRAM residency vs throughput ladder probe (decisive test for R3).

Allocates a resident tensor of X GB, then runs a fixed compute workload
(batched GEMM ~2.7 TFLOP/s ceiling) and measures throughput degradation
as residency grows. Also samples mem_get_info offset each step.

Run: PYTHONUTF8=1 venv/Scripts/python.exe benchmarks/bench_vram_ladder.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from bench_lib import DEV, append_result, bench, p, single_process_guard

torch.manual_seed(0)

# Workload: GEMM near the measured ceiling, ~50ms at 2.7 TFLOP/s
M = N = K = 4096
N_ITER = 6  # outer loop for stable medians


def make_workload(resident):
    a = torch.randn(M, K, device=DEV, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=DEV, dtype=torch.bfloat16)
    # resident filler in 1GB chunks (single allocations >4GB fail on this iGPU / WDDM)
    fillers = []
    for _ in range(resident):
        f = torch.empty((1 << 30) // 2, device=DEV, dtype=torch.bfloat16)
        f.fill_(0.5)  # touch all pages
        fillers.append(f)

    def run():
        for _ in range(N_ITER):
            c = a @ b
        return c

    return run, (a, b, fillers)


def main():
    single_process_guard()
    p(f"torch {torch.__version__} / {torch.xpu.get_device_name(0)}")
    results = []
    for gb in [2, 6, 9, 12, 16, 20]:
        run, holder = make_workload(gb)
        run()  # warmup
        r = bench(run, n=3, warmup=1)
        free, total = torch.xpu.mem_get_info(0)
        results.append({"gb": gb, "mean_ms": r["mean_ms"], "median_ms": r["median_ms"],
                        "free_gb": round(free / 2**30, 2)})
        p(f"resident={gb:>3}GB: mean={r['mean_ms']:>8.1f}ms median={r['median_ms']:>8.1f}ms  "
          f"(free={free / 2**30:.2f}GB)")
        del holder, run
        torch.xpu.empty_cache()
    append_result({"experiment": "vram_ladder", "rows": results})
    p("DONE")


if __name__ == "__main__":
    main()
