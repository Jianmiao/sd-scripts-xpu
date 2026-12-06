# -*- coding: utf-8 -*-
"""算子进化闭环的通用工具库：计时、显存、单进程守卫、账本。

方法论沿用项目既有资产与交接文档约束：
- 计时沿用 _bench_fp16.py:16（warmup3 + 边界 sync + n 次均值），另加逐次计时中位数
- 显存沿用 _bench_fp16.py:11 mem_of（empty_cache → reset_peak → max_memory_allocated）
- 单进程守卫对应交接文档第六节第 4 条（并行 GPU 测试互相污染）
- 逐行 flush（_clean_mm.py 的 p() 惯例，Windows 管道防丢输出）
"""

import datetime
import json
import os
import statistics
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LEDGER = os.path.join(HERE, "results.jsonl")

DEV = torch.device("xpu")


def p(msg=""):
    print(msg)
    sys.stdout.flush()


def single_process_guard():
    """列出其他 python/pythonw 进程 + GPU 显存占用，提醒并行 benchmark 污染风险。

    pythonw 后台应用（如 F:\\gpt-anime-denoise）若占 GPU 会污染数据，仅提醒不阻断。
    """
    procs = []
    try:
        raw = subprocess.run(["tasklist", "/FO", "CSV", "/NH"],
                             capture_output=True).stdout.decode("gbk", "ignore")
        for line in raw.splitlines():
            low = line.lower()
            if "python" not in low:
                continue
            cols = [c.strip().strip('"') for c in line.split('","')]
            if len(cols) < 2:
                continue
            name, pid = cols[0], cols[1]
            mem = cols[4] if len(cols) > 4 else "?"
            if str(os.getpid()) == pid:
                continue  # 排除自身
            procs.append((name, pid, mem))
    except Exception as e:
        p(f"[guard] tasklist 读取失败: {e}")

    if procs:
        p(f"[guard] 注意：检测到 {len(procs)} 个其他 python 进程（并行 GPU 测试会互相污染）")
        for name, pid, mem in procs:
            p(f"[guard]   {name} pid={pid} mem={mem}")
    else:
        p("[guard] 无其他 python 进程")

    try:
        free, total = torch.xpu.mem_get_info(0)
        p(f"[guard] GPU 显存 free={free / 2**30:.2f}GB / total={total / 2**30:.2f}GB")
    except Exception:
        pass
    return procs


def bench(fn, n=10, warmup=3):
    """计时。返回 dict(mean_ms, median_ms, n)。

    mean 沿用 _bench_fp16.py 口径（边界 sync + n 次总时长 / n），
    median 为逐次计时（含每次 launch 开销），更抗离群，决策用它。
    """
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.xpu.synchronize()
    mean_ms = (time.perf_counter() - t0) * 1000 / n

    ts = []
    for _ in range(n):
        torch.xpu.synchronize()
        t1 = time.perf_counter()
        fn()
        torch.xpu.synchronize()
        ts.append((time.perf_counter() - t1) * 1000)
    return {"mean_ms": round(mean_ms, 3), "median_ms": round(statistics.median(ts), 3), "n": n}


def mem_of(fn):
    """peak 显存 MB。沿用 _bench_fp16.py:11。"""
    torch.xpu.empty_cache()
    torch.xpu.reset_peak_memory_stats()
    fn()
    torch.xpu.synchronize()
    return round(torch.xpu.max_memory_allocated() / 2**20, 1)


def append_result(entry):
    """账本：benchmarks/results.jsonl，一行一个 JSON（含时间戳）。"""
    entry = dict(entry)
    entry["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
