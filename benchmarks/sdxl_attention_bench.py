"""Microbenchmark: SDXL CrossAttention backends on the current device.

Compares:
- sdpa: F.scaled_dot_product_attention (XPU math backend)
- mem_eff: existing bucket FlashAttentionFunction
- chunked: library.xpu_flash_attention.chunked_attention (XPU tiled FA-style)

Shapes approximate SDXL 1024x1024:
  self-attn:  B=1, S=4096, H=10, D=64, query_dim=640
  cross-attn: B=1, Sq=4096, Sk=77, H=10, D=64, cross_dim=2048

Run with the training venv from E:\\anima lora训练炉:
  python benchmarks/sdxl_attention_bench.py
"""

import time

import torch

from library.sdxl_original_unet import CrossAttention


def _sync(device):
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _reset_peak(device):
    if device.type == "xpu":
        torch.xpu.reset_peak_memory_stats()
        torch.xpu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def _peak_mb(device):
    if device.type == "xpu":
        return torch.xpu.max_memory_allocated() / 1024**2
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


def _run_case(name, ca, x, context, mode, iters=2):
    ca.zero_grad(set_to_none=True)
    _reset_peak(x.device)

    def step():
        if mode == "sdpa":
            out = ca.forward_sdpa(x, context)
        elif mode == "mem_eff":
            out = ca.forward_memory_efficient_mem_eff(x, context)
        elif mode == "flash":
            out = ca.forward_flash_attn(x, context)
        else:
            raise ValueError(mode)
        loss = out.float().mean()
        loss.backward()
        return out

    # warmup
    step()
    _sync(x.device)
    ca.zero_grad(set_to_none=True)
    _reset_peak(x.device)

    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    _sync(x.device)
    dt = (time.perf_counter() - t0) / iters
    peak = _peak_mb(x.device)
    ca.zero_grad(set_to_none=True)
    return dt, peak


def main():
    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    dtype = torch.bfloat16
    print(f"device={device} dtype={dtype}")

    # self-attention
    self_ca = CrossAttention(query_dim=640, cross_attention_dim=None, heads=10, dim_head=64).to(device, dtype)
    self_x = torch.randn(1, 4096, 640, device=device, dtype=dtype)

    # cross-attention
    cross_ca = CrossAttention(query_dim=640, cross_attention_dim=2048, heads=10, dim_head=64).to(device, dtype)
    cross_x = torch.randn(1, 4096, 640, device=device, dtype=dtype)
    cross_ctx = torch.randn(1, 77, 2048, device=device, dtype=dtype)

    for label, ca, x, ctx in [
        ("self", self_ca, self_x, None),
        ("cross", cross_ca, cross_x, cross_ctx),
    ]:
        print(f"\n--- {label}-attention ---")
        for mode in ("sdpa", "mem_eff", "flash"):
            # fresh grads for every case
            ca.zero_grad(set_to_none=True)
            try:
                dt, peak = _run_case(label, ca, x, ctx, mode)
                print(f"{mode:8s}: {dt*1000:8.1f} ms / iter   peak {peak:8.1f} MB")
            except Exception as e:
                print(f"{mode:8s}: FAILED {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
