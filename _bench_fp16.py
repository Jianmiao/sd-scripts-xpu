import torch, math, time
import fa2_xpu

def ref_attn(q,k,v,causal=False):
    d=q.shape[-1]
    s=q.float()@k.float().transpose(-2,-1)/math.sqrt(d)
    if causal:
        n=q.shape[-2]; s=s.masked_fill(~torch.tril(torch.ones(n,n,device=q.device,dtype=torch.bool)), float("-inf"))
    return s.softmax(-1)@v.float()

def mem_of(fn):
    torch.xpu.empty_cache(); torch.xpu.reset_peak_memory_stats()
    out = fn(); torch.xpu.synchronize()
    return torch.xpu.max_memory_allocated()/1024**2, out

def bench(fn, n=10):
    for _ in range(3): fn()
    torch.xpu.synchronize()
    t0=time.perf_counter()
    for _ in range(n): fn()
    torch.xpu.synchronize()
    return (time.perf_counter()-t0)/n*1000

print("=== fp16: 显存对比 (B=1,H=8,D=64) ===")
print(f"{'N':>6} {'naive(MB)':>11} {'flash(MB)':>11} {'节省':>8}")
for N in (1024, 2048, 4096, 8192):
    q=torch.randn(1,8,N,64,device='xpu',dtype=torch.float16)
    k=torch.randn_like(q); v=torch.randn_like(q)
    try:
        m1,_ = mem_of(lambda: ref_attn(q,k,v))
    except Exception:
        m1 = float('nan')
    m2,_ = mem_of(lambda: fa2_xpu.flash_attn_func(q,k,v))
    print(f"{N:>6} {m1:>11.0f} {m2:>11.0f} {m1/max(m2,1):>7.1f}x")
    del q,k,v; torch.xpu.empty_cache()

print("\n=== fp16: 速度 ===")
print(f"{'N':>6} {'naive(ms)':>10} {'flash(ms)':>10}")
for N in (1024, 2048, 4096):
    q=torch.randn(1,8,N,64,device='xpu',dtype=torch.float16)
    k=torch.randn_like(q); v=torch.randn_like(q)
    t1 = bench(lambda: ref_attn(q,k,v), 3)
    t2 = bench(lambda: fa2_xpu.flash_attn_func(q,k,v))
    print(f"{N:>6} {t1:>10.1f} {t2:>10.1f}")
    del q,k,v; torch.xpu.empty_cache()
