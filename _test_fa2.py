import torch, math
import fa2_xpu

torch.manual_seed(0)

def ref_attn(q, k, v, causal=False):
    d = q.shape[-1]
    s = q.float() @ k.float().transpose(-2, -1) / math.sqrt(d)
    if causal:
        n = q.shape[-2]
        mask = torch.tril(torch.ones(n, n, device=q.device, dtype=torch.bool))
        s = s.masked_fill(~mask, float("-inf"))
    p = s.softmax(-1)
    return p @ v.float()

def check(B, H, N, D, causal, dtype=torch.float32):
    q = torch.randn(B, H, N, D, device='xpu', dtype=dtype)
    k = torch.randn(B, H, N, D, device='xpu', dtype=dtype)
    v = torch.randn(B, H, N, D, device='xpu', dtype=dtype)

    out = fa2_xpu.flash_attn_func(q, k, v, causal=causal)
    ref = ref_attn(q, k, v, causal)
    err = (out.float() - ref).abs().max().item()

    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    o2 = fa2_xpu.flash_attn_func(q2, k2, v2, causal=causal)
    g = torch.randn_like(o2)
    o2.backward(g)

    q3 = q.detach().clone().requires_grad_(True)
    k3 = k.detach().clone().requires_grad_(True)
    v3 = v.detach().clone().requires_grad_(True)
    r = ref_attn(q3, k3, v3, causal)
    r.backward(g)

    e_q = (q2.grad - q3.grad).abs().max().item()
    e_k = (k2.grad - k3.grad).abs().max().item()
    e_v = (v2.grad - v3.grad).abs().max().item()
    tag = f"B{B} H{H} N{N} D{D} causal={str(causal):5s} {str(dtype).split('.')[-1]}"
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    ok = max(err, e_q, e_k, e_v) < tol
    print(f"{'PASS' if ok else 'FAIL'} {tag}: fwd={err:.2e} dq={e_q:.2e} dk={e_k:.2e} dv={e_v:.2e}")
    return ok

results = []
for causal in (False, True):
    results.append(check(1, 2, 128, 64, causal))
    results.append(check(1, 1, 100, 64, causal))
    results.append(check(2, 4, 256, 64, causal))
    results.append(check(1, 2, 512, 64, causal))
print()
for causal in (False, True):
    results.append(check(1, 2, 256, 64, causal, torch.bfloat16))
print("\nALL PASS" if all(results) else f"\n{results.count(False)} FAILED")
