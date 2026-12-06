import sys, torch, time, triton
import triton.language as tl
def p(*a): print(*a); sys.stdout.flush()

@triton.jit
def mm3(A,B,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid_m=tl.program_id(0); pid_n=tl.program_id(1)
    rm=pid_m*BM+tl.arange(0,BM); rn=pid_n*BN+tl.arange(0,BN)
    acc=tl.zeros([BM,BN],dtype=tl.float32)
    for k0 in range(0,K,BK):
        rk=k0+tl.arange(0,BK)
        a=tl.load(A+rm[:,None]*K+rk[None,:])
        b=tl.load(B+rk[:,None]*N+rn[None,:])
        acc=tl.dot(a,b,acc)
    tl.store(C+rm[:,None]*N+rn[None,:], acc.to(C.dtype.element_ty))

def bench(fn,n=10):
    for _ in range(3): fn()
    torch.xpu.synchronize()
    t0=time.perf_counter()
    for _ in range(n): fn()
    torch.xpu.synchronize()
    return (time.perf_counter()-t0)/n*1000

M=N=K=1024
a=torch.randn(M,K,device='xpu',dtype=torch.float16)
b=torch.randn(K,N,device='xpu',dtype=torch.float16)
c=torch.empty(M,N,device='xpu',dtype=torch.float16)
fl=2*M*N*K
p("=== 干净环境下单测 ===")
ref = bench(lambda: torch.matmul(a,b))
p(f"torch.matmul fp16:   {ref:7.2f} ms  {fl/(ref/1000)/1e12:6.2f} TFLOP/s")
p("")
p("BM  BN  BK warps  ms     TFLOP/s   vs torch")
best=(1e9,None)
for bm,bn,bk in ((64,64,32),(64,64,64),(32,64,32),(128,64,32)):
    for nw in (4,8):
        try:
            grid=(M//bm,N//bn)
            f2=lambda bm=bm,bn=bn,bk=bk,nw=nw: mm3[grid](a,b,c,M,N,K,BM=bm,BN=bn,BK=bk,num_warps=nw,num_stages=2)
            t2=bench(f2,5)
            p(f"{bm:3d} {bn:3d} {bk:3d} {nw:4d}  {t2:6.2f}  {fl/(t2/1000)/1e12:6.2f}   {ref/t2:5.2f}x")
            if t2<best[0]: best=(t2,(bm,bn,bk,nw))
        except Exception as e:
            p(f"{bm:3d} {bn:3d} {bk:3d} {nw:4d}  FAIL {str(e)[:35]}")
p(f"\nBEST: {best[1]} -> {best[0]:.2f} ms ({ref/best[0]:.2f}x of torch)")
