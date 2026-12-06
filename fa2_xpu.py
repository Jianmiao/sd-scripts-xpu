"""
FlashAttention-2 (Triton) for Intel XPU —— 前向 + 反向，手写融合 kernel。

设计目标（按重要性排序）：
1. 不物化 N x N 的注意力矩阵。显存从 O(N^2) 降到 O(N)。
2. 反向用重算（recompute）代替存 P，前向只存 O 和 logsumexp。
3. 在线 softmax（online softmax / flash 算法），单遍扫描 K 即可。
4. 用 exp2 + 预先吸收 log2(e) 常数，避免每次 exp 的额外乘法。
5. BLOCK 分块内 accumulator 常驻寄存器，只有块进出时碰显存。

XPU 注意事项（实测得出）：
- 必须 PYTHONUTF8=1，否则 triton 读 driver.c 会 GBK 解码失败。
- tl.dot 要求 M/N >= 16；bf16 输入、fp32 累加可用。
- 不支持 tl.dot 的 trans 优化路径时用 tl.trans() 显式转置。

用法：
    from fa2_xpu import flash_attn_func
    out = flash_attn_func(q, k, v, causal=False)   # q k v: [B, H, N, D]
    自动反向：flash_attn_func 挂了 autograd.Function。
"""

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------- forward

@triton.jit
def _attn_fwd(
    Q, K, V, Out, L,                      # L: logsumexp, shape [B,H,N]
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    N_CTX, NH,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # 每个 program 负责一个 (query block, batch*head)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_b = off_hz // NH
    off_h = off_hz % NH

    q_offset = off_b * stride_qb + off_h * stride_qh
    k_offset = off_b * stride_kb + off_h * stride_kh
    v_offset = off_b * stride_vb + off_h * stride_vh
    o_offset = off_b * stride_ob + off_h * stride_oh

    Q_block_ptr = Q + q_offset
    K_block_ptr = K + k_offset
    V_block_ptr = V + v_offset
    O_block_ptr = Out + o_offset

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    # ---- 只读一次 Q 块，常驻寄存器
    q = tl.load(
        Q_block_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX,
        other=0.0,
    )

    # ---- 在线 softmax 的统计量
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # log2(e) 吸收进 scale，后面统一用 exp2
    qk_scale = sm_scale * 1.44269504

    if CAUSAL:
        hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX)
    else:
        hi = N_CTX

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = tl.load(
            K_block_ptr + (start_n + offs_n)[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=(start_n + offs_n)[None, :] < N_CTX,
            other=0.0,
        )
        # qk: [BLOCK_M, BLOCK_N]，只在这一步碰显存
        qk = tl.dot(q, k) * qk_scale

        # 列越界（N 不是 BLOCK 整数倍时）必须置 -inf：
        # 被 mask 的 K 读成 0，q·0 = 0 会在 softmax 里拿到假权重。
        qk = tl.where((start_n + offs_n)[None, :] < N_CTX, qk, float("-inf"))
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], qk, float("-inf"))

        # ---- 在线 softmax 更新（不存 P）
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)          # 旧累加器的重标定因子
        qk = tl.exp2(qk - m_new[:, None])     # 本块的 P，用完即丢
        l_i = l_i * alpha + tl.sum(qk, 1)
        acc = acc * alpha[:, None]

        v = tl.load(
            V_block_ptr + (start_n + offs_n)[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=(start_n + offs_n)[:, None] < N_CTX,
            other=0.0,
        )
        # softmax 在 fp32 算，但 tl.dot 要求两边同 dtype；转回 v 的精度再累加。
        acc = tl.dot(qk.to(v.dtype), v, acc)
        m_i = m_new

    # ---- 归一化并写出；L 存 logsumexp 供反向用
    acc = acc / l_i[:, None]
    tl.store(L + off_hz * N_CTX + offs_m, m_i + tl.log2(l_i), mask=offs_m < N_CTX)
    tl.store(
        O_block_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        acc,
        mask=offs_m[:, None] < N_CTX,
    )


# ---------------------------------------------------------------- backward

@triton.jit
def _attn_bwd_preprocess(O, DO, Delta, N_CTX, NH, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    # delta_i = rowsum(dO_i * O_i)，反向里反复用到，先算好存下来
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    o = tl.load(
        O + off_hz * N_CTX * HEAD_DIM + off_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=off_m[:, None] < N_CTX, other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + off_hz * N_CTX * HEAD_DIM + off_m[:, None] * HEAD_DIM + offs_d[None, :],
        mask=off_m[:, None] < N_CTX, other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, 1)
    tl.store(Delta + off_hz * N_CTX + off_m, delta, mask=off_m < N_CTX)


@triton.jit
def _attn_bwd_dkdv(
    Q, K, V, DO, DK, DV, L, Delta, sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    N_CTX, NH,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # 每个 program 负责一个 (key block, batch*head)，循环扫所有 query block
    start_n = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_b = off_hz // NH
    off_h = off_hz % NH

    qo = off_b * stride_qb + off_h * stride_qh
    ko = off_b * stride_kb + off_h * stride_kh
    vo = off_b * stride_vb + off_h * stride_vh
    doo = off_b * stride_dob + off_h * stride_doh
    dko = off_b * stride_dkb + off_h * stride_dkh
    dvo = off_b * stride_dvb + off_h * stride_dvh

    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    # K/V 块只读一次
    k = tl.load(
        K + ko + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=offs_n[:, None] < N_CTX, other=0.0,
    )
    v = tl.load(
        V + vo + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=offs_n[:, None] < N_CTX, other=0.0,
    )

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504

    if CAUSAL:
        lo_m = start_n * BLOCK_N
    else:
        lo_m = 0

    for start_m in range(lo_m, N_CTX, BLOCK_M):
        start_m = tl.multiple_of(start_m, BLOCK_M)
        q = tl.load(
            Q + qo + (start_m + offs_m)[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=(start_m + offs_m)[:, None] < N_CTX, other=0.0,
        )
        qkT = tl.dot(k, tl.trans(q))                     # [BLOCK_N, BLOCK_M]
        qkT = qkT * qk_scale
        qkT = tl.where((start_m + offs_m)[None, :] < N_CTX, qkT, float("-inf"))
        if CAUSAL:
            qkT = tl.where((start_m + offs_m)[None, :] >= offs_n[:, None], qkT, float("-inf"))

        l_i = tl.load(L + off_hz * N_CTX + (start_m + offs_m), mask=(start_m + offs_m) < N_CTX, other=0.0)
        pT = tl.exp2(qkT - l_i[None, :])

        do = tl.load(
            DO + doo + (start_m + offs_m)[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=(start_m + offs_m)[:, None] < N_CTX, other=0.0,
        )
        dv = tl.dot(pT.to(do.dtype), do, dv)             # dV += P^T @ dO

        dpT = tl.dot(v, tl.trans(do))                    # dP^T = V @ dO^T（同 dtype）
        delta_i = tl.load(Delta + off_hz * N_CTX + (start_m + offs_m), mask=(start_m + offs_m) < N_CTX, other=0.0)
        dsT = pT * (dpT - delta_i[None, :])              # dS^T = P^T * (dP^T - delta)
        dsT = dsT * sm_scale
        dk = tl.dot(dsT.to(q.dtype), q, dk)              # dK += dS^T @ Q

    tl.store(
        DK + dko + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(DK.dtype.element_ty), mask=offs_n[:, None] < N_CTX,
    )
    tl.store(
        DV + dvo + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(DV.dtype.element_ty), mask=offs_n[:, None] < N_CTX,
    )


@triton.jit
def _attn_bwd_dq(
    Q, K, V, DO, DQ, L, Delta, sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    N_CTX, NH,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # 每个 program 负责一个 (query block, batch*head)，循环扫 key block
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_b = off_hz // NH
    off_h = off_hz % NH

    qo = off_b * stride_qb + off_h * stride_qh
    ko = off_b * stride_kb + off_h * stride_kh
    vo = off_b * stride_vb + off_h * stride_vh
    doo = off_b * stride_dob + off_h * stride_doh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(
        Q + qo + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=offs_m[:, None] < N_CTX, other=0.0,
    )
    do = tl.load(
        DO + doo + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=offs_m[:, None] < N_CTX, other=0.0,
    )
    l_i = tl.load(L + off_hz * N_CTX + offs_m, mask=offs_m < N_CTX, other=0.0)
    delta_i = tl.load(Delta + off_hz * N_CTX + offs_m, mask=offs_m < N_CTX, other=0.0)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504

    if CAUSAL:
        hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX)
    else:
        hi = N_CTX

    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = tl.load(
            K + ko + (start_n + offs_n)[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=(start_n + offs_n)[:, None] < N_CTX, other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        qk = tl.where((start_n + offs_n)[None, :] < N_CTX, qk, float("-inf"))
        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], qk, float("-inf"))
        p = tl.exp2(qk - l_i[:, None])

        v = tl.load(
            V + vo + (start_n + offs_n)[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=(start_n + offs_n)[:, None] < N_CTX, other=0.0,
        )
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta_i[:, None])
        ds = ds * sm_scale
        dq = tl.dot(ds.to(k.dtype), k, dq)

    tl.store(
        DQ + qo + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        dq.to(DQ.dtype.element_ty), mask=offs_m[:, None] < N_CTX,
    )


# ---------------------------------------------------------------- wrapper

def _s(x):
    return x.stride() if x is not None else (0, 0, 0, 0)


class _FlashAttn2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale, BLOCK_M, BLOCK_N):
        B, H, N, D = q.shape
        out = torch.empty_like(q)
        lse = torch.empty((B, H, N), device=q.device, dtype=torch.float32)

        grid = (triton.cdiv(N, BLOCK_M), B * H)
        _attn_fwd[grid](
            q, k, v, out, lse, sm_scale,
            *_s(q), *_s(k), *_s(v), *_s(out),
            lse.stride(0), lse.stride(1), lse.stride(2),
            N, H,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D, CAUSAL=causal,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.causal = causal
        ctx.sm_scale = sm_scale
        # 反向的 tile 更大（同时要 q/k/v/do 和 fp32 的 P），
        # 在 64KB shared memory 上限下必须用更小的 block。
        ctx.blocks = (BLOCK_M, BLOCK_N, min(BLOCK_M, 32), min(BLOCK_N, 32))
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse = ctx.saved_tensors
        B, H, N, D = q.shape
        BLOCK_M, BLOCK_N, BWD_M, BWD_N = ctx.blocks
        causal, sm_scale = ctx.causal, ctx.sm_scale

        do = do.contiguous()
        delta = torch.empty((B, H, N), device=q.device, dtype=torch.float32)

        _attn_bwd_preprocess[(triton.cdiv(N, BWD_M), B * H)](
            out, do, delta, N, H, BLOCK_M=BWD_M, HEAD_DIM=D, num_warps=4,
        )

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        _attn_bwd_dkdv[(triton.cdiv(N, BWD_N), B * H)](
            q, k, v, do, dk, dv, lse, delta, sm_scale,
            *_s(q), *_s(k), *_s(v), *_s(do), *_s(dk), *_s(dv),
            N, H,
            BLOCK_M=BWD_M, BLOCK_N=BWD_N, HEAD_DIM=D, CAUSAL=causal,
            num_warps=4, num_stages=1,
        )
        _attn_bwd_dq[(triton.cdiv(N, BWD_M), B * H)](
            q, k, v, do, dq, lse, delta, sm_scale,
            *_s(q), *_s(k), *_s(v), *_s(do),
            N, H,
            BLOCK_M=BWD_M, BLOCK_N=BWD_N, HEAD_DIM=D, CAUSAL=causal,
            num_warps=4, num_stages=1,
        )
        return dq, dk, dv, None, None, None, None


def flash_attn_func(q, k, v, causal=False, sm_scale=None, BLOCK_M=64, BLOCK_N=64):
    """q/k/v: [B, H, N, D]，dtype 建议 fp16 或 bf16。返回 out。"""
    assert q.shape == k.shape == v.shape, "q/k/v must have identical shapes"
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if sm_scale is None:
        sm_scale = q.shape[-1] ** -0.5
    return _FlashAttn2.apply(q, k, v, causal, sm_scale, BLOCK_M, BLOCK_N)
