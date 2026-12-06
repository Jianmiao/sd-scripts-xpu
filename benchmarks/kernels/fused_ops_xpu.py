# -*- coding: utf-8 -*-
"""R2 (t-2) / R5 (t-12) fused elementwise kernels for Intel XPU (triton-xpu 3.x).

实现依据：.collab/proposals/R2-fusion-proposal.md（K1 §3.1/§5.1、K2 §3.2/§5.3）
+ .collab/proposals/R5-proposal.md（K3 §B1/§B2）+ Lead 派工说明。

K1 fused_rmsnorm  : 复刻 library/anima_models.py:303-320 RMSNorm 语义
                    mean(x^2)+eps → rsqrt → 乘回 → round(dtype) → × fp32 weight（单次舍入）
                    布局：head (B,S,H,Dh=64) 与 hidden (N,D) 统一按 (rows, D) 处理。
K2 fused_rope     : 复刻 anima_models.py:207-247 _apply_rotary_pos_emb_base 核心
                    （NeoX chunk half-split、bshd、rot_dim==head_dim 满维旋转）。
                    输入 x (B,S,H,D) bf16/fp16；freqs (S,1,1,D) 或 (1,S,1,D) fp32
                    （前者是模型 compute_qkv 收到的布局，后者是 bshd transpose 后布局，
                    wrapper 统一归一成 (S,D) 表，二者均零拷贝或小表拷贝）。
                    cos/sin 在 kernel 内由 freqs 以 fp32 计算后转输入 dtype
                    （与 eager 的 cos_.to(t.dtype) 一致），随后的乘加按 eager 的
                    逐 op 舍入阶梯复刻 —— 与 eager 逐位对齐是本实现的取舍
                    （提案 §5.4 退档方向；单次舍入 fp32 变体见提案 §3.2，容差更薄）。
K3 fused_adaln    : R5 (t-12)。fused LayerNorm(no-affine, eps 外传, fp32 累计) +
                    AdaLN 调制 y = n·(1+scale) + shift（提案 §B1.1）。
                    x (B,T,H,W,D)；scale/shift (B,T,1,1,D) → 零拷贝视图 (G=B·T, D)；
                    GROUP=H·W=x.shape[2]·x.shape[3]（R5 §1.2 修正公式，展平后连续
                    H·W 行共享一个调制组）。autograd 闭式反传（提案 §B1.2）：
                    dx = rstd·(dn − mean(dn) − n·mean(dn·n))，dn = g·(1+s)；
                    dscale/dshift 为组内列归约，用确定性两级归约（每程序部分和
                    写 (n_progs, D) fp32 缓冲 + 二次归约 kernel 顺序求和），
                    禁止 tl.atomic_add —— adaln_modulation 默认吃 rank-16 LoRA
                    （R5 §1.3），dscale/dshift 是默认路径必选件，确定性保证 K123
                    臂 loss 逐位门可复现。
autograd          : K1 闭式反传（dx + dW，dW 用每程序部分和 + tl.atomic_add）；
                    K2 反传 = R(-theta)·dout（同一 kernel BACKWARD 分支，广义非对称表
                    形式：dx_lo = g_lo*c_lo + g_hi*s_hi，dx_hi = g_hi*c_hi - g_lo*s_lo，
                    对称表（本模型 cat([...]*2) 保证）退化为仅 sin 取反）；
                    K3 闭式反传（dx + dscale/dshift，两级确定性归约，无 atomic）。

硬约束：无 tl.dot；无 torch.compile；Triton kernel 输入 fp16/bf16（K3 另收 fp32
供 fp32 严格门测试）、内部 fp32 累计。
"""

import torch
import triton
import triton.language as tl

__all__ = ["fused_rmsnorm", "fused_rope", "fused_adaln_layernorm"]

_ROWS_PER_PROG = 8        # K1：每程序行数（提案 §4.2：ROWS ∈ {4,8,16} 微调，默认 8）
_ROPE_BLOCK_ROWS = 32     # K2：每程序行数（提案 §4.2：对齐一个 (s) 组，频率表 L2 友好）


# ---------------------------------------------------------------------------
# K1 fused RMSNorm
# ---------------------------------------------------------------------------

@triton.jit
def _rmsnorm_fwd_kernel(X, W, Y, RSTD, n_rows,
                        D: tl.constexpr, INV_D: tl.constexpr, EPS: tl.constexpr,
                        ROWS: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_D)
    rmask = rows < n_rows
    cmask = cols < D
    m2 = rmask[:, None] & cmask[None, :]

    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=1)                       # fp32 行内归约
    rstd = tl.rsqrt(ss * INV_D + EPS)                # mean(x^2)+eps → rsqrt
    tl.store(RSTD + rows, rstd, mask=rmask)          # 反传旁路（fp32）
    w = tl.load(W + cols, mask=cmask, other=0.0)     # fp32 weight
    y = (x * rstd[:, None]) * w[None, :]             # fp32 乘完单次舍入（提案 §3.1）
    tl.store(Y + rows[:, None] * D + cols[None, :], y.to(Y.dtype.element_ty), mask=m2)


@triton.jit
def _rmsnorm_bwd_kernel(X, W, G, RSTD, DX, DW, n_rows,
                        D: tl.constexpr, INV_D: tl.constexpr,
                        ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
                        NEED_DX: tl.constexpr, NEED_DW: tl.constexpr):
    # 提案 §5.1：dx_i = r*(w_i*g_i - x_i*r^2*c1/D)，c1 = Σ_j w_j*g_j*x_j（fp32 行内归约）
    #            dW_i = Σ_rows x_i*r*g_i（列归约 → 每程序部分和 + atomic_add）
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_D)
    rmask = rows < n_rows
    cmask = cols < D
    m2 = rmask[:, None] & cmask[None, :]

    x = tl.load(X + rows[:, None] * D + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    g = tl.load(G + rows[:, None] * D + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)
    w = tl.load(W + cols, mask=cmask, other=0.0)

    if NEED_DW:
        dw_part = tl.sum(x * rstd[:, None] * g, axis=0)      # (BLOCK_D,) fp32 部分和
        tl.atomic_add(DW + cols, dw_part, mask=cmask)
    if NEED_DX:
        c1 = tl.sum(w[None, :] * g * x, axis=1)              # (ROWS,)
        c1d = c1 * INV_D
        r2 = rstd * rstd
        dx = rstd[:, None] * (w[None, :] * g - x * r2[:, None] * c1d[:, None])
        tl.store(DX + rows[:, None] * D + cols[None, :], dx.to(DX.dtype.element_ty), mask=m2)


def _as_rows2d(x, d):
    """保证末维=d 且整体连续；返回 (同形连续张量, (rows,d) 视图)。"""
    xc = x if x.is_contiguous() else x.contiguous()
    return xc, xc.reshape(-1, d)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        d = weight.numel()
        assert x.dtype in (torch.float16, torch.bfloat16), "fused RMSNorm 仅支持 fp16/bf16 输入"
        assert weight.dtype == torch.float32, "fused RMSNorm 要求 fp32 weight"
        assert x.shape[-1] == d and x.ndim >= 1
        xc, x2 = _as_rows2d(x, d)
        n_rows = x2.shape[0]
        y2 = torch.empty_like(x2)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x2.device)
        grid = (triton.cdiv(n_rows, _ROWS_PER_PROG),)
        _rmsnorm_fwd_kernel[grid](
            x2, weight, y2, rstd, n_rows,
            D=d, INV_D=1.0 / d, EPS=float(eps),
            ROWS=_ROWS_PER_PROG, BLOCK_D=triton.next_power_of_2(d),
            num_warps=4,
        )
        ctx.save_for_backward(x2, weight, rstd)
        ctx._d = d
        ctx._x_shape = tuple(x.shape)
        return y2.reshape(ctx._x_shape)

    @staticmethod
    def backward(ctx, grad_out):
        x2, weight, rstd = ctx.saved_tensors
        d = ctx._d
        needs_x, needs_w, _ = ctx.needs_input_grad
        _, g2 = _as_rows2d(grad_out, d)
        n_rows = x2.shape[0]
        dx = torch.empty_like(x2) if needs_x else None
        dw = torch.zeros((d,), dtype=torch.float32, device=x2.device) if needs_w else None
        grid = (triton.cdiv(n_rows, _ROWS_PER_PROG),)
        _rmsnorm_bwd_kernel[grid](
            x2, weight, g2, rstd, dx, dw, n_rows,
            D=d, INV_D=1.0 / d,
            ROWS=_ROWS_PER_PROG, BLOCK_D=triton.next_power_of_2(d),
            NEED_DX=needs_x, NEED_DW=needs_w,
            num_warps=4,
        )
        dx_full = dx.reshape(ctx._x_shape) if needs_x else None
        return dx_full, dw, None


def fused_rmsnorm(x, weight, eps):
    """K1：fused RMSNorm。x (..., D) bf16/fp16 连续；weight (D,) fp32；eps float。"""
    return _FusedRMSNorm.apply(x, weight, eps)


# ---------------------------------------------------------------------------
# K2 fused RoPE (NeoX, bshd, rot_dim == head_dim)
# ---------------------------------------------------------------------------

@triton.jit
def _rope_kernel(X, TAB, Y, n_rows, S,
                 HEADS: tl.constexpr, HALF: tl.constexpr,
                 BACKWARD: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    # 行布局 (B,S,H,D)：row = b*S*H + s*H + h → s = (row // H) % S
    # 频率表 TAB (S,D) fp32（rope_emb (S,1,1,D) 或 (1,S,1,D) 的归一视图），L2 常驻。
    # cos/sin fp32 现算 → .to(输入 dtype)（复刻 eager cos_.to(t.dtype)）→ 逐 op 舍入阶梯。
    pid = tl.program_id(0)
    r = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    rmask = r < n_rows
    h = tl.arange(0, HALF)
    D: tl.constexpr = 2 * HALF
    s = (r // HEADS) % S

    x_lo = tl.load(X + r[:, None] * D + h[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    x_hi = tl.load(X + r[:, None] * D + HALF + h[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    f_lo = tl.load(TAB + s[:, None] * D + h[None, :], mask=rmask[:, None], other=0.0)
    f_hi = tl.load(TAB + s[:, None] * D + HALF + h[None, :], mask=rmask[:, None], other=0.0)

    dt = X.dtype.element_ty
    c_lo = tl.cos(f_lo).to(dt).to(tl.float32)
    s_lo = tl.sin(f_lo).to(dt).to(tl.float32)
    c_hi = tl.cos(f_hi).to(dt).to(tl.float32)
    s_hi = tl.sin(f_hi).to(dt).to(tl.float32)

    if BACKWARD:
        # 广义（两半角可不同）R^T 形式（提案 §5.3）：dx_j = g_j*c_j - eps_j*s_p(j)*g_p(j)
        # 对称表（本模型）下即「前向阶梯把 sin 取反」= R(-theta)·dout。
        g1_lo = (x_lo * c_lo).to(dt).to(tl.float32)
        gz_lo = (x_lo * s_lo).to(dt).to(tl.float32)
        g1_hi = (x_hi * c_hi).to(dt).to(tl.float32)
        gz_hi = (x_hi * s_hi).to(dt).to(tl.float32)
        y_lo = (g1_lo + gz_hi).to(dt)
        y_hi = (g1_hi - gz_lo).to(dt)
    else:
        # 前向：y = t*cos_ + rotate_half(t)*sin_（anima_models.py:246），逐 op 舍入阶梯
        t1_lo = (x_lo * c_lo).to(dt).to(tl.float32)
        t2_lo = (x_hi * s_lo).to(dt).to(tl.float32)
        y_lo = (t1_lo - t2_lo).to(dt)
        t1_hi = (x_hi * c_hi).to(dt).to(tl.float32)
        t2_hi = (x_lo * s_hi).to(dt).to(tl.float32)
        y_hi = (t1_hi + t2_hi).to(dt)

    tl.store(Y + r[:, None] * D + h[None, :], y_lo, mask=rmask[:, None])
    tl.store(Y + r[:, None] * D + HALF + h[None, :], y_hi, mask=rmask[:, None])


def _norm_freqs_table(rope_emb, d, seq_len):
    """(S,1,1,D) 或 (1,S,1,D) fp32 → (S,D) 连续 fp32 表（eager 的 freqs[:S] 语义）。"""
    assert rope_emb.dtype == torch.float32 and rope_emb.ndim == 4, "rope_emb 须为 4D fp32"
    assert rope_emb.shape[-1] == d, "rot_dim != head_dim 不支持（本实现仅满维旋转）"
    if rope_emb.shape[0] == 1:
        assert rope_emb.shape[2] == 1 and rope_emb.shape[1] >= seq_len, \
            f"freqs 序列长 {rope_emb.shape[1]} < 输入序列长 {seq_len}"
    else:
        assert rope_emb.shape[1] == 1 and rope_emb.shape[2] == 1 and rope_emb.shape[0] >= seq_len, \
            f"freqs 序列长 {rope_emb.shape[0]} < 输入序列长 {seq_len}"
    tab = rope_emb.reshape(-1, d)[:seq_len]
    return tab if tab.is_contiguous() else tab.contiguous()


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rope_emb):
        assert x.ndim == 4, "fused RoPE 输入须为 (B,S,H,D)"
        assert x.dtype in (torch.float16, torch.bfloat16), "fused RoPE 仅支持 fp16/bf16 输入"
        b, s, heads, d = x.shape
        assert d % 2 == 0
        tab = _norm_freqs_table(rope_emb, d, s)
        xc = x if x.is_contiguous() else x.contiguous()
        y = torch.empty_like(xc)
        n_rows = b * s * heads
        grid = (triton.cdiv(n_rows, _ROPE_BLOCK_ROWS),)
        _rope_kernel[grid](
            xc, tab, y, n_rows, s,
            HEADS=heads, HALF=d // 2,
            BACKWARD=False, BLOCK_ROWS=_ROPE_BLOCK_ROWS,
            num_warps=4,
        )
        ctx.save_for_backward(tab)   # 表是 rope_emb 的视图/小拷贝；反传时同一 kernel 重算 sincos
        ctx._dims = (s, heads, d)
        return y

    @staticmethod
    def backward(ctx, grad_out):
        (tab,) = ctx.saved_tensors
        s, heads, d = ctx._dims
        gc = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.empty_like(gc)
        n_rows = gc.numel() // d
        grid = (triton.cdiv(n_rows, _ROPE_BLOCK_ROWS),)
        _rope_kernel[grid](
            gc, tab, dx, n_rows, s,
            HEADS=heads, HALF=d // 2,
            BACKWARD=True, BLOCK_ROWS=_ROPE_BLOCK_ROWS,
            num_warps=4,
        )
        return dx, None


def fused_rope(x, rope_emb):
    """K2：fused RoPE。x (B,S,H,D) bf16/fp16；rope_emb (S,1,1,D) 或 (1,S,1,D) fp32。

    不支持对 rope_emb 求导（频率表在模型里是 requires_grad=False 的 buffer 链，
    提案 §5.3 第 2 点）。
    """
    if rope_emb.requires_grad:
        raise ValueError("fused_rope 不支持对 rope_emb 求导（频率表无参数，见提案 §5.3）")
    return _FusedRoPE.apply(x, rope_emb)


# ---------------------------------------------------------------------------
# K3 fused AdaLN-LayerNorm (R5, t-12)
# ---------------------------------------------------------------------------

_ADALN_REDUCE_BLOCK_C = 256   # 二次归约 kernel 每程序列宽（D=2048 → 8 程序 × G）
_ADALN_REDUCE_P_TILE = 8      # 二次归约 kernel 每次迭代装载的部分和行数


@triton.jit
def _adaln_fwd_kernel(X, SCALE, SHIFT, Y, MU, RSTD, group, progs_per_g,
                      D: tl.constexpr, INV_D: tl.constexpr, EPS: tl.constexpr,
                      ROWS: tl.constexpr, BLOCK_D: tl.constexpr):
    # 网格 (G*progs_per_g)；程序 (g, j) 处理组 g 内 [j*ROWS, j*ROWS+ROWS) 行。
    # 组内行在展平 (B·T·H·W, D) 后连续 → 整程序共享同一 (scale, shift) 组行，
    # scale/shift 每程序只装载一次。GROUP=H·W（R5 提案 §1.2 修正公式）。
    # 行内：μ/v biased 方差/rsqrt 全 fp32（nn.LayerNorm(affine=False) 同口径），
    # y = n·(1+s)+shift 全 fp32 单次舍入（提案 §B1.1 主案）。
    pid = tl.program_id(0)
    g = pid // progs_per_g
    j = pid % progs_per_g
    row0 = g * group + j * ROWS
    row_end = (g + 1) * group
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    s = tl.load(SCALE + g * D + cols, mask=cmask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT + g * D + cols, mask=cmask, other=0.0).to(tl.float32)
    o = 1.0 + s
    for i in tl.static_range(ROWS):
        r = row0 + i
        rm = r < row_end
        m = cmask & rm
        x = tl.load(X + r * D + cols, mask=m, other=0.0).to(tl.float32)
        mu = tl.sum(x, axis=0) * INV_D
        xc = tl.where(m, x - mu, 0.0)           # 无效行/列置零，避免污染方差
        var = tl.sum(xc * xc, axis=0) * INV_D   # biased 方差
        rstd = tl.rsqrt(var + EPS)
        y = (xc * rstd) * o + sh
        tl.store(Y + r * D + cols, y.to(Y.dtype.element_ty), mask=m)
        tl.store(MU + r, mu, mask=rm)           # 反传旁路（fp32，提案 §B1.1）
        tl.store(RSTD + r, rstd, mask=rm)


@triton.jit
def _adaln_bwd_kernel(X, SCALE, GOUT, MU, RSTD, DX, PART_DS, PART_DSH,
                      group, progs_per_g,
                      D: tl.constexpr, INV_D: tl.constexpr,
                      ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
                      NEED_DX: tl.constexpr, NEED_DS: tl.constexpr,
                      NEED_DSH: tl.constexpr):
    # 闭式反传（提案 §B1.2）：dn = g·(1+s)；
    # dx = rstd·(dn − mean_D(dn) − n·mean_D(dn·n))（affine=False LN 反传，行内 2 归约）；
    # dscale_g = Σ_{rows∈g} g·n、dshift_g = Σ_{rows∈g} g（组内列归约）。
    # 两级确定性归约（提案 §B1.3）：每程序部分和写 (n_progs, D) fp32 缓冲的专属行
    # （无竞争、无 atomic_add），二次归约 kernel 按固定顺序求和 → 逐位可复现。
    pid = tl.program_id(0)
    g = pid // progs_per_g
    j = pid % progs_per_g
    row0 = g * group + j * ROWS
    row_end = (g + 1) * group
    cols = tl.arange(0, BLOCK_D)
    cmask = cols < D
    s = tl.load(SCALE + g * D + cols, mask=cmask, other=0.0).to(tl.float32)
    o = 1.0 + s
    acc_ds = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_dsh = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for i in tl.static_range(ROWS):
        r = row0 + i
        rm = r < row_end
        m = cmask & rm
        x = tl.load(X + r * D + cols, mask=m, other=0.0).to(tl.float32)
        gy = tl.load(GOUT + r * D + cols, mask=m, other=0.0).to(tl.float32)
        mu = tl.load(MU + r, mask=rm, other=0.0)
        rstd = tl.load(RSTD + r, mask=rm, other=0.0)
        n = tl.where(m, (x - mu) * rstd, 0.0)
        dn = gy * o
        if NEED_DX:
            c1 = tl.sum(dn, axis=0) * INV_D
            c2 = tl.sum(dn * n, axis=0) * INV_D
            dx = rstd * (dn - c1 - n * c2)
            tl.store(DX + r * D + cols, dx.to(DX.dtype.element_ty), mask=m)
        if NEED_DS:
            acc_ds += gy * n
        if NEED_DSH:
            acc_dsh += gy
    if NEED_DS:
        tl.store(PART_DS + pid * D + cols, acc_ds, mask=cmask)
    if NEED_DSH:
        tl.store(PART_DSH + pid * D + cols, acc_dsh, mask=cmask)


@triton.jit
def _adaln_reduce_kernel(PART, OUT, progs_per_g,
                         D: tl.constexpr, BLOCK_C: tl.constexpr, P_TILE: tl.constexpr):
    # 二级归约：把 (G, progs_per_g, D) fp32 部分和沿 progs_per_g 维求和 → (G, D)。
    # 单程序内按固定 p 顺序 P_TILE 行装载 + 块内树归约 → 逐位确定（无 atomic）。
    pid = tl.program_id(0)
    CB = (D + BLOCK_C - 1) // BLOCK_C
    g = pid // CB
    cb = pid % CB
    cols = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < D
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    base = PART + g * progs_per_g * D
    for p0 in range(0, progs_per_g, P_TILE):
        ps = p0 + tl.arange(0, P_TILE)
        pm = ps < progs_per_g
        tile = tl.load(base + ps[:, None] * D + cols[None, :],
                       mask=pm[:, None] & cmask[None, :], other=0.0)
        acc += tl.sum(tile, axis=0)
    tl.store(OUT + g * D + cols, acc, mask=cmask)


class _FusedAdaLNLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift, eps, group):
        assert x.ndim == 5, "fused AdaLN-LayerNorm 输入须为 (B,T,H,W,D)"
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32), \
            "fused AdaLN-LayerNorm 仅支持 fp16/bf16/fp32 输入"
        assert scale.dtype == shift.dtype, "scale/shift dtype 须一致"
        b, t, h, w, d = x.shape
        assert tuple(scale.shape) == (b, t, 1, 1, d) and tuple(shift.shape) == (b, t, 1, 1, d), \
            f"scale/shift 须为 (B,T,1,1,D)={b,t,1,1,d}，收到 {tuple(scale.shape)}"
        assert group == h * w, \
            f"K3 group 口径应为 H·W={h * w}（R5 提案 §1.2 修正公式），收到 {group}"
        g = b * t
        rows = b * t * h * w
        progs_per_g = triton.cdiv(group, _ROWS_PER_PROG)
        # reshape 在连续时是零拷贝视图（引用输入激活存储），非连续时自动拷贝到标准
        # (B,T,H,W,D) 行主序 —— 组映射「连续 H·W 行共享一组」在两种情况下都成立。
        x2 = x.reshape(rows, d)
        s2 = scale.reshape(g, d)
        sh2 = shift.reshape(g, d)
        y2 = torch.empty_like(x2)
        mu = torch.empty((rows,), dtype=torch.float32, device=x2.device)
        rstd = torch.empty((rows,), dtype=torch.float32, device=x2.device)
        grid = (g * progs_per_g,)
        _adaln_fwd_kernel[grid](
            x2, s2, sh2, y2, mu, rstd, group, progs_per_g,
            D=d, INV_D=1.0 / d, EPS=float(eps),
            ROWS=_ROWS_PER_PROG, BLOCK_D=triton.next_power_of_2(d),
            num_warps=8 if d > 512 else 4,
        )
        ctx.save_for_backward(x2, s2, sh2, mu, rstd)
        ctx._meta = (tuple(x.shape), tuple(scale.shape), tuple(shift.shape),
                     int(group), int(progs_per_g), int(g), int(d))
        return y2.reshape(tuple(x.shape))

    @staticmethod
    def backward(ctx, grad_out):
        x2, s2, sh2, mu, rstd = ctx.saved_tensors
        x_shape, scale_shape, shift_shape, group, progs_per_g, g, d = ctx._meta
        needs_x, needs_s, needs_sh = ctx.needs_input_grad[:3]
        _, g2 = _as_rows2d(grad_out, d)
        n_progs = g * progs_per_g
        dx = torch.empty_like(x2) if needs_x else x2          # 未用时的占位指针
        part_ds = torch.empty((n_progs, d), dtype=torch.float32, device=x2.device) if needs_s else x2
        part_dsh = torch.empty((n_progs, d), dtype=torch.float32, device=x2.device) if needs_sh else x2
        grid = (n_progs,)
        _adaln_bwd_kernel[grid](
            x2, s2, g2, mu, rstd, dx, part_ds, part_dsh, group, progs_per_g,
            D=d, INV_D=1.0 / d,
            ROWS=_ROWS_PER_PROG, BLOCK_D=triton.next_power_of_2(d),
            NEED_DX=needs_x, NEED_DS=needs_s, NEED_DSH=needs_sh,
            num_warps=8 if d > 512 else 4,
        )
        dscale = dshift = None
        if needs_s or needs_sh:
            cb = triton.cdiv(d, _ADALN_REDUCE_BLOCK_C)
            rgrid = (g * cb,)
            if needs_s:
                ds = torch.empty((g, d), dtype=torch.float32, device=x2.device)
                _adaln_reduce_kernel[rgrid](
                    part_ds, ds, progs_per_g,
                    D=d, BLOCK_C=_ADALN_REDUCE_BLOCK_C, P_TILE=_ADALN_REDUCE_P_TILE,
                    num_warps=4,
                )
                dscale = ds.to(s2.dtype).reshape(scale_shape)
            if needs_sh:
                dsh = torch.empty((g, d), dtype=torch.float32, device=x2.device)
                _adaln_reduce_kernel[rgrid](
                    part_dsh, dsh, progs_per_g,
                    D=d, BLOCK_C=_ADALN_REDUCE_BLOCK_C, P_TILE=_ADALN_REDUCE_P_TILE,
                    num_warps=4,
                )
                dshift = dsh.to(sh2.dtype).reshape(shift_shape)
        return (dx.reshape(x_shape) if needs_x else None,
                dscale, dshift, None, None)


def fused_adaln_layernorm(x, scale, shift, eps, group):
    """K3：fused LayerNorm(no-affine) + AdaLN 调制 y = LN(x)·(1+scale) + shift。

    x (B,T,H,W,D) bf16/fp16（fp32 仅限 fp32 严格门测试）；scale/shift (B,T,1,1,D)
    与 x 同 dtype；eps 外传（模型 nn.LayerNorm(affine=False, eps=1e-6)）；
    group = H·W = x.shape[2]·x.shape[3]（R5 提案 §1.2 修正公式）。
    反传：dx 闭式 + dscale/dshift 确定性两级归约（无 atomic_add，逐位可复现）。
    """
    return _FusedAdaLNLayerNorm.apply(x, scale, shift, float(eps), int(group))
