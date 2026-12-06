# -*- coding: utf-8 -*-
"""R2 (t-2) / R5 (t-12) fused kernels 正确性门：K1 fused RMSNorm + K2 fused RoPE + K3 fused AdaLN-LayerNorm。

参考实现 = library/anima_models.py 的真实 RMSNorm 类 / apply_rotary_pos_emb /
nn.LayerNorm(affine=False)·(1+scale)+shift 链（eager）。
门限沿用 benchmarks/check_op.py TOL 表（fp32 1e-4 / fp16 2e-2 / bf16 3e-2 max abs err）。

覆盖（派工说明范围 + R2 提案 §7 + R5 提案 §B3）：
- shape：S ∈ {100, 1024, 16384}（含非对齐 S=100）、H=32、Dh=64；dtype fp16 + bf16
- K1 双布局：head (1,S,32,64) 与 hidden (N,64)；外加 (N,100) 非二次幂 D 稳健性用例
- K2 非对称频率表用例（提案 §7.2：防实现偷用对称性）+ (1,S,1,D) 输入布局用例
- 前向 + 梯度对照（K1：dx/dW；K2：dq/dk，频率无参数）
- 接入回归：ANIMA_XPU_FUSED_OPS 关闭时 compute_qkv 与原路径 bitwise 一致（提案 §7.5）；
  开启时 compute_qkv 端到端 max abs err（提案 §7.4）
- 顺手 microbench：fused vs eager 单实例（S=16384, bf16）
- K3（R5 t-12）：S∈{100,4096} + G>1/GROUP=1/尾行 + fp32 严格门 + 确定性逐位 +
  谓词回退矩阵 + Block/FinalLayer 接入（flag off bitwise / flag on TOL）+
  K3→K1/K2 链边界 + 微基准（eager LN+apply 链 vs fused，S=4096 bf16，
  fwd 与 fwd+bwd）+ B4 双界外推核对 + speedup≥1.0x 门

量级说明：TOL 表是绝对误差门，按 O(1) 量级校准；bf16/fp16 舍入是相对的，
1 ulp 在 |v|≈4 时已是 ~0.03。因此测试把输出量级压到 O(1)-O(3)
（K1 用 ~0.2-0.5 的 weight、K2 用 0.5x 输入 / 0.3x 梯度注入、K3 用 (1+scale)≈0.15±0.05
—— LN 输出尺度不变，(1+scale)/shift 是唯一量级把手；接入用例把
q_norm/k_norm.weight 缩到 0.3），使 1-2 ulp 的实现差异落在门限内 2x 以上；
公式级 bug 的误差是 O(量级)，仍远超门限，门的有效性不变。
K3 的 dscale/dshift 是 sqrt(rows) 量级的组归约（K1 dW 同款），绝对门按参考幅值
缩放（atol = max(TOL, 1e-2·|ref|max)）；fp32 模式走 rel≤1e-3 严格门（提案 §B3.3）。

运行：PYTHONUTF8=1 venv/Scripts/python.exe benchmarks/test_fused_ops.py [r2|k3|all]
"""

import os

os.environ.setdefault("PYTHONUTF8", "1")

import importlib
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT, os.path.join(HERE, "kernels")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import triton  # noqa: E402
from einops import rearrange  # noqa: E402

import bench_lib  # noqa: E402
import fused_ops_xpu as fo  # noqa: E402
from check_op import CheckReport, TOL  # noqa: E402

# 参考实现：真实 RMSNorm 类与 apply_rotary_pos_emb（import 前已设 PYTHONUTF8）
import library.anima_models as am  # noqa: E402

DEV = torch.device("xpu")
H, DH = 32, 64
EPS = 1e-6              # 模型里 q_norm/k_norm 的 eps（anima_models.py:398/401）
G_SCALE = 0.3           # 梯度注入幅度（量级控制，见文件头说明）
K2_X_SCALE = 0.5        # K2 输入幅度
S_LIST = (100, 1024, 16384)
DTYPES = (torch.bfloat16, torch.float16)

# K3 量级把手（见文件头）：o=1+scale≈0.15±0.05、shift σ=0.05 → |y| ≲ 1.3
K3_S_CENTER = -0.85
K3_S_SIG = 0.05
K3_SH_SIG = 0.05
# B4 双界外推常量（R5 提案 §B4）：3 调用/块 × fwd 2 次（含 checkpoint 重算）× 28 块 + bwd 84 次
K3_FWD_CALLS_PER_STEP = 3 * 2 * 28
K3_BWD_CALLS_PER_STEP = 3 * 1 * 28
K3_BASELINE_WALL_S = 51.08  # Phase 4 实测 steps2-4 合池基线
K3_B4_BAND_PCT = (0.26, 1.7)


def p(msg=""):
    bench_lib.p(msg)


class RecReport(CheckReport):
    """在 CheckReport 基础上记录每条 check 的数值，供账本使用。"""

    def __init__(self, label=""):
        super().__init__(label)
        self.rows = []

    def _one(self, name, got, ref, atol=None):
        super()._one(name, got, ref, atol)
        m = (got.detach().float() - ref.detach().float()).abs().max().item()
        self.rows.append({
            "name": name,
            "max_abs": round(m, 6),
            "atol": round(TOL.get(got.dtype, 1e-2) if atol is None else atol, 6),
            "dtype": str(got.dtype).split(".")[-1],
        })

    def raw(self, name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        p(f"{tag} {self.label}:{name} {detail}")
        self.rows.append({"name": name, "ok": ok, "detail": detail})
        if ok:
            self.n_pass += 1
        else:
            self.n_fail += 1


def _dt_name(dtype):
    return str(dtype).split(".")[-1]


def _seed(*parts):
    torch.manual_seed(abs(hash(parts)) % (2 ** 31))


# ---------------------------------------------------------------------------
# K1 fused RMSNorm
# ---------------------------------------------------------------------------

def check_k1(rep, dtype, S, layout, D=DH):
    """K1 前向 + dx + dW 对照参考（真实 RMSNorm 类）。"""
    _seed("k1", layout, S, D, _dt_name(dtype))
    shape = (1, S, H, D) if layout == "head" else (S * H, D)
    x = torch.randn(shape, device=DEV, dtype=torch.float32).to(dtype)
    # weight 量级 0.2±0.1：RMSNorm 输出 |n·w| ≲ 3（TOL 表按 O(1) 校准，见文件头）
    w = 0.2 + 0.1 * torch.randn(D, device=DEV, dtype=torch.float32)
    g = (G_SCALE * torch.randn(shape, device=DEV, dtype=torch.float32)).to(dtype)

    # eager 参考（真实类，eps=1e-6 与模型 q_norm/k_norm 一致）
    mod = am.RMSNorm(D, eps=EPS).to(DEV)
    with torch.no_grad():
        mod.weight.copy_(w)
    x_r = x.detach().clone().requires_grad_(True)
    y_r = mod(x_r)
    (y_r * g).sum().backward()

    # fused
    x_f = x.detach().clone().requires_grad_(True)
    w_f = w.detach().clone().requires_grad_(True)
    y_f = fo.fused_rmsnorm(x_f, w_f, EPS)
    (y_f * g).sum().backward()

    tag = f"K1/{layout}/S={S}/D={D}/{_dt_name(dtype)}"
    rep.check(f"{tag} fwd", y_f, y_r)
    rep.check(f"{tag} dx", x_f.grad, x_r.grad)
    # dW 是 sqrt(rows) 量级的列归约；fused 用全精度 n（提案 §5.1）而 eager autograd
    # 的参考里 n 有一次 bf16 舍入，差异按相对 ~2^-8 量级积累，绝对门按参考幅值缩放。
    dw_ref = mod.weight.grad
    atol_dw = max(TOL[torch.float32], 1e-2 * dw_ref.abs().max().item())
    rep.check(f"{tag} dW", w_f.grad, dw_ref, atol=atol_dw)


# ---------------------------------------------------------------------------
# K2 fused RoPE
# ---------------------------------------------------------------------------

def make_freqs(S, asymmetric=False):
    """构造 (S,1,1,D) fp32 频率表，复刻模型布局（generate_embeddings 输出形状）。"""
    half = torch.randn(S, DH // 2, device=DEV, dtype=torch.float32) * 3.0
    other = torch.randn(S, DH // 2, device=DEV, dtype=torch.float32) * 3.0
    tab = torch.cat([half, other], dim=-1) if asymmetric else torch.cat([half, half], dim=-1)
    return tab.view(S, 1, 1, DH)


def check_k2(rep, dtype, S, asymmetric=False, freqs_layout="S11D"):
    """K2 前向 + dq/dk 对照参考（真实 apply_rotary_pos_emb）。"""
    _seed("k2", S, _dt_name(dtype), asymmetric, freqs_layout)
    freqs = make_freqs(S, asymmetric)
    freqs_in = freqs.transpose(0, 1) if freqs_layout == "1S1D" else freqs
    x = (K2_X_SCALE * torch.randn((1, S, H, DH), device=DEV, dtype=torch.float32)).to(dtype)
    g = (G_SCALE * torch.randn((1, S, H, DH), device=DEV, dtype=torch.float32)).to(dtype)

    q_r = x.detach().clone().requires_grad_(True)
    y_r = am.apply_rotary_pos_emb(q_r, freqs, tensor_format="bshd", fused=False)
    (y_r * g).sum().backward()

    q_f = x.detach().clone().requires_grad_(True)
    y_f = fo.fused_rope(q_f, freqs_in)
    (y_f * g).sum().backward()

    tag = f"K2/S={S}/{_dt_name(dtype)}"
    if asymmetric:
        tag += "/asym"
    if freqs_layout != "S11D":
        tag += f"/{freqs_layout}"
    rep.check(f"{tag} fwd", y_f, y_r)
    rep.check(f"{tag} dq", q_f.grad, q_r.grad)


# ---------------------------------------------------------------------------
# 接入回归（提案 §7.4/§7.5）
# ---------------------------------------------------------------------------

def check_integration(rep):
    S = 1024
    _seed("intg", S)
    rope = make_freqs(S)
    x0 = torch.randn((1, S, 2048), device=DEV, dtype=torch.float32).to(torch.bfloat16)
    gq = (G_SCALE * torch.randn((1, S, H, DH), device=DEV, dtype=torch.float32)).to(torch.bfloat16)

    def build(attn_ref=None):
        attn = am.Attention(query_dim=2048, n_heads=H, head_dim=DH, qkv_format="bshd").to(DEV)
        # 对齐真实模型 dtype 布局：线性层 bf16（transformer_dtype），
        # RMSNorm weight 保持 fp32（anima_utils 按 ndim==1 保高精度，t-1 提案 §1.3）
        for lin in (attn.q_proj, attn.k_proj, attn.v_proj, attn.output_proj):
            lin.weight.data = lin.weight.data.to(torch.bfloat16)
        if attn_ref is not None:
            attn.load_state_dict(attn_ref.state_dict())
        else:
            # 量级控制：TOL 表按 O(1) 校准；RMSNorm 输出对 x 尺度不变，只能压 norm weight
            with torch.no_grad():
                attn.q_norm.weight.mul_(0.3)
                attn.k_norm.weight.mul_(0.3)
        return attn

    def manual_eager(attn, x):
        q = attn.q_proj(x)
        k = attn.k_proj(x)
        v = attn.v_proj(x)
        q, k, v = [rearrange(t, "b s (h d) -> b s h d", h=H, d=DH) for t in (q, k, v)]
        q = attn.q_norm(q)
        k = attn.k_norm(k)
        v = attn.v_norm(v)
        q = am.apply_rotary_pos_emb(q, rope, tensor_format="bshd", fused=False)
        k = am.apply_rotary_pos_emb(k, rope, tensor_format="bshd", fused=False)
        return q, k, v

    # 1) 开关关（默认）：与原路径 bitwise 一致（提案 §7.5）
    os.environ.pop("ANIMA_XPU_FUSED_OPS", None)
    importlib.reload(am)
    attn0 = build()
    q0, k0, v0 = attn0.compute_qkv(x0, None, rope_emb=rope)
    qm, km, vm = manual_eager(attn0, x0)
    rep.raw("INTG switch-off bitwise q", torch.equal(q0, qm))
    rep.raw("INTG switch-off bitwise k", torch.equal(k0, km))
    rep.raw("INTG switch-off bitwise v", torch.equal(v0, vm))

    # 2) 开关开：compute_qkv 端到端（q_proj→fused norm→fused rope）vs eager，门限内一致
    os.environ["ANIMA_XPU_FUSED_OPS"] = "1"
    importlib.reload(am)
    attn1 = build(attn_ref=attn0)
    x1 = x0.detach().clone().requires_grad_(True)
    q1, k1, v1 = attn1.compute_qkv(x1, None, rope_emb=rope)
    rep.raw("INTG flag-on v unchanged", torch.equal(v1, v0))
    rep.check("INTG flag-on q vs eager", q1, q0)
    rep.check("INTG flag-on k vs eager", k1, k0)

    # 3) 梯度端到端：对输入 x 的梯度（经 q_proj←fused norm←fused rope 链）vs eager
    (q1 * gq).sum().backward()
    x2 = x0.detach().clone().requires_grad_(True)
    q2, _, _ = attn0.compute_qkv(x2, None, rope_emb=rope)
    (q2 * gq).sum().backward()
    rep.check("INTG flag-on dx(x) vs eager", x1.grad, x2.grad)

    # 还原默认状态
    os.environ.pop("ANIMA_XPU_FUSED_OPS", None)
    importlib.reload(am)


# ---------------------------------------------------------------------------
# K3 fused AdaLN-LayerNorm（R5 t-12）
# ---------------------------------------------------------------------------

def check_k3(rep, dtype, shape, group, name):
    """K3 前向 + dx + dscale/dshift 对照参考（真实 nn.LayerNorm(affine=False) eager 链）。

    - bf16/fp16 模式：主参考 = eager 低精度链（TOL 宽门）+ fp32-upcast 严格参考（rel 门）；
    - fp32 模式：全 fp32 严格门（fwd/dx TOL 1e-4；dscale/dshift rel≤1e-3，提案 §B3.3）。
    dscale/dshift 是 sqrt(rows) 量级组归约，宽门按参考幅值缩放（K1 dW 同款）。
    """
    _seed("k3", name, _dt_name(dtype))
    b, t, h, w, d = shape
    x = torch.randn(shape, device=DEV, dtype=torch.float32).to(dtype)
    scale = (K3_S_CENTER + K3_S_SIG * torch.randn((b, t, 1, 1, d), device=DEV, dtype=torch.float32)).to(dtype)
    shift = (K3_SH_SIG * torch.randn((b, t, 1, 1, d), device=DEV, dtype=torch.float32)).to(dtype)
    gup = (G_SCALE * torch.randn(shape, device=DEV, dtype=torch.float32)).to(dtype)

    # eager 参考（真实 nn.LayerNorm(elementwise_affine=False, eps=1e-6)，与模型 :974/:983/:988 同式）
    ln = nn.LayerNorm(d, elementwise_affine=False, eps=EPS).to(DEV)
    x_r = x.clone().requires_grad_(True)
    s_r = scale.clone().requires_grad_(True)
    sh_r = shift.clone().requires_grad_(True)
    y_r = ln(x_r) * (1 + s_r) + sh_r
    (y_r * gup).sum().backward()

    # fused（autograd.Function 闭式反传 + 确定性两级归约）
    x_f = x.clone().requires_grad_(True)
    s_f = scale.clone().requires_grad_(True)
    sh_f = shift.clone().requires_grad_(True)
    y_f = fo.fused_adaln_layernorm(x_f, s_f, sh_f, EPS, group)
    (y_f * gup).sum().backward()

    tag = f"K3/{name}/{_dt_name(dtype)}"
    rep.check(f"{tag} fwd", y_f, y_r)
    rep.check(f"{tag} dx", x_f.grad, x_r.grad)
    if dtype == torch.float32:
        # 提案 §B3.3 fp32 严格门：确定性两级归约 vs fp32 eager，rel ≤1e-3（带 TOL 下限）
        atol_ds = max(TOL[torch.float32], 1e-3 * s_r.grad.abs().max().item())
        atol_dsh = max(TOL[torch.float32], 1e-3 * sh_r.grad.abs().max().item())
    else:
        # bf16/fp16 宽门：组归约 sqrt(rows) 量级，绝对门按参考幅值缩放（K1 dW 同款）
        atol_ds = max(TOL[dtype], 1e-2 * s_r.grad.abs().max().item())
        atol_dsh = max(TOL[dtype], 1e-2 * sh_r.grad.abs().max().item())
    rep.check(f"{tag} dscale", s_f.grad, s_r.grad, atol=atol_ds)
    rep.check(f"{tag} dshift", sh_f.grad, sh_r.grad, atol=atol_dsh)

    if dtype != torch.float32:
        # fp32-upcast 严格参考：同一组 bf16 输入值升 fp32 走 eager 链 autograd ——
        # 验证 K3 内部确为 fp32 累计（差异只剩输出 dtype 单次舍入，rel ~2^-9）
        x32 = x.float().requires_grad_(True)
        s32 = scale.float().requires_grad_(True)
        sh32 = shift.float().requires_grad_(True)
        y32 = ln(x32) * (1 + s32) + sh32
        (y32 * gup.float()).sum().backward()
        for nm, got, ref32 in (("dscale", s_f.grad, s32.grad), ("dshift", sh_f.grad, sh32.grad)):
            diff = (got.detach().float() - ref32.detach().float()).abs().max().item()
            denom = max(ref32.detach().float().abs().max().item(), 1e-12)
            rel = diff / denom
            ok = rel <= 1e-2
            rep.raw(f"{tag} {nm} vs fp32-upcast ref (rel<=1e-2)", ok,
                    f"rel={rel:.3e} max_abs={diff:.3e} ref|max|={denom:.3e}")


def check_k3_determinism(rep):
    """确定性硬项（提案 §B1.3）：同一输入两次反传 dscale/dshift 逐位一致（无 atomic_add 的意义所在）。"""
    shape, group, name = (1, 1, 64, 64, 2048), 4096, "S=4096"
    _seed("k3det", name)
    b, t, h, w, d = shape
    x = torch.randn(shape, device=DEV, dtype=torch.float32).to(torch.bfloat16)
    scale = (K3_S_CENTER + K3_S_SIG * torch.randn((b, t, 1, 1, d), device=DEV, dtype=torch.float32)).to(torch.bfloat16)
    shift = (K3_SH_SIG * torch.randn((b, t, 1, 1, d), device=DEV, dtype=torch.float32)).to(torch.bfloat16)
    gup = (G_SCALE * torch.randn(shape, device=DEV, dtype=torch.float32)).to(torch.bfloat16)
    grads = []
    for i in range(2):
        s_i = scale.clone().requires_grad_(True)
        sh_i = shift.clone().requires_grad_(True)
        (fo.fused_adaln_layernorm(x, s_i, sh_i, EPS, group) * gup).sum().backward()
        grads.append((s_i.grad.clone(), sh_i.grad.clone()))
    rep.raw("K3 determinism dscale bitwise", torch.equal(grads[0][0], grads[1][0]), "")
    rep.raw("K3 determinism dshift bitwise", torch.equal(grads[0][1], grads[1][1]), "")


def check_k3_predicate(rep):
    """接入回退矩阵（R5 提案 §B2.1/R2 §6.5）：支持谓词对不符条件逐一返回 False → 回退 eager。"""
    d = 128
    ln_ok = nn.LayerNorm(d, elementwise_affine=False, eps=EPS)
    ln_affine = nn.LayerNorm(d, elementwise_affine=True, eps=EPS)
    x = torch.randn(1, 1, 4, 4, d, device=DEV, dtype=torch.bfloat16)
    s = torch.randn(1, 1, 1, 1, d, device=DEV, dtype=torch.bfloat16)
    P = am._adaln_fused_supported
    rep.raw("K3 pred all-good bf16", P(x, s, s.clone(), ln_ok), "")
    rep.raw("K3 pred fp32 x rejected", not P(x.float(), s.float(), s.float(), ln_ok), "")
    rep.raw("K3 pred fp16 x accepted", P(x.to(torch.float16), s.to(torch.float16), s.to(torch.float16), ln_ok), "")
    rep.raw("K3 pred non-contig x rejected", not P(x.transpose(1, 2), s, s.clone(), ln_ok), "")
    rep.raw("K3 pred affine LN rejected", not P(x, s, s.clone(), ln_affine), "")
    rep.raw("K3 pred scale-shape mismatch rejected", not P(x, s.expand(1, 1, 2, 1, d), s.expand(1, 1, 2, 1, d), ln_ok), "")
    rep.raw("K3 pred scale-dtype mismatch rejected", not P(x, s.float(), s.float(), ln_ok), "")
    rep.raw("K3 pred cpu x rejected", not P(x.cpu(), s.cpu(), s.cpu().clone(), ln_ok), "")
    rep.raw("K3 pred 4D x rejected", not P(x[0], s[0], s[0].clone(), ln_ok), "")


def _sculpt_modulation(mod, n_chunks, const_col, scale_center, sig_shift, sig_scale, sig_gate):
    """把 adaln_modulation 末层 Linear 权重雕成量级可控形状（emb 最后一维恒 1 充当 bias）。

    chunk 顺序与模型一致：n_chunks=3 → (shift, scale, gate)；n_chunks=2 → (shift, scale)。
    scale chunk 输出 ≈ scale_center±0.05 → (1+scale)≈0.15（量级把手，见文件头）；
    gate chunk 保留 ~0.25 噪声使块输出差异可见；shift chunk σ≈0.05。
    """
    d_out = mod[1].weight.shape[0]
    d_in = mod[1].weight.shape[1]
    W = torch.zeros(d_out, d_in, device=DEV, dtype=torch.float32)
    chunk = d_out // n_chunks
    nn.init.normal_(W[:chunk], std=sig_shift / (d_in ** 0.5))
    nn.init.normal_(W[chunk:2 * chunk], std=sig_scale / (d_in ** 0.5))
    W[chunk:2 * chunk, const_col] = scale_center
    if n_chunks == 3:
        nn.init.normal_(W[2 * chunk:], std=sig_gate / (d_in ** 0.5))
    with torch.no_grad():
        mod[1].weight.copy_(W)


def _build_block(block_ref=None, D=256, const_col=None):
    """构建量级可控的小 Block（adaln_modulation 雕权重 + Linear 全 bf16，仿 t-2 build()）。"""
    block = am.Block(x_dim=D, context_dim=D, num_heads=4, mlp_ratio=4.0, use_adaln_lora=False).to(DEV)
    if const_col is not None:
        _sculpt_modulation(block.adaln_modulation_self_attn, 3, const_col, K3_S_CENTER, K3_SH_SIG, K3_S_SIG, 0.25)
        _sculpt_modulation(block.adaln_modulation_cross_attn, 3, const_col, K3_S_CENTER, K3_SH_SIG, K3_S_SIG, 0.25)
        _sculpt_modulation(block.adaln_modulation_mlp, 3, const_col, K3_S_CENTER, K3_SH_SIG, K3_S_SIG, 0.25)
    for m in (block.self_attn, block.cross_attn):
        for lin in (m.q_proj, m.k_proj, m.v_proj, m.output_proj):
            lin.weight.data = lin.weight.data.to(torch.bfloat16)
        # RMSNorm weight 转 bf16：SDPA 要求 q/k/v 同 dtype（本测试不开 autocast，
        # fp32 weight 会使 norm 输出升 fp32）；production 靠 ambient autocast 兜底，此处等价化。
        # v_norm 是 nn.Identity（t-1 修正：head norm 每 attn 仅 q/k），无 weight 需跳过。
        for nm in ("q_norm", "k_norm", "v_norm"):
            norm = getattr(m, nm)
            if getattr(norm, "weight", None) is not None:
                norm.weight.data = norm.weight.data.to(torch.bfloat16)
    block.mlp.layer1.weight.data = block.mlp.layer1.weight.data.to(torch.bfloat16)
    block.mlp.layer2.weight.data = block.mlp.layer2.weight.data.to(torch.bfloat16)
    for mod in (block.adaln_modulation_self_attn, block.adaln_modulation_cross_attn, block.adaln_modulation_mlp):
        mod[1].weight.data = mod[1].weight.data.to(torch.bfloat16)
    if block_ref is not None:
        block.load_state_dict(block_ref.state_dict())
    return block


def _manual_block_forward(block, x, emb, ctx_emb, rope):
    """逐 op 复刻 Block._forward（use_adaln_lora=False、extra_per_block_pos_emb=None），供 bitwise/TOL 对照。"""
    shift_s, scale_s, gate_s = block.adaln_modulation_self_attn(emb).chunk(3, dim=-1)
    shift_c, scale_c, gate_c = block.adaln_modulation_cross_attn(emb).chunk(3, dim=-1)
    shift_m, scale_m, gate_m = block.adaln_modulation_mlp(emb).chunk(3, dim=-1)
    shift_s = rearrange(shift_s, "b t d -> b t 1 1 d")
    scale_s = rearrange(scale_s, "b t d -> b t 1 1 d")
    gate_s = rearrange(gate_s, "b t d -> b t 1 1 d")
    shift_c = rearrange(shift_c, "b t d -> b t 1 1 d")
    scale_c = rearrange(scale_c, "b t d -> b t 1 1 d")
    gate_c = rearrange(gate_c, "b t d -> b t 1 1 d")
    shift_m = rearrange(shift_m, "b t d -> b t 1 1 d")
    scale_m = rearrange(scale_m, "b t d -> b t 1 1 d")
    gate_m = rearrange(gate_m, "b t d -> b t 1 1 d")

    B, T, Hh, Ww, D = x.shape
    normalized_x = block.layer_norm_self_attn(x) * (1 + scale_s) + shift_s
    result = rearrange(
        block.self_attn(rearrange(normalized_x, "b t h w d -> b (t h w) d"), None, rope_emb=rope),
        "b (t h w) d -> b t h w d", t=T, h=Hh, w=Ww,
    )
    x = x + gate_s * result

    normalized_x = block.layer_norm_cross_attn(x) * (1 + scale_c) + shift_c
    result = rearrange(
        block.cross_attn(rearrange(normalized_x, "b t h w d -> b (t h w) d"), ctx_emb, rope_emb=rope),
        "b (t h w) d -> b t h w d", t=T, h=Hh, w=Ww,
    )
    x = result * gate_c + x

    normalized_x = block.layer_norm_mlp(x) * (1 + scale_m) + shift_m
    result = block.mlp(normalized_x)
    x = x + gate_m * result
    return x


def check_k3_integration(rep):
    """接入回归（R5 提案 §B3.5/§B3.6）：Block 三个调用点 + FinalLayer，flag off bitwise / flag on TOL；
    K3→K1/K2 链边界（adaln → rearrange → compute_qkv）。"""
    _seed("k3intg")
    D = 256
    const_col = D - 1
    x5d = torch.randn(1, 1, 2, 2, D, device=DEV, dtype=torch.float32).to(torch.bfloat16)
    emb = torch.cat([0.5 * torch.randn(1, 1, D - 1, device=DEV), torch.ones(1, 1, 1, device=DEV)], dim=-1).to(torch.bfloat16)
    ctx_emb = (0.5 * torch.randn(1, 4, D, device=DEV, dtype=torch.float32)).to(torch.bfloat16)
    rope = make_freqs(8)

    # 1) flag off（默认）：Block.forward 与逐 op 复刻 bitwise 一致（默认路径零改动回归）
    os.environ.pop("ANIMA_XPU_FUSED_OPS", None)
    importlib.reload(am)
    block0 = _build_block(const_col=const_col)
    out0 = block0.forward(x5d, emb, ctx_emb, rope_emb_L_1_1_D=rope)
    manual0 = _manual_block_forward(block0, x5d, emb, ctx_emb, rope)
    rep.raw("K3 INTG switch-off Block bitwise", torch.equal(out0, manual0))

    # 2) flag on：Block.forward（3 个调用点全走 K3；块内 Attention 的 K1/K2 也随 flag 激活）
    #    vs block0 逐 op eager 复刻（block1 权重来自 block0 state_dict，纯 eager 参考），门限内一致
    os.environ["ANIMA_XPU_FUSED_OPS"] = "1"
    importlib.reload(am)
    block1 = _build_block(block_ref=block0)
    out1 = block1.forward(x5d, emb, ctx_emb, rope_emb_L_1_1_D=rope)
    rep.raw("K3 INTG flag-on Block output changed", not torch.equal(out1, out0))
    rep.check("K3 INTG flag-on Block vs eager", out1, manual0)

    # 3) FinalLayer：同式接入（:951），flag off bitwise / flag on TOL
    fl_args = dict(hidden_size=D, spatial_patch_size=2, temporal_patch_size=1, out_channels=16, use_adaln_lora=False)

    def build_fl(fl_ref=None):
        fl = am.FinalLayer(**fl_args).to(DEV)
        if fl_ref is None:
            _sculpt_modulation(fl.adaln_modulation, 2, const_col, K3_S_CENTER, K3_SH_SIG, K3_S_SIG, 0.0)
        fl.linear.weight.data = fl.linear.weight.data.to(torch.bfloat16)
        fl.adaln_modulation[1].weight.data = fl.adaln_modulation[1].weight.data.to(torch.bfloat16)
        if fl_ref is not None:
            fl.load_state_dict(fl_ref.state_dict())
        return fl

    os.environ.pop("ANIMA_XPU_FUSED_OPS", None)
    importlib.reload(am)
    fl0 = build_fl()
    fl_out0 = fl0.forward(x5d, emb)
    shift_f, scale_f = fl0.adaln_modulation(emb).chunk(2, dim=-1)
    fl_manual0 = fl0.layer_norm(x5d) * (1 + rearrange(scale_f, "b t d -> b t 1 1 d")) + rearrange(shift_f, "b t d -> b t 1 1 d")
    fl_manual0 = fl0.linear(fl_manual0)
    rep.raw("K3 INTG switch-off FinalLayer bitwise", torch.equal(fl_out0, fl_manual0))

    os.environ["ANIMA_XPU_FUSED_OPS"] = "1"
    importlib.reload(am)
    fl1 = build_fl(fl_ref=fl0)
    fl_out1 = fl1.forward(x5d, emb)
    rep.check("K3 INTG flag-on FinalLayer vs eager", fl_out1, fl_manual0)

    # 4) K3→K1/K2 链边界：fused adaln → rearrange → compute_qkv（K1/K2 在内）vs 全 eager 链
    x5d2 = x5d.clone()
    s5d = (K3_S_CENTER + K3_S_SIG * torch.randn(1, 1, 1, 1, D, device=DEV, dtype=torch.float32)).to(torch.bfloat16)
    sh5d = (K3_SH_SIG * torch.randn(1, 1, 1, 1, D, device=DEV, dtype=torch.float32)).to(torch.bfloat16)
    attn1 = am.Attention(query_dim=D, n_heads=H, head_dim=DH, qkv_format="bshd").to(DEV)
    for lin in (attn1.q_proj, attn1.k_proj, attn1.v_proj, attn1.output_proj):
        lin.weight.data = lin.weight.data.to(torch.bfloat16)
    with torch.no_grad():
        attn1.q_norm.weight.mul_(0.3)
        attn1.k_norm.weight.mul_(0.3)
        for nm in ("q_norm", "k_norm", "v_norm"):
            norm = getattr(attn1, nm)
            if getattr(norm, "weight", None) is not None:
                norm.weight.data = norm.weight.data.to(torch.bfloat16)
    normed_f = fo.fused_adaln_layernorm(x5d2, s5d, sh5d, EPS, 4)
    flat_f = rearrange(normed_f, "b t h w d -> b (t h w) d")
    q1, k1, v1 = attn1.compute_qkv(flat_f, None, rope_emb=rope)

    os.environ.pop("ANIMA_XPU_FUSED_OPS", None)
    importlib.reload(am)
    # eager 参考链必须用 flag-off 重载后的 am 构建（attn1 的 norm forward 绑定 flag-on 模块全局，
    # 直接复用会引入 K1 污染）；新建实例须先做与 attn1 相同的 bf16 cast（load_state_dict
    # 按 dt 原型拷值，fp32 参数会吃不下 bf16 输入），再经 state_dict 对齐权重。
    attn_e = am.Attention(query_dim=D, n_heads=H, head_dim=DH, qkv_format="bshd").to(DEV)
    for lin in (attn_e.q_proj, attn_e.k_proj, attn_e.v_proj, attn_e.output_proj):
        lin.weight.data = lin.weight.data.to(torch.bfloat16)
    for nm in ("q_norm", "k_norm", "v_norm"):
        norm = getattr(attn_e, nm)
        if getattr(norm, "weight", None) is not None:
            norm.weight.data = norm.weight.data.to(torch.bfloat16)
    attn_e.load_state_dict(attn1.state_dict())
    ln_e = nn.LayerNorm(D, elementwise_affine=False, eps=EPS).to(DEV)
    normed_e = ln_e(x5d2) * (1 + s5d) + sh5d
    flat_e = rearrange(normed_e, "b t h w d -> b (t h w) d")
    qe = attn_e.q_proj(flat_e)
    ke = attn_e.k_proj(flat_e)
    ve = attn_e.v_proj(flat_e)
    qe, ke, ve = [rearrange(tt, "b s (h d) -> b s h d", h=H, d=DH) for tt in (qe, ke, ve)]
    qe = attn_e.q_norm(qe)
    ke = attn_e.k_norm(ke)
    ve = attn_e.v_norm(ve)
    qe = am.apply_rotary_pos_emb(qe, rope, tensor_format="bshd", fused=False)
    ke = am.apply_rotary_pos_emb(ke, rope, tensor_format="bshd", fused=False)
    rep.check("K3 INTG chain q (K3->K1/K2)", q1, qe)
    rep.check("K3 INTG chain k (K3->K1/K2)", k1, ke)
    rep.check("K3 INTG chain v (K3->K1/K2)", v1, ve)

    # 还原默认状态
    os.environ.pop("ANIMA_XPU_FUSED_OPS", None)
    importlib.reload(am)


# ---------------------------------------------------------------------------
# microbench（顺手：fused vs eager 单实例，S=16384 bf16）
# ---------------------------------------------------------------------------

def microbench():
    S = 16384
    _seed("bench")
    x = torch.randn((1, S, H, DH), device=DEV, dtype=torch.float32).to(torch.bfloat16)
    w = 0.2 + 0.1 * torch.randn(DH, device=DEV, dtype=torch.float32)
    freqs = make_freqs(S)
    mod = am.RMSNorm(DH, eps=EPS).to(DEV)
    with torch.no_grad():
        mod.weight.copy_(w)
    xn = x.detach()
    rows = []
    with torch.no_grad():
        for name, fn in (
            ("rmsnorm_eager", lambda: mod(xn)),
            ("rmsnorm_fused", lambda: fo.fused_rmsnorm(xn, w, EPS)),
            ("rope_eager", lambda: am.apply_rotary_pos_emb(xn, freqs, tensor_format="bshd")),
            ("rope_fused", lambda: fo.fused_rope(xn, freqs)),
        ):
            r = bench_lib.bench(fn, n=10, warmup=3)
            rows.append({"op": name, "dtype": "bf16", "shape": f"S={S}", **r})
            p(f"[bench] {name:14s} S={S} bf16 median={r['median_ms']:.3f}ms mean={r['mean_ms']:.3f}ms")
    sp1 = rows[0]["median_ms"] / max(rows[1]["median_ms"], 1e-9)
    sp2 = rows[2]["median_ms"] / max(rows[3]["median_ms"], 1e-9)
    p(f"[bench] rmsnorm speedup {sp1:.1f}x / rope speedup {sp2:.1f}x")
    return rows


def _k3_bench_leaves(shape, dtype, count):
    """预生成 count 组独立叶子（x/scale/shift + 上游梯度），每迭代换新叶子。

    规避 Lead 探针发现的现象（eager bf16 叶子复用 + backward 报
    "backward through the graph a second time"，.collab/tmp/probe_compile.py）：
    每步用全新叶子，不触发同一 leaf 的二次反传路径，计时也不含 clone 开销。
    """
    b, t, h, w, d = shape
    pool = []
    for _ in range(count):
        x = torch.randn(shape, device=DEV, dtype=torch.float32).to(dtype).requires_grad_(True)
        s = (K3_S_CENTER + K3_S_SIG * torch.randn((b, t, 1, 1, d), device=DEV, dtype=torch.float32)).to(dtype).requires_grad_(True)
        sh = (K3_SH_SIG * torch.randn((b, t, 1, 1, d), device=DEV, dtype=torch.float32)).to(dtype).requires_grad_(True)
        g = (G_SCALE * torch.randn(shape, device=DEV, dtype=torch.float32)).to(dtype)
        pool.append((x, s, sh, g))
    return pool


def microbench_k3(rep):
    """K3 微基准（R5 提案 §B3.7 + 派工说明）：真实 eager nn.LayerNorm+apply 链 vs K3 fused。

    S=4096 bf16 主档（fwd / fwd+bwd），S=16384 bf16 对照档（B4 上界锚点口径）；
    每步外推按 §B4 口径（fwd 168 次 + bwd 84 次）核对 0.26-1.7% 净省双界；
    speedup≥1.0x 是 Track B 硬门（提案 §A9：microbench <1.0x → Track B NO-GO）。
    """
    rows = []
    measured = {}
    for tag, hw in (("S=4096", 64), ("S=16384", 128)):
        shape = (1, 1, hw, hw, 2048)
        group = hw * hw
        _seed("k3bench", tag)
        ln = nn.LayerNorm(2048, elementwise_affine=False, eps=EPS).to(DEV)
        pool = _k3_bench_leaves(shape, torch.bfloat16, 16)

        def step_eager(leaf):
            x, s, sh, g = leaf
            out = ln(x) * (1 + s) + sh
            (out * g).sum().backward()

        def step_fused(leaf):
            x, s, sh, g = leaf
            out = fo.fused_adaln_layernorm(x, s, sh, EPS, group)
            (out * g).sum().backward()

        idx = {"i": 0}

        def eager_fn():
            leaf = pool[idx["i"] % len(pool)]
            idx["i"] += 1
            step_eager(leaf)

        def fused_fn():
            leaf = pool[idx["i"] % len(pool)]
            idx["i"] += 1
            step_fused(leaf)

        with torch.no_grad():
            x0, s0, sh0, _ = pool[0]
            r_ef = bench_lib.bench(lambda: ln(x0) * (1 + s0) + sh0, n=10, warmup=3)
            r_ff = bench_lib.bench(lambda: fo.fused_adaln_layernorm(x0, s0, sh0, EPS, group), n=10, warmup=3)
        r_eb = bench_lib.bench(eager_fn, n=10, warmup=3)
        r_fb = bench_lib.bench(fused_fn, n=10, warmup=3)

        # bwd 单独口径 = fwd+bwd − fwd（同 leaf 计法一致）
        e_bwd = r_eb["median_ms"] - r_ef["median_ms"]
        f_bwd = r_fb["median_ms"] - r_ff["median_ms"]
        sp_fwd = r_ef["median_ms"] / max(r_ff["median_ms"], 1e-9)
        sp_bwd = e_bwd / max(f_bwd, 1e-9)
        sp_e2e = r_eb["median_ms"] / max(r_fb["median_ms"], 1e-9)
        measured[tag] = {"eager_fwd": r_ef["median_ms"], "fused_fwd": r_ff["median_ms"],
                         "eager_bwd": e_bwd, "fused_bwd": f_bwd,
                         "eager_fwbw": r_eb["median_ms"], "fused_fwbw": r_fb["median_ms"]}
        for nm, r in (("eager_fwd", r_ef), ("fused_fwd", r_ff), ("eager_fwbw", r_eb), ("fused_fwbw", r_fb)):
            rows.append({"op": f"adaln_{nm}", "dtype": "bf16", "shape": tag, **r})
            p(f"[bench-k3] {nm:10s} {tag} bf16 median={r['median_ms']:.3f}ms mean={r['mean_ms']:.3f}ms")
        p(f"[bench-k3] {tag} speedup fwd={sp_fwd:.2f}x bwd={sp_bwd:.2f}x fwd+bwd={sp_e2e:.2f}x")

        if tag == "S=4096":
            # B4 双界外推核对（提案 §B4：fwd 3调用×2次×28块 + bwd 3调用×1次×28块）
            saving_fwd_ms = r_ef["median_ms"] - r_ff["median_ms"]
            saving_bwd_ms = e_bwd - f_bwd
            per_step_s = (saving_fwd_ms * K3_FWD_CALLS_PER_STEP + saving_bwd_ms * K3_BWD_CALLS_PER_STEP) / 1000.0
            pct = per_step_s / K3_BASELINE_WALL_S * 100.0
            in_band = K3_B4_BAND_PCT[0] <= pct <= K3_B4_BAND_PCT[1]
            p(f"[bench-k3] B4 extrapolation: saving/step={per_step_s * 1000:.0f}ms "
              f"({pct:.2f}% of {K3_BASELINE_WALL_S}s baseline), band {K3_B4_BAND_PCT} -> "
              f"{'IN BAND' if in_band else 'OUT OF BAND'}")
            rep.raw("K3 bench fwd speedup >= 1.0x", sp_fwd >= 1.0, f"{sp_fwd:.2f}x")
            rep.raw("K3 bench fwd+bwd speedup >= 1.0x", sp_e2e >= 1.0, f"{sp_e2e:.2f}x")
            rows.append({"op": "b4_extrapolation", "per_step_s": round(per_step_s, 3),
                         "pct_of_baseline": round(pct, 3),
                         "band": list(K3_B4_BAND_PCT), "in_band": in_band})
    return rows, measured


def run_r2_suite(rep):
    """R2 (t-2) 回归：K1/K2 kernel + 接入 + microbench。"""
    for dtype in DTYPES:
        for S in S_LIST:
            check_k1(rep, dtype, S, "head")
        for S in S_LIST:
            check_k1(rep, dtype, S, "hidden")
        for S in S_LIST:
            check_k2(rep, dtype, S)

    # 提案 §7.2：非对称频率表（两半不同），防实现偷用对称性
    check_k2(rep, torch.bfloat16, 100, asymmetric=True)
    check_k2(rep, torch.bfloat16, 1024, asymmetric=True)
    # 派工说明：post-transpose (1,S,1,D) 输入布局等价性
    check_k2(rep, torch.bfloat16, 100, freqs_layout="1S1D")
    # K1 kernel 稳健性：非二次幂 D（BLOCK_D mask 路径）
    check_k1(rep, torch.bfloat16, 1000, "hidden", D=100)

    check_integration(rep)
    mb_rows = microbench()
    return mb_rows


def run_k3_suite(rep):
    """R5 (t-12)：K3 kernel + 接入 + 微基准（R5 提案 §B3 七项）。"""
    # §B3.4 形状矩阵：S∈{100,4096} 主档 bf16 + G>1/GROUP=1/尾行 + fp32/fp16 严格/_dtype 档
    k3_cases = [
        ("S=4096", (1, 1, 64, 64, 2048), 4096, torch.bfloat16),
        ("S=100", (1, 1, 10, 10, 2048), 100, torch.bfloat16),
        ("G>1", (2, 3, 4, 4, 2048), 16, torch.bfloat16),
        ("GROUP=1-per-token", (1, 5, 1, 1, 64), 1, torch.bfloat16),
        ("rows5-tail", (1, 1, 1, 5, 64), 5, torch.bfloat16),
        ("S=100-fp16", (1, 1, 10, 10, 2048), 100, torch.float16),
        ("S=4096-fp32", (1, 1, 64, 64, 2048), 4096, torch.float32),
        ("G>1-fp32", (2, 3, 4, 4, 2048), 16, torch.float32),
    ]
    for name, shape, group, dtype in k3_cases:
        check_k3(rep, dtype, shape, group, name)

    # §B3.3 确定性硬项（两级归约 vs atomic 的存在理由）
    check_k3_determinism(rep)
    # §B3.5 谓词回退矩阵
    check_k3_predicate(rep)
    # §B3.5/§B3.6 接入回归（Block 3 调用点 + FinalLayer + K3→K1/K2 链）
    check_k3_integration(rep)
    # §B3.7 微基准 + B4 双界外推核对 + speedup 硬门
    mb_rows, measured = microbench_k3(rep)
    return mb_rows, measured


def _ledger_common():
    return f"torch {torch.__version__} / triton {triton.__version__} / {torch.xpu.get_device_name(0)}"


def _worst_and_margin(rep):
    rows = [r for r in rep.rows if "max_abs" in r and r["max_abs"] > 0]
    margins = [r["atol"] / r["max_abs"] for r in rows]
    if not margins:
        return None, None
    worst = min(rows, key=lambda r: r["atol"] / r["max_abs"])
    return round(min(margins), 2), worst["name"]


def main():
    suite = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    assert suite in ("r2", "k3", "all"), f"未知 suite: {suite}（可选 r2|k3|all）"
    bench_lib.single_process_guard()
    p(f"torch {torch.__version__} / triton {triton.__version__} / {torch.xpu.get_device_name(0)} / suite={suite}")

    t0 = time.time()
    total_fail = 0

    if suite in ("r2", "all"):
        rep_r2 = RecReport("r2_impl")
        mb_rows = run_r2_suite(rep_r2)
        n_fail = rep_r2.summary()
        total_fail += n_fail
        if n_fail == 0:
            min_margin, worst = _worst_and_margin(rep_r2)
            bench_lib.append_result({
                "experiment": "r2_impl_correctness",
                "task": "t-2",
                "verdict": "ALL PASS",
                "note": "t-12 重跑回归（K3 并入后 K1/K2 不回归）",
                "n_checks": rep_r2.n_pass,
                "min_margin": min_margin,
                "worst_check": worst,
                "checks": rep_r2.rows,
                "microbench": mb_rows,
                "env": _ledger_common(),
            })
            p("[ledger] benchmarks/results.jsonl ← r2_impl_correctness (ALL PASS, t-12 rerun)")

    if suite in ("k3", "all"):
        rep_k3 = RecReport("r5_impl_k3")
        mb_rows, measured = run_k3_suite(rep_k3)
        n_fail = rep_k3.summary()
        total_fail += n_fail
        if n_fail == 0:
            min_margin, worst = _worst_and_margin(rep_k3)
            b4 = next((r for r in mb_rows if r.get("op") == "b4_extrapolation"), None)
            bench_lib.append_result({
                "experiment": "r5_impl_k3",
                "task": "t-12",
                "verdict": "ALL PASS",
                "n_checks": rep_k3.n_pass,
                "min_margin": min_margin,
                "worst_check": worst,
                "checks": rep_k3.rows,
                "microbench": mb_rows,
                "b4_band": {
                    "per_step_s": b4["per_step_s"] if b4 else None,
                    "pct_of_baseline": b4["pct_of_baseline"] if b4 else None,
                    "band": K3_B4_BAND_PCT,
                    "in_band": b4["in_band"] if b4 else None,
                    "note": "提案 §B4 双界 0.26-1.7% 外推核对（信息项，非正确性门）",
                },
                "env": _ledger_common(),
            })
            p("[ledger] benchmarks/results.jsonl ← r5_impl_k3 (ALL PASS)")

    dt = time.time() - t0
    p(f"total {dt:.1f}s")
    sys.exit(0 if total_fail == 0 else 1)


if __name__ == "__main__":
    main()
