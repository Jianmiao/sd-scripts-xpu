# -*- coding: utf-8 -*-
"""R4 (t-9) W8A8 int8 生成端量化：单层正确性门 + 置换链检查 + §4.4 微基准。

实现依据：.collab/proposals/R4-int8-gen-proposal.md（§6.1 单层门、§4.4 微基准补测清单）
+ Lead 派工说明（范围以派工说明为准）：
- 形状矩阵：M ∈ {1, 100, 2048} × K=2048 × N ∈ {2048, 6144}（外加 cross k/v (1024,2048)、
  mlp (2048,8192)/(8192,2048)、3D 前导维、bf16 各一档）
- rel-error 断言：rel ≤ 2.5e-2 单层（派工建议值，提案 §5.1 预测带 0.8-1.7% rms 之上留余量）
- 边界：零行激活（提案 §1.7 mask 场景，断言输出行恰为 0）、非连续输入、bias 有/无、
  fp 回退路径（keep_fp16 保留权重 / 反量化重建 / CPU 设备不符）
- 置换链（提案 §6.1-4/§6.1-5）：quantize_dit 只置换每块 10 个大层，adaln/t_embedder/
  x_embedder/final_layer 不动；EXCLUDE 命中者保持 nn.Linear；未合并 LoRA 残留 → 拒绝并报错；
  非 XPU → fail-loud；anima_gen.py 默认关回归（静态源码检查）+ 训练路径零接触
- §4.4 微基准：_int_mm 吞吐 @ (M=2048/4096/8192, K=2048, N=2048/6144/8192)（+M=1024 与
  cross k/v 形状）+ fp16 同形状对照 + QuantLinear 整体（含量化+dequant）vs F.linear；
  <6 TOPS 的 shape 标注 [LOW]（提案 §6.3/§8 收益风险线），结果写入账本 experiment=r4_impl

权重加载不依赖真实 DiT 权重：单元测试全部用随机张量模拟层（真实模型验证归 t-10）。
门限说明：2.5e-2 是"rel = max_abs_err / ref.abs().max()"口径（check_op atol 按 ref 量级缩放）。

运行：PYTHONUTF8=1 venv/Scripts/python.exe benchmarks/test_int8_gen.py
"""

import os

os.environ.setdefault("PYTHONUTF8", "1")

import copy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT, os.path.join(HERE, "kernels")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import bench_lib  # noqa: E402
import int8_gen_xpu as ig  # noqa: E402
from check_op import CheckReport  # noqa: E402

DEV = torch.device("xpu")
REL_GATE = 2.5e-2   # 单层 rel 门（派工说明建议值；atol = REL_GATE × ref.abs().max()）
OUTLIER_GATE = 2e-1  # 行内离群对抗用例的鲁棒性门（per-token 隔离离群行，非 2.5e-2 口径，见下）
LOW_TOPS = 6.0      # 提案 §6.3/§8：<6 TOPS 标注（影响收益模型，回 Lead 裁决）
K_MLP2 = 8192       # mlp.layer2 K=8192（int32 溢出哨兵用例，提案 §1.8/§6.1-3）


def p(msg=""):
    bench_lib.p(msg)


class RecReport(CheckReport):
    """记录每条 check 的 rel 数值，供账本使用（沿 test_fused_ops.py RecReport 惯例）。"""

    def __init__(self, label=""):
        super().__init__(label)
        self.rows = []

    def _one(self, name, got, ref, atol=None):
        super()._one(name, got, ref, atol)
        r = ref.detach().float()
        g = got.detach().float()
        denom = max(r.abs().max().item(), 1e-12)
        rel = ((g - r).abs().max() / denom).item()
        self.rows.append({
            "name": name,
            "rel": round(rel, 5),
            "gate_rel": round((atol / denom) if atol is not None else -1.0, 5),
        })

    def raw(self, name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        p(f"{tag} {self.label}:{name} {detail}")
        self.rows.append({"name": name, "ok": bool(ok), "detail": detail})
        if ok:
            self.n_pass += 1
        else:
            self.n_fail += 1


def make_weight(K, N, dtype=torch.float16, std=0.02, seed=0):
    """随机权重 (N,K)，std=0.02 对齐 DiT trunc_normal 初始化量级（anima_models.py:505）。"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    W = (torch.randn(N, K, generator=g) * std).to(dtype).to(DEV)
    return W


def make_x(M, K, dtype=torch.float16, seed=1, zero_rows=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(M, K, generator=g).to(dtype).to(DEV)
    if zero_rows:
        idx = torch.randperm(M, generator=g)[:zero_rows]
        x[idx] = 0
        return x, idx
    return x, None


def check_layer(rep, name, M, K, N, bias=False, dtype=torch.float16, seed=None,
                x=None, zero_rows=0, atol_rel=REL_GATE):
    """单层：QuantLinear 前向 vs fp32 真参考（量化误差的真参考，提案 §6.1-2）。"""
    seed = seed if seed is not None else (M * 1000 + K % 10000 + N)
    W = make_weight(K, N, dtype=dtype, seed=seed)
    b = (torch.randn(N, generator=torch.Generator().manual_seed(seed + 7)) * 0.02).to(dtype).to(DEV) if bias else None
    ql = ig.QuantLinear(K, N, bias=b, weight=W).to(DEV)
    if x is None:
        x, zidx = make_x(M, K, dtype=dtype, seed=seed + 1, zero_rows=zero_rows)
    else:
        zidx = None
    ref = x.reshape(-1, K).float() @ W.float().T          # (M,N) fp32 真参考
    if b is not None:
        ref = ref + b.float()
    out = ql(x)
    assert out.shape == tuple(x.shape[:-1]) + (N,), f"{name}: 输出形状 {tuple(out.shape)}"
    rep.check(name, out.reshape(-1, N), ref.reshape(-1, N), atol=atol_rel * max(ref.abs().max().item(), 1e-12))
    if zidx is not None and len(zidx):                     # 零行守卫：输出行恰为 0（提案 §3.5 回退矩阵）
        zero_ok = bool((out.reshape(-1, N)[zidx].abs().max().item() == 0.0)
                       and torch.isfinite(out).all().item())
        rep.raw(f"{name}:zero_rows_exact_zero", zero_ok, f"rows={len(zidx)}")
    return ql, W, b, x, ref


# ---------------------------------------------------------------------------
# 1) 单层正确性门（提案 §6.1）
# ---------------------------------------------------------------------------

def section_correctness(rep):
    p("")
    p("=" * 72)
    p("[1] 单层正确性门：QuantLinear vs fp32 真参考（rel 门 2.5e-2）")
    p("=" * 72)

    # 1a 派工形状矩阵：M ∈ {1, 100, 2048} × K=2048 × N ∈ {2048, 6144}
    for M in (1, 100, 2048):
        for N in (2048, 6144):
            check_layer(rep, f"matrix_M{M}_K2048_N{N}", M, 2048, N, seed=M * 97 + N)

    # 1b 补充形状：cross k/v (1024→2048)、mlp layer1/layer2、3D 前导维、bf16
    check_layer(rep, "cross_kv_M1024_K1024_N2048", 1024, 1024, 2048, seed=11)
    check_layer(rep, "mlp1_M2048_K2048_N8192", 2048, 2048, 8192, seed=12)
    check_layer(rep, "mlp2_M2048_K8192_N2048", 2048, K_MLP2, 2048, seed=13)
    x3 = torch.randn(2, 1024, 2048, generator=torch.Generator().manual_seed(14)).to(torch.float16).to(DEV)
    check_layer(rep, "leading3d_M2048_K2048_N2048", 2048, 2048, 2048, seed=15, x=x3)
    check_layer(rep, "bf16_M2048_K2048_N2048", 2048, 2048, 2048, dtype=torch.bfloat16, seed=16)

    # 1c bias 存在/不存在（提案 §2.1 bias 段：fp16 加回路径）
    check_layer(rep, "bias_M100_K2048_N2048", 100, 2048, 2048, bias=True, seed=21)
    check_layer(rep, "nobias_M100_K2048_N2048", 100, 2048, 2048, bias=False, seed=22)

    # 1d 零行激活（提案 §1.7：masked text token 全零行）
    check_layer(rep, "zerorows_M100_K2048_N2048", 100, 2048, 2048, zero_rows=10, seed=23)

    # 1e 非连续输入（提案 §2.3：stride 2 切片，reshape 内部 .contiguous()）
    xb = torch.randn(100, 4096, generator=torch.Generator().manual_seed(24)).to(torch.float16).to(DEV)
    x_nc = xb[:, ::2]
    assert not x_nc.is_contiguous()
    check_layer(rep, "noncontig_M100_K2048_N2048", 100, 2048, 2048, seed=25, x=x_nc)

    # 1f 行内离群对抗用例（提案 §6.1-3：x[:,0]×20，测 per-token absmax 鲁棒性）。
    #   说明：per-token 把离群隔离在该行（整行 Δ 变粗 → 该行 rel 约 5-15%），
    #   门用 OUTLIER_GATE=0.2 验证"不 NaN/不爆量级"，2.5e-2 门只适用于常规分布。
    xg = torch.randn(100, 2048, generator=torch.Generator().manual_seed(26)).to(torch.float16).to(DEV)
    xg[:, 0] *= 20.0
    ql_o, W_o, _, _, ref_o = check_layer(rep, "outlier_M100_K2048_N2048", 100, 2048, 2048,
                                         seed=27, x=xg, atol_rel=OUTLIER_GATE)
    rep.raw("outlier_finite", bool(torch.isfinite(ql_o(xg)).all().item()), "per-token 无溢出/NaN")

    # 1g int32 溢出哨兵（提案 §1.8：K=8192 上界 1.32e8，纸面余量 16.3× → 运行时断言）
    W8 = make_weight(K_MLP2, 2048, seed=31)
    x8_in, _ = make_x(2048, K_MLP2, seed=32)
    w8_T, sw = ig.quantize_weight(W8)
    x8_q, _ = ig.quantize_activation(x8_in, K_MLP2)
    out32 = torch._int_mm(x8_q, w8_T)
    sentinel_ok = bool(out32.abs().max().item() < 2 ** 31 / 16)
    rep.raw("int32_overflow_sentinel", sentinel_ok,
            f"max|out32|={out32.abs().max().item():.3e} < 2^31/16={2 ** 31 / 16:.3e}")

    # 1h Triton 融合 kernel vs eager 参考实现一致性（提案 §4.2：语义与 §2.1 逐算子一致）
    ig._triton_smoke()
    rep.raw("triton_smoke", ig._TRITON_OK,
            "Triton quant/dequant kernel 可编译可跑（失败则全量回退 eager 参考路径）")
    if ig._TRITON_OK:
        for tag, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            Wt = make_weight(2048, 2048, dtype=dt, seed=61)
            xt, _ = make_x(100, 2048, dtype=dt, seed=62)
            ql_t = ig.QuantLinear(2048, 2048, bias=None, weight=Wt).to(DEV)
            out_t = ql_t(xt)                                    # 默认 = Triton 路径
            saved = ig._TRITON_OK
            try:
                ig._TRITON_OK = False
                out_e = ql_t(xt)                                # 强制 eager 参考路径
            finally:
                ig._TRITON_OK = saved
            ref32 = xt.float() @ Wt.float().T
            rep.raw(f"triton_sx_bitwise_{tag}",
                    bool(torch.equal(ig.act_quant_triton(xt.reshape(-1, 2048))[1],
                                     ig.quantize_activation(xt, 2048)[1])),
                    "两路径 sx 逐位一致")
            # 一致性门 = 2×输出 dtype eps（fp16 实测逐位一致；bf16 允许 fp32 边界差造成
            # 最终 bf16 舍入 ±1 ulp 翻转——x8 罕见 ±1 由 rint 近似除法引起，幅度 ~sx·sw）
            rep.check(f"triton_vs_eager_{tag}", out_t, out_e,
                      atol=2 * torch.finfo(dt).eps * max(ref32.abs().max().item(), 1e-12))
            rep.check(f"triton_vs_fp32ref_{tag}", out_t, ref32,
                      atol=REL_GATE * max(ref32.abs().max().item(), 1e-12))

    return rep


# ---------------------------------------------------------------------------
# 2) fp 回退路径（派工说明：形状不满足/设备不符时回退原 fp16 路径）
# ---------------------------------------------------------------------------

def section_fallback(rep):
    p("")
    p("=" * 72)
    p("[2] fp 回退路径（提案 §3.5 回退矩阵 + 派工说明）")
    p("=" * 72)

    K, N, M = 256, 128, 32
    W = make_weight(K, N, seed=41)
    x, _ = make_x(M, K, seed=42)
    ref_fp32 = x.float() @ W.float().T

    # 2a keep_fp16=True + _int_mm 门关闭 → 原 fp16 权重路径，与原 nn.Linear 逐位一致
    ql = ig.QuantLinear(K, N, bias=None, weight=W, keep_fp16=True).to(DEV)
    saved = ig._INT_MM_AVAILABLE
    try:
        ig._INT_MM_AVAILABLE = False
        out_fb = ql(x)
    finally:
        ig._INT_MM_AVAILABLE = saved
    ref_fp16 = F.linear(x, W)
    exact = bool(torch.equal(out_fb, ref_fp16))
    rep.raw("fallback_keep_fp16_bitwise", exact,
            f"max|diff|={(out_fb.float() - ref_fp16.float()).abs().max().item():.3e}")

    # 2b keep_fp16=False（生产默认，VRAM 收益）+ 回退 → 从 w8/sw 反量化重建 fp16 GEMM
    ql2 = ig.QuantLinear(K, N, bias=None, weight=W, keep_fp16=False).to(DEV)
    try:
        ig._INT_MM_AVAILABLE = False
        out_fb2 = ql2(x)
    finally:
        ig._INT_MM_AVAILABLE = saved
    out_fast = ql2(x)                                           # 恢复后的快速路径
    rep.check("fallback_dequant_rebuild", out_fb2.reshape(-1, N), ref_fp32.reshape(-1, N),
              atol=REL_GATE * max(ref_fp32.abs().max().item(), 1e-12))
    rep.raw("fallback_vs_fast_consistent",
            bool(((out_fb2.float() - out_fast.float()).abs().max().item()) < 1e-2 * max(ref_fp32.abs().max().item(), 1e-12)),
            "回退输出与快速路径一致（同一量化权重）")

    # 2c 设备不符（XPU 层收到 CPU 输入）→ 回退原 fp16 路径
    x_cpu = x.detach().to("cpu")
    ql_cpu = ig.QuantLinear(K, N, bias=None, weight=W.cpu(), keep_fp16=True)
    out_cpu = ql_cpu(x_cpu)
    ref_cpu = F.linear(x_cpu, W.cpu())
    rep.raw("fallback_cpu_device_bitwise", bool(torch.equal(out_cpu, ref_cpu)),
            "CPU 层 + CPU 输入回退路径与原 Linear 逐位一致")

    # 2d 形状不满足（x 末维 != in_features）→ 回退路径报出与原 Linear 一致的错误
    try:
        ig._INT_MM_AVAILABLE = saved
        ql_bad = ig.QuantLinear(K, N, bias=None, weight=W, keep_fp16=True).to(DEV)
        bad_shape = torch.randn(M, K + 8, device=DEV).to(torch.float16)
        _ = ql_bad(bad_shape)
        rep.raw("shape_mismatch_raises", False, "形状不匹配未报错（异常）")
    except RuntimeError:
        rep.raw("shape_mismatch_raises", True, "形状不匹配 → F.linear 报错（与原 Linear 行为一致）")
    except Exception as e:
        rep.raw("shape_mismatch_raises", False, f"异常类型不符: {type(e).__name__}")

    return rep


# ---------------------------------------------------------------------------
# 3) quantize_dit 置换链（提案 §6.1-4/§6.1-5 + LoRA 前置检查）
# ---------------------------------------------------------------------------

class FakeAttention(nn.Module):
    def __init__(self, dim, ctx_dim, bias=False):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(ctx_dim, dim, bias=bias)
        self.v_proj = nn.Linear(ctx_dim, dim, bias=bias)
        self.output_proj = nn.Linear(dim, dim, bias=bias)


class FakeMLP(nn.Module):
    def __init__(self, dim, bias=False):
        super().__init__()
        self.layer1 = nn.Linear(dim, dim * 4, bias=bias)
        self.layer2 = nn.Linear(dim * 4, dim, bias=bias)


class FakeBlock(nn.Module):
    def __init__(self, dim, ctx_dim, mlp_bias=False):
        super().__init__()
        self.layer_norm_self_attn = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = FakeAttention(dim, dim)
        self.layer_norm_cross_attn = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = FakeAttention(dim, ctx_dim)
        self.mlp = FakeMLP(dim, bias=mlp_bias)
        self.adaln_modulation_self_attn = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim, bias=False))
        self.adaln_modulation_cross_attn = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim, bias=False))


class FakeDiT(nn.Module):
    """结构与 anima_models.py AnimaBlock 命名同构（尺寸缩小）；llm_adapter 用同名占位。"""

    def __init__(self, dim=128, ctx_dim=64, n_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([FakeBlock(dim, ctx_dim, mlp_bias=(i == 1)) for i in range(n_blocks)])
        self.t_embedder = nn.Linear(dim, dim, bias=False)          # 留 fp（提案 §2.2）
        self.x_embedder = nn.Linear(68, dim, bias=False)           # 留 fp（K=68 小层）
        self.final_layer = nn.Linear(dim, 64, bias=False)          # 留 fp（N=64 小层）
        self.llm_adapter = nn.Linear(dim, dim, bias=False)         # 防误伤哨兵


_QUANT_PATHS = ig._QUANT_LAYER_PATHS


def _count_quant_in(block):
    """统计单个 block 内 10 个目标层中已被置换为 QuantLinear 的数量。"""
    n = 0
    for path in _QUANT_PATHS:
        mod = block
        for nm in path.split("."):
            mod = getattr(mod, nm, None)
            if mod is None:
                break
        if isinstance(mod, ig.QuantLinear):
            n += 1
    return n


def _count_quant(model):
    return sum(_count_quant_in(block) for block in model.blocks)


def section_quantize_chain(rep):
    p("")
    p("=" * 72)
    p("[3] quantize_dit 置换链（10 大层/块 + 留 fp 清单 + EXCLUDE + LoRA 守卫 + fail-loud）")
    p("=" * 72)

    # 3a 全链置换：每块恰 10 个 QuantLinear；留 fp 清单 / llm_adapter 不动（提案 §2.2/§2.3）
    model = FakeDiT().to(DEV)
    model = model.to(torch.float16)
    keep = copy.deepcopy(model)                                 # fp16 参考快照（同卡，模型极小）
    stats = ig.quantize_dit(model, verbose=False)
    rep.raw("chain_quantized_count", stats["n_quantized"] == 20 and _count_quant(model) == 20,
            f"quantized={stats['n_quantized']} (期望 2 块 × 10)")
    untouched_ok = all(isinstance(getattr(model, nm), nn.Linear)
                       for nm in ("t_embedder", "x_embedder", "final_layer", "llm_adapter"))
    rep.raw("chain_fp_layers_untouched", untouched_ok, "t_embedder/x_embedder/final_layer/llm_adapter 仍为 nn.Linear")
    adaln_ok = all(isinstance(block.adaln_modulation_self_attn[1], nn.Linear)
                   and isinstance(block.adaln_modulation_cross_attn[1], nn.Linear)
                   for block in model.blocks)
    rep.raw("chain_adaln_untouched", adaln_ok, "adaln_modulation 各段留 fp（M=T=1 → 0.08 TOPS，提案 §1.2）")
    bias_kept = isinstance(model.blocks[1].mlp.layer1, ig.QuantLinear) \
        and model.blocks[1].mlp.layer1.bias_fp16 is not None
    rep.raw("chain_bias_preserved", bias_kept, "mlp_bias=True 块置换后 bias 保留")

    # 3b 整层 diff：置换后 vs 原 fp16 nn.Linear（部署基线，提案 §6.1-4），rel 门 2.5e-2
    for i, path in enumerate(_QUANT_PATHS):
        mod_old = keep.blocks[0]
        mod_new = model.blocks[0]
        for nm in path.split("."):
            mod_old = getattr(mod_old, nm)
            mod_new = getattr(mod_new, nm)
        x = torch.randn(256, mod_old.in_features,
                        generator=torch.Generator().manual_seed(50 + i)).to(torch.float16).to(DEV)
        y_old = mod_old(x)
        y_new = mod_new(x)
        rep.check(f"chain_block0_{path}", y_new, y_old,
                  atol=REL_GATE * max(y_old.float().abs().max().item(), 1e-12))

    # 3c EXCLUDE 名单：命中子串者保持 nn.Linear（提案 §3.1）
    m2 = FakeDiT().to(torch.float16).to(DEV)
    st2 = ig.quantize_dit(m2, exclude=["cross_attn"], verbose=False)
    cross_kept = all(isinstance(m2.blocks[i].cross_attn.q_proj, nn.Linear)
                     and isinstance(m2.blocks[i].cross_attn.k_proj, nn.Linear)
                     for i in range(2))
    self_quant = all(isinstance(m2.blocks[i].self_attn.q_proj, ig.QuantLinear) for i in range(2))
    rep.raw("exclude_cross_attn", st2["n_quantized"] == 12 and cross_kept and self_quant,
            f"quantized={st2['n_quantized']}（self 4+mlp 2 = 6/块），cross 8 层保持 fp16")
    m3 = FakeDiT().to(torch.float16).to(DEV)
    st3 = ig.quantize_dit(m3, exclude=["blocks.1"], verbose=False)
    rep.raw("exclude_block_suffix", st3["n_quantized"] == 10 and _count_quant_in(m3.blocks[1]) == 0,
            "子串 blocks.1 命中 → 块 1 整体不量化")

    # 3d LoRA 前置检查：未合并残留 → 拒绝量化并报错（派工说明 + 提案 §1.5/§3.2）
    class _FakeLoraModule(nn.Module):
        def forward(self, x):
            raise RuntimeError("unmerged lora forward must not run")

    m4 = FakeDiT().to(torch.float16).to(DEV)
    m4.blocks[0].self_attn.q_proj.forward = _FakeLoraModule().forward   # sd-scripts monkey-patch 形态
    try:
        ig.quantize_dit(m4, verbose=False)
        rep.raw("lora_guard_forward_patch", False, "forward 劫持未被检出")
    except RuntimeError as e:
        rep.raw("lora_guard_forward_patch", "未合并 LoRA" in str(e), f"RuntimeError: {str(e)[:60]}")

    m5 = FakeDiT().to(torch.float16).to(DEV)
    m5.blocks[1].mlp.layer2._tp_lora_adapter = object()                 # TP adapter 形态
    try:
        ig.quantize_dit(m5, verbose=False)
        rep.raw("lora_guard_tp_adapter", False, "_tp_lora_adapter 未被检出")
    except RuntimeError as e:
        rep.raw("lora_guard_tp_adapter", "未合并 LoRA" in str(e), f"RuntimeError: {str(e)[:60]}")

    m6 = FakeDiT().to(torch.float16).to(DEV)
    m6.blocks[0].cross_attn.k_proj.lora_adapter = _FakeLoraModule()     # 模型内 LoRA 模块实例
    try:
        ig.quantize_dit(m6, verbose=False)
        rep.raw("lora_guard_module_in_tree", False, "模型内 LoRA 模块实例未被检出")
    except RuntimeError as e:
        rep.raw("lora_guard_module_in_tree", "未合并 LoRA" in str(e), f"RuntimeError: {str(e)[:60]}")

    # 3e 非 XPU fail-loud（提案 §3.5：设备不符入口报错，不静默回退）
    m7 = FakeDiT()                                                     # 留在 CPU
    try:
        ig.quantize_dit(m7, verbose=False)
        rep.raw("entry_cpu_fail_loud", False, "CPU 模型未报错")
    except RuntimeError as e:
        rep.raw("entry_cpu_fail_loud", "fail-loud" in str(e), f"RuntimeError: {str(e)[:60]}")

    return rep


# ---------------------------------------------------------------------------
# 4) 默认关回归 + 训练路径零接触（提案 §6.1-5/§3.3，静态源码检查）
# ---------------------------------------------------------------------------

def section_static_regression(rep):
    p("")
    p("=" * 72)
    p("[4] 默认关回归 + 训练路径零接触（静态源码检查，提案 §3.3 grep 方案）")
    p("=" * 72)

    gen_src = open(os.path.join(ROOT, "anima_gen.py"), encoding="utf-8").read()
    guard = 'os.environ.get("ANIMA_XPU_INT8_GEN", "0") == "1"'
    rep.raw("gen_default_off_guard", guard in gen_src, "anima_gen.py 仅在 env==1 时进入量化分支")
    rep.raw("gen_one_shot_only",
            gen_src.count(guard) == 1 and "XPU-int8-gen BEGIN" in gen_src and "XPU-int8-gen END" in gen_src,
            f"接入点唯一（guard 出现 {gen_src.count(guard)} 次，BEGIN/END 标记配对）")
    server_seg = gen_src[gen_src.index("def run_server"):gen_src.index("def main")]
    rep.raw("gen_server_branch_clean", "INT8_GEN" not in server_seg and "int8_gen" not in server_seg,
            "server 分支零改动（server 动态 LoRA 与 int8 互斥，提案 §1.5）")

    train_files = [
        "anima_train.py", "anima_train_network.py", "anima_train_tensor_sequence_parallel.py",
        "anima_train_network_tensor_sequence_parallel.py", "train_network.py", "fine_tune.py",
        "library/anima_models.py", "library/anima_utils.py", "library/anima_train_utils.py",
    ]
    zero_touch = True
    bad = []
    for rel in train_files:
        src = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        for sym in ("int8_gen", "INT8_GEN", "_int_mm", "QuantLinear"):
            if sym in src:
                zero_touch = False
                bad.append(f"{rel}:{sym}")
    rep.raw("training_zero_touch", zero_touch, "R4 符号零命中" if zero_touch else f"命中: {bad[:6]}")

    return rep


# ---------------------------------------------------------------------------
# 5) §4.4 微基准：_int_mm 吞吐 + fp16 对照 + QuantLinear 整体
# ---------------------------------------------------------------------------

def section_microbench(rep):
    p("")
    p("=" * 72)
    p("[5] §4.4 微基准：_int_mm 吞吐（TOPS = 2·M·K·N / t）+ fp16 对照 + QuantLinear 整体")
    p("=" * 72)

    torch.manual_seed(0)
    tops = {}
    low_shapes = []
    M_LIST = (1024, 2048, 4096, 8192)   # 派工核心 M ∈ {2048, 4096, 8192}；M=1024 为 §4.4 附加档
    N_LIST = (2048, 6144, 8192)
    K = 2048

    p(f"{'M':>6} {'K':>6} {'N':>6} | {'int8 ms':>9} {'TOPS':>7} | {'fp16 ms':>9} {'TFLOP/s':>8} | {'加速比':>6}")
    for M in M_LIST:
        for N in N_LIST:
            a8 = torch.randint(-127, 128, (M, K), dtype=torch.int8, device=DEV)
            b8 = torch.randint(-127, 128, (K, N), dtype=torch.int8, device=DEV)
            ti = bench_lib.bench(lambda: torch._int_mm(a8, b8), n=10, warmup=3)
            tops_i = 2 * M * K * N / (ti["median_ms"] / 1e3) / 1e12

            x = torch.randn(M, K, device=DEV).to(torch.float16)
            W = (torch.randn(N, K, device=DEV) * 0.02).to(torch.float16)
            tf = bench_lib.bench(lambda: F.linear(x, W), n=10, warmup=3)
            tflop_f = 2 * M * K * N / (tf["median_ms"] / 1e3) / 1e12

            speedup = tf["median_ms"] / ti["median_ms"]
            flag = " [LOW]" if tops_i < LOW_TOPS else ""
            if tops_i < LOW_TOPS:
                low_shapes.append(f"M{M}_N{N}")
            p(f"{M:>6} {K:>6} {N:>6} | {ti['median_ms']:>9.3f} {tops_i:>7.2f} | "
              f"{tf['median_ms']:>9.3f} {tflop_f:>8.2f} | {speedup:>6.2f}x{flag}")
            tops[f"M{M}_K{K}_N{N}"] = {"int8_tops": round(tops_i, 2), "int8_ms": ti["median_ms"],
                                       "fp16_ms": tf["median_ms"], "fp16_tflops": round(tflop_f, 2),
                                       "speedup": round(speedup, 2), "low": tops_i < LOW_TOPS}
            del a8, b8, x, W

    # cross k/v 形状（提案 §4.4：(1024/2048, 1024→2048)）
    for M in (1024, 2048):
        Kc, Nc = 1024, 2048
        a8 = torch.randint(-127, 128, (M, Kc), dtype=torch.int8, device=DEV)
        b8 = torch.randint(-127, 128, (Kc, Nc), dtype=torch.int8, device=DEV)
        ti = bench_lib.bench(lambda: torch._int_mm(a8, b8), n=10, warmup=3)
        tops_i = 2 * M * Kc * Nc / (ti["median_ms"] / 1e3) / 1e12
        flag = " [LOW]" if tops_i < LOW_TOPS else ""
        if tops_i < LOW_TOPS:
            low_shapes.append(f"cross_M{M}")
        p(f"{M:>6} {Kc:>6} {Nc:>6} | {ti['median_ms']:>9.3f} {tops_i:>7.2f} | (cross k/v){flag}")
        tops[f"cross_M{M}_K{Kc}_N{Nc}"] = {"int8_tops": round(tops_i, 2), "int8_ms": ti["median_ms"],
                                           "low": tops_i < LOW_TOPS}
        del a8, b8

    # QuantLinear 整体（激活量化 + _int_mm + dequant）vs F.linear fp16（提案 §4.4 第三项）
    p("")
    p(f"{'M':>6} {'K':>6} {'N':>6} | {'QuantLinear ms':>14} {'fp16 ms':>9} {'整体加速比':>9}")
    e2e = {}
    for M in (2048, 8192):
        for (Kk, Nn) in ((2048, 2048), (2048, 8192)):
            W = make_weight(Kk, Nn, seed=M + Nn)
            ql = ig.QuantLinear(Kk, Nn, bias=None, weight=W).to(DEV)
            x = torch.randn(M, Kk, device=DEV).to(torch.float16)
            tq = bench_lib.bench(lambda: ql(x), n=10, warmup=3)
            tf = bench_lib.bench(lambda: F.linear(x, W), n=10, warmup=3)
            sp = tf["median_ms"] / tq["median_ms"]
            p(f"{M:>6} {Kk:>6} {Nn:>6} | {tq['median_ms']:>14.3f} {tf['median_ms']:>9.3f} {sp:>9.2f}x")
            e2e[f"M{M}_K{Kk}_N{Nn}"] = {"quantlinear_ms": tq["median_ms"], "fp16_ms": tf["median_ms"],
                                        "speedup": round(sp, 2)}
            del W, ql, x

    return tops, low_shapes, e2e


# ---------------------------------------------------------------------------

def main():
    bench_lib.single_process_guard()
    rep = RecReport("int8_gen")
    section_correctness(rep)
    section_fallback(rep)
    section_quantize_chain(rep)
    section_static_regression(rep)
    tops, low_shapes, e2e = section_microbench(rep)

    p("")
    n_fail = rep.summary()

    if n_fail == 0:
        bench_lib.append_result({
            "experiment": "r4_impl",
            "verdict": "PASS",
            "owner": "engineer",
            "task": "t-9",
            "config": {
                "env": {"ANIMA_XPU_INT8_GEN": "1(仅生成端接入, 测试直接调用)",
                        "ANIMA_XPU_INT8_GEN_EXCLUDE": os.environ.get("ANIMA_XPU_INT8_GEN_EXCLUDE", "")},
                "torch": torch.__version__,
                "device": "xpu",
                "rel_gate": REL_GATE,
                "triton_fused": ig._TRITON_OK,
            },
            "metrics": {
                "n_checks": rep.n_pass,
                "rel_max": max((r["rel"] for r in rep.rows if "rel" in r), default=None),
                "rel_gate_2p5e2_max": max((r["rel"] for r in rep.rows
                                           if "rel" in r and r["gate_rel"] is not None
                                           and abs(r["gate_rel"] - REL_GATE) < 1e-9), default=None),
                "int_mm_tops": tops,
                "low_tops_shapes": low_shapes,
                "quantlinear_e2e": e2e,
            },
            "note": "单层门 rel≤2.5e-2 全过（triton 融合 kernel vs eager 参考一致性含内）；"
                    "零行恰零/溢出哨兵/LoRA 守卫/fail-loud/静态回归过；§4.4 _int_mm 吞吐已记账"
                    "（[LOW]=<6 TOPS 需回 Lead 裁决收益模型）",
        })
        p(f"[ledger] results.jsonl 已记账 experiment=r4_impl（{rep.n_pass} checks）")
    else:
        p(f"[ledger] 未记账：{n_fail} 项 FAIL")

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
