# -*- coding: utf-8 -*-
"""R4 (t-9) W8A8 int8 量化生成端 Linear（Intel XPU, torch._int_mm + Triton 融合 kernel）。

实现依据：.collab/proposals/R4-int8-gen-proposal.md（数学定义 §2.1、量化集合 §2.2、
接入设计 §3、回退矩阵 §3.5、融合 dequant kernel §4.2）+ Lead 派工说明（范围以派工
说明为准：quantize_dit(model, exclude=...) 主函数 + 生成端 env 接入；forward 形状/
设备不满足时回退 fp16 GEMM 路径）。

组件：
- eager 参考实现：quantize_weight / quantize_activation / QuantLinear._dequant 的 eager 段
  （§2.1 逐算子定义，e2e 微基准证明其在 N=2048 主力形状上慢于 fp16 GEMM，仅作参考/回退）
- Triton 融合 kernel（默认路径，无 tl.dot、无 torch.compile）：
  _act_quant_kernel（per-token absmax + 量化，单趟行内完成：BLOCK_K=next_pow2(K) 单块
  覆盖整行，读 fp16 2B + 写 int8 1B + sx）
  _dequant_kernel（int32 → fp32 ×sx×sw → 激活 dtype 单趟，读 4B + 写 2B，bias 加回）
  语义与 §2.1 完全一致（fp32 内乘、单次舍入、零行守卫）；smoke 失败自动回退 eager 并告警。
- QuantLinear：forward = 激活量化 → torch._int_mm(x8, w8_T) → int32 → dequant → +bias；
  形状/设备不符时回退 fp16 GEMM 路径（keep_fp16 时用原权重，否则用 w8 反量化重建）。
- quantize_dit(model, exclude=...)：置换每块 10 个大层（§2.2 清单），LoRA 前置检查，
  非 XPU / _int_mm smoke 失败 fail-loud（提案 §3.5）。

数学（提案 §2.1，W8A8 对称量化）：
  权重  per-output-channel static scale（加载/量化时一次性）：
        sw[n] = absmax(W[n,:]) / 127                       (N,) fp32
        w8    = round(W / sw[:,None]).clamp(-127,127) int8  (N,K) 计算
        存储  w8_T (K,N) int8 连续（= w8.t().contiguous()，供 _int_mm 直接消费）
  激活  per-token dynamic scale（每次调用）：
        am    = absmax(x2, dim=1)                          (M,) fp32
        sx    = where(am > 0, am / 127, 1.0)               零行守卫（提案 §1.7/§2.1）
        x8    = round(x2.float() * (1/sx)[:,None]).clamp(-127,127) int8
  GEMM  out32 = torch._int_mm(x8, w8_T)                (M,N) int32
  dequant y = (out32.float() * sx[:,None] * sw[None,:]).to(x.dtype)   fp32 内乘、单次舍回
  bias  保留 fp16 加回路径（本模型 DiT 全部 bias=False，作为通用路径保留，提案 §1.1）

XPU 约定（R2/R3 惯例）：
- 环境开关在 anima_gen.py 解析（ANIMA_XPU_INT8_GEN，默认关，导入/接入不改变默认路径）；
- EXCLUDE 子名单 ANIMA_XPU_INT8_GEN_EXCLUDE 在本模块导入时解析一次（改 env 需重启进程）；
- 训练路径零接触：本模块只应被 anima_gen.py one-shot 分支 import。

XPU-int8-gen
"""

import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice as _libdevice

__all__ = ["QuantLinear", "quantize_dit", "quantize_dit_for_gen", "quantize_weight",
           "quantize_activation", "act_quant_triton", "dequant_int32_triton"]

# EXCLUDE 名单：导入时解析一次（提案 §3.1，R2/R3 惯例；改 env 需重启进程）。
# 逗号分隔的模块名子串，命中者不量化、保持 nn.Linear fp16。
_EXCLUDE_ENV = os.environ.get("ANIMA_XPU_INT8_GEN_EXCLUDE", "")
EXCLUDE_DEFAULT = tuple(s.strip() for s in _EXCLUDE_ENV.split(",") if s.strip()) if _EXCLUDE_ENV else ()

# keep_fp16 默认值（导入时解析）：=1 时 QuantLinear 保留原 fp16 权重（VRAM 收益落空，仅调试/消融用）。
_KEEP_FP16_ENV = os.environ.get("ANIMA_XPU_INT8_GEN_KEEP_FP16", "0") == "1"

# 量化目标层（提案 §2.2/§2.3：每块 10 个大层，不做全树 walk——只匹配 blocks.{i} 下
# 的显式名字清单，adaln_modulation / t_embedder / x_embedder / final_layer / llm_adapter
# 等一律不触碰，匹配不到的层保持原 nn.Linear 原样）。
_QUANT_LAYER_PATHS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj",
    "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj",
    "mlp.layer1", "mlp.layer2",
)
# blocks.{i}.{path} 的整体校验正则（防误伤：llm_adapter 等不含 "blocks.<int>." 前缀）
_BLOCK_LAYER_RE = re.compile(
    r"^blocks\.\d+\.(?:self_attn|cross_attn)\.(?:q_proj|k_proj|v_proj|output_proj)$"
    r"|^blocks\.\d+\.mlp\.layer[12]$"
)


def quantize_weight(W):
    """权重 per-output-channel 对称量化（提案 §2.1 static 段）。

    W: (N, K) fp16/bf16 nn.Linear.weight。
    返回 (w8_T, sw)：w8_T (K,N) int8 连续（_int_mm 直接消费，避免调用期转置视图）、
    sw (N,) fp32。
    """
    N, K = W.shape
    am_w = W.detach().float().abs().amax(dim=1)                 # (N,) 每输出通道 absmax（fp32 归约）
    sw = am_w / 127.0                                           # (N,) fp32 scale
    # 零通道守卫：全零权重行 → sw=0 会除零；约定 scale 取 1（w8=0，结果仍为 0）
    sw = torch.where(am_w > 0, sw, torch.ones_like(sw))
    w8 = torch.round(W.detach().float() / sw[:, None]).clamp_(-127, 127).to(torch.int8)  # (N,K)
    w8_T = w8.t().contiguous()                                  # (K,N) 连续布局，一次性转置拷贝
    return w8_T, sw


def quantize_activation(x, K=None):
    """激活 per-token 动态量化（提案 §2.1 dynamic 段）。

    x: (..., K) 任意前导维（nn.Linear 语义）；返回 (x8 (M,K) int8, sx (M,) fp32)。
    零行守卫（提案 §1.7）：masked text token 全零行 → am=0 → sx=1（该行 x8=0、输出=0，
    与 fp16 行为一致）。XPU 注释：量化与 _int_mm 均与激活 dtype 无关（fp16/bf16 通用）。
    """
    if K is None:
        K = x.shape[-1]
    x2 = x.reshape(-1, K)                                       # (M,K)，见后置连续检查
    if not x2.is_contiguous():                                  # 非连续输入（提案 §2.3）：瞬态小开销
        x2 = x2.contiguous()
    am = x2.detach().float().abs().amax(dim=1)                  # (M,) 行内最大绝对值
    sx = torch.where(am > 0, am / 127.0, torch.ones_like(am))   # (M,) fp32；零行守卫 sx=1
    x8 = torch.round(x2.detach().float() * (1.0 / sx)[:, None]).clamp_(-127, 127).to(torch.int8)
    return x8, sx


# ---------------------------------------------------------------------------
# XPU 融合 kernel（提案 §4.2 stretch 项落地：Triton 元素级，无 tl.dot、无 torch.compile）
# 依据（e2e 实测，benchmarks/test_int8_gen.py §5）：eager 逐算子量化/dequant 的
# fp32 中间量流量使 QuantLinear 整体在 N=2048 主力形状上反而慢于 fp16 GEMM
#（0.61-0.82x）——与提案 §4.2 预警一致，故融合 kernel 为本实现默认路径；
# eager 逐算子路径保留为参考/回退（quantize_activation / QuantLinear._dequant 的 eager 段）。
# 语义与 §2.1 逐算子定义一致：absmax 在 fp32 归约、量化乘法 fp32、dequant
# fp32 内 ×sx×sw 单次舍回激活 dtype、bias 在舍回后以 fp16 加回。
# ---------------------------------------------------------------------------

_TRITON_OK = True           # quantize_dit 入口 smoke 失败时置 False → 全量走 eager 参考路径


@triton.jit
def _act_quant_kernel(X, X8, SX, K, BLOCK_K: tl.constexpr):
    """逐行（per-token）激活量化，单趟行内完成：fp32 absmax → sx（零行守卫 sx=1）→
    rint(x*(1/sx)).clamp(±127) → int8。与 §2.1 eager 定义同值（fp32 乘法后单次舍入）。

    注意：本 kernel 不做 K 方向分块循环——实测本 triton 构建（3.8.0 intel）对
    "python 标量在 runtime-trip-count 循环内被提升为张量再携带"会产生错误结果
    （K>BLOCK_K 时 sx 错，见 t-9 探测），故由 wrapper 保证 BLOCK_K=next_pow2(K)
    单块覆盖整行（本模型最大 K=8192）。"""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    m = offs < K
    xc = tl.load(X + row * K + offs, mask=m, other=0.0).to(tl.float32)
    am = tl.max(tl.abs(xc), axis=0)                                 # 行内 fp32 absmax（精确）
    sx = tl.where(am > 0, am / 127.0, 1.0)                          # 零行守卫（提案 §1.7）
    tl.store(SX + row, sx)
    inv = 1.0 / sx
    # 注：本 triton 构建无 tl.round，用 libdevice.rint（half-to-even，与 eager
    # torch.round 语义一致；±1 边界差由 §1 一致性检查把关）
    q = _libdevice.rint(xc * inv)
    q = tl.minimum(tl.maximum(q, -127.0), 127.0)
    tl.store(X8 + row * K + offs, q.to(tl.int8), mask=m)


@triton.jit
def _dequant_kernel(OUT32, SX, SW, BIAS, Y, N, BLOCK_N: tl.constexpr, HAS_BIAS: tl.constexpr):
    """dequant：y = (out32(fp32) × sx[行] × sw[列]).to(激活 dtype)，fp32 内乘、单次舍回；
    bias 存在时在舍回后以原 dtype 加回（提案 §2.1 bias 段）。2D grid：(row, N/BLOCK_N)。"""
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = offs < N
    sx = tl.load(SX + row)
    sw = tl.load(SW + offs, mask=m, other=0.0)
    o = tl.load(OUT32 + row * N + offs, mask=m, other=0).to(tl.float32)
    y = (o * sx * sw).to(Y.dtype.element_ty)
    if HAS_BIAS:
        b = tl.load(BIAS + offs, mask=m, other=0.0).to(Y.dtype.element_ty)
        y = y + b
    tl.store(Y + row * N + offs, y, mask=m)


_QUANT_K_MAX = 8192   # 单块覆盖上限（本模型最大 K=mlp.layer2 的 8192；更大 K 回退 eager）


def act_quant_triton(x2):
    """Triton per-token 激活量化（x2: (M,K) 连续 fp16/bf16）→ (x8 int8, sx fp32)。

    K 必须 ≤ _QUANT_K_MAX（BLOCK_K=next_pow2(K) 单块覆盖整行）；超出返回 None 由
    调用方回退 eager 参考路径。
    """
    M, K = x2.shape
    if K > _QUANT_K_MAX:
        return None
    x8 = torch.empty((M, K), dtype=torch.int8, device=x2.device)
    sx = torch.empty((M,), dtype=torch.float32, device=x2.device)
    BLOCK_K = max(triton.next_power_of_2(K), 16)
    _act_quant_kernel[(M,)](x2, x8, sx, K, BLOCK_K=BLOCK_K, num_warps=8)
    return x8, sx


def dequant_int32_triton(out32, sx, sw, bias=None, out_dtype=torch.float16):
    """Triton dequant（out32: (M,N) int32 连续；sx (M,) fp32；sw (N,) fp32；bias 可选）。"""
    M, N = out32.shape
    y = torch.empty((M, N), dtype=out_dtype, device=out32.device)
    grid = (M, triton.cdiv(N, 2048))
    _dequant_kernel[grid](out32, sx, sw, bias, y, N, BLOCK_N=2048,
                          HAS_BIAS=bias is not None, num_warps=8)
    return y


def _triton_smoke():
    """入口 smoke（quantize_dit 调用）：量化→_int_mm→dequant 全链可编译可跑。

    失败 → 置 _TRITON_OK=False 并告警（回退 eager 参考路径，数值语义不变、仅性能回退；
    打印告警保证 A/B 记账诚实）。XPU-int8-gen
    """
    global _TRITON_OK
    try:
        x = torch.randn(8, 64, device="xpu", dtype=torch.float16)
        w8_T, sw = quantize_weight(torch.randn(64, 64, device="xpu") * 0.02)
        x8, sx = act_quant_triton(x)
        out32 = torch._int_mm(x8, w8_T)
        y = dequant_int32_triton(out32, sx, sw, None, torch.float16)
        assert y.shape == (8, 64) and torch.isfinite(y).all().item()
        return True
    except Exception as e:
        _TRITON_OK = False
        print(f"[int8_gen] WARN: Triton 融合 kernel smoke 失败，回退 eager 参考路径: {e}")
        return False


class QuantLinear(nn.Module):
    """W8A8 量化 Linear 替换件（提案 §2.1/§2.3）。

    forward = 激活量化 → torch._int_mm(x8, w8_T) → int32 → dequant（fp32 内 × sx×sw，
    单次舍回 x.dtype）→ +bias（若存在）。形状/设备不满足快速路径前置条件时回退
    fp16 GEMM 路径（派工说明 + 提案 §3.5 回退矩阵语义）。

    显存（提案 §3.4）：keep_fp16=False（默认）时不保留原 fp16 权重——回退路径按需从
    w8/sw 反量化重建（fp16 GEMM 语义等价于"量化后权重"的 fp16 路径）；keep_fp16=True
    仅调试/消融用（ANIMA_XPU_INT8_GEN_KEEP_FP16=1）。
    """

    def __init__(self, in_features, out_features, bias=True, weight=None, keep_fp16=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if weight is None:
            raise ValueError("QuantLinear 需要原始权重（weight=(N,K)），不提供随机初始化构造")
        w8_T, sw = quantize_weight(weight)
        # XPU 注释：w8_T/sw 以 buffer 注册（随 .to(device) 迁移，不进 state_dict 语义外对象）
        self.register_buffer("w8_T", w8_T)                      # (K,N) int8 连续
        self.register_buffer("sw", sw)                          # (N,) fp32
        if bias is not None and bias is not False and (isinstance(bias, torch.Tensor) and bias.numel()):
            self.register_buffer("bias_fp16", bias.detach().to(weight.dtype).clone())
        else:
            self.bias_fp16 = None
        self._w_fp16 = None                                     # 原 fp16 权重（keep_fp16 时保留）
        if keep_fp16 is None:
            keep_fp16 = _KEEP_FP16_ENV
        if keep_fp16:
            self._w_fp16 = weight.detach().to(weight.dtype).clone()

    # -- 快速路径前置条件（XPU + _int_mm 可用 + 形状/连续性满足）----------------
    def _fast_path_ok(self, x):
        if not _INT_MM_AVAILABLE:                               # _int_mm 不可用（入口 smoke 失败时置 False）
            return False
        if x.device.type != "xpu":                              # 设备不符 → 回退（_int_mm 为 XPU 专用路径）
            return False
        if x.device != self.w8_T.device:                        # 设备不符 → 回退
            return False
        if x.shape[-1] != self.in_features:                     # 形状不满足 → 回退
            return False
        return True

    def _fallback_forward(self, x):
        """fp16 GEMM 回退路径（派工说明"回退原 fp16 路径"）。

        keep_fp16=True：使用原 fp16 权重（与被替换的 nn.Linear 逐位一致）；
        keep_fp16=False：从 w8/sw 反量化重建 fp16 权重（量化近似权重走 fp16 GEMM）。
        """
        if self._w_fp16 is not None:
            w = self._w_fp16
        else:
            w = (self.w8_T.detach().float() * self.sw[None, :]).to(x.dtype)  # (K,N) → F.linear 需要 (N,K)
            w = w.t()
        b = self.bias_fp16.to(x.dtype) if self.bias_fp16 is not None else None
        return F.linear(x, w.to(x.dtype), b)

    def _quantize_act(self, x2):
        """激活量化：默认 Triton 融合 kernel（提案 §4.2），失败/不可用时回退 eager 参考实现。

        x2: (M,K) 已连续化的 2D 视图。两条路径数值语义一致（§2.1），见 §1 单层门 + 一致性检查。
        """
        global _TRITON_OK
        if _TRITON_OK and x2.dtype in (torch.float16, torch.bfloat16):
            try:
                r = act_quant_triton(x2)
                if r is not None:                               # K 超单块上限 → 回退 eager
                    return r
            except Exception as e:
                _TRITON_OK = False
                print(f"[int8_gen] WARN: Triton 激活量化失败，本次起回退 eager 参考路径: {e}")
        return quantize_activation(x2, self.in_features)

    def _dequant(self, out32, sx, out_dtype):
        """dequant（含 bias 加回）：Triton 融合 kernel（fp32 内 ×sx×sw 单次舍回 + bias）
        或 eager 参考实现（提案 §4.2：融合 kernel 避免 fp32 中间量落显存）。"""
        global _TRITON_OK
        if _TRITON_OK and out_dtype in (torch.float16, torch.bfloat16):
            try:
                return dequant_int32_triton(out32, sx, self.sw, self.bias_fp16, out_dtype)
            except Exception as e:
                _TRITON_OK = False
                print(f"[int8_gen] WARN: Triton dequant 失败，本次起回退 eager 参考路径: {e}")
        y = (out32.float() * sx[:, None] * self.sw[None, :]).to(out_dtype)
        if self.bias_fp16 is not None:
            y = y + self.bias_fp16.to(out_dtype)
        return y

    def forward(self, x):
        if not self._fast_path_ok(x):
            return self._fallback_forward(x)
        K, N = self.in_features, self.out_features
        x2 = x.reshape(-1, K)                                   # (M,K)；非连续时 .contiguous()（提案 §2.3）
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        x8, sx = self._quantize_act(x2)                         # (M,K) int8, (M,) fp32
        out32 = torch._int_mm(x8, self.w8_T)                    # (M,N) int32（XPU 专用算子）
        y = self._dequant(out32, sx, x.dtype)                   # fp32 内乘 sx×sw 单次舍回 + bias
        return y.reshape(*x.shape[:-1], N)                      # 恢复 nn.Linear 前导维语义

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, dtype=w8a8_int8_xpu"


# _int_mm 可用性：导入时不做探测（探测在 quantize_dit 入口 smoke 失败时置 False；
# 单独 import 本模块做纯 CPU/单元测试不触发 XPU 依赖）。
_INT_MM_AVAILABLE = True


# ---------------------------------------------------------------------------
# quantize_dit 主函数（派工说明：quantize_dit(model, exclude=...)）
# ---------------------------------------------------------------------------

def _iter_quant_targets(model):
    """枚举 quantize 目标（提案 §2.3：显式名字清单，不做全树 walk）。

    yield (qname, parent_module, leaf_name, module)；只产出 blocks.{i} 下
    10 个大层且当前仍为 nn.Linear 的（EXCLUDE/重复调用时命中者被跳过）。
    """
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        return
    for i, block in enumerate(blocks):
        for path in _QUANT_LAYER_PATHS:
            parent = block
            ok = True
            for name in path.split(".")[:-1]:
                parent = getattr(parent, name, None)
                if parent is None:
                    ok = False
                    break
            if not ok:
                continue
            leaf = path.split(".")[-1]
            mod = getattr(parent, leaf, None)
            if mod is None or not isinstance(mod, nn.Linear):
                continue
            qname = f"blocks.{i}.{path}"
            if not _BLOCK_LAYER_RE.match(qname):                # 双保险（防结构性意外）
                continue
            yield qname, parent, leaf, mod


def _assert_no_unmerged_lora(model):
    """LoRA 时序前置检查（派工说明 + 提案 §1.5/§3.2）。

    若存在未合并 LoRA 模块/forward 劫持则拒绝量化并报错——量化会把未合并权重
    烧进 int8（不可逆错误）。检测三类残留：
      1) 目标层 forward 被替换为 LoRA 模块的绑定方法（networks/lora.py apply_to
         的 monkey-patch 形态：org_module.forward = self.forward）；
      2) 目标层挂载了 TP LoRA adapter 属性（networks/lora_anima.py: `_tp_lora_adapter`）；
      3) 全模型树上存在类名含 "lora" 的子模块实例（LoRAModule/LoHA/LoKr 等挂在模型内）。
    注意：one-shot 路径 load_models 内 merge_to 后网络对象已 del，正常状态零命中。
    """
    offenders = []
    for qname, parent, leaf, mod in _iter_quant_targets(model):
        fwd_self = getattr(mod.forward, "__self__", None)
        if fwd_self is not None and fwd_self is not mod:
            offenders.append(f"{qname}: forward 被劫持（疑似未合并 LoRA）")
        if getattr(mod, "_tp_lora_adapter", None) is not None:
            offenders.append(f"{qname}: 存在 _tp_lora_adapter（疑似未合并 LoRA）")
    if not offenders:
        for name, m in model.named_modules():
            if "lora" in type(m).__name__.lower() and isinstance(m, nn.Module):
                offenders.append(f"{name}: 模型内存在 LoRA 模块实例 {type(m).__name__}")
                break
    if offenders:
        raise RuntimeError(
            "[int8_gen] 检测到未合并 LoRA 残留，拒绝量化（LoRA 必须先 merge 后量化，提案 §1.5）。"
            "请确认走 one-shot 路径（load_models 已完成 merge）。命中：" + "; ".join(offenders[:8])
        )


def _int_mm_smoke():
    """入口 _int_mm smoke（提案 §2.3/§3.5：(4,64,64) 级别；失败 fail-loud，不静默回退）。"""
    try:
        a = torch.randint(-127, 128, (4, 64), dtype=torch.int8, device="xpu")
        b = torch.randint(-127, 128, (64, 64), dtype=torch.int8, device="xpu")
        out = torch._int_mm(a, b)
        assert out.dtype == torch.int32 and out.shape == (4, 64)
        return True
    except Exception as e:
        raise RuntimeError(f"[int8_gen] torch._int_mm XPU smoke 失败，fail-loud（不做静默回退）: {e}")


def quantize_dit(model, exclude=None, keep_fp16=None, verbose=True):
    """置换 DiT 每块 10 个大层为 QuantLinear（派工说明主入口；提案 §2.2/§2.3/§3.2）。

    model: 已 .to(xpu) 且 LoRA 已 merge 的 DiT（anima_gen.load_models 之后、采样之前调用）。
    exclude: None → 用导入时解析的 ANIMA_XPU_INT8_GEN_EXCLUDE；否则用传入的子串列表
             （命中 qualified name（如 blocks.3.cross_attn.k_proj）者保持 nn.Linear fp16）。
    keep_fp16: None → 用导入时解析的 ANIMA_XPU_INT8_GEN_KEEP_FP16。
    返回统计 dict（n_quantized / n_excluded / n_missing / quantized_names）。

    不量化（提案 §2.2）：adaln_modulation（M=T=1 → 0.08 TOPS 反而慢 34× + 调制参数
    直接进残差流）、t_embedder / x_embedder（K=68 小层）/ final_layer（N=64 小层）。
    """
    dev = next(model.parameters(), None)
    dev = dev.device if dev is not None else torch.device("cpu")
    if dev.type != "xpu":
        raise RuntimeError(
            f"[int8_gen] DiT 不在 XPU 上（device={dev.type}），fail-loud（提案 §3.5：不做静默回退）。"
        )
    global _INT_MM_AVAILABLE
    _int_mm_smoke()                                             # XPU 入口 smoke（失败抛错）
    _INT_MM_AVAILABLE = True
    _triton_smoke()                                             # 融合 kernel smoke（失败回退 eager，仅性能）
    _assert_no_unmerged_lora(model)

    if exclude is None:
        exclude = EXCLUDE_DEFAULT
    exclude = tuple(exclude or ())

    n_q = n_ex = n_missing = 0
    quantized_names = []
    for qname, parent, leaf, mod in list(_iter_quant_targets(model)):
        if not isinstance(mod, nn.Linear):
            continue                                            # 已置换过（幂等保护）
        if any(sub in qname for sub in exclude):
            n_ex += 1
            if verbose:
                print(f"[int8_gen] excluded (keep fp16): {qname}")
            continue
        ql = QuantLinear(
            mod.in_features, mod.out_features,
            bias=mod.bias if mod.bias is not None else None,
            weight=mod.weight,
            keep_fp16=keep_fp16,
        ).to(mod.weight.device)
        # 整体模块置换（提案 §2.3：setattr 整体替换，原 fp16 权重引用随旧模块丢弃 → 显存收益成立）
        setattr(parent, leaf, ql)
        n_q += 1
        quantized_names.append(qname)
        if verbose and n_q % 20 == 0:
            print(f"[int8_gen] quantized {n_q} layers...")

    # 匹配计数（每块应有 10 个大层；块数 ×10 为期望值，便于日志核对）
    n_blocks = len(getattr(model, "blocks", []))
    if verbose:
        print(f"[int8_gen] quantize_dit done: quantized={n_q}/{n_blocks * 10} "
              f"(excluded={n_ex}, missing={max(0, n_blocks * 10 - n_q - n_ex)}), device={dev}")
    if n_blocks and n_q + n_ex != n_blocks * 10:
        print(f"[int8_gen] WARN: 期望 {n_blocks * 10} 个大层，实得 {n_q + n_ex}（结构异常请检查）")
    torch.xpu.empty_cache()                                     # 释放被置换模块的 fp16 残留
    return {
        "n_quantized": n_q,
        "n_excluded": n_ex,
        "n_blocks": n_blocks,
        "device": str(dev),
        "quantized_names": quantized_names,
    }


# 提案 §3.2 命名别名（接线层用哪个都行；anima_gen.py 使用 quantize_dit）
quantize_dit_for_gen = quantize_dit
