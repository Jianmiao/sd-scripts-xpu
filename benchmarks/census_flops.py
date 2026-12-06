# -*- coding: utf-8 -*-
"""benchmarks/census_flops.py — R6-A：真实形状下单步训练的逐算子 FLOP 普查（任务 t-15）。

方法：torch.utils.flop_counter.FlopCounterMode（ATen 层计数，ATen 算子真实执行、后端无关）。
本机 XPU 已验证（.collab/tmp/flop_verify.py + flop_smoke*.py）：
  - mm/bmm 手算 MATCH；本机 XPU SDPA 走 math 分解为 aten.bmm（fwd 2×bmm / bwd 4×bmm）；
  - ModuleTracker 模块归属在 forward 精确（全局 hook 按 fqn 命名 DiT 树）；
  - backward 相位路径归属不可靠（grad-hook 时机泄漏，块间串扰）→ bwd 模块级用结构解析推导，
    Global 级 per-op 计数始终精确。

真实形状（anima_lora_xpu.toml + library/anima_models.py + anima_train_network.py）：
  - DiT: MiniTrainDIT, model_channels=2048, 28 blocks, heads=16(head_dim=128), mlp_ratio=4,
    crossattn_emb_channels=1024, use_adaln_lora=True(256), out_channels=16, bf16
  - 输入: 1024x1024 图 → WanVAE /8 → latent (B=1, C=16, T=1, H=128, W=128)
    → concat padding mask → x_embedder patch2 → tokens S=4096
  - 文本条件: Qwen3-0.6B 缓存输出 prompt_embeds (1, 512, 1024)；t5_input_ids (1,512)
    触发 LLM adapter（检查点含 adapter 权重 → use_llm_adapter=True，随前向执行、冻结、梯度穿行）
  - LoRA: networks/lora_anima.py rank16 alpha16, 目标 = Block 内全部 nn.Linear
    （16 个/块 × 28 = 448 模块；type_dims/emb_dims 默认 None → x_embedder/t_embedder/
    final_layer/llm_adapter 不吃 LoRA）；TE 不训（network_train_unet_only）
  - 训练步: gradient_checkpointing=true（ANIMA_CHECKPOINT_RATIO=1.0 全块 checkpoint,
    use_reentrant=False → bwd 内逐块重算前向，重算 FLOPs 计入 bwd 相位）；
    base 全冻结，仅 LoRA 参数 + 输入叶子（noisy_model_input / prompt_embeds，
    checkpoint 要求）参与 autograd → base Linear 只算 dX（dW 不执行）。

两遍测量（同权重同形状，仅差 LoRA 挂接）：
  pass A = base-only（无 LoRA）  →  base 模型 fwd/bwd FLOPs + 模块类归属（Exclusive 前缀分解）
  pass B = LoRA attached（rank16）→  真实训练步 fwd/bwd FLOPs
  LoRA 份额 = B − A（Global per-op 差分, 精确）
  一致性门：B_fwd − lora_diff ≡ A_fwd（per-op 相等）→ 证明 base 图两遍一致、差分即 LoRA。

关键形状事实（冒烟4 逐 mm 实测确认）：
  - self_attn GEMM 全在 S=4096 图像 token；cross q/out 同；cross k/v 在文本序列 M=512
    （adapter 输出）上；cross SDPA = q4096 × kv512。
  - adaln_modulation / t_embedder / final.adaln 的 GEMM M 维 = T（图像=1；与 t-8 note 一致）。
  - LoRA 树路径在 fwd 归入共享名 "Linear"（ModuleTracker 对 DiT 树外模块按类名命名），
    该路径计数只含 LoRA mm（冒烟4 验证），用作诊断；正式份额走 A/B 差分。

诚实口径：
  - FlopCounterMode 只登记 matmul 族/conv/SDPA；逐元素（gelu/LN/RoPE/softmax 数值部分/
    embedding 查表/rearrange）计 0 → 报告附解析估算（FLOP 口径可忽略，时间口径访存主力）。
  - 计数运行被 counter 拖慢数倍，时长仅记录；真实步耗时用既有 step_profile
    （r2ab_base_rep*.log steps2-4：fwd≈21.7s / bwd≈28.9s / opt≈0.4s）交叉核对。

运行：PYTHONUTF8=1 venv\\Scripts\\python.exe benchmarks/census_flops.py（项目根）
输出：stdout 表格 + .collab/tmp/census_flops_detail.json + benchmarks/results.jsonl
"""
import copy
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.chdir(ROOT)

import torch
from torch.utils.flop_counter import FlopCounterMode

from library.device_utils import init_ipex

init_ipex()

from library import anima_train_utils, anima_utils  # noqa: E402
from networks import lora_anima  # noqa: E402

import bench_lib  # noqa: E402

M = 2**20


def p(msg=""):
    print(msg)
    sys.stdout.flush()


def tf(x):
    return f"{x / 1e12:.3f}"


# ---------------------------------------------------------------- 配置
CONFIG = os.path.join(ROOT, "anima_lora_xpu.toml")
# venv 为 Python 3.10（无 tomllib/tomli）→ 只需 5 个标量，用受限正则提取（键=行首、值=行内）。
_txt = open(CONFIG, encoding="utf-8").read()


def _toml_get(key, default=None):
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*\"([^\"]*)\"", _txt, re.M)
    if m:
        return m.group(1)
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*(true|false|[\d.]+)", _txt, re.M | re.I)
    if m:
        v = m.group(1)
        if v.lower() == "true":
            return True
        if v.lower() == "false":
            return False
        try:
            return int(v)
        except ValueError:
            return float(v)
    return default


DIT_PATH = _toml_get("dit_path")
NET_DIM = int(_toml_get("network_dim", 16))
NET_ALPHA = _toml_get("network_alpha", 16)
GRAD_CKPT = bool(_toml_get("gradient_checkpointing", True))
MIXED_PREC = _toml_get("mixed_precision", "bf16")
WEIGHT_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[MIXED_PREC]

B, C, T, H, W = 1, 16, 1, 128, 128
S_TOKENS = (H // 2) * (W // 2)          # 4096
N_TEXT = 512                             # qwen3_max_token_length 默认
D_MODEL, D_CONTEXT, N_HEADS = 2048, 1024, 16
N_BLOCKS = 28
T_EMB = 1                                # 图像 T=1 → adaln/t_embedder GEMM M 维

p(f"[env] torch={torch.__version__} xpu={torch.xpu.is_available()}")
bench_lib.single_process_guard()

# ================================================================ 计数器（双模式）
# 主选：torch.utils.flop_counter.FlopCounterMode（官方 ATen 登记 + ModuleTracker 归属）。
# 退路（ANIMA_CENSUS_COUNTER=lean 或 FlopCounterMode 探针 OOM 时）：LeanFlopCounterMode ——
#   与 FlopCounterMode 注册表同公式的精简 ATen TorchDispatchMode（无 ModuleTracker 的
#   grad-hook、无 decompose 重入）。启动时用小模型断言两种计数器 Global 逐 op 一致；
#   真实 pass 上再以"手算锚点"逐类核对。属于任务书允许的"手动 per-op 计数"退路，方法差异入报告。
from torch.nn.modules.module import (  # noqa: E402
    register_module_forward_hook, register_module_forward_pre_hook)
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

USE_LEAN = os.environ.get("ANIMA_CENSUS_COUNTER", "flop_counter")


class LeanFlopCounterMode(TorchDispatchMode):
    """与 FlopCounterMode 同公式的精简计数模式。

    - 公式逐条对齐 flop_counter.py 注册表（mm/addmm/bmm/baddbmm/_scaled_mm/SDPA 系）；
    - fwd/bwd 相位用 torch._C._current_graph_task_id() 判定（checkpoint 重算 → bwd 相位，
      与主脚本"快照差分"口径一致）；
    - 模块路径归属：全局 module hook push/pop（无张量持留），per-path 仅 fwd 记录（inclusive
      语义与 ModuleTracker 相同，供 Exclusive 前缀分解）。
    """

    def __init__(self, root_module=None):
        super().__init__()
        self.fwd_global = {}
        self.bwd_global = {}
        self.fwd_path = {}
        self.uncounted = set()
        self._fqn = {}
        self._handles = []
        self._stack = []
        if root_module is not None:
            for fqn, m in root_module.named_modules():
                self._fqn[id(m)] = fqn

    def _attach_hooks(self):
        self._handles.append(register_module_forward_pre_hook(self._pre))
        self._handles.append(register_module_forward_hook(self._post))

    def _detach_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _pre(self, mod, inp):
        self._stack.append(self._fqn.get(id(mod), type(mod).__name__))

    def _post(self, mod, inp, out):
        if self._stack:
            self._stack.pop()

    @staticmethod
    def _opname(func):
        try:
            s = str(func._overloadpacket)
        except Exception:
            s = str(func)
        m = re.search(r"op='([^']+)'", s)
        return m.group(1) if m else s

    def _flops(self, name, args):
        try:
            if name == "aten.addmm":
                # addmm(self, mat1, mat2) —— self 是 bias 广播项
                a, b = args[1], args[2]
                return int(a.shape[-2]) * int(b.shape[-1]) * 2 * int(a.shape[-1])
            if name in ("aten.mm", "aten._scaled_mm"):
                a, b = args[0], args[1]
                return int(a.shape[-2]) * int(b.shape[-1]) * 2 * int(a.shape[-1])
            if name in ("aten.bmm", "aten.baddbmm"):
                a, b = args[0], args[1]
                return int(a.shape[0]) * int(a.shape[-2]) * int(b.shape[-1]) * 2 * int(a.shape[-1])
            if name in ("aten._scaled_dot_product_efficient_attention",
                        "aten._scaled_dot_product_flash_attention",
                        "aten._scaled_dot_product_cudnn_attention",
                        "aten._scaled_dot_product_fused_attention_overrideable"):
                # 本机 XPU 真实形状下 SDPA 实际落点（eager 实测）：fused_attention_overrideable
                q, k, v = args[0], args[1], args[2]
                bh, sq, dq = q.shape[0] * q.shape[1], q.shape[2], q.shape[3]
                sk, dv = k.shape[2], v.shape[3]
                return 2 * (bh * sq * dq * sk) + 2 * (bh * sq * sk * dv)
            if name in ("aten._scaled_dot_product_efficient_attention_backward",
                        "aten._scaled_dot_product_flash_attention_backward",
                        "aten._scaled_dot_product_cudnn_attention_backward",
                        "aten._scaled_dot_product_fused_attention_overrideable_backward"):
                q, k, v = args[1], args[2], args[3]
                bh, sq, dq = q.shape[0] * q.shape[1], q.shape[2], q.shape[3]
                sk, dv = k.shape[2], v.shape[3]
                return 4 * (bh * sq * sk * dq)  # 本机 bwd 实测分解为 bmm+softmax_bwd, 此分支兜底
        except Exception:
            return None
        return None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = self._opname(func)
        f = self._flops(name, args)
        if f is None:
            self.uncounted.add(name)
            return out
        is_bw = torch._C._current_graph_task_id() != -1
        if is_bw:
            self.bwd_global[name] = self.bwd_global.get(name, 0) + f
        else:
            self.fwd_global[name] = self.fwd_global.get(name, 0) + f
            for par in self._stack:
                d = self.fwd_path.setdefault(par, {})
                d[name] = d.get(name, 0) + f
        return out

    def __enter__(self):
        self.fwd_global, self.bwd_global, self.fwd_path, self.uncounted = {}, {}, {}, set()
        self._stack = []
        self._attach_hooks()
        return super().__enter__()

    def __exit__(self, *args_):
        self._detach_hooks()
        return super().__exit__(*args_)

    def snapshot(self):
        """统一快照：per-path 仅 fwd 计数；Global = fwd + bwd（累计口径）。
        fwd 相位调用时 bwd_global 为空 → Global 即 fwd。"""
        snap = {k: dict(v) for k, v in self.fwd_path.items()}
        g = dict(self.fwd_global)
        for k, v in self.bwd_global.items():
            g[k] = g.get(k, 0) + v
        snap["Global"] = g
        return snap


class FlopCounterSnapshot(FlopCounterMode):
    """FlopCounterMode + 统一快照接口（op packet → 名字字符串，无 deepcopy）。"""

    def __init__(self):
        super().__init__(display=False)

    def snapshot(self):
        return {k: {self._opname(op): v for op, v in ops.items()}
                for k, ops in self.flop_counts.items()}

    @staticmethod
    def _opname(op):
        s = str(op)
        m = re.search(r"op='([^']+)'", s)
        name = m.group(1) if m else s
        return name[:-8] if name.endswith(".default") else name


def make_flop_counter():
    return FlopCounterSnapshot()


def make_lean_counter():
    return LeanFlopCounterMode(root_module=dit)


# ---- 小模型等价门：两种计数器 Global 逐 op 一致（fwd 与 bwd 相位）----
def _equivalence_gate():
    small = torch.nn.Sequential(
        torch.nn.LayerNorm(256, elementwise_affine=False),
        torch.nn.Linear(256, 1024, bias=False), torch.nn.GELU(), torch.nn.Linear(1024, 256, bias=False),
    ).to("xpu", torch.bfloat16)
    small.requires_grad_(False)
    small[1].weight.requires_grad_(True)
    small[3].weight.requires_grad_(True)
    torch.manual_seed(3)
    x = torch.randn(100, 256, device="xpu", dtype=torch.bfloat16, requires_grad=True)

    def run(c):
        with c, torch.autocast("xpu", dtype=torch.bfloat16, enabled=True):
            y = small(x)
            y.float().pow(2).mean().backward()
        return c.snapshot()

    f_fwd = run(make_flop_counter())
    lean = LeanFlopCounterMode(root_module=None)
    l_fwd = run(lean)
    gf_f, gf_l = f_fwd.get("Global", {}), l_fwd.get("Global", {})
    ops = set(gf_f) | set(gf_l)
    bad = [op for op in ops if gf_f.get(op, 0) != gf_l.get(op, 0)]
    p(f"[gate] 计数器等价门（小模型, FlopCounterMode vs Lean, Global 逐 op fwd+bwd 累计）: "
      f"{'PASS' if not bad else 'FAIL ' + str(bad)} | lean 未登记算子: {sorted(lean.uncounted)}")
    return not bad


_equiv_ok = _equivalence_gate()

# ---------------------------------------------------------------- 加载模型（与 trainer 同路径）
p(f"[load] DiT from {DIT_PATH}")
t0 = time.time()
dit = anima_utils.load_anima_dit(DIT_PATH, dtype=WEIGHT_DTYPE, device="cpu")
USE_LLM_ADPT = bool(getattr(dit, "use_llm_adapter", False))
p(f"[load] done in {time.time() - t0:.1f}s | params={sum(q.numel() for q in dit.parameters()):,}"
  f" | use_llm_adapter={USE_LLM_ADPT}")

dit.to("xpu")
dit.requires_grad_(False)                # train_network.py:1031
if GRAD_CKPT:
    dit.enable_gradient_checkpointing()  # ratio=1.0 全块 checkpoint（R3 默认）
    p("[setup] gradient_checkpointing=on (全块, use_reentrant=False)")
dit.train()

# ---------------------------------------------------------------- 输入张量（复刻 get_noise_pred_and_target）
args_like = type("A", (), {})()
args_like.timestep_sample_method = "logit_normal"
args_like.discrete_flow_shift = 3.0
args_like.ip_noise_gamma = None


def make_inputs(seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn(B, C, T, H, W, generator=g).to("xpu", WEIGHT_DTYPE)
    noise = torch.randn(B, C, T, H, W, generator=g).to("xpu", WEIGHT_DTYPE)
    noisy, timesteps, sigmas = anima_train_utils.get_noisy_model_input_and_timesteps(
        args_like, latents, noise, torch.device("xpu"), WEIGHT_DTYPE)
    prompt_embeds = torch.randn(B, N_TEXT, D_CONTEXT, generator=g).to("xpu", WEIGHT_DTYPE)
    prompt_embeds.requires_grad_(True)   # trainer: checkpointing 时对浮点条件开 grad
    attn_mask = torch.ones(B, N_TEXT, dtype=torch.long, device="xpu")
    t5_input_ids = torch.ones(B, N_TEXT, dtype=torch.long, device="xpu")
    t5_attn_mask = torch.ones(B, N_TEXT, dtype=torch.long, device="xpu")
    padding_mask = torch.zeros(B, 1, H, W, dtype=WEIGHT_DTYPE, device="xpu")
    noisy.requires_grad_(True)
    target = noise - latents
    return dict(latents=latents, noise=noise, noisy=noisy, timesteps=timesteps, sigmas=sigmas,
                prompt_embeds=prompt_embeds, attn_mask=attn_mask, t5_input_ids=t5_input_ids,
                t5_attn_mask=t5_attn_mask, padding_mask=padding_mask, target=target)


def run_step(make_counter, inp, tag):
    """一个训练步（前向 + MSE + backward）。返回 fwd/total 快照、计时、峰值显存。"""
    autocast_enabled = MIXED_PREC in ("bf16", "fp16")
    torch.xpu.empty_cache()
    torch.xpu.reset_peak_memory_stats()
    counter = make_counter()
    with counter, torch.autocast("xpu", dtype=WEIGHT_DTYPE, enabled=autocast_enabled):
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        pred = dit(
            inp["noisy"], inp["timesteps"], inp["prompt_embeds"],
            padding_mask=inp["padding_mask"],
            source_attention_mask=inp["attn_mask"],
            t5_input_ids=inp["t5_input_ids"],
            t5_attn_mask=inp["t5_attn_mask"],
        )
        torch.xpu.synchronize()
        t_fwd = time.perf_counter() - t0
        fwd_snap = counter.snapshot()
        t1 = time.perf_counter()
        loss = torch.nn.functional.mse_loss(pred.float(), inp["target"].float())
        loss.backward()
        torch.xpu.synchronize()
        t_bwd = time.perf_counter() - t1
        total_snap = counter.snapshot()
    peak = torch.xpu.max_memory_allocated()
    p(f"[{tag}] census-run timing（counter 拖慢, 仅记录）: fwd={t_fwd:.1f}s bwd={t_bwd:.1f}s"
      f" | peak_vram={peak / M:.0f}MB | loss={loss.item():.6f}")
    del pred, loss
    for v in inp.values():
        if isinstance(v, torch.Tensor) and v.grad is not None:
            v.grad = None
    return fwd_snap, total_snap, (t_fwd, t_bwd), peak


# ================================================================ pass A：base-only
p("\n===== PASS A: base-only（无 LoRA）=====")
# 计数器选择：默认 FlopCounterMode；ANIMA_CENSUS_COUNTER=lean 直接走退路。
# 实证依据（.collab/tmp/flop_mem_probe4.log, 同进程同输入）：真实模型 eager 反向 peak=8128MB
# 正常完成，FlopCounterMode 反向在 checkpoint 重算段爆至 22.78GB OOM（forward 两臂同为
# 7097MB——爆点在 backward）。合成探针（probe2/3/5: 单/多参、无 grad 参、SDPA、gate）均
# 1.00x 无法缩小触发面 → 按任务书退路改用手动 ATen 计数（LeanFlopCounterMode，公式与
# FlopCounterMode 注册表同源、小模型逐 op 等价门 PASS），方法差异写明。
_counter_name = {"lean": "LeanFlopCounterMode", "flop_counter": "FlopCounterMode"}[
    os.environ.get("ANIMA_CENSUS_COUNTER", "lean")]
_active_counter = None


def _make_counter():
    global _active_counter
    _active_counter = make_lean_counter() if _counter_name == "LeanFlopCounterMode" else make_flop_counter()
    return _active_counter


inpA = make_inputs(seed=1234)
A_fwd, A_total, A_time, A_peak = run_step(_make_counter, inpA, "A")
del inpA

# ================================================================ pass B：+ LoRA rank16
p("\n===== PASS B: + LoRA rank16 alpha16（真实训练步）=====")
network = lora_anima.create_network(1.0, NET_DIM, NET_ALPHA, None, None, dit)
network.apply_to(None, dit, apply_text_encoder=False, apply_unet=True)
network.to(dit.device)
network.train()
network.requires_grad_(True)
if hasattr(network, "enable_gradient_checkpointing"):
    network.enable_gradient_checkpointing()
n_lora = len(network.unet_loras)
trainable = sum(q.numel() for q in network.parameters() if q.requires_grad)
p(f"[LoRA] modules={n_lora} trainable_params={trainable:,} ({trainable * 4 / M:.1f}MB fp32 master)")
assert n_lora == N_BLOCKS * 16, f"LoRA module 数 {n_lora} != 预期 448"

inpB = make_inputs(seed=1234)
B_fwd, B_total, B_time, B_peak = run_step(_make_counter, inpB, "B" if _counter_name == "FlopCounterMode" else "B-lean")
del inpB

# ================================================================ Global per-op 提取（精确）
def op_name(op):
    s = str(op)
    m = re.search(r"op='([^']+)'", s)
    name = m.group(1) if m else s
    if name.endswith(".default"):
        name = name[:-8]
    return name


def ops_of(snap):
    return {op_name(k): v for k, v in snap.get("Global", {}).items()}


def phase_ops(total_ops, fwd_ops):
    return {k: v - fwd_ops.get(k, 0) for k, v in total_ops.items() if v - fwd_ops.get(k, 0) > 0}


A_g, A_gt = ops_of(A_fwd), ops_of(A_total)
B_g, B_gt = ops_of(B_fwd), ops_of(B_total)
A_bwd = phase_ops(A_gt, A_g)
B_bwd = phase_ops(B_gt, B_g)

A_flops_fwd, A_flops_tot = sum(A_g.values()), sum(A_gt.values())
B_flops_fwd, B_flops_tot = sum(B_g.values()), sum(B_gt.values())
bwd_base = A_flops_tot - A_flops_fwd          # base bwd（精确）
bwd_all = B_flops_tot - B_flops_fwd           # LoRA 步 bwd（精确）
lora_fwd_ops = {k: B_g.get(k, 0) - A_g.get(k, 0) for k in B_g if B_g.get(k, 0) - A_g.get(k, 0) > 0}
lora_bwd_ops = {k: B_bwd.get(k, 0) - A_bwd.get(k, 0) for k in B_bwd if B_bwd.get(k, 0) - A_bwd.get(k, 0) > 0}
lora_fwd_total = sum(lora_fwd_ops.values())
lora_bwd_total = sum(lora_bwd_ops.values())

# 一致性门：B_fwd − lora ≡ A_fwd（per-op 相等）→ base 图两遍一致、差分即 LoRA
mismatch = {k: (A_g.get(k, 0), B_g.get(k, 0) - lora_fwd_ops.get(k, 0))
            for k in set(A_g) | set(B_g)
            if A_g.get(k, 0) != B_g.get(k, 0) - lora_fwd_ops.get(k, 0)}
p(f"[gate] base图一致性: B_fwd − lora ≡ A_fwd {'PASS' if not mismatch else 'FAIL ' + str(mismatch)}")

# 诊断：LoRA 树路径（共享名 "Linear"）计数（只含 lora mm, 冒烟4 验证）
lin_f = sum(v for k, v in B_fwd.items() if k == "Linear" for v in v.values())
lin_b = sum(v - B_fwd.get("Linear", {}).get(op, 0) for k, v in B_total.items()
            if k == "Linear" for op, v in v.items())
p(f"[diag] 'Linear'(lora树)路径: fwd={lin_f:,} (A/B差分={lora_fwd_total:,})"
  f" bwd路径差分={lin_b:,} (A/B差分={lora_bwd_total:,})"
  f"{' — lean 计数器无 bwd 路径, bwd 路径口径 n/a' if _counter_name != 'FlopCounterMode' else ''}"
  " — 路径口径仅供诊断, 份额走 A/B 差分")

# ================================================================ 模块类归属（pass A; Exclusive 前缀分解）
CLASS_ORDER = ["self_qkv", "self_out", "self_attn_core", "cross_qkv", "cross_out", "cross_attn_core",
               "mlp", "adaln", "norm", "embedder", "t_norm", "final", "llm_adapter", "lora", "other"]

RULES = [
    # llm_adapter 必须最先匹配：其路径含 "blocks.N.self_attn..." 子串，会被通用 DiT 规则抢先误分类
    ("llm_adapter", re.compile(r"llm_adapter($|\.)")),
    ("self_qkv", re.compile(r"blocks\.\d+\.self_attn\.(q_proj|k_proj|v_proj)$")),
    ("self_out", re.compile(r"blocks\.\d+\.self_attn\.output_proj$")),
    ("self_attn_core", re.compile(r"blocks\.\d+\.self_attn$")),
    ("cross_qkv", re.compile(r"blocks\.\d+\.cross_attn\.(q_proj|k_proj|v_proj)$")),
    ("cross_out", re.compile(r"blocks\.\d+\.cross_attn\.output_proj$")),
    ("cross_attn_core", re.compile(r"blocks\.\d+\.cross_attn$")),
    ("mlp", re.compile(r"blocks\.\d+\.mlp\.layer\d$")),
    ("adaln", re.compile(r"blocks\.\d+\.adaln_modulation_(self_attn|cross_attn|mlp)\.\d$")),
    ("norm", re.compile(r"blocks\.\d+\.(layer_norm_self_attn|layer_norm_cross_attn|layer_norm_mlp)$")),
    ("embedder", re.compile(r"(x_embedder|t_embedder)(\.|$)")),
    ("t_norm", re.compile(r"t_embedding_norm$")),
    ("final", re.compile(r"final_layer($|\.)")),
]
LORA_RX = re.compile(r"lora_unet_|^Linear$")


def exclusive_class_decomp(snap):
    """对 fwd 快照做 Exclusive 前缀分解（每 op FLOPs 归入其最深 module 路径），再按规则归类。

    per-path 计数含全部祖先（inclusive）。inclusive 链恒等式：
      counter[P] = own[P] + Σ_{直接子代 C} counter[C]
    → own[P] = counter[P] − Σ_{直接子代 C} counter_original[C]（减原始计数器, 非减后值）。
    前提：栈上每个中间 module 都有计数路径（有计数 op 才成路径）。
    """
    paths = [k for k in snap if k != "Global" and not LORA_RX.search(k)]
    parent = {}
    for q in paths:
        best = None
        for cand in paths:
            # cand == ""（named_modules 的根）时所有非根路径都是其子代
            if cand != q and (q.startswith(cand + ".") or (cand == "" and q != "")):
                if best is None or len(cand) > len(best):
                    best = cand
        parent[q] = best
    order = sorted(paths, key=lambda s: -s.count("."))  # 深者优先
    excl = {}
    for q in order:
        own = {op_name(op): v for op, v in snap[q].items()}
        for child in paths:
            if parent.get(child) == q:
                for op, v in snap[child].items():   # 原始 counter（inclusive）
                    n = op_name(op)
                    own[n] = own.get(n, 0) - v
        excl[q] = own
    per_class = {}
    for q, ops in excl.items():
        cls = None
        for c, rx in RULES:
            if rx.search(q):
                cls = c
                break
        cls = cls or "other"
        d = per_class.setdefault(cls, {})
        for n, v in ops.items():
            if v > 0:
                d[n] = d.get(n, 0) + v
    return per_class, excl


A_cls_fwd, A_excl = exclusive_class_decomp(A_fwd)

# 手算核对锚点（必须精确命中, 否则归属有 bug → 打印路径后退出）
def _dump_raw():
    """锚点判定前把原始快照落盘（防判定失败丢数据）。"""

    def _j(snap):
        return {k: {op_name(op): v for op, v in ops.items()} for k, ops in snap.items()}

    with open(os.path.join(ROOT, ".collab", "tmp", "census_raw_snapshots.json"), "w", encoding="utf-8") as f:
        json.dump({"A_fwd": _j(A_fwd), "A_total": _j(A_total),
                   "B_fwd": _j(B_fwd), "B_total": _j(B_total)}, f, ensure_ascii=False)


_dump_raw()

def lin(m, k, n):
    return 2 * m * k * n


def bmmf(hq, sq, sk, dq, dv):
    return 2 * (hq * sq * dq * sk) + 2 * (hq * sq * sk * dv)


ADPT_LIN = (6 * 8 + 1) * lin(N_TEXT, 1024, 1024) + 6 * 2 * lin(N_TEXT, 1024, 4096)
#   8 mm/块（self/cross 各 qkvo, bias=False）+ out_proj 1 个（整个 adapter 1 个, bias=True→addmm）
#   + mlp 2 addmm/块（4096 隐层）
ADPT_ROTARY = 2 * lin(1, 1, 32 * N_TEXT)   # AdapterRotaryEmbedding 的 inv_freq@position_ids ×2（raw dump 实证 65,536）
ADPT_SDPA = 12 * bmmf(16, N_TEXT, N_TEXT, 64, 64)   # 6 块 × 2 attention × 2 bmm

exp = {
    "self_qkv": N_BLOCKS * 3 * lin(S_TOKENS, D_MODEL, D_MODEL),
    "self_out": N_BLOCKS * lin(S_TOKENS, D_MODEL, D_MODEL),
    "cross_qkv": N_BLOCKS * (lin(S_TOKENS, D_MODEL, D_MODEL) + 2 * lin(N_TEXT, D_CONTEXT, D_MODEL)),
    "cross_out": N_BLOCKS * lin(S_TOKENS, D_MODEL, D_MODEL),
    "mlp": N_BLOCKS * 2 * lin(S_TOKENS, D_MODEL, 4 * D_MODEL),
    "adaln": N_BLOCKS * 3 * (lin(T_EMB, D_MODEL, 256) + lin(T_EMB, 256, 3 * D_MODEL)),
    "self_attn_core": N_BLOCKS * bmmf(N_HEADS, S_TOKENS, S_TOKENS, D_MODEL // N_HEADS, D_MODEL // N_HEADS),
    "cross_attn_core": N_BLOCKS * bmmf(N_HEADS, S_TOKENS, N_TEXT, D_MODEL // N_HEADS, D_MODEL // N_HEADS),
    "embedder": lin(S_TOKENS, 68, D_MODEL) + lin(T_EMB, D_MODEL, D_MODEL) + lin(T_EMB, D_MODEL, 3 * D_MODEL),
    "final": lin(S_TOKENS, D_MODEL, 64) + lin(T_EMB, D_MODEL, 256) + lin(T_EMB, 256, 2 * D_MODEL),
    "llm_adapter": (ADPT_LIN + ADPT_ROTARY + ADPT_SDPA) if USE_LLM_ADPT else 0,
}
p("\n===== 手算核对锚点（pass A fwd 分类 vs 逐层解析, 必须精确命中）=====")
all_ok = True
for cls, e in exp.items():
    got = sum(A_cls_fwd.get(cls, {}).values())
    ok = got == e
    all_ok &= ok
    p(f"  {cls:<16} got={got:>16,}  exp={e:>16,}  {'MATCH' if ok else 'MISMATCH!'}")
# 分解守恒：Σexcl == Global
cons = sum(sum(v.values()) for v in A_excl.values())
p(f"  {'(守恒)':<16} Σexcl={cons:,}  Global={A_flops_fwd:,}  {'MATCH' if cons == A_flops_fwd else 'MISMATCH!'}")
all_ok &= cons == A_flops_fwd
if not all_ok:
    p("\n[debug] 全部 module 路径（前 80）:")
    for k in sorted(A_fwd.keys())[:80]:
        if k != "Global":
            p(f"    {k}: {dict(A_fwd.get(k, {}))}")
    p("[debug] 分类计数:")
    for c, o in sorted(A_cls_fwd.items()):
        p(f"    {c}: {o}")
    if hasattr(_active_counter, "uncounted"):
        p(f"[debug] uncounted: {sorted(_active_counter.uncounted)}")
    sys.exit(2)
if _counter_name == "LeanFlopCounterMode":
    p(f"[lean] 未登记算子（应全为逐元素/视图类）: {sorted(_active_counter.uncounted)}")

# bwd 相位构成解析（由锚点验证过的 fwd 分类值严格推导; 结构由代码路径+冒烟确认）：
#   块内（checkpoint, use_reentrant=False）: bwd = 重算fwd(1×) + dX(1×) + SDPA math-bwd(2×)
#   块外（x_embedder/final/adapter, 非 checkpoint）: bwd = dX(1×) + SDPA math-bwd(2×)
#   无 grad 路径的 GEMM（adaln/t_embedder org, input=emb 无 grad）: 无 bwd（仅重算）
ckpt_lin = {"self_qkv", "self_out", "cross_qkv", "cross_out", "mlp"}   # 重算 + dX
ckpt_core = {"self_attn_core", "cross_attn_core"}                       # 重算 + math-bwd
nonckpt_dx = {"embedder", "final", "llm_adapter"}                       # 仅 dX（+math-bwd）
cls_bwd = {}
for c in CLASS_ORDER:
    f_ops = A_cls_fwd.get(c, {})
    f_bmm = sum(v for k, v in f_ops.items() if k == "aten.bmm")
    f_lin = sum(v for k, v in f_ops.items() if k != "aten.bmm")
    if c in ckpt_core:
        cls_bwd[c] = 3 * f_bmm
    elif c in ckpt_lin:
        cls_bwd[c] = 2 * f_lin + 3 * f_bmm
    elif c in nonckpt_dx:
        cls_bwd[c] = f_lin + 2 * f_bmm
    elif c == "adaln":
        cls_bwd[c] = f_lin
    else:
        cls_bwd[c] = None
derive_bwd_total = sum(v for c, v in cls_bwd.items() if v is not None and c != "lora")

# ================================================================ 报告
GEMM_OPS = {"aten.mm", "aten.addmm", "aten.bmm", "aten.baddbmm", "aten._scaled_mm",
            "aten.convolution", "aten._convolution", "aten.cudnn_convolution",
            "aten.convolution_overrideable", "aten._slow_conv2d_forward"}
SDPA_OPS = {"aten._scaled_dot_product_efficient_attention", "aten._scaled_dot_product_flash_attention",
            "aten._scaled_dot_product_cudnn_attention",
            "aten._scaled_dot_product_efficient_attention_backward",
            "aten._scaled_dot_product_flash_attention_backward",
            "aten._scaled_dot_product_cudnn_attention_backward",
            "aten._flash_attention_forward", "aten._flash_attention_backward",
            "aten._efficient_attention_forward", "aten._efficient_attention_backward"}


def gemm_split(ops):
    g = sum(v for k, v in ops.items() if k in GEMM_OPS)
    s = sum(v for k, v in ops.items() if k in SDPA_OPS)
    o = sum(ops.values()) - g - s
    return g, s, o


p("\n" + "=" * 104)
p("R6-A 训练步 FLOP 普查 — 真实形状 B=1, latent(1,16,1,128,128), S=4096, D=2048, 28块, bf16, LoRA r16")
p("=" * 104)

p("\n[1] 总量 × 相位 × base/LoRA（TFLOP）")
p(f"{'相位':<14}{'base':>12}{'LoRA':>12}{'合计':>12}{'LoRA占比':>10}")
for name, base_v, all_v in (
    ("fwd", A_flops_fwd, B_flops_fwd),
    ("bwd(含重算)", bwd_base, bwd_all),
    ("step 合计", A_flops_tot, B_flops_tot),
):
    lora_v = all_v - base_v
    p(f"{name:<14}{tf(base_v):>12}{tf(lora_v):>12}{tf(all_v):>12}{lora_v / all_v:>9.3%}")

p("\n[2] GEMM vs 非GEMM（已登记 ATen 算子口径；本机 XPU SDPA=math 分解 bmm, 并入 GEMM 列）")
for tag, fwd_ops, tot_ops in (("base", A_g, A_gt), ("+LoRA(step)", B_g, B_gt)):
    bwd_ops = phase_ops(tot_ops, fwd_ops)
    for ph, ops in (("fwd", fwd_ops), ("bwd", bwd_ops)):
        g, s, o = gemm_split(ops)
        tot = sum(ops.values())
        p(f"  [{tag:<11}{ph}] GEMM(mm/addmm/bmm)={tf(g):>9} TF ({g / tot:>6.2%})"
          f"  SDPA注册式={tf(s):>9} TF ({s / tot:>6.2%})  其他已登记={tf(o):>9} TF ({o / tot:>6.2%})")

p("\n[3] 按模块类（fwd=passA 测量+锚点验证; bwd=结构解析推导; lora=A/B 差分）")
sum_f_cls = sum(sum(v.values()) for v in A_cls_fwd.values())
sum_b_cls = derive_bwd_total + lora_bwd_total
p(f"{'class':<18}{'fwd TF':>10}{'%fwd':>8}{'bwd TF':>10}{'%bwd':>8}{'合计 TF':>10}")
for c in CLASS_ORDER:
    f_all = sum(A_cls_fwd.get(c, {}).values())
    if c == "lora":
        f_all = lora_fwd_total
    b_v = lora_bwd_total if c == "lora" else (cls_bwd.get(c) or 0)
    if f_all == 0 and b_v == 0:
        continue
    p(f"{c:<18}{tf(f_all):>10}{f_all / B_flops_fwd:>8.2%}{tf(b_v):>10}{b_v / sum_b_cls:>8.2%}{tf(f_all + b_v):>10}")
p(f"{'TOTAL':<18}{tf(B_flops_fwd):>10}{'100%':>8}{tf(sum_b_cls):>10}{'100%':>8}{tf(B_flops_fwd + sum_b_cls):>10}")
p(f"  一致性: fwd 分类合计 {tf(sum_f_cls)} TF vs Global fwd(base) {tf(A_flops_fwd)} TF;"
  f" bwd 推导 {tf(derive_bwd_total)} TF vs 实测 base bwd {tf(bwd_base)} TF"
  f"（差 {abs(derive_bwd_total - bwd_base) / bwd_base:.3%}）")

p("\n[4] top-10 算子（真实步 +LoRA, 按相位, Global 口径精确）")
for tag, ops in (("fwd", B_g), ("bwd(含重算)", B_bwd)):
    tot = sum(ops.values())
    p(f"  [{tag}]")
    for op, v in sorted(ops.items(), key=lambda kv: -kv[1])[:10]:
        p(f"    {op:<24}{v:>18,}  ({v / 1e12:>8.3f} TF, {v / tot:>6.2%})")

p("\n[5] LoRA 份额明细（rank16, A/B 差分精确）")
p(f"  fwd: {tf(lora_fwd_total)} TF = 每模块 down+up 各 1 次 mm（448 模块 × 2）")
p(f"  bwd: {tf(lora_bwd_total)} TF = dW_up/dW_down（全部模块）+ dX_lora（仅 input 需 grad 的模块;"
  f" adaln 系 input=emb 无 grad → 无 dX）+ 重算中的 lora fwd")
p(f"  LoRA 占 step 总 FLOPs: {(lora_fwd_total + lora_bwd_total) / B_flops_tot:.3%}")

# ---------------------------------------------------------------- 交叉核对
p("\n[6] FLOP ↔ step_profile 时间交叉核对（真实步耗时 = r2ab_base_rep*.log steps2-4 n=6 合池）")
prof = dict(fwd_s=21.72, bwd_s=28.94, opt_s=0.42, wall_s=51.08)
tfs_fwd = B_flops_fwd / 1e12 / prof["fwd_s"]
tfs_bwd = bwd_all / 1e12 / prof["bwd_s"]
p(f"  fwd: {tf(B_flops_fwd)} TF / {prof['fwd_s']}s = {tfs_fwd:.2f} TFLOP/s 有效")
p(f"  bwd: {tf(bwd_all)} TF / {prof['bwd_s']}s = {tfs_bwd:.2f} TFLOP/s 有效（含 checkpoint 重算）")
p(f"  FLOP 比 bwd/fwd = {bwd_all / B_flops_fwd:.3f}x ; 时间比 bwd/fwd = {prof['bwd_s'] / prof['fwd_s']:.3f}x")
p(f"  opt 相位（AdamW8bit 逐元素, ~0 GEMM FLOP）= {prof['opt_s']}s ; wall = {prof['wall_s']}s")

# ---------------------------------------------------------------- 解析估算（未登记算子）
p("\n[7] 未登记（计 0）算子的解析估算 — 非 GEMM FLOPs, 每步")
N_tok = S_TOKENS * D_MODEL
per_block = {
    "LayerNorm(affine=False)x3": 3 * 5 * N_tok,
    "AdaLN 逐元素": 3 * 4 * N_tok,
    "GELU": 8 * S_TOKENS * 4 * D_MODEL,
    "RoPE(q,k)": 6 * 2 * N_tok,
    "q/k RMSNorm x2": 2 * 5 * N_tok,
    "softmax(self)": 5 * N_HEADS * S_TOKENS * S_TOKENS,
    "softmax(cross)": 5 * N_HEADS * S_TOKENS * N_TEXT,
}
ew_fwd = N_BLOCKS * sum(per_block.values())
p(f"  fwd ≈ {tf(ew_fwd)} TF（28块 × 逐项: " + ", ".join(f"{k}={v / 1e9:.2f}G" for k, v in per_block.items()) + "）")
p(f"  bwd ≈ {tf(2 * ew_fwd)} TF（≈2x 前向, 保守）")
p(f"  → 占登记 GEMM 总量比例 < {max(ew_fwd, 2 * ew_fwd) / B_flops_tot:.3%}（FLOP 口径可忽略）")
p("  注：这些算子是访存受限的时间主力（softmax 分数矩阵每步 ~45GB 级读写字节量），")
p("      解释 FLOP 份额与时间份额的错位（见 [6]）。")

# ---------------------------------------------------------------- 保存
def snap_to_json(snap):
    return {k: {op_name(op): v for op, v in ops.items()} for k, ops in snap.items()}


detail = {
    "config": {
        "dit_path": DIT_PATH, "model_channels": D_MODEL, "num_blocks": N_BLOCKS,
        "num_heads": N_HEADS, "S_tokens": S_TOKENS, "latent_shape": [B, C, T, H, W],
        "text_len": N_TEXT, "dtype": MIXED_PREC, "lora_rank": NET_DIM, "lora_alpha": NET_ALPHA,
        "lora_modules": n_lora, "gradient_checkpointing": GRAD_CKPT,
        "use_llm_adapter": USE_LLM_ADPT,
        "torch": torch.__version__,
        "counter": _counter_name,
        "counter_equiv_gate": _equiv_ok,
        "params_dit": sum(q.numel() for q in dit.parameters()),
        "params_trainable": trainable,
    },
    "global_ops": {
        "A_fwd": A_g, "A_total": A_gt, "B_fwd": B_g, "B_total": B_gt,
        "A_bwd": A_bwd, "B_bwd": B_bwd,
        "lora_fwd_diff": lora_fwd_ops, "lora_bwd_diff": lora_bwd_ops,
    },
    "module_classes_fwd_base": {c: A_cls_fwd.get(c, {}) for c in CLASS_ORDER},
    "module_classes_bwd_derived": {c: cls_bwd.get(c) for c in CLASS_ORDER},
    "module_paths_sample": sorted({k for k in (B_fwd.keys() | B_total.keys()) if k != "Global"})[:120],
    "anchor_checks": {c: {"got": sum(A_cls_fwd.get(c, {}).values()), "exp": e} for c, e in exp.items()},
    "consistency": {
        "base_graph_gate_pass": not mismatch,
        "fwd_class_sum": sum_f_cls,
        "bwd_derived_total": derive_bwd_total,
        "bwd_measured_base": bwd_base,
    },
    "timing_census_run": {"A": A_time, "B": B_time},
    "peak_vram_mb": {"A": round(A_peak / M, 1), "B": round(B_peak / M, 1)},
    "step_profile_reference": prof,
    "elementwise_estimate_fwd_tf": round(ew_fwd / 1e12, 4),
    "elementwise_estimate_bwd_tf": round(2 * ew_fwd / 1e12, 4),
}
with open(os.path.join(ROOT, ".collab", "tmp", "census_flops_detail.json"), "w", encoding="utf-8") as f:
    json.dump(detail, f, ensure_ascii=False, indent=1)
p("\n[save] 明细 → .collab/tmp/census_flops_detail.json")

bench_lib.append_result({
    "experiment": "r6_flop_census",
    "task": "t-15",
    "method": f"ATen 逐算子计数 ({_counter_name}; 公式与 torch.utils.flop_counter 注册表同源,"
              f" 小模型逐 op 等价门={'PASS' if _equiv_ok else 'FAIL'}; LoRA 份额=A/B per-op 差分)",
    "shape": "B=1 latent(1,16,1,128,128) S=4096 D=2048 28blocks bf16 text_len=512",
    "lora": f"rank{NET_DIM} alpha{NET_ALPHA} modules={n_lora} trainable={trainable}",
    "grad_ckpt": GRAD_CKPT,
    "base_fwd_tflop": round(A_flops_fwd / 1e12, 3),
    "base_bwd_tflop": round(bwd_base / 1e12, 3),
    "step_fwd_tflop": round(B_flops_fwd / 1e12, 3),
    "step_bwd_tflop": round(bwd_all / 1e12, 3),
    "step_total_tflop": round(B_flops_tot / 1e12, 3),
    "lora_fwd_tflop": round(lora_fwd_total / 1e12, 3),
    "lora_bwd_tflop": round(lora_bwd_total / 1e12, 3),
    "lora_share_of_step": round((lora_fwd_total + lora_bwd_total) / B_flops_tot, 6),
    "gemm_share_fwd": round(gemm_split(B_g)[0] / B_flops_fwd, 6),
    "gemm_share_bwd": round(gemm_split(B_bwd)[0] / bwd_all, 6),
    "effective_tfs_fwd": round(tfs_fwd, 3),
    "effective_tfs_bwd": round(tfs_bwd, 3),
    "flop_ratio_bwd_over_fwd": round(bwd_all / B_flops_fwd, 4),
    "time_ratio_bwd_over_fwd": round(prof["bwd_s"] / prof["fwd_s"], 4),
    "bwd_recompute_note": "bwd 相位含 checkpoint(use_reentrant=False) 逐块前向重算；base 冻结只算 dX 无 dW",
    "peak_vram_mb": round(B_peak / M, 1),
    "anchor_checks_all_match": bool(all_ok and not mismatch),
    "step_profile_src": "r2ab_base_rep*.log steps2-4 n=6 合池 (t-7)",
    "note": "counter 拖慢口径运行时长见 detail.json；真实耗时 fwd=21.72/bwd=28.94/opt=0.42s 来自既有 step_profile",
})
p("[save] 账本 → benchmarks/results.jsonl (experiment=r6_flop_census)")
p("\nCENSUS DONE")
bench_lib.single_process_guard()
