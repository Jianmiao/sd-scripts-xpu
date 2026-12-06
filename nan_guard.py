"""NaN 守门（LoRA 训练用）

背景：这台 A770 + XPU 的栈上偶发「前向/反向出 inf → loss=nan」的一次性数值故障
（墨中梦 seed42 两次分别在第 10 步、第 386 步，前一步 loss 完全正常）。故障来自算子，
不是优化器尖峰（实测默认 eps 下单步最大只有 2×lr）。所以这里不改优化器算法，只做守门：

  - 每 N 步把可训练参数快照一份到显存（rank16 的 LoRA 约 80MB）
  - 每次 optimizer.step() 之前检查梯度是否有限
  - 出现非有限梯度 → 回滚到最近快照、清梯度、跳过这一步（Adam 的 m/v 不动，保持有限）
  - 回滚次数过多直接抛错，避免在一张毒图上空转

不动 sdxl_train_network.py 本体，只给 torch.optim.AdamW.step 打补丁，由 sdxl_train_guard.py 启动。
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)

SNAPSHOT_INTERVAL = int(os.environ.get("NAN_GUARD_INTERVAL", "5"))
MAX_RECOVERIES = int(os.environ.get("NAN_GUARD_MAX_RECOVER", "20"))
CONSECUTIVE_LIMIT = int(os.environ.get("NAN_GUARD_CONSECUTIVE", "3"))

_state = {}


def _collect_params(opt):
    return [p for group in opt.param_groups for p in group.get("params", []) if p.requires_grad]


def _grads_finite(params):
    """一次同步判断所有梯度是否有限；不可用时退回逐张量检查。"""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return True
    try:
        norms = torch._foreach_norm(grads, ord=2)
        total = torch.stack(norms).isfinite().all()
        return bool(total)
    except Exception:
        for g in grads:
            if not bool(torch.isfinite(g).all()):
                return False
        return True


def install(interval=SNAPSHOT_INTERVAL, cls=torch.optim.AdamW):
    if getattr(cls.step, "_nan_guarded", False):
        return False
    orig_step = cls.step

    def step(self, *args, **kwargs):
        params = _collect_params(self)
        st = _state.setdefault(id(self), {"n": 0, "snap": None, "recoveries": 0, "consecutive": 0})

        if not _grads_finite(params):
            st["recoveries"] += 1
            st["consecutive"] += 1
            if st["snap"] is not None:
                with torch.no_grad():
                    for p, saved in zip(params, st["snap"]):
                        p.copy_(saved)
                how = f"回滚到第 {st['n']} 步快照"
            else:
                how = "尚无快照，仅跳过"
            for p in params:
                p.grad = None
            logger.warning(
                "[nan-guard] 第 %d 步检测到非有限梯度，%s，跳过该步（累计 %d 次，连续 %d 次）",
                st["n"] + 1, how, st["recoveries"], st["consecutive"],
            )
            if st["consecutive"] > CONSECUTIVE_LIMIT or st["recoveries"] > MAX_RECOVERIES:
                raise RuntimeError(
                    f"[nan-guard] 连续回滚 {st['consecutive']} 次 / 累计 {st['recoveries']} 次，"
                    "疑似持续性问题（毒图或权重已坏），停止训练"
                )
            return None

        st["consecutive"] = 0
        st["n"] += 1
        result = orig_step(self, *args, **kwargs)
        # 快照存在「成功的一步之后」，回滚时正好回到上一个好状态，不丢步
        if st["snap"] is None or st["n"] % interval == 0:
            with torch.no_grad():
                st["snap"] = [p.detach().clone() for p in params]
        return result

    step._nan_guarded = True
    cls.step = step
    logger.info("[nan-guard] 已启用：每 %d 步快照，梯度非有限则回滚", interval)
    return True
