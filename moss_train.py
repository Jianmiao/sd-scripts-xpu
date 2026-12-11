"""MOSS-Image LoRA 训练入口（训练炉 UI 后端）。

本脚本不提供任何自己的界面，只把训练炉的 TOML 任务配置翻译成 kohakumoss 的
运行参数，然后调用官方 bundle 里的训练/缓存脚本。权重不进整合包，路径由任务
配置里的 moss_arguments.weights 指定（Diffusers 目录结构：transformer/ +
text_encoder/ + vae/ + scheduler/）。

用法（由 training-ui 调用）：
    python moss_train.py --config <job>/config.toml --stage all
    python moss_train.py --config <job>/config.toml --stage cache
    python moss_train.py --config <job>/config.toml --stage train --dry-run

--stage:
    cache  只建离线 latent / 文本缓存
    train  只训练（需要缓存已建好，或任务里把缓存设为 online）
    all    先建缓存再训练
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

# A770（Alchemist）上 Triton 后端默认不可用（RemoveLayoutConversions pass 对含
# tl.dot 的内核会在 LLVM 层断言崩溃，进程级 abort）。该 pass 只做布局优化、不改
# 语义，用 TRITON_INTEL_SKIP_RLC=1 跳过即可编译通过（数值已对 torch 参考验证到
# bf16 量级）；仍需在 import torch 之前关掉 dynamo，并让 LyCORIS 走纯 torch 实现。
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("LYCORIS_KERNEL_BACKEND", "torch")
os.environ.setdefault("TRITON_INTEL_SKIP_RLC", "1")

import toml

import kohakumoss

BUNDLE = Path(kohakumoss.__file__).resolve().parent / "bundle" / "scripts"
BASE_CONFIG = (
    Path(kohakumoss.__file__).resolve().parent
    / "bundle"
    / "configs"
    / "moss"
    / "_base"
    / "base_lora.py"
)

# Arc A 系列（A770）的 XPU 内核后端：
#   eager  （默认）PyTorch 原生算子，最稳；
#   triton 优先跑 kohakumoss 自带的 Triton 内核（Intel 后端 + 跳过 RLC pass），
#          单配置编译 3-5 分钟、结果缓存后再跑不再付，失败会按 BUILD_ERRORS 回退。
# 选 triton 时同时把 tuning 设成 off：否则 tuner 会对每个问题键编译 10 个候选做
# 计时赛，首轮要几十分钟；off 模式下直接用 SAFE 单配置。MOSS_TUNE=off 可单独把
# tuning 关掉（eager 后端下文本编码器仍会自己挑 Triton 内核，同样会撞计时赛）。
try:
    from kohakumoss_kernels import registry as _kernel_registry

    _backend = os.environ.get("MOSS_XPU_BACKEND", "eager").strip().lower()
    _kernel_registry._STATE.priority["xpu"] = (
        ("triton", "eager") if _backend == "triton" else ("eager",)
    )
    if _backend == "triton" or os.environ.get("MOSS_TUNE", "").strip().lower() == "off":
        from kohakumoss_kernels.tuning import tuner as _tuner

        _tuner.set_mode("off")
except Exception:  # pragma: no cover - 内核包结构变化时不影响训练启动
    pass

# ---------------------------------------------------------------------------
# TOML 键 -> kohakumoss 配置名（只映射训练炉里暴露的那部分，其余用官方默认值）
# ---------------------------------------------------------------------------
KEY_MAP = {
    "weights": "WEIGHTS",
    "variant": "VARIANT",
    "text_encoder": "TEXT_ENCODER",
    "text_device": "TEXT_DEVICE",
    "text_encode": "TEXT_ENCODE",
    "vae_encode": "VAE_ENCODE",
    "vae": "VAE",
    "target_area": "TARGET_AREA",
    "resolution_mode": "RESOLUTION_MODE",
    "batching": "BATCHING",
    "max_tokens": "MAX_TOKENS",
    "batch_size": "BATCH_SIZE",
    "latent_cache": "LATENT_CACHE",
    "text_cache": "TEXT_CACHE",
    "cache_dir": "CACHE_DIR",
    "caption_template": "CAPTION",
    "text_drop": "TEXT_DROP",
    "algo": "ALGO",
    "preset": "PRESET",
    "dim": "DIM",
    "alpha": "ALPHA",
    "dropout": "DROPOUT",
    "optimizer": "OPTIMIZER",
    "lr": "LR",
    "weight_decay": "WEIGHT_DECAY",
    "schedule": "SCHEDULE",
    "grad_clip": "GRAD_CLIP",
    "precision": "PRECISION",
    "memory_profile": "MEMORY_PROFILE",
    "base_precision": "BASE_PRECISION",
    "checkpoint": "CHECKPOINT",
    "stream": "STREAM",
    "act_offload": "ACT_OFFLOAD",
    "steps": "STEPS",
    "output_dir": "OUTPUT_DIR",
    "run_name": "RUN_NAME",
    "seed": "SEED",
    "log_every": "LOG_EVERY",
    "save_every": "SAVE_EVERY",
    "keep_last": "KEEP_LAST",
    "resume": "RESUME",
    "export_formats": "EXPORT_FORMATS",
    "sample_every": "SAMPLE_EVERY",
    "sample_prompts": "SAMPLE_PROMPTS",
    "sample_cfg": "SAMPLE_CFG",
    "sample_steps": "SAMPLE_STEPS",
    "sample_size": "SAMPLE_SIZE",
    "devices": "DEVICES",
    "parallel": "PARALLEL",
    "compile": "COMPILE",
    "kernels": "KERNELS",
    "tune": "TUNE",
}


def load_base() -> dict:
    """读取官方 base_lora.py 的全部默认值。"""
    g = {}
    exec(compile(BASE_CONFIG.read_text("utf-8"), str(BASE_CONFIG), "exec"), g)
    return {k: v for k, v in g.items() if k.isupper()}


def build_knobs(config_path: Path) -> dict:
    cfg = toml.loads(Path(config_path).read_text("utf-8"))
    moss = cfg.get("moss_arguments") or {}
    dataset_dir = str(moss.get("dataset") or "").strip()
    if not dataset_dir:
        raise SystemExit("moss_arguments.dataset 为空：请先在任务里选择数据集目录")

    knobs = load_base()
    knobs["WEIGHTS"] = moss.get("weights", "")
    ds_path = Path(dataset_dir)
    dataset_entry = {
        "source": "kohya",
        "path": dataset_dir.replace("\\", "/"),
        "repeat_prefix": "first",
    }
    # 我们的数据集是平铺目录（图片 + 同名 .txt），kohya 源默认只扫一级子目录
    try:
        if any(
            p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
            for p in ds_path.iterdir()
        ):
            dataset_entry["include_root"] = True
    except OSError:
        pass
    knobs["DATASETS"] = [dataset_entry]
    knobs["OUTPUT_DIR"] = moss.get("output_dir", "runs/moss")
    knobs["RUN_NAME"] = moss.get("run_name", "moss_lora")

    for key, target in KEY_MAP.items():
        if key in moss and moss[key] not in (None, ""):
            knobs[target] = moss[key]

    # 文本编码器默认走 CPU 离线缓存：Arc A 系列（A770）上 kohakumoss 的
    # Triton textenc 内核会在 TritonIntelGPURemoveLayoutConversions 处编译失败，
    # int8 / eager 覆盖都绕不过去。缓存只建一次，之后训练直接复用。
    if "text_encode" not in moss:
        knobs["TEXT_ENCODE"] = {
            "memory": "cpu",
            "precision": "compute",
            "forward": "kernels",
            "batch": 4,
            "max_tokens": 512,
        }

    # DiT 侧所有算子也默认走 eager：A770 上 Triton 编译器对 scratch / fp64 都有硬限制
    if "kernels" not in moss:
        knobs["KERNELS"] = {
            "rms_norm": "eager",
            "rms_norm_mod": "eager",
            "qk_norm_rope": "eager",
            "attention_varlen": "eager",
            "situ_glu": "eager",
            "gated_residual": "eager",
            "token_mse": "eager",
            "linear_qk_rope": "eager",
            "linear_situ": "eager",
            "linear_gated_residual": "eager",
        }

    # 逐元素转 tuple（TOML 里是 list，某些地方按 tuple 判断）
    for key in ("DEVICES", "SAMPLE_SIZE", "SAMPLE_SEEDS", "EXPORT_FORMATS", "KEEP_FP32"):
        if key in knobs and isinstance(knobs[key], list):
            knobs[key] = tuple(knobs[key])

    # 小步数冒烟时 warmup 不能 >= 总步数，否则 lr 永远不离开 warmup
    steps = int(knobs.get("STEPS") or 0)
    schedule = dict(knobs.get("SCHEDULE") or {})
    if steps and int(schedule.get("warmup") or 0) >= steps:
        schedule["warmup"] = max(0, min(int(schedule.get("warmup") or 0), steps // 10))
        knobs["SCHEDULE"] = schedule

    # 缓存脚本自己不带权重路径，从 weights 目录推出来（用户只需选一个权重根目录）
    import torch

    device = "xpu" if torch.xpu.is_available() else "cpu"
    text_plan = knobs.get("TEXT_ENCODE") or {}
    text_device = "cpu" if str(text_plan.get("memory", "")).lower() == "cpu" else device
    weights = str(knobs.get("WEIGHTS") or "").strip()
    if weights:
        wdir = Path(weights)
        if wdir.is_dir():
            knobs.setdefault(
                "IMAGE_ENCODER_KWARGS", {"path": str(wdir / "vae"), "device": device}
            )
            knobs.setdefault(
                "TEXT_ENCODER_KWARGS",
                {"path": str(wdir / "text_encoder"), "device": text_device},
            )
    return knobs


def run_script(script_name: str, knobs: dict) -> int:
    path = BUNDLE / script_name
    if not path.exists():
        raise SystemExit(f"找不到 kohakumoss 脚本：{path}")
    spec = importlib.util.spec_from_file_location(f"_moss_{path.stem}", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 训练脚本不认识编码器 kwargs（只有缓存脚本吃这两个键）
    skip = {"IMAGE_ENCODER_KWARGS", "TEXT_ENCODER_KWARGS"} if "train" in script_name else set()
    for key, value in knobs.items():
        if key not in skip:
            setattr(mod, key, value)
    mod.main()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MOSS-Image LoRA runner (training-ui backend)")
    ap.add_argument("--config", required=True, help="任务 config.toml")
    ap.add_argument("--stage", choices=("cache", "train", "all"), default="train")
    ap.add_argument("--dry-run", action="store_true", help="只打印解析后的参数")
    args = ap.parse_args(argv)

    knobs = build_knobs(Path(args.config))
    if args.dry_run:
        for key in sorted(knobs):
            print(f"{key} = {knobs[key]!r}")
        return 0

    if args.stage in ("cache", "all") and knobs.get("LATENT_CACHE") == "offline":
        print("[moss] 建 latent 缓存 ...", flush=True)
        run_script("data/cache_latents.py", knobs)
    if args.stage in ("cache", "all") and knobs.get("TEXT_CACHE") == "offline":
        print("[moss] 建文本缓存 ...", flush=True)
        run_script("data/cache_text.py", knobs)
    if args.stage in ("train", "all"):
        print("[moss] 开始训练 ...", flush=True)
        run_script("train/moss.py", knobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
