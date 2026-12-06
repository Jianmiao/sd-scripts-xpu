import functools
import gc
import os
import time
from typing import Optional, Union

import torch


try:
    # intel gpu support for pytorch older than 2.5
    # ipex is not needed after pytorch 2.5
    import intel_extension_for_pytorch as ipex  # noqa
except Exception:
    pass


try:
    HAS_CUDA = torch.cuda.is_available()
except Exception:
    HAS_CUDA = False

try:
    HAS_MPS = torch.backends.mps.is_available()
except Exception:
    HAS_MPS = False

try:
    HAS_XPU = torch.xpu.is_available()
except Exception:
    HAS_XPU = False


# torch 2.15 的 XPU empty_cache 会破坏缓存分配器：调用之后的下一次较大分配可能
# 直接 access violation，或整卡 DEVICE_LOST。默认行为不变，只有显式设置
# ANIMA_XPU_SKIP_EMPTY_CACHE=1 时才跳过（2.15 环境请打开）。
_SKIP_XPU_EMPTY_CACHE = os.environ.get("ANIMA_XPU_SKIP_EMPTY_CACHE", "0").lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).lower() in ("1", "true", "yes", "on")


_PROFILE_MEMCLEAN = _env_flag("ANIMA_MEMCLEAN_PROFILE")
_SKIP_MEMCLEAN_GC = _env_flag("ANIMA_SKIP_MEMCLEAN_GC")
_memclean_call_count = 0


def _empty_cache_xpu():
    if _SKIP_XPU_EMPTY_CACHE:
        return
    torch.xpu.empty_cache()


def clean_memory():
    gc.collect()
    if HAS_CUDA:
        torch.cuda.empty_cache()
    if HAS_XPU:
        _empty_cache_xpu()
    if HAS_MPS:
        torch.mps.empty_cache()


def clean_memory_on_device(device: Optional[Union[str, torch.device]]):
    r"""
    Clean memory on the specified device, will be called from training scripts.
    """
    global _memclean_call_count
    t_gc = t_ec = 0.0
    if _SKIP_MEMCLEAN_GC:
        pass
    elif _PROFILE_MEMCLEAN:
        t0 = time.perf_counter()
        gc.collect()
        t_gc = time.perf_counter() - t0
    else:
        gc.collect()
    if device is None:
        return
    if isinstance(device, str):
        device = torch.device(device)
    # device may "cuda" or "cuda:0", so we need to check the type of device
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if device.type == "xpu":
        if _PROFILE_MEMCLEAN:
            t0 = time.perf_counter()
            _empty_cache_xpu()
            t_ec = time.perf_counter() - t0
        else:
            _empty_cache_xpu()
    if device.type == "mps":
        torch.mps.empty_cache()
    if _PROFILE_MEMCLEAN:
        _memclean_call_count += 1
        if t_gc + t_ec > 0.05:
            print(f"[memclean] call={_memclean_call_count} gc={t_gc:.2f}s empty_cache={t_ec:.2f}s", flush=True)


def synchronize_device(device: Optional[Union[str, torch.device]]):
    if device is None:
        return
    if isinstance(device, str):
        device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@functools.lru_cache(maxsize=None)
def get_preferred_device() -> torch.device:
    r"""
    Do not call this function from training scripts. Use accelerator.device instead.
    """
    if HAS_CUDA:
        device = torch.device("cuda")
    elif HAS_XPU:
        device = torch.device("xpu")
    elif HAS_MPS:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"get_preferred_device() -> {device}")
    return device


def init_ipex():
    """
    Apply IPEX to CUDA hijacks using `library.ipex.ipex_init`.

    This function should run right after importing torch and before doing anything else.

    If xpu is not available, this function does nothing.
    """
    try:
        # Native XPU (torch >= 2.5) no longer needs the cuda->xpu alias hijack.
        # That hijack touches torch.xpu internals removed in 2.13, so skip it and
        # let accelerate/diffusers use the xpu device directly.
        try:
            _tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        except Exception:
            _tv = (0, 0)
        if _tv >= (2, 5):
            return
        if HAS_XPU:
            from library.ipex import ipex_init

            is_initialized, error_message = ipex_init()
            if not is_initialized:
                print("failed to initialize ipex:", error_message)
        else:
            return
    except Exception as e:
        print("failed to initialize ipex:", e)
