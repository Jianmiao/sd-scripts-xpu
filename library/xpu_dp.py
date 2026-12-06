"""XPU 双卡数据并行（共享内存版），绕开 Windows 上缺失的 xccl 后端。

设计：
- 两个进程各绑一张卡（ZE_AFFINITY_MASK），用环境变量区分 rank
- 主机侧用两块命名共享内存做梯度交换，配四个内核事件做同步握手，
  不走 TCP：显存直接拷进共享内存，对端写完再读，省掉两次多余拷贝
- 每步反传后把 LoRA 梯度拍平成一块 bf16，与对端取平均后写回梯度，
  语义等同 DDP 的 all-reduce / world_size
- 数据集按 rank 跨步采样，两个进程各取互不重叠的一半

环境变量：
  XPU_DP=1              启用
  XPU_DP_RANK           进程编号（0/1）
  XPU_DP_WORLD          进程数
  XPU_DP_SHM            共享内存/事件名前缀
  XPU_DP_INIT           初始参数广播用的临时文件
  XPU_DP_RUNID          本次运行标识，避免读到上次的广播文件
  XPU_DP_VERBOSE=1      打印同步分段耗时
"""

import ctypes
import mmap
import os
import time

import torch

_STATE = {
    "on": os.environ.get("XPU_DP", "0") == "1",
    "rank": int(os.environ.get("XPU_DP_RANK", "0")),
    "world": int(os.environ.get("XPU_DP_WORLD", "1")),
    "shm": None,
}

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateEventW.restype = ctypes.c_void_p
_k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool, ctypes.c_wchar_p]
_k32.SetEvent.argtypes = [ctypes.c_void_p]
_k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
_k32.WaitForSingleObject.restype = ctypes.c_uint32

_INFINITE = 0xFFFFFFFF


def enabled() -> bool:
    return _STATE["on"]


def is_main() -> bool:
    return _STATE["rank"] == 0


def rank() -> int:
    return _STATE["rank"]


def _event(name):
    h = _k32.CreateEventW(None, False, False, name)
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())
    return h


def _setup(total):
    """按梯度总元素数建立共享内存与事件。"""
    prefix = os.environ.get("XPU_DP_SHM", "Local\\xdp")
    size = total * 2  # bf16
    mine = "A" if _STATE["rank"] == 0 else "B"
    theirs = "B" if _STATE["rank"] == 0 else "A"

    st = _STATE
    st["mm_own"] = mmap.mmap(-1, size, tagname=f"{prefix}_{mine}")
    st["mm_peer"] = mmap.mmap(-1, size, tagname=f"{prefix}_{theirs}")
    st["buf_own"] = torch.frombuffer(st["mm_own"], dtype=torch.bfloat16, count=total)
    st["buf_peer"] = torch.frombuffer(st["mm_peer"], dtype=torch.bfloat16, count=total)
    st["ev_write_own"] = _event(f"{prefix}_w_{mine}")
    st["ev_write_peer"] = _event(f"{prefix}_w_{theirs}")
    st["ev_read_own"] = _event(f"{prefix}_r_{mine}")
    st["ev_read_peer"] = _event(f"{prefix}_r_{theirs}")
    st["shm"] = total


def broadcast_params(module):
    """把 rank0 的参数状态同步给其他 rank，保证起点一致。"""
    if not _STATE["on"] or _STATE["world"] <= 1:
        return
    path = os.environ.get("XPU_DP_INIT", r"C:\lora训练炉\.collab\tmp\dp_init.pt")
    runid = os.environ.get("XPU_DP_RUNID", "run")
    marker = path + ".done"
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if is_main():
        if os.path.exists(marker):
            os.remove(marker)
        torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, path)
        with open(marker, "w", encoding="utf-8") as f:
            f.write(runid)
        return

    deadline = time.time() + 900
    while True:
        if os.path.exists(marker):
            try:
                with open(marker, "r", encoding="utf-8") as f:
                    ok = f.read().strip() == runid
            except OSError:
                ok = False
            if ok:
                break
        if time.time() > deadline:
            raise RuntimeError("等待 rank0 广播初始参数超时")
        time.sleep(0.25)
    state = torch.load(path, map_location="cpu")
    missing, _unexpected = module.load_state_dict(state, strict=False)
    if missing:
        print(f"[xpu_dp] load_state_dict missing={len(missing)} keys", flush=True)


def all_reduce_grads(module):
    """梯度在两张卡之间取平均（world=2）。传输用 bf16。"""
    if not _STATE["on"] or _STATE["world"] <= 1:
        return
    if _STATE["world"] != 2:
        raise NotImplementedError("当前仅实现 2 卡")
    if os.environ.get("XPU_DP_NOSYNC", "0") == "1":
        return  # 诊断用：跳过同步，单独看并发下的步速

    params = [p for p in module.parameters() if p.grad is not None]
    if not params:
        return
    total = sum(p.numel() for p in params)
    st = _STATE
    if st["shm"] != total:
        _setup(total)

    dev = params[0].grad.device
    if st.get("out") is None or st["out"].numel() != total:
        st["out"] = torch.empty(total, device=dev, dtype=torch.bfloat16)

    t0 = time.perf_counter()
    torch.xpu.synchronize()
    t_wait = time.perf_counter()

    buf_own = st["buf_own"]
    off = 0
    for p in params:                      # 直接拍平写进共享内存，省一次主机中转
        n = p.numel()
        buf_own[off:off + n].copy_(p.grad.reshape(-1))
        off += n
    torch.xpu.synchronize()
    t_flat = time.perf_counter()

    _k32.SetEvent(st["ev_write_own"])
    _k32.WaitForSingleObject(st["ev_write_peer"], _INFINITE)
    t_ex = time.perf_counter()

    buf_own.add_(st["buf_peer"])
    buf_own.div_(2)
    t_add = time.perf_counter()
    _k32.SetEvent(st["ev_read_own"])
    _k32.WaitForSingleObject(st["ev_read_peer"], _INFINITE)

    merged = st["out"]
    merged.copy_(buf_own)
    off = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(merged[off:off + n].view_as(p.grad))
        off += n
    torch.xpu.synchronize()
    t_end = time.perf_counter()

    if os.environ.get("XPU_DP_VERBOSE", "0") == "1":
        st["n"] = st.get("n", 0) + 1
        acc = st.setdefault("acc", {})
        for nm, val in (("wait", t_wait - t0), ("flat", t_flat - t_wait),
                        ("ex", t_ex - t_flat), ("add", t_add - t_ex),
                        ("back", t_end - t_add)):
            acc[nm] = acc.get(nm, 0.0) + val
        if st["n"] % 5 == 0:
            k = st["n"]
            print(f"[xpu_dp] rank{st['rank']} #{k} {total/1e6:.1f}M "
                  + " ".join(f"{nm}={acc[nm]/k*1000:.0f}ms" for nm in ("wait", "flat", "ex", "add", "back")),
                  flush=True)


class StridedShuffleSampler(torch.utils.data.Sampler):
    """每轮用同一个随机排列，按 rank 取跨步，保证两卡样本不重叠。"""

    def __init__(self, size, rank, world, seed=42):
        self.size = size
        self.rank = rank
        self.world = world
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.size, generator=g).tolist()
        self.epoch += 1
        return iter(perm[self.rank::self.world])

    def __len__(self):
        return len(range(self.rank, self.size, self.world))


def shard_dataloader(dl):
    """把 DataLoader 换成分片采样版本，其余参数保持一致。"""
    if not _STATE["on"] or _STATE["world"] <= 1:
        return dl
    ds = dl.dataset
    sampler = StridedShuffleSampler(len(ds), _STATE["rank"], _STATE["world"])
    workers = int(getattr(dl, "num_workers", 0) or 0)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=int(getattr(dl, "batch_size", 1) or 1),
        sampler=sampler,
        collate_fn=getattr(dl, "collate_fn", None),
        num_workers=workers,
        persistent_workers=bool(getattr(dl, "persistent_workers", False)) and workers > 0,
    )
