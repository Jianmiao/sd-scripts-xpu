# fa2_xpu — FlashAttention-2 手写 Triton Kernel（XPU 版）

## 现状一句话

**算法正确、显存收益巨大（最高 86 倍）、但在这台机器上比 PyTorch 慢约 19 倍。**
慢的根因已定位：triton-xpu 3.7.2 在 Windows 上 tl.dot 没走 XMX 硬件矩阵单元。
等 triton-xpu 更新后，这个 kernel 应该直接变快，不用改代码。

---

## 用法

PYTHONUTF8=1 是硬前提（否则 triton 读 driver.c 会 GBK 解码失败）。

    import fa2_xpu
    out = fa2_xpu.flash_attn_func(q, k, v, causal=False)

q/k/v: [B, H, N, D]，fp16 / bf16 / fp32。autograd 全接入，backward 自动。
（triton-xpu 3.8.0 起 bf16 tl.dot 可用；D=128 也可编译，但速度依旧受 tl.dot 限制。）

## 训练炉接入（2026-11-23）

训练端已接入的是 `library/xpu_flash_attention.py` 的 PyTorch 分块实现（默认 `fast`，
`ANIMA_XPU_ATTN_MODE=lowmem` 可切到重算省显存版），不是本文件的 Triton kernel。
原因是本 kernel 在 Anima 的真实形状（N=9216、H=16、D=128）下单层前向约 19s，
无法用于训练。

本 kernel 保留为显式实验路径：

    ANIMA_XPU_FA2_TRITON=1 ... anima_train_network.py --flash_attn

设置后 `library/anima_models.py` 会选择 `fa2_xpu` 后端；cross-attention 因 q/kv
长度不同会自动回退到分块实现。除非上游修好 tl.dot 的 XMX 路径，否则不要用于正式训练。

## 正确性（全部通过）

- fp32：10 组，误差 1e-7 量级（causal / 非 causal / N=100 非对齐 / N=512）
- fp16：2 组，误差 2e-4 量级
- bf16：triton-xpu 3.8.0 起可用（D=128 / N=1024 误差 ~1e-3），但训练不默认走本 kernel

## 显存实测（B=1, H=8, D=64, fp16）

| N | 朴素实现 | fa2_xpu | 节省 |
|---|---|---|---|
| 1024 | 71 MB | 6 MB | 11.8x |
| 2048 | 271 MB | 12 MB | 22.5x |
| 4096 | 1054 MB | 24 MB | 43.7x |
| 8192 | 4156 MB | **48 MB** | **86.1x** |

朴素实现在 N=8192 已经要 4GB，N=16384 直接爆；fa2_xpu 全程 48MB。
原因：不物化 N×N 注意力矩阵（O(N^2) → O(N)），前向只存 O 和 logsumexp，
反向用重算。长序列这是唯一的活路。

## 速度实测（同配置）

| N | naive | fa2_xpu | 差距 |
|---|---|---|---|
| 1024 | 5.9 ms | 110.9 ms | 19x 慢 |
| 2048 | 16.5 ms | 428.0 ms | 26x 慢 |
| 4096 | 67.6 ms | 1688.1 ms | 25x 慢 |

## 慢的根因（已定位，非本 kernel 问题）

对照实验：1024x1024 fp16 matmul，

- torch.matmul（oneAPI SYCL 后端）：**1.56 ms**
- triton tl.dot（任意 block/warps 组合）：**58.51 ms**，慢 37 倍

结论：tl.dot 在 Windows triton-xpu 上没走 XMX 硬件矩阵单元，纯 SIMT 慢速路径。
这不是调参能救的——扫了 8 种 block/warps 配置都一样。

旁证（3.7.2 时代）：tl.dot 的 bf16 输入会触发 SPIR-V 编译错误
（SPV_KHR_bfloat16 未在 --spirv-ext 白名单，白名单由 libtriton.pyd 内置）；
triton-xpu 3.8.0 已解锁 bf16，但 fp16 仍是本 kernel 验证最充分的路径。

## 已知限制

1. HEAD_DIM 64 / 128 已验证可编译运行（128 需要 32x32/32x64 小 block，速度极慢）
2. 反向 block 被压到 32x32（64KB shared memory 上限，num_stages 已降为 1）
3. BLOCK_M=128 编译失败：寄存器溢出 341KB > PTSS 262KB 上限
4. 训练器：已保留 `ANIMA_XPU_FA2_TRITON=1` 实验入口；正式训练默认走分块注意力

## 什么情况下这个文件会变有用

- triton-xpu 修复 tl.dot 的 XMX 路径（Windows 支持在上游活跃开发）
- 或需要在超长序列（N>=8192）下训练：那时朴素实现直接 OOM，
  只有这个 kernel 能跑，慢一点也比跑不了强。

## 文件清单

- fa2_xpu.py —— kernel 本体（前向 1 + 反向 3 个 Triton kernel + autograd 包装）
- _test_fa2.py —— 正确性测试（10 组对照）
- _bench_fp16.py —— 显存/速度基准
- _clean_mm.py —— tl.dot vs torch.matmul 的根因对照实验
