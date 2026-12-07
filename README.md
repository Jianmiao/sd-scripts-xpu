# lora训练炉 · XPU 专用 LoRA 训练整合包

给 **Intel XPU（Arc 独显）** 用的 sd-scripts 分支，SDXL / Anima / Lumina 的 LoRA 训练都在上面跑通过，附带真机实测的显存与速度结论。

> 上游：[kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)（Apache-2.0）。本仓库是在其基础上做的 XPU 适配与调优，不是简单改个设备字符串：注意力、梯度检查点、显存换出路径都动过。

## 适用环境

| 项 | 实测配置 |
|---|---|
| GPU | Intel Arc A770 16GB ×2（训练只用单卡；插显示器的那张卡会被桌面占用约 0.85GB） |
| OS | Windows 11 |
| Python | 3.10.11 |
| PyTorch | 2.13.0+xpu |
| 训练入口 | `sdxl_train_network.py` / `anima_train_network.py` / `lumina_train_network.py` |

Linux + oneAPI 理论上同样可用，但本仓库的参数是在 Windows 上量出来的。

## 关键优化与实测数据

### 1. DataLoader worker：4 个 + persistent 最快

SDXL 1536² / batch 1，同一轮训练里的整轮平均步时：

| 配置 | 实测 s/it |
|---|---|
| **`flash_attn=true` + `workers=4` + `persistent=true`** | **8.32**（banai1145：1145 张预缩 1536²、9160 步整轮平均）；**8.16**（空调 1536²、780 步整轮） |
| `sdpa=true` + `workers=1`（旧结论） | 9.24–9.28；同轮 workers 2 / 6 / 8 反而 11.6 / 13.6 / 14.8 |
| `sdpa=true` + 1536² 显存溢出 | 34.6–40.5，专用显存打满 + 共享显存被撑到 16GB |

现在的默认是 **4 worker + persistent**。旧表（workers 越少越快）是在 SDPA 后端、显存换页的状态下量的，那时瓶颈根本不在算力；切到分块注意力后显存不再溢出，数据加载才重新变成可并行的部分。`workers=0`（主进程读）只在数据集极小、或机械盘随机读很慢时才偶尔更快，不要当默认。

### 2. `ANIMA_XPU_ATTN_GC=1`：注意力不缓存，反向重算

1536 档下每层注意力 P 矩阵约 302MB × 28 层，打开后省约 **8.5GB** 显存，代价是多一次 attention forward。Anima 大模型必开。

### 3. `--unsloth_offload_checkpointing`：把 checkpoint 激活放到内存

Anima（4.18GB DiT、28 block、2048 通道）在 1536² 下原本每步 **96 秒**，根因不是算力而是显存超卖：专用显存 15.48GB 满、共享显存被撑到 22.57GB，驱动在 PCIe 上反复换入换出。

打开后每步 **15 秒**（约 6.4×），原理是数学等价的：前向把 block 输入存到 CPU pinned 内存（`non_blocking`），反向拷回 GPU 重算，GPU 只保留瞬时重算缓冲，显存高水位从约 38GB 降到约 21GB。每步显式搬运约 1GB，异步流水。

```bash
python anima_train_network.py --config_file config_anima.toml --unsloth_offload_checkpointing
```

### 4. 不要用的几个方向（都实测过）

| 方案 | 结果 |
|---|---|
| `--blocks_to_swap 12` | XPU 上不省显存：换入换出的 staging 缓冲被 caching allocator 缓存，12 步时仍是 14.6GB 专用 + 9.1GB 共享，速度 61–69 s/步 |
| `ANIMA_XPU_ATTN_MODE=lowmem` | 峰值降到约 1.8GB，但约 35 s/步，慢 2.3 倍且仍溢出 |
| `torch.compile` | Windows 上 `pass_fds not supported`；单线程编译撞 triton `Total size of kernel arguments exceeds limit! 2260 > 2048` |
| 双卡 DataParallel | 卡0 被桌面占用，1536² 下换出到 19.16 s/it；双卡锁步 17.2 s/it，只有 1.14× |
| `--fp8_base` | Arc A770 没有 FP8 单元，不可用 |
| `expandable_segments` | 24.3 s/it，明显更差 |

## 默认配置（新建任务即继承）

两套都是真机跑完整轮、可直接当基线用的配置：

| | Anima（墨中梦，1888 步） | SDXL（banai1145，9160 步） |
|---|---|---|
| 模板文件 | `Anima_lora_configs.toml` | `mzm_sdxl.toml` |
| 分辨率 | 1536² | 1536²（图片先进预缩目录，开 bucket 也行） |
| 轮数 | 8 | 8（按数据集张数换算步数） |
| 优化器 | AdamW + `weight_decay=0.01`、lr 1e-4 cosine | AdamW、lr 1e-4 `constant_with_warmup` |
| 精度 | bf16 + `full_bf16` + `save_precision=bf16` | bf16 |
| 网络 | dim16 / alpha16、`network_train_unet_only` | dim16–32、`network_train_unet_only` |
| DataLoader | `workers=2` + `persistent=true` | `workers=4` + `persistent=true` |
| 注意力 | `flash_attn=true` | `flash_attn=true`、`sdpa=false` |
| 实测 | **8.98 s/step**、`avr_loss 0.0983` | **8.32 s/step**、`avr_loss 0.0839` |

数据集模板的两个默认值也很关键：`resolution=[1536,1536]`、`caption_dropout_rate=0`。后者是为了不触发 `cache_text_encoder_outputs_to_disk` 的兼容断言（有 caption_dropout / shuffle_caption 时缓存会被强制关掉，白丢一份缓存）。

## 下载整合包（推荐）

不想自己配环境，直接用 Releases 里的开箱即用包：

**[lora_trainer_XPU_torch2.13_20261207_slim.7z](https://github.com/Jianmiao/sd-scripts-xpu/releases/download/v20261207/lora_trainer_XPU_torch2.13_20261207_slim.7z)** · 1,536,905,893 B（1.43 GiB）

- SHA256 `21EB90911613D08057A1E3E7C67D05D1A268948A0220DF7277DAF4AB8FD4EA00`（GitHub 资源摘要同值，可直接核对）
- 解压约 4.2 GB / 33,800 文件，内含 venv（torch 2.13.0+xpu / triton 3.7.2，自检 `xpu True`）、sd-scripts 源码、训练 UI（`localhost:3000`）、WD14 打标模型、Anima / SDXL 两套默认配置模板
- 已剔除 1.64 GB 调试符号（`libtriton.ilk`/`.pdb`、`libproton.*` 等），运行时不需要；体积从 2.17 GB 压到 1.43 GB
- 用 7-Zip 解压到非系统盘，先跑一次「首次安装.bat」，再启动训练 UI

## 安装（手动）

```bash
git clone https://github.com/Jianmiao/sd-scripts-xpu.git
cd sd-scripts-xpu

py -3.10 -m venv venv
venv\Scripts\activate

pip install torch==2.13.0+xpu torchvision --index-url https://download.pytorch.org/whl/xpu
pip install -r requirements.txt
```

模型（DiT / VAE / 文本编码器 / 底模）需自行准备，仓库不含权重。

## 训练示例

SDXL LoRA：

```powershell
$env:ZE_AFFINITY_MASK='1'
accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 `
  sdxl_train_network.py --config_file mzm_sdxl.toml
```

Anima LoRA（含本仓库的关键开关）：

```powershell
$env:ZE_AFFINITY_MASK='1'
$env:ANIMA_XPU_ATTN_GC='1'
accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 `
  anima_train_network.py --config_file Anima_lora_configs.toml `
  --unsloth_offload_checkpointing --resume "output\xxx-state"
```

`ZE_AFFINITY_MASK=1` 表示只用第二张卡；单卡机器删掉这行。

## 打标（WD14）

仓库带 `tools/wd14_caption.py`（wd-swinv2-tagger-v3，ONNX，CPU 推理，输出 booru tag），模型权重约 400MB 不进仓库，首次用时拉一次：

```powershell
venv\Scripts\python.exe tools\fetch_wd14_model.py
$env:PYTHONUTF8='1'
venv\Scripts\python.exe tools\wd14_caption.py --image-dir "数据集目录" --trigger <触发词> --threshold 0.35
```

- 默认模型目录 `models/tagger/wd-swinv2-v3/`（`model.onnx` + `selected_tags.csv`），可用 `--model-dir` 覆盖
- 已有 `.txt` 默认跳过，`--overwrite` 覆盖；rating 标签不写入
- 中文自然语言标注走 `tools/caption_images.py`（llama.cpp），与本脚本分开

## 目录

```
library/             XPU 适配过的训练库（注意力、模型、train_util 等）
networks/            LoRA / LoCon 网络定义
anima_*.py           Anima 训练与推理
sdxl_*.py            SDXL 训练与推理
lumina_*.py          Lumina 训练
Anima_lora_configs.toml  Anima 默认训练配置（墨中梦基准）
mzm_sdxl.toml        SDXL 默认训练配置（banai1145 基准）
scripts/             启动、队列、基准测试脚本（PowerShell）
configs/             模型配置
docs → 交接文档.md、优化实测报告.md、README-XPU-适配说明.md、fa2_xpu-说明.md
```

## 已知限制

- 只验证过 Windows + Arc A770；其他 XPU 型号需要自行复测显存水位。
- 多卡并行在 XPU 上收益极低，建议单卡串行队列（`scripts/queue_sdxl3.ps1` 是现成实现，带失败重试与断点续训）。
- `max_train_steps` 在本版 trainer 里会被 epoch 推导覆盖，训练轮数请用 `max_train_epochs` 控制。
- 预装环境包不放在 Git 仓库里，走 Release 单资产分发（当前 1.43 GB，GitHub 单文件上限 2 GB）；想要更轻就按上面的安装步骤重建。

## 许可

Apache-2.0，见 `LICENSE.md`。上游版权归 kohya-ss 及 sd-scripts 贡献者所有。
