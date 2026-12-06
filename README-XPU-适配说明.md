# Anima LoRA 训练炉 — Intel Arc (XPU) 适配完成

安装时间：2026-11-15
机器：Intel Core Ultra 5 125H / Intel Arc 集显 / 32GB RAM
显卡库：`torch 2.13.0+xpu`（Arc 走 XPU，不是 CUDA）

---

## 一、怎么开始训练

### 方式 A：图形界面（推荐）

双击 `training-ui\启动训练界面.bat`，浏览器打开 <http://localhost:3000>

界面里：

1. 左下角齿轮 = 全局设置，模型路径**已经填好**了，不用再填。
2. 新建 job → 指定数据集文件夹 → 调参数 → Start Training。
3. 训练日志、loss 曲线、采样图都在界面里看。

### 方式 B：命令行

双击 `开始训练.bat`（读 `anima_lora_xpu.toml`），或者：

```bat
打开命令行.bat
python anima_train_network.py --config_file anima_lora_xpu.toml
```

---

## 二、模型路径（已配置好）

| 用途 | 路径 |
|---|---|
| DiT 主模型 | `H:\Stablediffusion模型\stablediffusion\anima_baseV1.safetensors` |
| 文本编码器 | `H:\Stablediffusion模型\clip\Qwen3-0.6B-Base.safetensors` |
| VAE | `H:\Stablediffusion模型\VAE\qwen_image_vae.safetensors` |

这三个是从 H 盘里筛出来的，大小和 Anima 官方 split_files 结构对得上（DiT 3.9GB / TE 1.4GB / VAE 242MB）。

---

## 三、数据集怎么放

```
datasets/
  mydataset/
    10_mychar/          <- 图片放这里（10 是重复次数）
      a.png
      a.txt             <- 同名 .txt 写描述
      b.png
      b.txt
```

然后改 `datasets\dataset_example.toml` 里的 `image_dir`，或在界面里直接选文件夹。

描述文件格式参考 Anima 官方示例：逗号分隔的标签即可。

---

## 四、为跑通 XPU 改了什么（重要，升级前先看）

这套训练器原本是给 NVIDIA CUDA 写的，直接装到 Arc 上有 4 个坑，逐个修了：

### 1. `library/device_utils.py` — 跳过 IPEX 劫持

原代码在检测到 XPU 时会调用 `library/ipex/ipex_init()`，把 `torch.cuda.*` 全部替换成 `torch.xpu.*`。
那是给 torch 2.4 及更早版本用的；torch 2.13 的 `torch.xpu` 已经没有 `Optional`、`Union`、`_device` 这些属性，劫持一跑就炸。

改法：在 `init_ipex()` 里加版本判断，torch >= 2.5 直接 return（原生 XPU 不需要劫持）。

### 2. `library/ipex/__init__.py` — javahijack 逐行加 try

即使不走劫持，这个文件也可能被别处 import。给那 133 行 `torch.cuda.X = torch.xpu.X` 赋值逐行包了 `try/except pass`，缺哪个属性就跳过哪个，不再整体抛异常。

### 3. `training-ui/server.js` — 三处

- **GPU 探测**：原来只认 `nvidia-smi` 和 `torch.cuda`，Arc 上永远返回空数组。加了 `torch.xpu` 分支，现在能识别出 `Intel(R) Arc(TM) Graphics (XPU)`。
- **UTF-8**：Windows 中文环境下 Python 默认用 GBK 打开文件，`import diffusers` 直接死在编码上。给训练进程加了 `PYTHONUTF8=1`。
- **单卡不加 accelerate 壳**：单 GPU 时原本也要走 `accelerate launch`，多一层监督进程，Windows 上会莫名死掉还吞掉真实退出码。单卡现在直接 `python script.py`。

### 4. `training-ui/templates/config_template.toml` — 优化器

`AdamW8bit` 在这台机器上**可用**（走 bitsandbytes 的 XPU 后端，不是 CUDA 内核），已验证状态压成 uint8。默认保留 `AdamW8bit`；万一以后升级出错，改回 `AdamW` 即可。

---

## 五、验证结果

**已跑通**：真实训练两个 step，loss 从 0.0244 降到 0.0145，LoRA 正常保存（33MB），设备显示 `xpu:0`，dtype `bfloat16`。

**8bit 优化器：可用**（bitsandbytes 0.50.2 的 XPU 后端，不是 CUDA 后端）

实测：状态张量落在 `xpu:0`，dtype `uint8`，2048×2048 参数两种优化器状态从 32MB 压到 8.1MB，约省 4 倍。整条训练链跑通，loss 曲线与普通 AdamW 一致。配置文件默认已设为 `AdamW8bit`。

**已知限制**：

- `flash_attn`：XPU 上不再依赖 NVIDIA 包，`--flash_attn` 会自动走 `library/xpu_flash_attention.py` 的
  分块注意力（默认 `fast`，可选 `ANIMA_XPU_ATTN_MODE=lowmem`），不会物化 S×S 矩阵；CUDA 仍走原生 flash-attn。
  1536×1536 首步 backward 已实测通过，不再 OOM。
- `flash_attn`（SDXL）：`sdxl_train_network.py` 也已接入同一套分块实现，配置写 `flash_attn = true`、
  `sdpa = false`（WebUI 的「Flash Attention」勾选框会生成这组字段）。
  **1536×1536 实测（1145 张，dim32，8 轮 9160 步）：分块注意力 8.6–9.0 s/it、峰值 14.3GB，稳定跑通；
  同一份数据同一套参数换 SDPA，首步就因物化 9216×9216 分数矩阵把 16GB 撑爆，退一步能跑时也要 34.6 s/it。
  也就是 3.5 倍——这一档不是「省显存、慢一点」，是「不开根本跑不动」。**
  历史上那条「1024² 下 flash 比 SDPA 慢约 6%、显存不紧时优先 SDPA」的结论只在短序列成立，
  已作废，1440 以上一律用分块注意力。分块大小默认 1024（`ANIMA_XPU_ATTN_CHUNK` 可调），
  实测 1024 比 512 快约 2.2 倍，2048 反而退化。
- 训练速度：1024×1024 单张约 49-80 秒/step（取决于 grad checkpoint 和分辨率）。这机器是集显，别期待 4090 的速度。
- 大分辨率 VAE 编码：1536² 时 SDXL VAE encoder 的 attention 会尝试单块分配 >7GiB，虽然总显存有 25GB 仍会 OOM。
  训练炉现在在 `max(H,W)>1024` 时自动开启 VAE tiling（默认 1024px tile，峰值约 1.8GB；`KOHYA_VAE_TILE_SIZE=512`
  可降到约 0.5GB），1024² 及以下保持非 tiled 原行为。tiling 会轻微改变 latent（512 tile 在 1024² 对照中
  最大绝对差约 0.08，均值约 0.008），属于正常现象。

---

## 六、目录说明

```
anima lora训练炉/
├── venv/                       Python 环境（已装好 torch-xpu 全家桶）
├── anima_train_network.py      LoRA 训练主脚本
├── anima_lora_xpu.toml         XPU 适配好的训练配置
├── 开始训练.bat                命令行训练入口
├── 打开命令行.bat              带 venv 的命令行
├── datasets/
│   └── dataset_example.toml   数据集配置模板
├── training-ui/
│   ├── 启动训练界面.bat        图形界面入口
│   ├── global_config.toml     模型路径（已填好）
│   └── jobs/                  每个训练任务一个文件夹
└── output/                    LoRA 输出
```

---

## 七、如果以后重装

不要直接跑作者的 `setup_env.bat`，它装的是 CUDA 版 torch，Arc 上用不了。正确命令：

```bat
python -m venv venv
venv\Scripts\python.exe -m pip install torch==2.13.0+xpu torchvision==0.28.0+xpu --index-url https://download.pytorch.org/whl/xpu
venv\Scripts\python.exe -m pip install -r requirements.txt
```

然后上面第四节那 4 处补丁要重新打一遍。
