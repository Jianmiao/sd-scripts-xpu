# 打标工具说明（llama.cpp Vulkan 路线）

给动漫图批量生成 caption，输出 kohya 格式同名 `.txt`（UTF-8）。**两种风格**：

- `--style anima`（默认）：**中文自然语言**，触发词句首——给 **Anima**（Qwen3 编码器）用
- `--style sdxl`：**英文 booru tag**（逗号分隔小写，触发词是第一个 tag）——给 **SDXL**（CLIP 编码器）用。
  **WebUI 上的「英文 tag（SDXL）」现在直接走包内 WD14，不再经过 Qwen/Llama**，见第三-B 节

与训练环境彻底解耦：**零 venv、零 torch、零 transformers**，打标脚本只用 Python
标准库（urllib/base64/json/subprocess），llama.cpp 用官方 Windows Vulkan 预编译包，
解压即用，不需要编译。

> 背景：本机原模型 `H:\Qwen--Qwen3.5-4B` 是 HF safetensors 格式，llama.cpp 不能直接
> 用；打标改用社区 GGUF。现在默认换成 **`hrm-labs/Qwen3.5-4B-Uncensored`**
> （HauhauCS Aggressive 去审查微调，原生多模态，Q4_K_M dense），仍走 Vulkan 后端。
> 旧 `Qwen3.5-4B-Q4_K_M.gguf` / `mmproj-F16.gguf` 仍保留在目录里，但默认不会被选中；
> 需要回退时手动传 `--model` 和 `--mmproj`。

## 一、文件清单（tools/llama/）

| 文件 | 体积 | 来源 |
|---|---|---|
| `llama-server.exe` 等一整套 | zip 37MB | llama.cpp release **b12627** 的 `llama-b12627-bin-win-vulkan-x64.zip` |
| `Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf` | 2,707,513,696 字节（2582 MiB） | `hrm-labs/Qwen3.5-4B-Uncensored` |
| `mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf` | 675,568,768 字节（644 MiB） | 同上（视觉编码器，图片必需） |

下载直链（2026-11-23 验证可用，HTTP 200）：

```
https://huggingface.co/hrm-labs/Qwen3.5-4B-Uncensored/resolve/main/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf
https://huggingface.co/hrm-labs/Qwen3.5-4B-Uncensored/resolve/main/mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf
```

断点续传（Windows curl 走 schannel，HF CDN 会中途掐连接报 `curl (56)
schannel: server closed abruptly`，**重跑同一条命令即可续传**，`-C -` 会接着下）：

```bash
cd "E:\anima lora训练炉\tools\llama"
curl -L --fail --retry 8 --retry-delay 5 --retry-all-errors -C - \
  -o Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf \
  "https://huggingface.co/hrm-labs/Qwen3.5-4B-Uncensored/resolve/main/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
curl -L --fail --retry 8 --retry-delay 5 --retry-all-errors -C - \
  -o mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf \
  "https://huggingface.co/hrm-labs/Qwen3.5-4B-Uncensored/resolve/main/mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
```

完整判据：主模型恰好 **2,707,513,696** 字节、`mmproj` 恰好 **675,568,768** 字节
（与 HF 元数据逐字节核对过）。

SHA256（2026-11-23 下载后核对，与 HF `X-Linked-ETag` 一致）：

```
主模型  79e28ecacf84e75b6056cf4059636d435aa9eb67795780f7b7dbc7d32a962741
mmproj  a1e32e86ea99aa7a56f3dcfe7e63c1d0be9439d31fd07087099f15bc0fda0f22
```

> 模型卡标注该模型支持 MTP；本工具不启用 `--spec-type draft-mtp`，只用普通解码。
> 若 Vulkan 图片处理异常，先确认没有额外打开 MTP 投机解码，再考虑换其他量化。

## 二、怎么起服务

脚本会**自动拉起**服务，一般不用手动起。手动起的命令（想要常驻/调试时用）：

```bash
cd "E:\anima lora训练炉\tools\llama"
./llama-server.exe \
  -m Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf \
  --mmproj mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf \
  -ngl 99 --host 127.0.0.1 --port 8912 --jinja --reasoning off
```

- `-ngl 99`：全部层 offload 到 Vulkan 设备（Intel iGPU/Arc，自动枚举）。
- `--reasoning off`：关掉 Qwen3.5 系的思考段，150 个 token 全部留给 caption 本体
  （旧写法 `--chat-template-kwargs '{"enable_thinking": false}'` 在 b12627 上已弃用）。
- 确认 Vulkan 生效：看启动日志里的设备名与 `offloaded XX/XX layers to GPU`，
  日志里应出现 `ggml_vulkan` / 显卡名（如 Intel(R) Arc ...）字样。
- 服务就绪判据：`GET http://127.0.0.1:8912/health` 返回 200 `{"status":"ok"}`。

## 三、怎么打标

在项目根目录（`E:\anima lora训练炉`）下：

```bash
# 正式数据集：caption 写在图片旁边（kohya 标准用法）
PYTHONUTF8=1 python tools/caption_images.py \
  --image_dir datasets/mydataset/10_mychar --trigger 你的触发词

# 测试：写进临时目录，不动原图目录
PYTHONUTF8=1 python tools/caption_images.py \
  --image_dir datasets/smoke/10_smoke --trigger 测试角色 \
  --out .collab/tmp/caption_test
```

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--image_dir` | `datasets/mydataset/10_mychar` | 图片目录（png/jpg/jpeg/webp/bmp） |
| `--out` | 同图片目录 | caption 输出目录 |
| `--trigger` | 空 | 触发词，插到每条 caption 句首 |
| `--overwrite` | 关 | 覆盖已有 .txt；默认跳过（断点续跑） |
| `--port` | 8912 | llama-server 端口 |
| `--max-tokens` | 150 | 每张图最多生成的 token 数 |

打标指令（脚本内置）：一到两句简体中文自然语言，第一句以触发词开头，先写固定特征
（发色/瞳色/服装），再写画面内容（动作/场景/表情/构图/光线）；不要标签列表，不要
markdown。模型若没把触发词放句首，脚本会兜底手动插到句首。贪心解码
（temperature=0），结果可复现。

运行行为：
- 启动时探测 `127.0.0.1:<port>`；不在线就自动 `spawn` llama-server 并等 `/health`
  就绪，**脚本退出时按 PID 关闭自己拉起的 server**（外部手动起的 server 不动）。
- PID 会写入 `.collab/tmp/llama_server_<port>.pid`；服务日志在
  `.collab/tmp/llama_server_<port>.log`。
- 逐图 try/except，单图失败不影响后续；结束打印 成功/失败/平均耗时 统计。
- 退出码：0 全部成功；1 有失败；2 参数/目录问题；3 服务起不来。

## 三-B、英文 tag 走包内 WD14（WebUI「英文 tag（SDXL）」）

WebUI 的英文风格不再让 Qwen 现编标签，直接调 `tools/wd14_caption.py`：

- 模型：`models/tagger/wd-swinv2-v3/`（SmilingWolf **wd-swinv2-tagger-v3**，`model.onnx` 467MB + `selected_tags.csv`），随包分发
- 推理：onnxruntime **CPU**（venv 内已有，无需 llama-server / Vulkan）
- 阈值默认 0.35（WebUI「WD14 标签阈值」可调 0.05–0.95）；rating 标签（general/sensitive/questionable/explicit）不写入；触发词作为第一个 tag
- 速度：单图约 0.7–0.8s（91 张约 70s），CPU 占用高但和训练共用 GPU 无冲突（训练中仍按 GPU 互斥规则禁止打标）

命令行等价用法：

```bash
PYTHONUTF8=1 venv\Scripts\python.exe tools/wd14_caption.py \
  --image-dir "C:\lora训练炉\月狐娘数据集" --trigger tsukifox --out .collab\tmp\wd14_test
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--image-dir` | `datasets/mydataset/10_mychar_sdxl` | 图片目录（递归不含子目录） |
| `--out-dir` | 同图片目录 | caption 输出目录 |
| `--trigger` | 空 | 触发词，作为第一个 tag（不给则不加） |
| `--threshold` | 0.35 | 置信度阈值，越高标签越少 |
| `--model-dir` | `models/tagger/wd-swinv2-v3` | 模型目录（model.onnx + selected_tags.csv） |
| `--overwrite` | 关 | 覆盖已有 .txt；默认跳过（断点续跑） |

输出行格式与 `caption_images.py` 对齐（`[plan]` / `[N/M] 完成` / `[stats]`），WebUI 进度条可直接解析。

## 四、常见问题

1. **下载中断 `curl (56) schannel: server closed abruptly`**
   HF CDN 常见行为，重跑同一条 curl 命令（带 `-C -`）即可断点续传；用文件字节数
   判断是否下完整，不要只看命令退出码（重定向到 tail 等管道会掩盖 curl 的退出码）。
2. **图片请求崩溃 / 疑似 MTP 崩溃**
   确认用的是 dense 非 MTP 变体（本目录的 Q4_K_M 即是）；llama.cpp #23233 报告
   Vulkan 下 MoE/MTP 图片处理会崩。
3. **caption 里混入 `<think>` 段**
   服务必须带 `--chat-template-kwargs '{"enable_thinking": false}'`（脚本自动带的
   就是这个）；脚本也会兜底剥离 `<think>...</think>`。
4. **确认 Vulkan/GPU 后端是否生效**
   看 `.collab/tmp/llama_server_<port>.log`：启动横幅应包含 `Vulkan` 与显卡名，
   并有 `offloaded ... layers to GPU`；没有就查显卡驱动 / `vulkaninfo`。
5. **端口被占用**
   `--port` 换一个；或先看 `.collab/tmp/llama_server_8912.pid` 里有没有残留 PID，
   `taskkill /PID <pid> /F` 清掉。
6. **速度慢**
   iGPU（共享显存）上 4B Q4_K_M 单图含视觉编码约几秒到几十秒属正常；首次请求还要
   额外做一次 mmproj 加载，会更慢一点。
7. **Windows 控制台中文报 UnicodeEncodeError**
   必须 `PYTHONUTF8=1` 运行，且不要加 `-I`/`-E`（会吞掉该环境变量）。脚本自己也
   会把 stdout/stderr 强制切到 UTF-8 兜底。

## 五、与训练环境的边界

- 本工具不进任何 venv、不 import torch/transformers、不写 `library/`、不碰
  `caption_venv/`（那是上一代 XPU+transformers 路线的遗留，已废弃不用但保留）。
- llama.cpp 解压物、gguf、mmproj 都放 `tools/llama/`，训练数据集与训练配置零接触。

## 六、--style 与注意事项（2026-11-22）

- **同一图片目录只有一份 .txt**：同一批图如果既要训 Anima 又要训 SDXL，
  建议建两个数据集目录分别打标（如 `10_mychar_anima` / `10_mychar_sdxl`），
  不要用 `--overwrite` 来回覆盖。
- **llama-server 偶发加载挂死**：极少数情况下服务卡在显存规划阶段
  （/health 一直 503 直到超时）。2026-11-22 实测重跑一次即恢复（间歇性，
  疑似 Vulkan 设备瞬时状态）；连续挂死就重启机器再试，与脚本参数无关。
- sdxl 风格输出经过标签规范化（中文标点转英文逗号、去句读、触发词兜底
  插入第一个 tag），2026-11-22 冒烟实测 2/2 通过（17.5s/图）。
