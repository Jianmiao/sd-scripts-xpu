# -*- coding: utf-8 -*-
"""
tools/caption_images.py —— 批量打标工具（llama.cpp Vulkan 后端，纯 Python 标准库）

用途:
    用本地多模态模型 Qwen3.5-4B-Uncensored（GGUF 量化版）给动漫图片批量生成
    「中文自然语言 caption」，写成 kohya 格式的同名 .txt（UTF-8）。
    推理走 llama.cpp 官方 Windows Vulkan 预编译包（零编译、零 venv、零 torch、
    零 transformers），与训练环境彻底解耦：只需要系统 Python 3.x 标准库。

用法示例（在项目根目录 E:\\anima lora训练炉 下，Git Bash）:
    # 1) 冒烟测试：把 caption 写到临时目录，不动原图目录
    PYTHONUTF8=1 python tools/caption_images.py \\
        --image_dir datasets/smoke/10_smoke --trigger 测试角色 \\
        --out .collab/tmp/caption_test

    # 2) 给正式数据集打标（kohya 惯例：caption 写在图片旁边的同名 .txt）
    PYTHONUTF8=1 python tools/caption_images.py \\
        --image_dir datasets/mydataset/10_mychar --trigger 你的角色触发词

    # 3) 断点续跑：默认跳过已存在 .txt；想全部重打加 --overwrite
    PYTHONUTF8=1 python tools/caption_images.py \\
        --image_dir datasets/mydataset/10_mychar --trigger 你的角色触发词 --overwrite

    # 4) 给 SDXL 数据集打标（英文 booru tag 风格；CLIP 编码器的标准姿势）
    PYTHONUTF8=1 python tools/caption_images.py \\
        --image_dir datasets/mydataset/10_mychar --trigger 你的角色触发词 --style sdxl

参数:
    --image_dir  图片目录（默认 datasets/mydataset/10_mychar）
    --out        caption 输出目录（默认同图片目录，kohya 标准用法；测试时可用
                 临时目录隔离）
    --trigger    触发词，插到每条 caption 句首（例如角色名）
    --style      caption 风格：anima=中文自然语言（默认）；sdxl=英文 booru tag
    --overwrite  覆盖已存在的 .txt（默认跳过，支持断点续跑）
    --port       llama-server 端口（默认 8912）
    --max-tokens 每张图最多生成的 token 数（默认 150）

首跑说明:
    1) 首次运行前需把文件放齐（详见 tools/README-打标.md）：
       - tools/llama/llama-server.exe 等（llama.cpp 官方 win-vulkan-x64 预编译包解压）
       - tools/llama/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf
         （主模型，约 2.5GB）
       - tools/llama/mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf
         （视觉投影器，约 644MB，必须与主模型配套）
       三者也可用 --model / --mmproj / --server 指定其他路径。
    2) 启动时脚本会先探测 127.0.0.1:<port> 是否已有 llama-server 在线：
       在线则直接复用；不在线则自动拉起 llama-server（-ngl 99 全层进 Vulkan/GPU），
       等它就绪后开始打标。脚本退出时只关闭「自己拉起的」server（按 PID 终止），
       外部手动启动的 server 一律不动。PID 同时写入 .collab/tmp/llama_server_<port>.pid，
       脚本被强杀后可按该 PID 手动清理。
    3) Windows 控制台请带 PYTHONUTF8=1 运行（不要加 -I/-E，会吞掉该环境变量）。
    4) 服务日志在 .collab/tmp/llama_server_<port>.log，其中含 Vulkan 设备与
       offload 层数信息，可用于确认 GPU 后端生效。
    5) iGPU 上 4B Q4_K_M 单图大约 5-30 秒（含图片编码），脚本会打印
       「第几张/共几张」进度与单图耗时统计。
"""

import argparse
import base64
import collections
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Windows 控制台默认 GBK，强制切 UTF-8，避免打印中文时 UnicodeEncodeError
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent  # 项目根（tools/ 的上一级）
LLAMA_DIR = SCRIPT_DIR / "llama"

# 打标主模型：hrm-labs/Qwen3.5-4B-Uncensored（HauhauCS Aggressive 的去审查微调）
# 原生多模态，必须配套 mmproj 视觉编码器；两者都放在 tools/llama/ 下。
DEFAULT_MODEL_NAME = "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
DEFAULT_MMPROJ_NAME = "mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf"

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}


def build_instruction(trigger: str, style: str = "anima") -> str:
    """构造打标指令。anima=中文自然语言；sdxl=英文 booru tag（逗号分隔小写）。"""
    if style == "sdxl":
        trig = f"第一个标签必须是「{trigger}」。" if trigger else ""
        return (
            "请看图后输出英文 booru 风格标签（danbooru tag 风格）："
            "全部为小写英文短语，用英文逗号+空格分隔，不要写成句子。" + trig +
            "标签顺序：人数（1girl/1boy 等）、发色发型、瞳色、服装、"
            "动作姿势、场景背景、光线氛围。"
            "只输出标签本身：不要编号、不要 markdown、不要解释、不要句号。"
        )
    if trigger:
        base = (
            f"请看图后用一到两句简体中文自然语言描述这张图片。"
            f"第一句必须以「{trigger}」开头。"
            f"先写人物的固定特征（发色、瞳色、服装），"
            f"再写画面内容（动作、场景、表情、构图、光线）。"
        )
    else:
        base = (
            f"请看图后用一到两句简体中文自然语言描述这张图片。"
            f"先写人物的固定特征（发色、瞳色、服装），"
            f"再写画面内容（动作、场景、表情、构图、光线）。"
        )
    base += (
        "只输出描述文字本身：不要输出标签列表，不要使用 markdown，"
        "不要任何解释、引号或前缀。"
    )
    return base


def clean_caption(text: str) -> str:
    """清理模型输出：去掉思考段/markdown 痕迹，压成单行（kohya 惯例一行一条）。"""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("<think>", "")
    for ch in ("*", "`", "#", "\""):
        text = text.replace(ch, "")
    text = " ".join(seg.strip() for seg in text.splitlines() if seg.strip())
    return text.strip()


def ensure_trigger_prefix(text: str, trigger: str, style: str = "anima") -> str:
    """触发词兜底：模型没按要求开头时手动插入。anima 用中文逗号，sdxl 用英文逗号。"""
    sep = "，" if style == "anima" else ", "
    if trigger and not text.lower().startswith(trigger.lower()):
        text = f"{trigger}{sep}{text}" if text else trigger
    return text


def normalize_tags(text: str) -> str:
    """sdxl 标签规范化：中文标点转英文逗号、去句读、合并空白、丢空标签。"""
    for ch in ("。", "！", "？", "；", "、"):
        text = text.replace(ch, ",")
    tags = [t.strip().strip(".").strip() for t in text.split(",")]
    tags = [t for t in tags if t]
    return ", ".join(tags)


_EYE_OTHER = {
    "white eyes", "red eyes", "green eyes", "brown eyes", "yellow eyes",
    "purple eyes", "black eyes", "grey eyes", "gray eyes", "heterochromia",
}


def hard_flaws(text: str, style: str, trigger: str) -> list:
    """返回硬伤列表（空=通过自检）。只拦严重问题：空标/非ASCII/首标签错/
    崩溃循环/矛盾瞳色；口水词、同义堆叠等宽松问题留给后续清单人工复核。"""
    flaws = []
    raw = (text or "").strip()
    if not raw:
        return ["空标注"]
    if re.search(r"[^\x00-\x7f]", raw):
        flaws.append("非ASCII残留")
    tags = [re.sub(r"\s+", " ", x.strip().lower()) for x in raw.split(",") if x.strip()]
    if len(tags) < 2:
        flaws.append("标签过少")
    if trigger and tags and tags[0] != trigger.lower():
        flaws.append("首标签非触发词")
    if tags:
        cnt = collections.Counter(tags)
        if cnt.most_common(1)[0][1] / len(tags) >= 0.5:
            flaws.append("崩溃循环")
    if style == "sdxl":
        colors = [t for t in tags if t in _EYE_OTHER]
        if "blue eyes" in tags and any(c != "blue eyes" for c in colors):
            flaws.append("矛盾瞳色:" + "/".join(sorted(set(colors))))
    return flaws


def resolve_path(p: str) -> Path:
    """相对路径先按当前目录解释，不存在再按项目根解释。"""
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    alt = ROOT / path
    if alt.exists():
        return alt
    return path


def probe_health(port: int):
    """探测 /health。返回 200（就绪）/ 503（加载中）/ None（服务不在线）。"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def http_post_json(url: str, payload: dict, timeout: float):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def find_server_exe(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            print(f"[error] --server 指定的 llama-server 不存在: {p}", file=sys.stderr)
            sys.exit(2)
        return p
    cand = LLAMA_DIR / "llama-server.exe"
    if cand.is_file():
        return cand
    # 兜底：在 tools/llama 下递归找一层
    if LLAMA_DIR.is_dir():
        for p in LLAMA_DIR.rglob("llama-server.exe"):
            return p
    print(f"[error] 找不到 llama-server.exe（默认找 {cand}），"
          "请先按 tools/README-打标.md 放置 llama.cpp Vulkan 包，或用 --server 指定。",
          file=sys.stderr)
    sys.exit(2)


def find_model(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            print(f"[error] --model 指定的 gguf 不存在: {p}", file=sys.stderr)
            sys.exit(2)
        return p
    cand = LLAMA_DIR / DEFAULT_MODEL_NAME
    if cand.is_file():
        return cand
    print(f"[error] 找不到主模型 gguf（默认找 {cand}），"
          "请先下载（见 tools/README-打标.md）或用 --model 指定。", file=sys.stderr)
    sys.exit(2)


def find_mmproj(explicit: str | None):
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            print(f"[error] --mmproj 指定的文件不存在: {p}", file=sys.stderr)
            sys.exit(2)
        return p
    cand = LLAMA_DIR / DEFAULT_MMPROJ_NAME
    if cand.is_file():
        return cand
    print(f"[error] 找不到视觉投影器 mmproj（默认找 {cand}），"
          "图片打标必须配套下载；或用 --mmproj 指定。", file=sys.stderr)
    sys.exit(2)


def spawn_server(server: Path, model: Path, mmproj, port: int, log_path: Path):
    """拉起 llama-server，返回 (Popen, 日志文件句柄)。"""
    cmd = [
        str(server),
        "-m", str(model),
        "-ngl", "99",
        "--host", "127.0.0.1",
        "--port", str(port),
        # Qwen3.5 系模板支持 enable_thinking 开关；关掉思考段，token 全留给 caption
        # 关掉 Qwen3.5 系的思考段（官方推荐语法，替代弃用的 enable_thinking kwarg），
        # token 全留给 caption；旧语法 --chat-template-kwargs 会打 deprecation 警告
        "--reasoning", "off",
        "--jinja",
        # 提高日志级别，让 Vulkan 设备横幅与逐层 offload 记录进日志（便于自查 GPU 生效）
        "-lv", "6",
    ]
    if mmproj is not None:
        cmd += ["--mmproj", str(mmproj)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "ab")
    print(f"[server] 启动 llama-server（PID 写入 {log_path} 同目录 pid 文件）", flush=True)
    print(f"[server] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    pid_file = ROOT / ".collab" / "tmp" / f"llama_server_{port}.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    print(f"[server] PID {proc.pid}（已写入 {pid_file}）", flush=True)
    return proc, log_f, pid_file


def kill_server(proc: subprocess.Popen, log_f, pid_file: Path):
    """按 PID 关闭自己拉起的 server（正常 terminate，10s 不退再 kill）。"""
    if proc.poll() is None:
        print(f"[server] 按 PID {proc.pid} 关闭 llama-server ...", flush=True)
        try:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        except Exception as e:
            print(f"[warn] 关闭 llama-server 异常（{e}）；"
                  f"可手动 taskkill /PID {proc.pid} /F", file=sys.stderr)
        print(f"[server] llama-server 已退出（exit={proc.poll()}）", flush=True)
    if log_f:
        log_f.close()
    try:
        pid_file.unlink(missing_ok=True)
    except Exception:
        pass


def wait_ready(port: int, proc, log_path: Path, timeout_s: float) -> bool:
    """轮询 /health 直到就绪；server 进程死亡时打印日志尾部并返回 False。"""
    t0 = time.time()
    last_report = 0.0
    while True:
        status = probe_health(port)
        if status == 200:
            print(f"[server] /health 就绪（等待 {time.time() - t0:.1f}s）", flush=True)
            return True
        if proc is not None and proc.poll() is not None:
            print(f"[error] llama-server 进程已退出（exit={proc.returncode}），"
                  f"日志尾部见下：", file=sys.stderr)
            _print_log_tail(log_path)
            return False
        elapsed = time.time() - t0
        if elapsed > timeout_s:
            print(f"[error] 等待 /health 就绪超时（{timeout_s:.0f}s，最后状态 {status}），"
                  f"日志: {log_path}", file=sys.stderr)
            return False
        if elapsed - last_report >= 10:
            last_report = elapsed
            print(f"[server] 等待模型加载/服务就绪 ...（{elapsed:.0f}s，health={status}）",
                  flush=True)
        time.sleep(1)


def _print_log_tail(log_path: Path, n_lines: int = 25):
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-n_lines:]:
            print(f"    {line}", flush=True)
    except Exception as e:
        print(f"    （读取日志失败: {e}）", flush=True)


def caption_one(base_url: str, image_path: Path, instruction: str,
                max_tokens: int, timeout: float = 600.0) -> str:
    """对单张图生成 caption：base64 编码 → /v1/chat/completions → 清理文本。"""
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    mime = MIME.get(image_path.suffix.lower(), "image/png")
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": instruction},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,  # 贪心解码，结果可复现
    }
    data = http_post_json(f"{base_url}/v1/chat/completions", payload, timeout)
    text = data["choices"][0]["message"]["content"] or ""
    return clean_caption(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 llama.cpp Vulkan 后端跑本地多模态模型，给动漫图批量生成"
                    "中文自然语言 caption（kohya 同名 .txt）。纯标准库，零 venv。"
    )
    parser.add_argument("--image_dir", default="datasets/mydataset/10_mychar",
                        help="图片目录（默认 datasets/mydataset/10_mychar）")
    parser.add_argument("--out", default=None,
                        help="caption 输出目录（默认同图片目录；测试时可指向临时目录）")
    parser.add_argument("--trigger", default="",
                        help="角色触发词，插到每条 caption 句首")
    parser.add_argument("--style", choices=("anima", "sdxl"), default="anima",
                        help="caption 风格：anima=中文自然语言（默认）；sdxl=英文 booru tag")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的 .txt（默认跳过，支持断点续跑）")
    parser.add_argument("--port", type=int, default=8912,
                        help="llama-server 端口（默认 8912）")
    parser.add_argument("--max-tokens", type=int, default=150,
                        help="每张图最多生成的 token 数（默认 150）")
    parser.add_argument("--max-retry", type=int, default=1,
                        help="自检发现硬伤时当场重试次数（默认 1；0=不重试）")
    parser.add_argument("--server", default=None,
                        help="llama-server.exe 路径（默认 tools/llama/llama-server.exe）")
    parser.add_argument("--model", default=None,
                        help=f"主模型 gguf 路径（默认 tools/llama/{DEFAULT_MODEL_NAME}）")
    parser.add_argument("--mmproj", default=None,
                        help=f"mmproj gguf 路径（默认 tools/llama/{DEFAULT_MMPROJ_NAME}）")
    parser.add_argument("--wait-timeout", type=float, default=600.0,
                        help="等待 llama-server 就绪的最长秒数（默认 600）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_dir = resolve_path(args.image_dir)
    if not image_dir.is_dir():
        print(f"[error] 图片目录不存在: {image_dir}", file=sys.stderr, flush=True)
        return 2

    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print(f"[error] 目录里没有图片（支持 {sorted(IMAGE_EXTS)}）: {image_dir}",
              file=sys.stderr, flush=True)
        return 2

    # 断点续跑：目标 .txt 已存在且未指定 --overwrite 时跳过
    todo = []
    skipped = 0
    for img in images:
        target = (out_dir / (img.stem + ".txt")) if out_dir else (img.parent / (img.stem + ".txt"))
        if target.exists() and not args.overwrite:
            skipped += 1
        else:
            todo.append(img)
    print(f"[plan] 共 {len(images)} 张图：待生成 {len(todo)} 张，跳过 {skipped} 张（已有 .txt）",
          flush=True)
    if not todo:
        print("[done] 无需生成（全部已存在）。要强制重打请加 --overwrite", flush=True)
        return 0

    # llama-server：在线则复用；不在线则自动拉起，退出时按 PID 关闭
    base_url = f"http://127.0.0.1:{args.port}"
    server_exe = find_server_exe(args.server)
    model_path = find_model(args.model)
    mmproj_path = find_mmproj(args.mmproj)
    log_path = ROOT / ".collab" / "tmp" / f"llama_server_{args.port}.log"

    proc = None
    log_f = None
    pid_file = None
    if probe_health(args.port) is not None:
        print(f"[server] 检测到 127.0.0.1:{args.port} 已有 llama-server 在线，直接复用"
              "（退出时不会关闭它）", flush=True)
        if probe_health(args.port) != 200:
            ok = wait_ready(args.port, None, log_path, args.wait_timeout)
            if not ok:
                return 3
    else:
        proc, log_f, pid_file = spawn_server(
            server_exe, model_path, mmproj_path, args.port, log_path)
        if not wait_ready(args.port, proc, log_path, args.wait_timeout):
            kill_server(proc, log_f, pid_file)
            return 3

    instruction = build_instruction(args.trigger, args.style)
    success, failures = 0, []
    per_image_times = []
    t_start = time.time()
    exit_code = 0
    try:
        for idx, img in enumerate(todo, 1):
            t0 = time.time()
            print(f"[{idx}/{len(todo)}] {img.name} ...", flush=True)
            try:
                target = (out_dir / (img.stem + ".txt")) if out_dir else \
                         (img.parent / (img.stem + ".txt"))
                text, flaws = "", []
                for attempt in range(args.max_retry + 1):
                    raw = caption_one(base_url, img, instruction, args.max_tokens)
                    if args.style == "sdxl":
                        raw = normalize_tags(raw)
                    raw = ensure_trigger_prefix(raw, args.trigger, args.style)
                    flaws = hard_flaws(raw, args.style, args.trigger)
                    text = raw
                    if not flaws:
                        break
                    if attempt < args.max_retry:
                        print(f"[{idx}/{len(todo)}] 自检未过（{'; '.join(flaws)}），"
                              f"重试 {attempt + 1}/{args.max_retry}", flush=True)
                target.write_text(text, encoding="utf-8")
                elapsed = time.time() - t0
                per_image_times.append(elapsed)
                if flaws:
                    failures.append((img.name, "自检硬伤: " + "; ".join(flaws)))
                    print(f"[{idx}/{len(todo)}] 自检仍未过 {img.name}: "
                          f"{'; '.join(flaws)}（已写盘待人工复核）",
                          file=sys.stderr, flush=True)
                else:
                    success += 1
                print(f"[{idx}/{len(todo)}] 完成 {img.name} -> {target.name} "
                      f"({elapsed:.1f}s): {text[:60]}{'...' if len(text) > 60 else ''}",
                      flush=True)
            except Exception:
                import traceback
                failures.append((img.name, traceback.format_exc(limit=3)))
                print(f"[{idx}/{len(todo)}] 失败 {img.name}（已记录，继续下一张）:",
                      file=sys.stderr, flush=True)
                print(traceback.format_exc(limit=3), file=sys.stderr, flush=True)
    finally:
        total_time = time.time() - t_start
        print("=" * 60, flush=True)
        stats = f"[stats] 成功 {success} / 失败 {len(failures)} / 总耗时 {total_time:.1f}s"
        if per_image_times:
            avg = sum(per_image_times) / len(per_image_times)
            stats += (f"（平均 {avg:.1f}s/图，最快 {min(per_image_times):.1f}s，"
                      f"最慢 {max(per_image_times):.1f}s）")
        print(stats, flush=True)
        if failures:
            print("[stats] 失败清单：", flush=True)
            for name, err in failures:
                print(f"  - {name}: {err.strip().splitlines()[-1]}", flush=True)
            exit_code = 1
        # 只关闭自己拉起的 server；外部 server 一律不动
        if proc is not None:
            kill_server(proc, log_f, pid_file)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
