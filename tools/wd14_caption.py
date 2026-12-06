# -*- coding: utf-8 -*-
"""
wd14_caption.py —— 训练炉 WD14（wd-swinv2-tagger-v3, ONNX）批量 booru tag 打标

接入说明：
  - WebUI「打标」标签页的「英文 tag（SDXL）」风格走本脚本（server.js 调起）；
    中文自然语言（Anima）仍走 tools/caption_images.py + llama.cpp。
  - 模型随训练炉分发：<训练炉根>/models/tagger/wd-swinv2-v3/（model.onnx + selected_tags.csv）
  - 推理走 onnxruntime CPU，单图亚秒级；venv 内的 onnxruntime/cv2/numpy 即可
  - 阈值默认 0.35（--threshold 可调）；rating 标签（general/sensitive/...）不写入 caption
  - 输出：英文 booru tag，逗号+空格分隔，小写；触发词作为第一个 tag（给了才加）
  - 已有 .txt 默认跳过（断点续跑），--overwrite 覆盖
  - 进度/统计输出格式与 caption_images.py 对齐，供 WebUI 进度条解析

用法（项目根目录）:
    PYTHONUTF8=1 venv\\Scripts\\python.exe tools/wd14_caption.py \\
        --image-dir "C:\\lora训练炉\\月狐娘数据集" --trigger tsukifox --threshold 0.35
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
import onnxruntime as ort

Image.MAX_IMAGE_PIXELS = None

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
# 模型随训练炉分发：<训练炉根>/models/tagger/wd-swinv2-v3（可用 --model-dir 覆盖）
DEFAULT_MODEL_DIR = ROOT / "models" / "tagger" / "wd-swinv2-v3"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def make_square(img, target_size):
    old = img.shape[:2]
    desired = max(max(old), target_size)
    dh, dw = desired - old[0], desired - old[1]
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    import cv2
    return cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=[255, 255, 255])


def smart_resize(img, size):
    import cv2
    if img.shape[0] > size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    elif img.shape[0] < size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img


class WD14Tagger:
    def __init__(self, model_dir: Path):
        model_path = model_dir / "model.onnx"
        tags_path = model_dir / "selected_tags.csv"
        if not model_path.exists() or not tags_path.exists():
            raise FileNotFoundError(f"WD14 模型文件缺失: {model_dir}")
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.label_name = self.session.get_outputs()[0].name
        _, self.height, _, _ = self.session.get_inputs()[0].shape

        self.names, self.categories = [], []
        with open(tags_path, encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                self.names.append(row["name"])
                self.categories.append(row["category"])
        # 前 4 个为 rating（general/sensitive/questionable/explicit）
        self.rating_idx = {i for i, c in enumerate(self.categories) if c == "9"}

    def interrogate(self, image: Image.Image):
        image = image.convert("RGBA")
        bg = Image.new("RGBA", image.size, "WHITE")
        bg.paste(image, mask=image)
        image = bg.convert("RGB")
        arr = np.asarray(image)[:, :, ::-1]  # RGB -> BGR
        arr = make_square(arr, self.height)
        arr = smart_resize(arr, self.height)
        arr = arr.astype(np.float32)
        arr = np.expand_dims(arr, 0)
        conf = self.session.run([self.label_name], {self.input_name: arr})[0][0]
        return conf

    def postprocess(self, conf, threshold: float, trigger: str):
        scored = []
        for i, name in enumerate(self.names):
            if i in self.rating_idx:
                continue
            c = float(conf[i])
            if c >= threshold:
                tag = name.replace("_", " ")
                scored.append((tag, c))
        scored.sort(key=lambda x: x[1], reverse=True)
        tags = list(dict.fromkeys(t for t, _ in scored))
        if trigger:
            tags = [trigger] + [t for t in tags if t != trigger]
        return tags


def resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() or path.exists() else ROOT / path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", default="datasets/mydataset/10_mychar_sdxl")
    ap.add_argument("--out-dir", default=None, help="默认同图片目录")
    ap.add_argument("--trigger", default="", help="触发词，作为第一个 tag（不给则不加）")
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    image_dir = resolve(args.image_dir)
    if not image_dir.is_dir():
        print(f"[error] 图片目录不存在: {image_dir}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else image_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in image_dir.iterdir()
                     if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        print("[error] 目录内没有图片", file=sys.stderr)
        return 2

    print(f"加载 WD14 模型: {args.model_dir}（阈值 {args.threshold}）", flush=True)
    tagger = WD14Tagger(Path(args.model_dir))
    print(f"模型输入尺寸 {tagger.height}，标签 {len(tagger.names)} 个", flush=True)

    # 断点续跑：目标 .txt 已存在且未指定 --overwrite 时跳过（与 caption_images.py 同语义）
    todo, skipped = [], 0
    for img_path in images:
        txt_path = out_dir / (img_path.stem + ".txt")
        if txt_path.exists() and not args.overwrite:
            skipped += 1
        else:
            todo.append(img_path)
    print(f"[plan] 共 {len(images)} 张图：待生成 {len(todo)} 张，跳过 {skipped} 张（已有 .txt）",
          flush=True)
    if not todo:
        print("[done] 无需生成（全部已存在）。要强制重打请加 --overwrite", flush=True)
        return 0

    done, failed, per_image = 0, [], []
    t_start = time.time()
    total = len(todo)
    for idx, img_path in enumerate(todo, 1):
        txt_path = out_dir / (img_path.stem + ".txt")
        print(f"[{idx}/{total}] {img_path.name} ...", flush=True)
        t0 = time.time()
        try:
            with Image.open(img_path) as image:
                conf = tagger.interrogate(image)
            tags = tagger.postprocess(conf, args.threshold, args.trigger)
            txt_path.write_text(", ".join(tags) + "\n", encoding="utf-8")
            elapsed = time.time() - t0
            per_image.append(elapsed)
            done += 1
            print(f"[{idx}/{total}] 完成 {img_path.name} -> {txt_path.name} "
                  f"({elapsed:.2f}s, {len(tags)} tags): {', '.join(tags[:12])}", flush=True)
        except Exception as e:
            failed.append((img_path.name, str(e)))
            print(f"[{idx}/{total}] 失败 {img_path.name}: {e}",
                  file=sys.stderr, flush=True)

    total_time = time.time() - t_start
    print("=" * 60, flush=True)
    stats = (f"[stats] 成功 {done} / 失败 {len(failed)} / 跳过 {skipped} / "
             f"总耗时 {total_time:.1f}s")
    if per_image:
        stats += (f"（平均 {sum(per_image) / len(per_image):.2f}s/图，"
                  f"最快 {min(per_image):.2f}s，最慢 {max(per_image):.2f}s）")
    print(stats, flush=True)
    for name, err in failed:
        print(f"  失败: {name} ({err})", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
