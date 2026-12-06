# -*- coding: utf-8 -*-
"""
fetch_wd14_model.py —— 拉取 WD14 tagger 模型到训练炉目录

用法（项目根目录）:
    venv\\Scripts\\python.exe tools/fetch_wd14_model.py
    venv\\Scripts\\python.exe tools/fetch_wd14_model.py --repo SmilingWolf/wd-swinv2-tagger-v3

默认下载到 models/tagger/wd-swinv2-v3/：
    model.onnx            (~400MB，wd-swinv2-tagger-v3)
    selected_tags.csv     (标签表)

模型体积超过 GitHub 单文件限制，所以仓库只带脚本，权重要在本地拉一次。
国内网络可先设置 HF_ENDPOINT=https://hf-mirror.com
"""
import argparse
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="SmilingWolf/wd-swinv2-tagger-v3")
    parser.add_argument(
        "--dest",
        default=str(Path(__file__).resolve().parent.parent / "models" / "tagger" / "wd-swinv2-v3"),
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("缺少 huggingface_hub，请先 pip install huggingface-hub", file=sys.stderr)
        return 1

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("model.onnx", "selected_tags.csv"):
        print(f"下载 {args.repo}/{filename} ...")
        path = hf_hub_download(repo_id=args.repo, filename=filename)
        shutil.copy(path, dest / filename)
        print(f"  -> {dest / filename}")
    print("完成。可直接运行 tools/wd14_caption.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
