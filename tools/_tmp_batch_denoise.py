# -*- coding: utf-8 -*-
"""批量对合格候选跑 denoise.py 默认 v3_60_l0 方案，模型加载一次。"""
import csv, os, sys, time
from pathlib import Path

DENOISE_DIR = r"F:\gpt-anime-denoise"
sys.path.insert(0, DENOISE_DIR)
import denoise as dn  # noqa: E402

GAL = r"E:\GPT-Image-2生图工具\.gptimage2\gallery"
JUDGE = r"E:\墨中梦数据集\GPT生图_三档判定清单.csv"
OUT = r"E:\墨中梦数据集\GPT换装_去噪"
METHOD = "v3_60_l0"

rows = list(csv.DictReader(open(JUDGE, encoding="utf-8-sig")))
qual = [r for r in rows if r["档位"] == "合格"]
os.makedirs(OUT, exist_ok=True)

device = dn.select_device("auto")
print(f"device: {device} · {dn.device_name(device)}", flush=True)
models = {"v3": dn.load_model("v3", Path(os.path.expanduser("~/.cache/gpt-anime-denoise")), device)}

done, skip, fail = 0, 0, []
for r in qual:
    src_fp = os.path.join(GAL, r["图片"])
    stem = os.path.splitext(r["图片"])[0]
    out_fp = os.path.join(OUT, f"{stem}_{METHOD}.png")
    if os.path.exists(out_fp):
        skip += 1
        continue
    if not os.path.exists(src_fp):
        fail.append((r["id"], "源图缺失"))
        continue
    try:
        src, alpha, icc = dn.open_image(src_fp)
        res = dn.run(src, [METHOD], models, device, dn.L0, 1.0)
        dn.save_png(res[METHOD], out_fp, alpha, icc)
        done += 1
        print(f"[{done+skip}/{len(qual)}] {r['id']} -> {os.path.basename(out_fp)}", flush=True)
    except Exception as e:
        fail.append((r["id"], str(e)))
        print(f"!! 失败 {r['id']}: {e}", flush=True)

print(f"\n完成: 新跑 {done}, 跳过已有 {skip}, 失败 {len(fail)}")
for f in fail:
    print("  FAIL", f)
