# -*- coding: utf-8 -*-
"""存档筛查骨架：低清/已纳入旧图/denoise 成对自动标注，输出 CSV。"""
import os, glob, re, csv, json
from PIL import Image

ROOT = r"E:\GPT生图存档"
EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
TH = 1536 * 1536
pref = set(json.load(open(r"E:\anima lora训练炉\.collab\tmp\existing_prefixes.json")))

files = [f for f in glob.glob(ROOT + "/**/*", recursive=True) if f.lower().endswith(EXTS)]
rows = []
for f in sorted(files):
    b = os.path.basename(f)
    im = Image.open(f); w, h = im.size
    area = w * h
    in_zkz = os.sep + "1_zkz" + os.sep in f
    m = re.search(r"img_([0-9a-f]{32})", b)
    hit = m.group(1) in pref if m else False
    den = "_denoise" in b
    # 成对：去掉 _denoise 后与 -1.png 同名
    base_den = b.replace("_denoise", "")
    paired = any(os.path.exists(os.path.join(os.path.dirname(f), x))
                 for x in [base_den]) if den else False
    if area < TH:
        tier = "剔除-低清"
    elif hit:
        tier = "已在训练集"
    else:
        tier = "待核"
    rows.append({"tier": tier, "dir": "1_zkz" if in_zkz else "root",
                  "file": b, "w": w, "h": h, "area_mp": round(area / 1e6, 2),
                  "denoise": "是" if den else "", "path": f})

out = r"E:\墨中梦数据集\GPT存档_筛查骨架.csv"
with open(out, "w", encoding="utf-8-sig", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=["tier", "dir", "file", "w", "h", "area_mp", "denoise", "path"])
    w.writeheader(); w.writerows(rows)

from collections import Counter
print("总数", len(rows))
print(Counter(r["tier"] for r in rows))
print(Counter((r["dir"], r["tier"]) for r in rows))
print("输出", out)
