# -*- coding: utf-8 -*-
import json, os, csv
from PIL import Image

h = r"E:\GPT-Image-2生图工具\.gptimage2\history.json"
gal = r"E:\GPT-Image-2生图工具\.gptimage2\gallery"
out = r"E:\墨中梦数据集\GPT生图_79条分类清单.csv"
d = json.load(open(h, encoding="utf-8"))
items = d["items"]

STRONG = ["墨中梦", "mzm", "白发", "银白", "蓝瞳", "X发夹", "X发卡", "十字发卡"]
OUTFIT = [
    ("女仆", ["女仆", "maid", "围裙", "女仆装"]),
    ("泳装", ["泳装", "比基尼", "bikini", "泳衣", "贝壳"]),
    ("裙装", ["连衣裙", "百褶裙", "短裙", "吊带裙", "长裙", "lo裙", "洛丽塔"]),
    ("制服校服", ["制服", "校服", "水手服", "西装"]),
    ("婚纱", ["婚纱", "花嫁", "头纱"]),
    ("和服浴衣", ["和服", "浴衣", "振袖"]),
    ("毛衣针织", ["毛衣", "针织", "开衫", "卫衣"]),
    ("睡衣居家", ["睡衣", "睡裙", "居家", "吊带"]),
    ("运动", ["运动", "网球", "运动服", "跑步"]),
    ("风衣大衣", ["风衣", "大衣", "斗篷", "披风", "外套"]),
]

rows = []
for it in items:
    p = it.get("prompt", "") or ""
    if not any(k in p for k in STRONG):
        continue
    outfits = [name for name, kws in OUTFIT if any(k in p for k in kws)]
    outfit = "/".join(outfits) if outfits else "未分类"
    for im in it.get("images", []):
        fn = im["url"].split("/")[-1]
        fp = os.path.join(gal, fn)
        size = ""
        if os.path.exists(fp):
            try:
                w, hgt = Image.open(fp).size
                size = f"{w}x{hgt}"
            except Exception:
                pass
        rows.append({"id": it["id"], "图片": fn, "尺寸": size,
                     "服装初判": outfit, "prompt摘要": p[:100].replace("\n", " ")})

with open(out, "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=["id", "图片", "尺寸", "服装初判", "prompt摘要"])
    w.writeheader()
    w.writerows(rows)

from collections import Counter
c = Counter(r["服装初判"] for r in rows)
print("图片条目:", len(rows))
for k, v in c.most_common():
    print(f"  {k}: {v}")
print("清单:", out)
