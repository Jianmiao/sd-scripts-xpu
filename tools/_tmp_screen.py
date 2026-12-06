# -*- coding: utf-8 -*-
import json, os
from PIL import Image

h = r"E:\GPT-Image-2生图工具\.gptimage2\history.json"
gal = r"E:\GPT-Image-2生图工具\.gptimage2\gallery"
d = json.load(open(h, encoding="utf-8"))
items = d["items"]

STRONG = ["墨中梦", "mzm", "白发", "银白", "蓝瞳", "X发夹", "X发卡", "十字发卡"]
WEAK = ["光环"]

strong, weak_only, other = [], [], []
for it in items:
    p = it.get("prompt", "") or ""
    imgs = [im["url"].split("/")[-1] for im in it.get("images", [])]
    if any(k in p for k in STRONG):
        strong.append((it["id"], imgs, p[:60].replace("\n", " ")))
    elif any(k in p for k in WEAK):
        weak_only.append((it["id"], imgs))
    else:
        other.append(it["id"])

print("强身份相关:", len(strong))
print("仅弱词(光环)命中:", len(weak_only))
print("其余:", len(other))

# 读强相关图片尺寸
print("\n=== 强相关条目尺寸 ===")
for id_, imgs, _ in strong:
    for im in imgs:
        fp = os.path.join(gal, im)
        if os.path.exists(fp):
            try:
                w, hgt = Image.open(fp).size
                print(f"{id_}  {w}x{hgt}  {im}")
            except Exception as e:
                print(id_, "读图失败", e)
