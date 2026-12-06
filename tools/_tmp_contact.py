# -*- coding: utf-8 -*-
import os, csv, sys
from PIL import Image, ImageDraw

gal = r"E:\GPT-Image-2生图工具\.gptimage2\gallery"
sheet_dir = r"E:\anima lora训练炉\.collab\tmp"
os.makedirs(sheet_dir, exist_ok=True)

rows = list(csv.DictReader(open(r"E:\墨中梦数据集\GPT生图_79条分类清单.csv", encoding="utf-8-sig")))
group = sys.argv[1] if len(sys.argv) > 1 else "泳装"
items = [r for r in rows if group in r["服装初判"]]

cols = 4
thumb_w = 300
label_h = 26
pad = 8
thumbs = []
for r in items:
    fp = os.path.join(gal, r["图片"])
    if not os.path.exists(fp):
        continue
    im = Image.open(fp).convert("RGB")
    ratio = thumb_w / im.width
    thumb = im.resize((thumb_w, int(im.height * ratio)))
    thumbs.append((r["图片"], thumb))

rows_n = (len(thumbs) + cols - 1) // cols
cell_h = max(t.height for _, t in thumbs) + label_h
sheet_w = cols * (thumb_w + pad) + pad
sheet_h = rows_n * (cell_h + pad) + pad
sheet = Image.new("RGB", (sheet_w, sheet_h), (40, 40, 40))
draw = ImageDraw.Draw(sheet)

for i, (fn, t) in enumerate(thumbs):
    x = pad + (i % cols) * (thumb_w + pad)
    y = pad + (i // cols) * (cell_h + pad)
    sheet.paste(t, (x, y))
    draw.text((x + 2, y + t.height + 4), fn[:18], fill=(255, 255, 0))

out = os.path.join(sheet_dir, f"contact_{group}.png")
sheet.save(out)
print(f"组[{group}] {len(thumbs)} 张 -> {out}  尺寸 {sheet.size}")
