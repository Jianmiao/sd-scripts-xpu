# -*- coding: utf-8 -*-
import json, re, os

h = r"E:\GPT-Image-2生图工具\.gptimage2\history.json"
d = json.load(open(h, encoding="utf-8"))
items = d["items"]

# 墨中梦身份锚点关键词
IDENT = ["墨中梦", "mzm", "白发", "银白", "蓝瞳", "蓝色光环", "光环", "X发夹", "X发卡", "十字发卡"]
# 服装类型关键词
OUTFIT = {
    "基准套装": ["外套", "衬衫", "领带", "短裤", "挎包"],
    "女仆": ["女仆", "maid", "围裙"],
    "泳装": ["泳装", "比基尼", "bikini", "泳衣"],
    "裙装": ["连衣裙", "百褶裙", "短裙", "吊带裙", "长裙"],
    "制服": ["制服", "校服", "水手服", "校服"],
    "婚纱": ["婚纱", "花嫁", "头纱"],
    "和服": ["和服", "浴衣", "振袖"],
    "毛衣/针织": ["毛衣", "针织", "开衫"],
    "睡衣": ["睡衣", "睡裙", "居家"],
    "运动": ["运动", "网球", "泳", "运动服"],
    "风衣/大衣": ["风衣", "大衣", "斗篷", "披风"],
}

rows = []
for it in items:
    p = it.get("prompt", "") or ""
    ident = any(k in p for k in IDENT)
    outfits = [name for name, kws in OUTFIT.items() if any(k in p for k in kws)]
    imgs = [im["url"].split("/")[-1] for im in it.get("images", [])]
    rows.append((it["id"], ident, outfits, imgs, p[:50]))

print("总条目:", len(items))
print("含身份锚点条目:", sum(1 for r in rows if r[1]))
print("\n=== 非锚点条目(其他OC/无关) 数量 ===")
print(sum(1 for r in rows if not r[1]))

print("\n=== 锚点条目服装分布 ===")
from collections import Counter
c = Counter()
for r in rows:
    if r[1]:
        for o in r[2]:
            c[o] += 1
for k, v in c.most_common():
    print(f"  {k}: {v}")
