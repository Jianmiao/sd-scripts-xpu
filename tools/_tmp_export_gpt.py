# -*- coding: utf-8 -*-
import json, csv, os

h = r"E:\GPT-Image-2生图工具\.gptimage2\history.json"
out = r"E:\墨中梦数据集\GPT生图_换装候选清单.csv"
d = json.load(open(h, encoding="utf-8"))
items = d["items"]

IDENT = ["墨中梦", "mzm", "白发", "银白", "蓝瞳", "蓝色光环", "光环", "X发夹", "X发卡", "十字发卡"]
OUTFIT = {
    "基准套装": ["外套", "衬衫", "领带", "短裤", "挎包"],
    "女仆": ["女仆", "maid", "围裙"],
    "泳装": ["泳装", "比基尼", "bikini", "泳衣"],
    "裙装": ["连衣裙", "百褶裙", "短裙", "吊带裙", "长裙"],
    "制服": ["制服", "校服", "水手服"],
    "婚纱": ["婚纱", "花嫁", "头纱"],
    "和服": ["和服", "浴衣", "振袖"],
    "毛衣针织": ["毛衣", "针织", "开衫"],
    "睡衣居家": ["睡衣", "睡裙", "居家"],
    "运动": ["运动", "网球", "运动服"],
    "风衣大衣": ["风衣", "大衣", "斗篷", "披风"],
}

rows = []
for it in items:
    p = it.get("prompt", "") or ""
    if not any(k in p for k in IDENT):
        continue
    outfits = [name for name, kws in OUTFIT.items() if any(k in p for k in kws)]
    imgs = ";".join(im["url"].split("/")[-1] for im in it.get("images", []))
    # 取 prompt 中含服装/人物的关键句
    rows.append({
        "id": it["id"],
        "images": imgs,
        "服装": "/".join(outfits) if outfits else "未分类",
        "prompt摘要": p[:120].replace("\n", " "),
    })

with open(out, "w", newline="", encoding="utf-8-sig") as fp:
    w = csv.DictWriter(fp, fieldnames=["id", "images", "服装", "prompt摘要"])
    w.writeheader()
    w.writerows(rows)

print("导出锚点条目:", len(rows))
print("清单:", out)
for r in rows[:15]:
    print(r["id"], "|", r["服装"], "|", r["images"])
