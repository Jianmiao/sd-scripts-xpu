# -*- coding: utf-8 -*-
"""存档最终三档落表：合格候选 / 存疑(交用户) / 剔除。
依据：骨架CSV(低清/已在训练集自动标) + 人工放大复核字典。"""
import csv, os, re

SRC = r"E:\墨中梦数据集\GPT存档_筛查骨架.csv"
OUT = r"E:\墨中梦数据集\GPT存档_三档判定清单.csv"

# 剔除：前缀 -> 原因
REJECT = {
    # root 兽耳 OC（紫/金瞳、猫耳、星星饰、月亮包、双马尾）与局部素材，contact 目检
    "a9c04170": "兽耳OC：紫瞳猫耳星星月亮包双马尾",
    "ab5055a6": "兽耳OC：紫瞳猫耳黄卫衣轮滑",
    "db68b2d3": "兽耳OC：紫瞳猫耳紫礼服盘发",
    "f355bc3b": "无脸局部持枪素材，身份不可辨",
    "d78fc0d2": "兽耳OC：紫瞳猫耳星星月亮包双马尾",
    # zkz
    "e29f8f61": "3D娃娃/树脂人像写实风，与赛璐璐画风不符",
}

# 存疑：前缀 -> 原因（交用户拍板，不自行纳入）
DOUBT = {
    "55efce": "基准套装但缺失光环，夜景",
    "849782c6": "蓝白露肩裙，走光露内裤边缘，擦边",
    "2e9cf7": "星空长裙远景，人物小面部身份弱",
    "e547e8": "猫耳耳机睡衣（猫耳为耳机配饰）",
    "73b332": "猫耳耳机睡衣（猫耳为耳机配饰）",
    "b7df56": "白色内衣居家，擦边",
}

# root 待核除以下前缀外，contact 目检全部判为兽耳 OC / 局部素材
ROOT_MZM = {"0e627e2f": "深蓝泳衣立绘：蓝瞳白发X发卡蓝光环"}

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
def hit(b, table):
    for k, v in table.items():
        if k in b: return k, v
    return None, None

out = []
for r in rows:
    b = r["file"]; dirn = r["dir"]; tier0 = r["tier"]
    pref = ""
    m = re.search(r"img_([0-9a-f]{8})", b)
    if m: pref = m.group(1)
    if tier0 == "剔除-低清":
        tier, reason = "剔除", "面积低于1536²低清"
    elif tier0 == "已在训练集":
        tier, reason = "已在训练集", "现有SDXL训练集同源旧图，不重复纳入"
    else:
        rk, rv = hit(b, REJECT)
        dk, dv = hit(b, DOUBT)
        mk, mv = hit(b, ROOT_MZM)
        if rk:
            tier, reason = "剔除", rv
        elif dk:
            tier, reason = "存疑", dv
        elif dirn == "root":
            if mk:
                tier, reason = "合格候选", mv
            else:
                tier, reason = "剔除", "兽耳OC/其他角色或局部素材，身份要素不符"
        else:  # zkz 待核默认合格候选
            tier, reason = "合格候选", "身份四要素齐全，光环完好"
    out.append({"档位": tier, "目录": dirn, "文件名": b,
                "宽": r["w"], "高": r["h"], "面积MP": r["area_mp"],
                "判定说明": reason, "路径": r["path"]})

with open(OUT, "w", encoding="utf-8-sig", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=["档位","目录","文件名","宽","高","面积MP","判定说明","路径"])
    w.writeheader(); w.writerows(out)

from collections import Counter
c = Counter((r["目录"], r["档位"]) for r in out)
for k, v in sorted(c.items()): print(k, v)
print("---总计---")
for k, v in Counter(r["档位"] for r in out).items(): print(k, v)
print("输出", OUT)
