# -*- coding: utf-8 -*-
"""
check_sdxl_tags.py —— SDXL booru tag 标注三维校验
  错标：矛盾瞳色 / 非ASCII / 崩溃循环 / 首标签错 / 空标
  多标：重复标签 / 互斥情绪堆叠 / 口水泛化词 / 部件循环 / 标签总数过多
  漏标：身份锚点（白发/蓝瞳/光环）缺失，或对照 Anima 自然语言 caption 中
        出现的服装/配饰要素在 SDXL tag 里没有对应线索

用法（项目根目录）:
    PYTHONUTF8=1 python tools/check_sdxl_tags.py --dir datasets/mydataset/10_mychar_sdxl \
        --anima-dir datasets/mydataset/10_mychar
"""
import os, re, csv, argparse, collections

TRIGGER = "mzm"
EYE_COLORS = {
    "white eyes", "red eyes", "green eyes", "brown eyes", "yellow eyes",
    "purple eyes", "black eyes", "grey eyes", "gray eyes", "heterochromia",
}
HAIR_ANCHORS = ("white hair", "silver hair")
EYE_ANCHOR = "blue eyes"
HALO = "halo"

# 口水/泛化质量词（不算画面要素）
FILLER = {
    "anime style", "illustration", "high quality", "beautiful", "pretty", "cute",
    "masterpiece", "best quality", "good quality", "amazing", "stunning", "detailed",
    "anime", "cartoon", "nice", "lovely",
}
# 互斥/易堆叠情绪词
EMOTIONS = {
    "smiling", "smile", "frowning", "frown", "crying", "angry", "sleepy",
    "surprised", "confused", "sad", "happy", "excited", "bored", "tired",
    "shocked", "asleep", "awake", "laughing", "thirsty", "hungry",
}
# 服装部件词（重复罗列即部件循环）
PARTS = {"pocket", "zipper", "collar", "sleeve", "button", "trim", "frill",
         "ribbon", "strap", "buckle", "ornament", "cuff"}

# Anima 中文要素 → SDXL 英文线索（任一命中即算覆盖）
ELEMENT_MAP = [
    ("外套", ["jacket", "coat"]),
    ("衬衫", ["shirt"]),
    ("领带", ["tie"]),
    ("短裤", ["shorts"]),
    ("包", ["bag"]),
    ("裙", ["dress", "gown", "skirt"]),
    ("帽", ["hat", "cap"]),
    ("袜", ["stockings", "thighhighs", "socks", "legwear"]),
    ("毛衣", ["sweater", "knit"]),
    ("背带", ["suspender", "strap"]),
    ("蝴蝶结", ["bow"]),
    ("发卡", ["hairclip", "hairpin", "hair_ornament"]),
]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def check_one(text: str, anima_caption: str):
    err, extra, miss = [], [], []
    raw = text.strip()
    if not raw:
        return ["空标注"], [], []
    tags = [norm(x) for x in raw.split(",") if norm(x)]
    tagset = set(tags)

    # ---- 错标 ----
    if tags[0] != TRIGGER:
        err.append("首标签非触发词")
    if len(tags) < 3:
        err.append("标签过少")
    colors = [t for t in tags if t in EYE_COLORS]
    if EYE_ANCHOR in tagset and any(c != EYE_ANCHOR for c in colors):
        err.append("矛盾瞳色:" + "/".join(sorted(set(colors))))
    elif colors and EYE_ANCHOR not in tagset:
        err.append("缺蓝瞳且含其他瞳色:" + "/".join(sorted(set(colors))))
    if re.search(r"[^\x00-\x7f]", raw):
        err.append("非ASCII残留")
    if tags:
        top_n = collections.Counter(tags).most_common(1)[0][1]
        if top_n / len(tags) >= 0.5:
            err.append("崩溃循环")

    # ---- 多标 ----
    cnt = collections.Counter(tags)
    dup = [t for t, n in cnt.items() if n >= 2]
    if dup:
        extra.append("重复:" + "/".join(sorted(dup)))
    emo = [t for t in tags if t in EMOTIONS]
    if len(emo) >= 2:
        extra.append("互斥情绪堆叠:" + "/".join(sorted(set(emo))))
    filler = [t for t in tags if t in FILLER]
    if filler:
        extra.append("口水泛化词:" + "/".join(sorted(set(filler))))
    parts = [t for t in tags if any(p in t for p in PARTS)]
    if len(parts) >= 4:
        extra.append("部件循环:" + "/".join(sorted(parts)))
    if len(tags) > 28:
        extra.append(f"标签堆叠({len(tags)})")

    # ---- 漏标（锚点）----
    if not any(h in tagset for h in HAIR_ANCHORS):
        miss.append("缺白发锚点")
    if EYE_ANCHOR not in tagset:
        miss.append("缺蓝瞳锚点")
    if HALO not in tagset:
        miss.append("缺光环halo")

    # ---- 漏标（对照 Anima 要素）----
    if anima_caption:
        for cn, clues in ELEMENT_MAP:
            if cn in anima_caption and not any(any(c in t for c in clues) for t in tags):
                miss.append(f"漏要素[{cn}]")

    return err, extra, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/mydataset/10_mychar_sdxl")
    ap.add_argument("--anima-dir", default="datasets/mydataset/10_mychar")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d, ad = args.dir, args.anima_dir
    txts = sorted(f for f in os.listdir(d) if f.lower().endswith(".txt"))
    rows = []
    n_err = n_extra = n_miss = 0
    for f in txts:
        text = open(os.path.join(d, f), encoding="utf-8").read()
        a_path = os.path.join(ad, f)
        anima = ""
        if os.path.exists(a_path):
            anima = open(a_path, encoding="utf-8").read().strip()
        err, extra, miss = check_one(text, anima)
        if err: n_err += 1
        if extra: n_extra += 1
        if miss: n_miss += 1
        if err or extra or miss:
            rows.append([f, len([x for x in text.split(",") if x.strip()]),
                         "; ".join(err), "; ".join(extra), "; ".join(miss), text.strip()])

    out = args.out or os.path.join(d, "_tag校验问题清单.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["文件", "标签数", "错标", "多标", "漏标", "标签全文"])
        w.writerows(rows)

    print(f"扫描 {len(txts)} 份 | 有错标 {n_err} | 有多标 {n_extra} | 有漏标 {n_miss} | 干净 {len(txts)-len(rows)}")
    for r in rows:
        print(f"  {r[0]}\n      错:{r[2] or '—'}\n      多:{r[3] or '—'}\n      漏:{r[4] or '—'}")
    print(f"问题清单: {out}")


if __name__ == "__main__":
    main()
