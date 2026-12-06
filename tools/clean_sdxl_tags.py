# -*- coding: utf-8 -*-
"""
clean_sdxl_tags.py —— SDXL booru tag 自动清洗 + 返工/复核清单

分层处理（不把问题甩给人工）：
  A. 可安全自动清洗（直接写回，原件先备份到 _raw_backup/）：
     - 规范化、去重保序
     - 删口水泛化词（FILLER）
     - 矛盾瞳色：已含 blue eyes 时删掉其他瞳色；仅含其他瞳色则列入复核，不自动替换
     - 互斥情绪堆叠：保留第一个情绪词
     - 触发词 mzm 置顶；身份锚点（white hair / blue eyes）缺失时补回
  B. 必须重打（不写回，列入 _tag返工清单.csv）：
     - 崩溃循环 / 非ASCII残留 / 空标 / 标签过少
  C. 需回图确认（列入 _tag复核清单.csv）：
     - 仅其他瞳色无蓝瞳、缺 halo、Anima 标注里的服装要素未覆盖

用法（项目根目录）:
    PYTHONUTF8=1 python tools/clean_sdxl_tags.py --dir datasets/mydataset/10_mychar_sdxl \
        --anima-dir datasets/mydataset/10_mychar [--dry-run]
"""
import os, re, csv, argparse, collections, shutil

TRIGGER = "mzm"
EYE_OTHER = {
    "white eyes", "red eyes", "green eyes", "brown eyes", "yellow eyes",
    "purple eyes", "black eyes", "grey eyes", "gray eyes", "heterochromia",
}
HAIR_ANCHORS = ("white hair", "silver hair")
EYE_ANCHOR = "blue eyes"
HALO = "halo"

FILLER = {
    "anime style", "illustration", "high quality", "beautiful", "pretty", "cute",
    "masterpiece", "best quality", "good quality", "amazing", "stunning", "detailed",
    "anime", "cartoon", "nice", "lovely",
}
EMOTIONS = {
    "smiling", "smile", "frowning", "frown", "crying", "angry", "sleepy",
    "surprised", "confused", "sad", "happy", "excited", "bored", "tired",
    "shocked", "asleep", "awake", "laughing", "thirsty", "hungry",
}
# 闭眼/遮眼类词：出现时不强行补蓝瞳
EYE_CLOSED = {"closed eyes", "half-closed eyes", "looking away", "blush"}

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


def parse_tags(text: str) -> list:
    for ch in ("。", "！", "？", "；", "、"):
        text = text.replace(ch, ",")
    return [norm(x) for x in text.split(",") if norm(x)]


def hard_flaws(tags: list) -> list:
    flaws = []
    if not tags:
        return ["空标注"]
    raw = ", ".join(tags)
    if re.search(r"[^\x00-\x7f]", raw):
        flaws.append("非ASCII残留")
    if len(tags) < 3:
        flaws.append("标签过少")
    if tags[0] != TRIGGER:
        flaws.append("首标签非触发词")
    cnt = collections.Counter(tags)
    if cnt.most_common(1)[0][1] / len(tags) >= 0.5:
        flaws.append("崩溃循环")
    return flaws


def clean_tags(tags: list, anima_caption: str):
    """返回 (cleaned_tags, actions, review_notes)。"""
    actions, review = [], []
    seen, out = set(), []
    emo_kept = False

    for t in tags:
        if t in FILLER:
            actions.append(f"删口水词:{t}")
            continue
        if t in EYE_OTHER:
            continue  # 瞳色在下方统一处理
        if t in EMOTIONS:
            if emo_kept:
                actions.append(f"删重复情绪:{t}")
                continue
            emo_kept = True
        if t in seen:
            actions.append(f"去重:{t}")
            continue
        seen.add(t)
        out.append(t)

    tagset = set(out)

    # 瞳色处理
    other = [t for t in tags if t in EYE_OTHER]
    if EYE_ANCHOR in tagset and other:
        actions.append("清矛盾瞳色:" + "/".join(sorted(set(other))))
    elif other and EYE_ANCHOR not in tagset:
        if tagset & EYE_CLOSED:
            review.append("闭眼/遮眼，瞳色待看图")
        else:
            review.append("仅其他瞳色无蓝瞳:" + "/".join(sorted(set(other))))

    # 身份锚点补全
    if not any(h in tagset for h in HAIR_ANCHORS):
        out.insert(1, "white hair")
        actions.append("补白发锚点:white hair")
        tagset.add("white hair")
    if EYE_ANCHOR not in tagset and not (tagset & EYE_CLOSED):
        idx = next((i for i, t in enumerate(out) if any(h in t for h in HAIR_ANCHORS)), 1)
        out.insert(idx + 1, EYE_ANCHOR)
        actions.append("补蓝瞳锚点:blue eyes")
        tagset.add(EYE_ANCHOR)

    # 触发词置顶
    if out and out[0] != TRIGGER:
        out = [TRIGGER] + [t for t in out if t != TRIGGER]
        actions.append("触发词置顶")

    # 复核：halo / Anima 要素
    if HALO not in tagset:
        review.append("缺光环halo")
    if anima_caption:
        for cn, clues in ELEMENT_MAP:
            if cn in anima_caption and not any(any(c in t for c in clues) for t in out):
                review.append(f"漏要素[{cn}]")

    return out, actions, review


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="datasets/mydataset/10_mychar_sdxl")
    ap.add_argument("--anima-dir", default="datasets/mydataset/10_mychar")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写回")
    args = ap.parse_args()

    d, ad = args.dir, args.anima_dir
    backup = os.path.join(d, "_raw_backup")
    os.makedirs(backup, exist_ok=True)

    txts = sorted(f for f in os.listdir(d) if f.lower().endswith(".txt"))
    redo, review_rows, changed = [], [], []

    for f in txts:
        p = os.path.join(d, f)
        raw = open(p, encoding="utf-8").read()
        tags = parse_tags(raw)
        flaws = hard_flaws(tags)

        a_path = os.path.join(ad, f)
        anima = open(a_path, encoding="utf-8").read().strip() if os.path.exists(a_path) else ""

        cleaned, actions, review = clean_tags(tags, anima)

        # 硬伤未消除 → 列入返工，不写回
        remain = hard_flaws(cleaned)
        if remain:
            redo.append([f, "; ".join(remain), raw.strip()])
            continue

        new_text = ", ".join(cleaned)
        if new_text != raw.strip():
            if not args.dry_run:
                bak = os.path.join(backup, f)
                if not os.path.exists(bak):
                    shutil.copy2(p, bak)
                open(p, "w", encoding="utf-8").write(new_text + "\n")
            changed.append([f, "; ".join(actions), new_text])
        if review:
            review_rows.append([f, "; ".join(review), new_text])

    out_redo = os.path.join(d, "_tag返工清单.csv")
    out_review = os.path.join(d, "_tag复核清单.csv")

    if not args.dry_run:
        for path, rows in ((out_redo, redo), (out_review, review_rows)):
            with open(path, "w", newline="", encoding="utf-8-sig") as fp:
                w = csv.writer(fp)
                w.writerow(["文件", "问题", "标签全文"])
                w.writerows(rows)

    print(f"扫描 {len(txts)} 份 | 已清洗 {len(changed)} | 待重打 {len(redo)} | 待看图复核 {len(review_rows)}")
    print("\n== 待重打（崩溃循环/非ASCII/过少/空）==")
    for r in redo:
        print(f"  {r[0]}  [{r[1]}]")
    print("\n== 待看图复核 ==")
    for r in review_rows:
        print(f"  {r[0]}  [{r[1]}]")
    if not args.dry_run:
        print(f"\n返工清单: {out_redo}\n复核清单: {out_review}\n原始备份: {backup}")


if __name__ == "__main__":
    main()
