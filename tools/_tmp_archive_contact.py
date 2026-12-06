# -*- coding: utf-8 -*-
"""存档目检：面积>=1536² 过滤，分批生成 contact sheet，导出清单 CSV。"""
import os, glob, csv, sys, math
from PIL import Image, ImageDraw

ROOT = r"E:\GPT生图存档"
TMP = r"E:\anima lora训练炉\.collab\tmp"
TH = 1536 * 1536
EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
PER = 24
COLS = 4
TW = 280

sub = sys.argv[1] if len(sys.argv) > 1 else "all"  # all / root / zkz

files = [f for f in glob.glob(ROOT + "/**/*", recursive=True) if f.lower().endswith(EXTS)]
rows = []
for f in sorted(files):
    rel = os.path.relpath(f, ROOT)
    in_zkz = os.sep + "1_zkz" + os.sep in f
    if sub == "root" and in_zkz: continue
    if sub == "zkz" and not in_zkz: continue
    try:
        im = Image.open(f); w, h = im.size
    except Exception as e:
        print("ERR", f, e); continue
    if w * h < TH: continue
    rows.append({"path": f, "rel": rel, "w": w, "h": h, "kb": os.path.getsize(f) // 1024})

print(f"达标 {len(rows)} 张 (sub={sub})")
os.makedirs(TMP, exist_ok=True)
manifest = os.path.join(TMP, f"archive_manifest_{sub}.csv")
with open(manifest, "w", encoding="utf-8-sig", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=["rel", "w", "h", "kb", "path"])
    w.writeheader(); w.writerows(rows)

batches = math.ceil(len(rows) / PER)
for b in range(batches):
    chunk = rows[b * PER:(b + 1) * PER]
    thumbs = []
    for r in chunk:
        im = Image.open(r["path"]).convert("RGB")
        t = im.resize((TW, int(im.height * TW / im.width)))
        thumbs.append((os.path.basename(r["path"]), t))
    lh, pad = 26, 8
    ch = max(t.height for _, t in thumbs) + lh
    sheet = Image.new("RGB", (COLS * (TW + pad) + pad,
                              math.ceil(len(thumbs) / COLS) * (ch + pad) + pad), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for i, (fn, t) in enumerate(thumbs):
        x = pad + (i % COLS) * (TW + pad)
        y = pad + (i // COLS) * (ch + pad)
        sheet.paste(t, (x, y))
        d.text((x + 2, y + t.height + 4), fn[:20], fill=(255, 255, 0))
    out = os.path.join(TMP, f"archive_{sub}_b{b+1:02d}.png")
    sheet.save(out)
    print(f"  批 {b+1}/{batches}: {out} ({len(thumbs)})")
