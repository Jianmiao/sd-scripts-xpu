# -*- coding: utf-8 -*-
import os
sd = r"E:\anima lora训练炉\datasets\mydataset\10_mychar_sdxl"
ad = r"E:\anima lora训练炉\datasets\mydataset\10_mychar"
fixed = []
for f in sorted(os.listdir(sd)):
    if not f.endswith(".txt") or f.startswith("_"):
        continue
    ap = os.path.join(ad, f)
    anima = open(ap, encoding="utf-8").read() if os.path.exists(ap) else ""
    if "短裤" not in anima:
        continue
    p = os.path.join(sd, f)
    tags = [x.strip() for x in open(p, encoding="utf-8").read().split(",") if x.strip()]
    if not any("skirt" in t for t in tags):
        continue
    kept = [t for t in tags if "skirt" not in t]
    if not any("shorts" in t for t in kept):
        kept.insert(2, "black shorts")
    new = ", ".join(kept)
    open(p, "w", encoding="utf-8").write(new + "\n")
    fixed.append(f)
print("修正短裤误标裙:", len(fixed))
for x in fixed:
    print("  ", x)
