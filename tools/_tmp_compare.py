# -*- coding: utf-8 -*-
import os
sd = r"E:\anima lora训练炉\datasets\mydataset\10_mychar_sdxl"
ad = r"E:\anima lora训练炉\datasets\mydataset\10_mychar"
for f in sorted(os.listdir(sd)):
    if not f.endswith(".txt") or f.startswith("_"):
        continue
    tags = [x.strip() for x in open(os.path.join(sd, f), encoding="utf-8").read().split(",") if x.strip()]
    if not any("skirt" in t for t in tags):
        continue
    ap = os.path.join(ad, f)
    anima = open(ap, encoding="utf-8").read() if os.path.exists(ap) else ""
    kind = "短裤" if "短裤" in anima else ("裙" if "裙" in anima else "未提")
    print(f"{kind}  {f}")
