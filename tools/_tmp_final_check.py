# -*- coding: utf-8 -*-
import os, re, collections
d = r"E:\anima lora训练炉\datasets\mydataset\10_mychar_sdxl"
files = [f for f in sorted(os.listdir(d)) if f.endswith(".txt") and not f.startswith("_")]
n = len(files)
first_bad, dup_bad, ascii_bad = [], [], []
counts = []
for f in files:
    tags = [x.strip() for x in open(os.path.join(d, f), encoding="utf-8").read().split(",") if x.strip()]
    counts.append(len(tags))
    if tags[0] != "mzm":
        first_bad.append(f)
    if [t for t, c in collections.Counter(tags).items() if c >= 2]:
        dup_bad.append(f)
    if re.search(r"[^\x00-\x7f]", open(os.path.join(d, f), encoding="utf-8").read()):
        ascii_bad.append(f)

print(f"txt 总数: {n}")
print(f"首标签非 mzm: {len(first_bad)}")
print(f"含重复标签: {len(dup_bad)}")
print(f"含非ASCII: {len(ascii_bad)}")
print(f"标签数: min={min(counts)} max={max(counts)} 平均={sum(counts)/len(counts):.1f}")
over = [(f, c) for f, c in zip(files, counts) if c > 40]
print(f"标签数>40: {len(over)}")
for f, c in over:
    print("   ", f.split('_v3')[0][:34], c)
