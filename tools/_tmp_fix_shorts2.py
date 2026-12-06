# -*- coding: utf-8 -*-
import os
sd = r"E:\anima lora训练炉\datasets\mydataset\10_mychar_sdxl"

# 看图确认短裤：删裙类，确保 black shorts
shorts_confirmed = [
    "img_0b10c8f24b1b5246345ea360a15cd704-1_denoise.txt",
]
# 下装不可见：仅删裙类标签，不臆测补裤
remove_skirt_only = [
    "img_a97b3406ac8b3355fae476d4c57a7344-1_denoise.txt",
    "img_01ee25d8ded0d126f4bc8b0a00b2f6c0-1_denoise.txt",
    "img_3248eba52f2a706bfc8cb11cedef2387-1_denoise.txt",
    "img_5f4fe0ddf3bc57c709656f0e6a77898c-1_denoise.txt",
    "img_627ee53cc40c9228e5449fcb72dc5992-1_denoise.txt",
    "img_caa770fb62ebb917063554929647322c-1_denoise.txt",
    "img_e97efe16819746162f66508edbca236b-1_denoise.txt",
    "img_f854671aab2c4e0a225df19c4b6f9066-1_denoise.txt",
]

def process(f, add_shorts):
    p = os.path.join(sd, f)
    tags = [x.strip() for x in open(p, encoding="utf-8").read().split(",") if x.strip()]
    kept = [t for t in tags if "skirt" not in t]
    if add_shorts and not any("shorts" in t for t in kept):
        kept.insert(2, "black shorts")
    open(p, "w", encoding="utf-8").write(", ".join(kept) + "\n")

for f in shorts_confirmed:
    process(f, True)
    print("短裤补回:", f)
for f in remove_skirt_only:
    process(f, False)
    print("删裙类:", f)
