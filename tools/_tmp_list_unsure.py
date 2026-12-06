# -*- coding: utf-8 -*-
import os
sd = r"E:\anima lora训练炉\datasets\mydataset\10_mychar_sdxl"
ad = r"E:\anima lora训练炉\datasets\mydataset\10_mychar"
unsure = [
    "Image_1793147045023_v3_60_l0.txt",
    "Image_1793147058402_v3_60_l0.txt",
    "img_01ee25d8ded0d126f4bc8b0a00b2f6c0-1_denoise.txt",
    "img_0b10c8f24b1b5246345ea360a15cd704-1_denoise.txt",
    "img_3248eba52f2a706bfc8cb11cedef2387-1_denoise.txt",
    "img_5f4fe0ddf3bc57c709656f0e6a77898c-1_denoise.txt",
    "img_627ee53cc40c9228e5449fcb72dc5992-1_denoise.txt",
    "img_a97b3406ac8b3355fae476d4c57a7344-1_denoise.txt",
    "img_caa770fb62ebb917063554929647322c-1_denoise.txt",
    "img_e97efe16819746162f66508edbca236b-1_denoise.txt",
    "img_eee8fadba6ff2f22a3d8bbef060a9d7d-1_denoise.txt",
    "img_f854671aab2c4e0a225df19c4b6f9066-1_denoise.txt",
]
for f in unsure:
    p = os.path.join(sd, f)
    if os.path.exists(p):
        print("=== ", f)
        print(open(p, encoding="utf-8").read().strip())
        print()
