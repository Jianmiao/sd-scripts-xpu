# -*- coding: utf-8 -*-
"""补跑存疑转保留的 6 张图去噪，默认 v3_60_l0。存档落 GPT存档_去噪，gallery 落 GPT换装_去噪。"""
import os, sys, time
from pathlib import Path

DENOISE_DIR = r"F:\gpt-anime-denoise"
sys.path.insert(0, DENOISE_DIR)
import denoise as dn  # noqa: E402

METHOD = "v3_60_l0"
ARCH_OUT = r"E:\墨中梦数据集\GPT存档_去噪"
GAL_OUT = r"E:\墨中梦数据集\GPT换装_去噪"

JOBS = [
    (r"E:\GPT生图存档\1_zkz\20260919075522-55efce-0.png", ARCH_OUT),
    (r"E:\GPT生图存档\1_zkz\20260924173045-2e9cf7-0.png", ARCH_OUT),
    (r"E:\GPT生图存档\1_zkz\20260927101044-b7df56-0.png", ARCH_OUT),
    (r"E:\GPT生图存档\1_zkz\20260927103110-e547e8-0.png", ARCH_OUT),
    (r"E:\GPT生图存档\1_zkz\20260927105552-73b332-0.png", ARCH_OUT),
    (r"E:\GPT-Image-2生图工具\.gptimage2\gallery\20260927101414-b0602e-0.png", GAL_OUT),
]

os.makedirs(ARCH_OUT, exist_ok=True)
os.makedirs(GAL_OUT, exist_ok=True)

device = dn.select_device("auto")
print(f"device: {device} · {dn.device_name(device)}", flush=True)
models = {"v3": dn.load_model("v3", Path(os.path.expanduser("~/.cache/gpt-anime-denoise")), device)}

done, skip, fail = 0, 0, []
t0 = time.time()
for src, outdir in JOBS:
    stem = os.path.splitext(os.path.basename(src))[0]
    out_fp = os.path.join(outdir, f"{stem}_{METHOD}.png")
    if os.path.exists(out_fp) and os.path.getsize(out_fp) > 0:
        skip += 1
        print("skip", os.path.basename(out_fp), flush=True)
        continue
    if not os.path.exists(src):
        fail.append((src, "源图缺失"))
        continue
    try:
        s, alpha, icc = dn.open_image(src)
        res = dn.run(s, [METHOD], models, device, dn.L0, 1.0)
        dn.save_png(res[METHOD], out_fp, alpha, icc)
        done += 1
        print(f"done [{done+skip}/6] {os.path.basename(out_fp)} ({time.time()-t0:.0f}s)", flush=True)
    except Exception as e:
        fail.append((src, str(e)))
        print(f"!! 失败 {src}: {e}", flush=True)

print(f"\n完成: 新跑 {done}, 跳过 {skip}, 失败 {len(fail)}, 用时 {time.time()-t0:.0f}s")
for f in fail:
    print("  FAIL", f)
