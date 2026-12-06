# -*- coding: utf-8 -*-
"""对存档合格候选批量跑 denoise 默认 v3_60_l0，模型加载一次。跳过成对 _denoise 版。"""
import csv, os, sys, time
from pathlib import Path

DENOISE_DIR = r"F:\gpt-anime-denoise"
sys.path.insert(0, DENOISE_DIR)
import denoise as dn  # noqa: E402

JUDGE = r"E:\墨中梦数据集\GPT存档_三档判定清单.csv"
OUT = r"E:\墨中梦数据集\GPT存档_去噪"
METHOD = "v3_60_l0"

rows = list(csv.DictReader(open(JUDGE, encoding="utf-8-sig")))
qual = [r for r in rows if r["档位"] == "合格候选" and "_denoise" not in r["文件名"]]
os.makedirs(OUT, exist_ok=True)
print(f"待去噪 {len(qual)} 张", flush=True)

device = dn.select_device("auto")
print(f"device: {device} · {dn.device_name(device)}", flush=True)
models = {"v3": dn.load_model("v3", Path(os.path.expanduser("~/.cache/gpt-anime-denoise")), device)}

done, skip, fail = 0, 0, []
t0 = time.time()
for r in qual:
    src_fp = r["路径"]
    stem = os.path.splitext(r["文件名"])[0]
    out_fp = os.path.join(OUT, f"{stem}_{METHOD}.png")
    if os.path.exists(out_fp) and os.path.getsize(out_fp) > 0:
        skip += 1
        continue
    if not os.path.exists(src_fp):
        fail.append((r["文件名"], "源图缺失"))
        continue
    try:
        src, alpha, icc = dn.open_image(src_fp)
        res = dn.run(src, [METHOD], models, device, dn.L0, 1.0)
        dn.save_png(res[METHOD], out_fp, alpha, icc)
        done += 1
        el = time.time() - t0
        print(f"[{done+skip}/{len(qual)}] {os.path.basename(out_fp)}  ({el:.0f}s)", flush=True)
    except Exception as e:
        fail.append((r["文件名"], str(e)))
        print(f"!! 失败 {r['文件名']}: {e}", flush=True)

print(f"\n完成: 新跑 {done}, 跳过已有 {skip}, 失败 {len(fail)}, 用时 {time.time()-t0:.0f}s")
for f in fail:
    print("  FAIL", f)
