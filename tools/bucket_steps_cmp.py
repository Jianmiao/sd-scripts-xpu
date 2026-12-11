import math, os
from collections import Counter
from PIL import Image

MAX_AREA = 1536 * 1536
SRC = r"C:\lora训练炉\月狐娘数据集"

sizes = []
for f in sorted(os.listdir(SRC)):
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        with Image.open(os.path.join(SRC, f)) as im:
            sizes.append(im.size)

def bucket_for(iw, ih, step):
    ar = iw / ih
    r = lambda x: int(x + 0.5) - int(x + 0.5) % step
    if iw * ih > MAX_AREA:
        rw = math.sqrt(MAX_AREA * ar); rh = MAX_AREA / rw
        bw = r(rw); bh_w = r(bw / ar); ar_w = bw / bh_w
        bh = r(rh); bw_h = r(bh * ar); ar_h = bw_h / bh
        if abs(ar_w - ar) < abs(ar_h - ar):
            resized = (bw, int(bw / ar + 0.5))
        else:
            resized = (int(bh * ar + 0.5), bh)
    else:
        resized = (iw, ih)
    return (resized[0] - resized[0] % step, resized[1] - resized[1] % step)

for step in (64, 96, 128):
    c = Counter(bucket_for(w, h, step) for w, h in sizes)
    areas = [b[0] * b[1] for b in c]
    print(f"reso_steps={step}: {len(c)} 个桶, 覆盖 {sum(c.values())} 张, 面积均值 {sum(areas)/len(areas)/1e6:.2f} MP")
    for b, n in c.most_common(6):
        print(f"    {b[0]}x{b[1]}  x{n}")
