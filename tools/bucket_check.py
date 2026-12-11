import math, os
from collections import Counter
from PIL import Image

MAX_AREA = 1536 * 1536
STEP = 64
SRC = r"C:\lora训练炉\月狐娘数据集"

def round_to_steps(x):
    x = int(x + 0.5)
    return x - x % STEP

def bucket_for(iw, ih):
    ar = iw / ih
    if iw * ih > MAX_AREA:
        rw = math.sqrt(MAX_AREA * ar)
        rh = MAX_AREA / rw
        bw = round_to_steps(rw)
        bh_w = round_to_steps(bw / ar)
        ar_w = bw / bh_w
        bh = round_to_steps(rh)
        bw_h = round_to_steps(bh * ar)
        ar_h = bw_h / bh
        if abs(ar_w - ar) < abs(ar_h - ar):
            resized = (bw, int(bw / ar + 0.5))
        else:
            resized = (int(bh * ar + 0.5), bh)
    else:
        resized = (iw, ih)
    return (resized[0] - resized[0] % STEP, resized[1] - resized[1] % STEP)

cnt = Counter()
area_sum = 0
n = 0
for f in sorted(os.listdir(SRC)):
    if not f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        continue
    with Image.open(os.path.join(SRC, f)) as im:
        w, h = im.size
    b = bucket_for(w, h)
    cnt[b] += 1
    area_sum += b[0] * b[1]
    n += 1

print("images:", n)
for b, c in cnt.most_common():
    print(f"  {b[0]}x{b[1]}  area={b[0]*b[1]}  ({b[0]*b[1]/MAX_AREA*100:.0f}% of 1536^2)  x{c}")
print("mean area:", int(area_sum / max(n, 1)))
print("mean MP: %.2f" % (area_sum / max(n, 1) / 1e6))
