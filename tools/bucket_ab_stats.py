import glob, os, sys, statistics as st
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def load(path):
    ea = EventAccumulator(path, size_guidance={'scalars': 0})
    ea.Reload()
    ev = ea.Scalars('loss/current')
    ts = [e.wall_time for e in ev]
    return [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]

def find(root):
    hits = glob.glob(os.path.join(root, '**', 'network_train'), recursive=True)
    if not hits:
        hits = glob.glob(os.path.join(root, '**'), recursive=True)
        hits = [h for h in hits if os.path.isdir(h)]
    return sorted(hits)[-1]

def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

def summarize(name, d):
    d6 = d[5:]          # drop first 5 steps (oneDNN compile warm-up)
    slow = [x for x in d6 if x >= 12.0]
    fast = [x for x in d6 if x < 12.0]
    print(f"\n[{name}]  步数={len(d)+1}  样本={len(d6)}（剔除前5步）")
    print(f"  mean={st.mean(d6):.2f}  median={st.median(d6):.2f}  p90={pct(d6,90):.2f}  p99={pct(d6,99):.2f}  max={max(d6):.2f}")
    print(f"  慢步(>=12s) {len(slow)}/{len(d6)} = {100*len(slow)/len(d6):.1f}%，这些慢步平均 {st.mean(slow):.2f}s" if slow else "  无慢步")
    if fast:
        print(f"  快步(<12s) 平均 {st.mean(fast):.2f}s（median {st.median(fast):.2f}）")
    print(f"  估计整轮 160 步总时长={sum(d6)+5*st.median(d6):.1f}s")
    return st.mean(d6)

base = r'E:\bucket_ab'
res = {}
for tag, root in (('A_baseline', os.path.join(base, 'A')), ('B_grouped', os.path.join(base, 'B'))):
    p = find(root)
    d = load(p)
    print(f"\n=== {tag}  event: {p} ===")
    res[tag] = summarize(tag, d)

a, b = res['A_baseline'], res['B_grouped']
print(f"\n>>> B 相对 A: {b:.2f} vs {a:.2f} s/step，提速 {100*(a-b)/a:.1f}%")
