import re, statistics

LOG = r"C:\lora训练炉\training-ui\jobs\夜哀乐\logs\queue4_2026-12-08T16-53-04_attempt1.log"
pat = re.compile(r"(\d+)/1215 \[([\d:]+)<([^,]+),\s*([\d.]+)s/it")

raw = open(LOG, "r", encoding="utf-16", errors="ignore").read()
lines = re.split(r"[\r\n]+", raw)

prev_step = prev_t = None
rows = []
for line in lines:
    m = pat.search(line)
    if not m:
        continue
    step = int(m.group(1))
    parts = [int(x) for x in m.group(2).split(":")]
    t = parts[0] * 3600 + parts[1] * 60 + parts[2] if len(parts) == 3 else parts[0] * 60 + parts[1]
    if prev_step is None:
        prev_step, prev_t = step, t
        continue
    if step > prev_step:
        dt = t - prev_t
        if 0 < dt < 120:
            rows.append((step, dt))
        prev_step, prev_t = step, t

d = sorted(r[1] for r in rows)
def pct(p):
    return d[min(len(d) - 1, int(len(d) * p))]

print("measured steps:", len(d))
print("mean %.2f  median %.2f  p10 %.2f  p90 %.2f  p99 %.2f  max %.2f" % (
    statistics.mean(d), statistics.median(d), pct(0.10), pct(0.90), pct(0.99), max(d)))
print("top spikes:", sorted(rows, key=lambda x: -x[1])[:10])
print("per-100 mean:")
b = {}
for s, dt in rows:
    b.setdefault(s // 100 * 100, []).append(dt)
for k in sorted(b):
    print("  %4d  mean %.2f  max %.2f  n=%d" % (k, statistics.mean(b[k]), max(b[k]), len(b[k])))
