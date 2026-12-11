import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\lora训练炉\training-ui\jobs\月狐娘\logs\20261207161838\network_train"
ea = EventAccumulator(path, size_guidance={'scalars': 0})
ea.Reload()
tags = ea.Tags().get('scalars', [])
print("scalar tags:", tags)
for t in tags[:5]:
    ev = ea.Scalars(t)
    print(f"{t}: {len(ev)} pts, step {ev[0].step}..{ev[-1].step}")
    if len(ev) > 3:
        d = [ev[i+1].wall_time - ev[i].wall_time for i in range(min(12, len(ev)-1))]
        print("   first deltas:", [round(x, 3) for x in d])
