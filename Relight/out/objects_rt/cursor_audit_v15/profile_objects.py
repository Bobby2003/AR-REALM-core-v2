"""Time the objects-only stages of the live stream on a replay clip.

Usage (from Relight): profile_objects.py <clip.npz> [repeats]
"""
import cProfile
import io
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, '.')
from objects_rt import ObjectTracker
from stream_room import Structure

clip = np.load(sys.argv[1])
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
fx, fy, cx, cy = clip['K']
intr = (fx, fy, cx, cy, 640, 480)
scene, tracker = Structure(intr), ObjectTracker(intr)
rgb, depth, poses = clip['rgb'], clip['depth'], clip['poses']
for i in range(5):
    scene.predict(rgb[i]); scene.predict(rgb[i], full=True)

base, full, upd = [], [], []
prof = cProfile.Profile()
for r in range(reps):
    tracker.clear()
    for i in range(len(rgb)):
        t = time.perf_counter(); scene.predict(rgb[i]); base.append(time.perf_counter() - t)
        t = time.perf_counter(); _, ids = scene.predict(rgb[i], full=True); full.append(time.perf_counter() - t)
        t = time.perf_counter()
        prof.enable()
        tracker.update(rgb[i], depth[i], poses[i], ids, i + 1, True, i == 0)
        prof.disable()
        upd.append(time.perf_counter() - t)

q = lambda a: 'p50 %6.1f  p95 %6.1f  mean %6.1f ms' % (np.median(a) * 1e3, np.percentile(a, 95) * 1e3, np.mean(a) * 1e3)
print('predict          ', q(base))
print('predict full=True', q(full))
print('tracker.update   ', q(upd))
s = io.StringIO()
pstats.Stats(prof, stream=s).sort_stats('cumulative').print_stats(25)
print(s.getvalue())
