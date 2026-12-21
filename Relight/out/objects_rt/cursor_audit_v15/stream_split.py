"""Split end-to-end latency of a bench run: Python packet time vs browser side.

Usage: stream_split.py <bench dir> [<bench dir> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def q(a):
    a = np.asarray(a, float)
    return f'p50 {np.median(a):7.1f}  p95 {np.percentile(a, 95):7.1f}  mean {a.mean():7.1f}'


for d in map(Path, sys.argv[1:]):
    rows = [json.loads(l) for l in (d / 'stream.jsonl').read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get('seq', 0) > 1]
    stamp = np.array([r['stamp'] for r in rows])
    ms = [r['ms'] for r in rows if 'ms' in r]
    span = (stamp[-1] - stamp[0]) / 1000
    print(d.name, 'packets', len(rows), 'span s', round(span, 1), 'stream fps', round((len(rows) - 1) / span, 2))
    print('  python ms/packet  ', q(ms))
    print('  packet interval ms', q(np.diff(stamp)))
    times = d / 'times.json'
    if times.exists():
        t = np.array(json.loads(times.read_text()), float)
        print('  browser latency   ', q(t[:, 2] - t[:, 1]), 'frames', len(t))
        by = {r['seq']: r.get('ms') for r in rows}
        net = [(c - s) - by[int(k)] for k, s, c in t if by.get(int(k)) is not None]
        print('  latency - python  ', q(net))
