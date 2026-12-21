"""Run the repository's robustness suite on live object anchors and raw ADE labels."""
import argparse
import json
from pathlib import Path

import numpy as np

import verify_objects_rt as bench
from objects_rt import KINDS, ObjectTracker
from stream_room import Structure


def factory(intr):
    tracker = ObjectTracker(intr)

    def measure(rgb, depth, pose, ade, down, seq):
        # Same online initialization as the viewer, without privileged gravity.
        info, _ = tracker.update(rgb, depth, pose, ade, seq)
        return {kind: a['center'] for kind, a in info['anchors'].items()}

    return measure


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expect', choices=KINDS, action='append', default=[])
    args = ap.parse_args()
    dest = args.out / 'stability.json'
    if dest.exists():
        ap.error('Choose an output directory without a previous stability.json')
    clip = bench.load_clip(args.clip)
    rgb = clip[0]
    model = Structure([*map(float, clip[3]), rgb.shape[2], rgb.shape[1]])
    labels = np.stack([model.predict(image, full=True)[1] for image in rgb])
    runs = bench.evaluate(clip, labels, factory)
    issues = bench.failures(runs, args.expect)
    report = dict(method='ObjectTracker with Structure.predict(full=True)',
                  source=args.clip.name, failures=issues, runs=runs)
    args.out.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(dest, issues)
    return int(bool(issues))


if __name__ == '__main__':
    raise SystemExit(main())
