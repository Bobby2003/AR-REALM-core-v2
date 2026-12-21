"""Run the repository's robustness suite on live object anchors and raw ADE labels."""
import argparse
import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

import verify_objects_rt as bench
from objects_rt import KINDS, ObjectTracker
from stream_room import Structure


def factory(intr):
    tracker = ObjectTracker(intr)

    def measure(rgb, depth, pose, ade, down, seq):
        # Same online initialization as the viewer, without privileged gravity.
        info, mask = tracker.update(rgb, depth, pose, ade, seq)
        if not info['anchors'] and mask.any():
            raise ValueError(f'orphan object mask at replay step {seq}')
        return {kind: a['center'] for kind, a in info['anchors'].items()}

    return measure


def transition_checks(clip, labels):
    """Branch from actual visible frames. Each control starts with identical history."""
    rgb, depth, poses, k, _ = clip
    _, h, w = depth.shape
    tracker = ObjectTracker([*map(float, k), w, h])
    seen: set[str] = set()
    checks = []
    for i, (image, z, pose, ade) in enumerate(zip(rgb, depth, poses, labels, strict=True)):
        info, _ = tracker.update(image, z, pose, ade, i + 1)
        if seen.issuperset(info["anchors"]):
            continue
        seen.update(info["anchors"])
        # Force a large photometric and metric change at the *same* pose.
        dark = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) < 128
        changed = np.repeat((dark.astype("B") * 255)[:, :, None], 3, axis=2)
        far = np.where(z > 2000, 750, 3000).astype("H")
        blank = np.zeros_like(ade)
        for mode, color, mm, ids in (
            ("reset", image, z, ade),
            ("lost", image, z, ade),
            ("scene_cut", changed, far, blank),
            ("no_target", image, z, blank),
            ("no_depth", image, np.zeros_like(z), ade),
        ):
            after, mask = deepcopy(tracker).update(
                color, mm, pose, ids, i + 2, good=mode != "lost", reset=mode == "reset"
            )
            restarted = after["generation"] > info["generation"]
            checks.append(
                {
                    "index": i,
                    "before": sorted(info["anchors"]),
                    "mode": mode,
                    "restarted": restarted,
                    "remaining": sorted(after["anchors"]),
                    "mask_pixels": int(np.count_nonzero(mask)),
                }
            )
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', type=Path, required=True)
    ap.add_argument('--ade', type=Path, help='Cached half-resolution uint8 ADE IDs from verify_objects_rt.py')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expect', choices=KINDS, action='append', default=[])
    args = ap.parse_args()
    dest = args.out / 'stability.json'
    if dest.exists():
        ap.error('Choose an output directory without a previous stability.json')
    clip = bench.load_clip(args.clip)
    rgb = clip[0]
    if args.ade:
        labels = np.load(args.ade, allow_pickle=False)
    else:
        model = Structure([*map(float, clip[3]), rgb.shape[2], rgb.shape[1]])
        labels = np.stack([model.predict(image, full=True)[1] for image in rgb])
    runs = bench.evaluate(clip, labels, factory)
    checks = transition_checks(clip, labels)
    issues = bench.failures(runs, args.expect, checks)
    method = 'cached ADE' if args.ade else 'Structure.predict(full=True)'
    report = {
        'method': 'ObjectTracker with ' + method, 'source': args.clip.name,
        'failures': issues, 'runs': runs, 'transitions': checks,
    }
    if args.ade:
        report['ade'] = args.ade.name
    args.out.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(dest, issues)
    return int(bool(issues))


if __name__ == '__main__':
    raise SystemExit(main())
