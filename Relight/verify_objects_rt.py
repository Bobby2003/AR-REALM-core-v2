"""Replay object tracking under controlled input changes, with one ADE pass.

All comparisons use the same source image, even when replaying a subset or
running backwards. Coverage is not precision or recall: no ground truth
object boxes are assumed. See out/objects_rt/robustness.md for usage.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

KINDS = ("window", "desk", "chair", "cup")
GROUPS = {"desk": [15, 33], "chair": [19, 30, 31, 75], "window": [8, 63, 18]}


def load_clip(path):
    """Read either a live_scan replay or a repository RGB-D sample."""
    with np.load(path, allow_pickle=False) as src:
        rgb = src["rgb"]
        depth = src["depth"] if "depth" in src else src["depth_mm"]
        poses = src["poses"]
        k = src["K"].ravel()
        split = src.get("split")
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[3] != 3 or not len(rgb):
        raise ValueError("expected nonempty uint8 RGB frames")
    if depth.dtype != np.uint16 or depth.shape != rgb.shape[:3]:
        raise ValueError("expected aligned uint16 millimetre depth")
    if poses.shape != (len(rgb), 4, 4) or not np.isfinite(poses).all():
        raise ValueError("expected finite camera-to-world poses per frame")
    if k.size != 4 or not np.isfinite(k).all() or min(k[:2]) <= 0:
        raise ValueError("K must be [fx, fy, cx, cy]")
    if split is not None and split.shape != (len(rgb),):
        raise ValueError("expected one split label per frame")
    return rgb, depth, poses, k, split


def schedules(count, split):
    """Index from zero within the supplied clip. Each run is a cold start."""
    indices = np.arange(count)
    yield "base", indices
    yield "rigid", indices
    for start in sorted({count // 3, 2 * count // 3} - {0}):
        yield f"start_{start}", indices[start:]
    yield "reverse", indices[::-1]
    yield "stride3", indices[::3]
    yield "resize", indices
    yield "noise", indices
    if split is not None:
        heldout = indices[np.isin(split, ("test", "heldout"))]
        if heldout.size:
            yield "heldout", heldout


def world_change():
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(np.array([0.71, -1.03, 0.36]))[0]
    transform[:3, 3] = [2.4, -0.72, -1.35]
    return transform


def resized_intrinsics(k, width, height):
    """Use pixel centres, like INTER_LINEAR / INTER_NEAREST_EXACT."""
    w, h = round(width * 0.375) * 2, round(height * 0.375) * 2
    sx, sy = w / width, h / height
    fx, fy, cx, cy = map(float, k)
    return [fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5, w, h]


def perturb(depth, index):
    # Independent of run order. Never invent returns in sensor holes.
    rng = np.random.default_rng(index)
    jitter = rng.normal(0, 5, depth.shape)
    out = np.clip(np.rint(depth + jitter), 1, 65535).astype("H")
    out[(depth == 0) | (rng.random(depth.shape) < 0.03)] = 0
    return out


def compare(baseline, trial):
    """Compare per-kind centres in camera space and expose one-sided misses."""
    result = {}
    for kind in KINDS:
        ref = {i for i in trial if kind in baseline[i]}
        found = {i for i, row in trial.items() if kind in row}
        both = sorted(ref & found)
        errors = [np.linalg.norm(trial[i][kind] - baseline[i][kind]) for i in both]
        result[kind] = {
            "base_present": len(ref),
            "present": len(found),
            "both": len(both),
            "missed": len(ref - found),
            "added": len(found - ref),
            "missed_examples": sorted(ref - found)[:5],
            "added_examples": sorted(found - ref)[:5],
            "worst_index": both[int(np.argmax(errors))] if both else None,
            "center_p95_mm": round(1000 * float(np.percentile(errors, 95)), 2) if both else None,
            "center_max_mm": round(1000 * float(max(errors)), 2) if both else None,
        }
    return result


def camera_centers(objects, pose):
    """Convert world anchors to a common observed frame before comparison."""
    centers = {}
    for kind, center in objects.items():
        point = np.asarray(center, dtype=float)
        if kind not in KINDS or point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"invalid {kind} anchor")
        centers[kind] = pose[:3, :3].T @ (point - pose[:3, 3])
    return centers


def centroid_control(intr):
    """Numerical control only: mean measured support, including false labels.

    Deliberately has no tracking, scene priors or geometry rejection. This
    checks the replay and comparison math independently of object detection.
    """
    fx, fy, cx, cy, w, h = intr
    y, x = np.mgrid[:h:2, :w:2]
    ray = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=2)
    lut = np.zeros(150, "B")
    for code, ids in enumerate(GROUPS.values(), 1):
        lut[ids] = code

    def measure(image, depth, pose, ade, down, seq):
        z = depth[::2, ::2]
        grouped = lut[ade]
        result = {}
        for code, kind in enumerate(GROUPS, 1):
            mask = (grouped == code) & (z > 0)
            if mask.sum() < 0.008 * z.size:
                continue
            points = ray[mask] * (z[mask, None] * 0.001)
            result[kind] = (points @ pose[:3, :3].T + pose[:3, 3]).mean(axis=0)
        return result

    return measure


def baseline_motion(rows, poses):
    """Static-scene diagnostic. Compare adjacent observations, never across a gap."""
    summary = {}
    for kind in KINDS:
        points = {
            i: poses[i, :3, :3] @ row[kind] + poses[i, :3, 3] for i, row in rows.items() if kind in row
        }
        steps = [np.linalg.norm(point - points[i - 1]) for i, point in points.items() if i - 1 in points]
        summary[kind] = {
            "indices": list(points),
            "adjacent_pairs": len(steps),
            "step_p95_mm": round(1000 * float(np.percentile(steps, 95)), 2) if steps else None,
        }
    return summary


def validate_labels(depth, labels):
    n, h, w = depth.shape
    if h % 2 or w % 2 or min(h, w) < 4:
        raise ValueError("expected even RGB-D dimensions of at least 4 pixels")
    if labels.dtype != np.uint8 or labels.shape != (n, h // 2, w // 2) or labels.max() >= 150:
        raise ValueError("expected one uint8 ADE-150 label map per RGB-D frame")


def evaluate(clip, labels, factory):
    rgb, depth, poses, k, split = clip
    n, h, w = depth.shape
    validate_labels(depth, labels)
    report = {}
    for variant, indices in schedules(n, split):
        resize = variant == "resize"
        intr = resized_intrinsics(k, w, h) if resize else [*map(float, k), w, h]
        transform = world_change() if variant == "rigid" else np.eye(4)
        tracker = factory(intr)
        rows, timings = {}, []
        last_present = False
        for step, index in enumerate(indices):
            i = int(index)
            image, z, ade = rgb[i], depth[i], labels[i]
            pose = transform @ poses[i]
            if resize:
                size = int(intr[-2]), int(intr[-1])
                image = cv2.resize(image, size)
                z = cv2.resize(z, size, interpolation=cv2.INTER_NEAREST_EXACT)
                ade = cv2.resize(
                    ade, (size[0] // 2, size[1] // 2), interpolation=cv2.INTER_NEAREST_EXACT
                )
            if variant == "noise":
                z = perturb(z, i)
            # Preserve gaps for dropped frames, but start each cold replay at one.
            seq = step * (3 if variant == "stride3" else 1) + 1
            start = perf_counter()
            objects = tracker(image, z, pose, ade, transform[:3, 1], seq)
            timings.append((perf_counter() - start) * 1000)
            rows[i] = camera_centers(objects, pose)
            last_present = bool(objects)
        if variant == "base":
            baseline = rows
        report[variant] = {
            "frames": len(rows),
            "step_p95_ms": round(float(np.percentile(timings, 95)), 2),
            "objects": compare(baseline, rows),
            "blank_after_present": last_present,
            "blank_leaks": [],
        }
        if variant == "base":
            report[variant]["motion"] = baseline_motion(rows, poses)
        # Switch to an empty stream without a reset. A grace period may
        # preserve an identity internally, but not a visible replacement.
        for gap in (1, 2, 12):
            leaked = tracker(
                np.zeros_like(image),
                np.zeros_like(z),
                pose,
                np.zeros_like(ade),
                transform[:3, 1],
                seq + gap,
            )
            if leaked:
                report[variant]["blank_leaks"].append({"gap": gap, "kinds": sorted(leaked)})
    return report


def infer_ade(rgb, model):
    """CPU reference path matching stream_room's raw argmax before the LUT."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    key = session.get_inputs()[0].name
    n, h, w, _ = rgb.shape
    result = np.empty((n, h // 2, w // 2), "B")
    for i, image in enumerate(rgb):
        x = cv2.resize(image, (512, 512)).astype("f")
        x -= np.array([123.675, 116.28, 103.53], "f")
        x /= np.array([58.395, 57.12, 57.375], "f")
        logits = session.run(None, {key: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0]
        if logits.shape[:2] != (1, 150):
            raise ValueError("expected ADE-150 logits [1,150,H,W]")
        result[i] = cv2.resize(
            logits[0].argmax(0).astype("B"), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST
        )
    return result


def semantic_summary(labels):
    """Raw semantic support, useful even before installing a tracker."""
    groups = {**GROUPS, "bottle_glass_vase": [98, 147, 135], "sidewalk": [11], "booth": [88]}
    result = {}
    for kind, ids in groups.items():
        areas = np.array([np.isin(frame, ids).sum() for frame in labels])
        result[kind] = {
            "median_px": float(np.median(areas)),
            "max_px": int(areas.max()),
            "frames_ge_0.8pct": int((areas >= labels[0].size * 0.008).sum()),
        }
    return result


def failures(report, expected, checks=()):
    issues = []
    for kind in KINDS:
        stats = report["rigid"]["objects"][kind]
        if kind in expected and not stats["base_present"]:
            issues.append(f"{kind}: no baseline detections")
        if stats["missed"] or stats["added"] or (stats["center_max_mm"] or 0) > 10:
            issues.append(f"{kind}: changed under rigid transform")
    if not any(s["present"] for s in report["base"]["objects"].values()):
        issues.append("no baseline detections, invariance untested")
    for name, run in report.items():
        if run["blank_leaks"]:
            issues.append(f"{name}: visible object after empty input")
    for check in checks:
        needs_reset = check["mode"] in ("reset", "lost", "scene_cut")
        if check["remaining"] or check["mask_pixels"] or (needs_reset and not check["restarted"]):
            issues.append(f"{check['mode']}: failed transition after source index {check['index']}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="report directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ade", type=Path, help="cached N x H/2 x W/2 uint8 class IDs (.npy)")
    source.add_argument(
        "--onnx",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "RealityEdit/indoor_ade512.onnx",
    )
    parser.add_argument("--expect", choices=list(GROUPS), action="append", default=[])
    parser.add_argument(
        "--semantics-only", action="store_true", help="prepare cache without the tracker"
    )
    args = parser.parse_args()
    if args.semantics_only and args.expect:
        parser.error("--expect requires a tracker run")
    clip = load_clip(args.clip)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.ade:
        labels = np.load(args.ade, allow_pickle=False)
    else:
        labels = infer_ade(clip[0], args.onnx)
        np.save(args.out / "ade.npy", labels)
    validate_labels(clip[1], labels)
    report = {
        "clip": args.clip.name,
        "source": (args.ade or args.onnx).name,
        "frames": len(labels),
        "grid_hw": list(labels.shape[1:]),
        "semantics": semantic_summary(labels),
    }
    if not args.semantics_only:
        report["method"] = "semantic centroid control only"
        report["runs"] = evaluate(clip, labels, centroid_control)
        report["failures"] = failures(report["runs"], args.expect)
    name = "semantics.json" if args.semantics_only else "robustness.json"
    path = args.out / name
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    for message in report.get("failures", []):
        print(message)
    return int(bool(report.get("failures")))


if __name__ == "__main__":
    raise SystemExit(main())
