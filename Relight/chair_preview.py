"""Preview a change of upholstery on the fr1_room office chair using its two RGB-D clips."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from window_preview import frames

SAMPLES = Path(__file__).resolve().parents[1] / "temp/tum/samples"
CLIPS = (SAMPLES / "chair_540/chair_clip_520_570.npz",
         SAMPLES / "chair_666/chair_clip_640_700.npz")
FABRICS = {"rust": (155, 74, 45), "teal": (29, 115, 114)}
# Approximate upholstery planes in the shared room coordinates, in metres.
# The back leans relative to the seat. The common lateral axis locks the weave.
BACK = np.array([.745, .31, -.592])
DOWN = np.array([.035, .98, .19])
WIDTH = np.cross(BACK, DOWN)
WIDTH /= np.linalg.norm(WIDTH)
PANELS = (
    (np.array([1.51, .86, -.98]), BACK, (.231, .222)),
    (np.array([1.35, 1.13, -.765]), DOWN, (.241, .244)),
)


def panel_coordinates(shape, pose, intr, center, normal):
    """Intersect unnormalized OpenCV rays with one surface, preserving camera z."""
    fx, fy, cx, cy = intr
    origin = pose[:3, 3] - center
    vertical = np.cross(WIDTH, normal)
    vertical /= np.linalg.norm(vertical)
    basis = np.column_stack((WIDTH, vertical, normal))
    rotation = pose[:3, :3].T @ basis
    y, x = np.ogrid[:shape[0], :shape[1]]
    x, y = (x - cx) / fx, (y - cy) / fy
    u, v, w = origin @ basis

    def direction(axis):
        return x * rotation[0, axis] + y * rotation[1, axis] + rotation[2, axis]

    denominator = direction(2)
    z = np.divide(-w, denominator, out=np.zeros(shape), where=np.abs(denominator) > .1)
    return u + z * direction(0), v + z * direction(1), z


def fabric_color(light, u, v, finish, pattern):
    # The pattern repeats in metres and follows the seat and back independently.
    thread = np.cos((u + v) * (2 * np.pi / .012))
    color = light[:, None] * (.90 + .022 * thread[:, None]) * FABRICS[finish]
    if pattern == "plaid":
        for uv in (u, v):
            stripe = np.abs((uv + .04) % .08 - .04)
            color *= (1. - .26 * np.clip((.016 - stripe) / .005, 0, 1))[:, None]
            color += (light * np.clip((.003 - stripe) / .002, 0, 1))[:, None] * [54, 49, 37]
    return color


def render(rgb, depth_mm, pose, intr, finish="rust", require_depth=False, pattern="twill"):
    """Re-cover only the blue seat and back, with a mask for visibility auditing."""
    if depth_mm is None or depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Registered chair depth required")
    depth = depth_mm * .001
    # Blur chroma before thresholding: single pixels on dark cloth are noisy.
    r, g, b = cv2.GaussianBlur(rgb, (9, 9), 2).astype(np.float32).transpose(2, 0, 1)
    blue = (b - g > 7) & (b - r > 1) & (r + g + b < 200)
    blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    blue = cv2.medianBlur(blue, 7) > 0
    # Retain broad folds and contact shadows while attenuating sensor noise.
    light = np.clip((.30 * r + .59 * g + .11 * b + 4.) / 28., .25, 1.3) ** .78
    result = rgb.copy()
    mask = np.zeros_like(rgb)
    nearest = np.full(depth.shape, np.inf)
    for center, normal, (half_w, half_h) in PANELS:
        u, v, z = panel_coordinates(depth.shape, pose, intr, center, normal)
        # Rounded envelope around the curved cushion, with a 5 cm corner radius.
        du = np.maximum(abs(u) - half_w + .05, 0.)
        dv = np.maximum(abs(v) - half_h + .05, 0.)
        footprint = (z > .15) & (z < 3.) & (du * du + dv * dv < .05 ** 2)
        valid = (depth > 0) & (np.abs(depth - z) < .105)
        core = footprint & valid & blue
        if core.sum() < 100:
            continue
        # Near the edge of a dark cushion, the sensor can report the wall
        # behind it. Allow a narrow extension, never across a nearer surface.
        distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
        inferred = ((depth == 0) & (distance < 70)) | ((depth > z + .105) & (distance < 18))
        candidate = footprint & blue & (valid | inferred) & (z < nearest)
        count, labels = cv2.connectedComponents(candidate.astype(np.uint8))
        support = np.bincount(labels[core], minlength=count)
        candidate &= support[labels] >= 100
        mask[footprint & (depth > 0) & (depth < z - .105) & np.isinf(nearest), 0] = 255
        mask[candidate, 0] = 0
        mask[candidate, 1] = valid[candidate] * 255
        mask[candidate, 2] = inferred[candidate] * 255
        nearest[candidate] = z[candidate]
        edit = candidate & (valid | (not require_depth))
        # A nearer inferred patch can supersede an earlier panel in strict mode.
        result[candidate & ~edit] = rgb[candidate & ~edit]
        color = fabric_color(light[edit], u[edit], v[edit], finish, pattern)
        # Fade to the original dark piping at the silhouette.
        distance = cv2.distanceTransform(edit.astype(np.uint8), cv2.DIST_L2, 3)
        mix = np.minimum(distance[edit, None] / 5., 1.)
        result[edit] = np.clip(color * mix + rgb[edit] * (1. - mix), 0, 255)
    return result, mask


def preview(clips, out, finish="rust", require_depth=False, pattern="twill"):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for clip in clips:
        for name, rgb, depth, pose, intr in frames(clip):
            if (out / f"{name}-compare.png").exists():
                raise ValueError(f"Duplicate source frame {name}")
            image, mask = render(rgb, depth, pose, intr, finish, require_depth, pattern)
            changed = (image != rgb).any(axis=2)
            protected = mask[:, :, 1] == 0 if require_depth else ~mask[:, :, 1:].any(axis=2)
            red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
            if (protected & changed).any():
                raise RuntimeError(f"Modified protected pixels in {name}")
            rows.append({"name": name, "occluded": red, "visible": green,
                         "inferred": blue, "changed": int(changed.sum())})
            for kind, data in (("compare", np.hstack([rgb, image])), ("mask", mask)):
                cv2.imencode(".png", data[:, :, ::-1])[1].tofile(out / f"{name}-{kind}.png")
    report = {"finish": finish, "pattern": pattern, "require_depth": require_depth, "frames": rows}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Compared {len(rows)} frames, {sum(row['changed'] > 0 for row in rows)} with edits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clip", type=Path, action="append", help="Default: both chair samples")
    parser.add_argument("--finish", choices=FABRICS, default="rust")
    parser.add_argument("--pattern", choices=["twill", "plaid"], default="twill")
    parser.add_argument("--require-depth", action="store_true")
    args = parser.parse_args()
    preview(args.clip or CLIPS, args.out, args.finish, args.require_depth, args.pattern)
