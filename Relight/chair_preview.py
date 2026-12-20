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
FABRICS = {"rust": (81, 48, 39), "teal": (30, 65, 61)}
# Approximate upholstery planes in the shared room coordinates, in metres.
# The back leans relative to the seat. The common lateral axis locks the weave.
BACK = np.array([.745, .31, -.592])
DOWN = np.array([.035, .98, .19])
WIDTH = np.cross(BACK, DOWN)
WIDTH /= np.linalg.norm(WIDTH)
PANELS = (
    (np.array([1.51, .86, -.98]), BACK, (.239, .227)),
    (np.array([1.35, 1.13, -.765]), DOWN, (.244, .248)),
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
    # A shallow bow towards the edges avoids ruler-straight stripes on
    # rounded upholstery. Keep the weave and checks in the same metric frame.
    u, v = u * (1. + .50 * v**2), v + .13 * u**2
    thread = np.cos((u + v) * (2 * np.pi / .008))
    color = light[:, None] * (.96 + .04 * thread[:, None]) * FABRICS[finish]
    if pattern == "plaid":
        for uv in (u, v):
            stripe = np.abs((uv + .04) % .08 - .04)
            color *= (1. - .26 * np.clip((.018 - stripe) / .008, 0, 1))[:, None]
            color += (light * np.exp(-.5 * (stripe / .0022)**2))[:, None] * [27, 24, 19]
    else:
        # A second, wider diagonal rib survives downsampling at grazing angles.
        color *= (1. + .09 * np.cos((u - v) * (2 * np.pi / .016)))[:, None]
    return color


def coverage_weight(mask, require_depth):
    # Evaluate support on the whole chair before editing either panel. A
    # missing strip at the sensor edge is unlike scattered holes at seams.
    supported = mask[:, :, 1] > 0
    inferred = mask[:, :, 2] > 0
    total = int(supported.sum() + inferred.sum())
    if not total:
        return 0.
    fraction = inferred.sum() / total
    if require_depth:
        distance = cv2.distanceTransform((~supported).astype(np.uint8), cv2.DIST_L2, 3)
        far = np.count_nonzero(inferred & (distance > 14)) / total
        return float(np.clip(min((.20 - fraction) / .08, (.05 - far) / .05), 0., 1.))
    return float(np.clip((.44 - fraction) / .19, 0., 1.))


def render(rgb, depth_mm, pose, intr, finish="rust", require_depth=False, pattern="twill"):
    """Re-cover only the blue seat and back, with a mask for visibility auditing."""
    if depth_mm is None or depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Registered chair depth required")
    depth = depth_mm * .001
    # Blur chroma before thresholding: single pixels on dark cloth are noisy.
    r, g, b = cv2.GaussianBlur(rgb, (7, 7), 1.6).astype(np.float32).transpose(2, 0, 1)
    blue = (b - g > 6) & (b - r > 1) & (r + g + b < 208)
    blue = cv2.morphologyEx(blue.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    blue = cv2.medianBlur(blue, 7) > 0
    # Retain broad folds and contact shadows while attenuating sensor noise.
    tone = .30 * r + .59 * g + .11 * b
    light = np.clip((tone + 3.) / 30., .20, 1.25) ** .85
    result = rgb.copy()
    mask = np.zeros_like(rgb)
    nearest = np.full(depth.shape, np.inf)
    fabric = np.zeros_like(rgb, dtype=np.float32)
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
        inferred = ((depth == 0) & (distance < 52)) | ((depth > z + .105) & (distance < 18))
        candidate = footprint & blue & (valid | inferred) & (z < nearest)
        count, labels = cv2.connectedComponents(candidate.astype(np.uint8))
        support = np.bincount(labels[core], minlength=count)
        candidate &= support[labels] >= 100
        mask[footprint & (depth > 0) & (depth < z - .105) & np.isinf(nearest), 0] = 255
        mask[candidate, 0] = 0
        mask[candidate, 1] = valid[candidate] * 255
        mask[candidate, 2] = inferred[candidate] * 255
        nearest[candidate] = z[candidate]
        fabric[candidate] = fabric_color(light[candidate], u[candidate], v[candidate], finish, pattern)

    weight = coverage_weight(mask, require_depth)
    if not weight:
        return result, mask
    edit = mask[:, :, 1] > 0 if require_depth else mask[:, :, 1:].any(axis=2)
    # Filter the projected weave at sensor scale, then transfer the original
    # luminance residual so local highlights, grain and folds survive.
    fabric[~edit] = rgb[~edit]
    if finish == "rust":
        # Ease the warm cloth into a dark binding beside preserved blue edges.
        # Use the silhouette of both panels, not individual depth holes.
        panels = cv2.morphologyEx(edit.astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((9, 9), np.uint8))
        inset = cv2.distanceTransform(panels, cv2.DIST_L2, 5)[edit]
        binding = np.clip((8. - inset) / 4., 0., 1.)[:, None]
        fabric[edit] *= 1. - binding * [.69, .49, .21]
    cloth = cv2.GaussianBlur(fabric, (7, 7), 1.35)
    residual = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) - tone
    # Tint from bright low-chroma surroundings, bounded for blown-out desks.
    white = (tone > 140) & (tone < 235) & (np.abs(r - b) < 35) & (np.abs(r - g) < 35)
    if white.sum() >= 100:
        neutral = rgb[white].mean(axis=0)
        cloth *= np.clip(neutral / neutral.mean(), .92, 1.08)
    cloth += .85 * residual[:, :, None]
    distance = cv2.distanceTransform(edit.astype(np.uint8), cv2.DIST_L2, 3)
    mix = weight * np.minimum(distance[edit, None] / 2., 1.)
    result[edit] = np.clip(cloth[edit] * mix + rgb[edit] * (1. - mix), 0, 255)
    return result, mask


def ease_coverage(samples):
    """Limit changes to 1/5 per frame, without carrying pixels across views."""
    pending = []
    previous = None
    ceiling = 1.
    for sample in samples:
        number = int(sample[0].split("-")[0])
        if previous is not None and number != previous + 1:
            yield from pending
            pending.clear()
            ceiling = 1.
        previous = number
        ceiling = min(sample[-1], ceiling + .2)
        # Four future frames suffice: the fifth cannot lower a weight <= 1.
        for i, (earlier, weight) in enumerate(pending):
            limit = ceiling + .2 * (len(pending) - i)
            if limit < weight:
                pending[i] = (earlier, limit)
        pending.append((sample, ceiling))
        if len(pending) == 5:
            yield pending.pop(0)
    yield from pending


def preview(clips, out, finish="rust", require_depth=False, pattern="twill"):
    out.mkdir(parents=True, exist_ok=False)
    rows = []

    def samples(clip):
        for name, rgb, depth, pose, intr in frames(clip):
            image, mask = render(rgb, depth, pose, intr, finish, require_depth, pattern)
            yield name, rgb, image, mask, coverage_weight(mask, require_depth)

    for clip in clips:
        for (name, rgb, image, mask, coverage), weight in ease_coverage(samples(clip)):
            if (out / f"{name}-compare.png").exists():
                raise ValueError(f"Duplicate source frame {name}")
            if weight < coverage:
                mix = weight / coverage
                image = cv2.addWeighted(image, mix, rgb, 1. - mix, 0.)
            changed = (image != rgb).any(axis=2)
            protected = mask[:, :, 1] == 0 if require_depth else ~mask[:, :, 1:].any(axis=2)
            red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
            if (protected & changed).any():
                raise RuntimeError(f"Modified protected pixels in {name}")
            rows.append({"name": name, "occluded": red, "visible": green,
                         "inferred": blue, "changed": int(changed.sum()),
                         "inferred_changed": int(np.count_nonzero(changed & (mask[:, :, 2] > 0))),
                         "coverage_weight": round(coverage, 3),
                         "applied_weight": round(weight, 3)})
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
