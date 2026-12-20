"""Offline desk finishes in the fr1_room RGB-D clip, optionally with chair and mug."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import chair_preview
import cup_preview
from window_preview import frames

HERE = Path(__file__).resolve().parent
# The main keyboard desk, in the same metre-scale coordinates as the cup.
# Plane equation: y - .03 x + .245 z = .727. The adjacent laptop desk is separate.
NORMAL = np.array([-.03, 1., .245])
LEVEL = .727


def desk_coordinates(shape, pose, intr):
    """Use a fixed world plane for texture coordinates even at depth holes."""
    fx, fy, cx, cy = intr
    y, x = np.ogrid[:shape[0], :shape[1]]
    rx, ry = (x - cx) / fx, (y - cy) / fy
    camera = pose[:3, 3]
    normal = NORMAL @ pose[:3, :3]
    denom = rx * normal[0] + ry * normal[1] + normal[2]
    z = np.divide(LEVEL - camera @ NORMAL, denom, out=np.zeros(shape), where=denom > .18)

    def world(i):
        return camera[i] + z * (rx * pose[i, 0] + ry * pose[i, 1] + pose[i, 2])

    return world(0), world(2), z, denom


@lru_cache(maxsize=2)
def texture(finish):
    if finish == "oak":
        path = HERE / "tex_wood.png"
    elif finish == "slate":
        path = HERE.parent / "ALL/Material/1/1_albedo.jpg"
    else:
        raise ValueError(f"Unknown finish {finish}")
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    if finish == "oak":
        # Remove the dark flooring joints before sampling the wood as veneer.
        seams = (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 65).astype(np.uint8)
        clean = cv2.inpaint(image, cv2.dilate(seams, np.ones((3, 3), np.uint8)), 4, cv2.INPAINT_TELEA)
        rgb = cv2.GaussianBlur(clean, (5, 5), .8)[:, :, ::-1].astype(np.float32)
        return rgb * .78 + rgb.mean(axis=2, keepdims=True) * .16
    # Keep the mineral veins in the existing texture, with a cool slate tint.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip((gray - gray.mean())[:, :, None] * 1.8 + [112, 132, 140], 0, 255).astype(np.float32)


def render(rgb, depth_mm, pose, intr, finish="oak", require_depth=False):
    """Return RGB and a mask of foreground (red), supported (green) and inferred (blue)."""
    if depth_mm is None or depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Registered desk depth required")
    u, v, z, denom = desk_coordinates(depth_mm.shape, pose, intr)
    area = (z > .3) & (z < 2.3) & (u > -.04) & (u < .797) & (v > -1.25) & (v < .21)
    result, mask = rgb.copy(), np.zeros_like(rgb)
    if not area.any():
        return result, mask
    # The thin white keyboard is almost coplanar with the desk. Reserve its
    # footprint even when keys are overexposed or below depth resolution.
    keyboard = ((u > .31) & (u + .10 * (v + 1.05) < .596)
                & (v > -1.067 + .32 * (u - .6)) & (v < -.568 + .17 * (u - .55)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(rgb, (9, 9), 2.)
    neutral = (smooth.max(axis=2) - smooth.min(axis=2) < 43) & (gray > 137)
    # Reject narrow dark wires and their softer edges before admitting any fill.
    wire = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), gray)
    ridge = cv2.subtract(cv2.blur(gray, (13, 13)), gray)
    surface = area & neutral & ~keyboard & (wire < 32) & (ridge < 20)
    error = (depth_mm * .001 - z) * denom
    # Estimate a small per-frame depth bias on the clear strip at the front.
    reference = surface & (u > .62) & (u < .76) & (abs(error) < .04)
    if reference.sum() < 150:
        return result, mask
    bias = np.clip(np.median(error[reference]), -.02, .02)
    foreground = area & (depth_mm > 0) & (error < bias - .022)
    core = surface & (depth_mm > 0) & (abs(error - bias) < .022)
    distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    inferred = surface & (depth_mm == 0) & (distance < 70)
    allowed = core | inferred
    count, labels = cv2.connectedComponents(allowed.astype(np.uint8))
    supported = np.bincount(labels[core], minlength=count) >= 180
    allowed &= supported[labels]
    mask[foreground, 0] = 255
    mask[allowed & core, 1] = 255
    mask[allowed & inferred, 2] = 255
    edit = allowed & (core | (not require_depth))
    # Keep the recorded illumination and shadows of desk objects. Texture
    # orientation follows the long side of the desk, not the camera.
    tex = texture(finish)
    scale = 1.65 if finish == "oak" else 1.25
    tx = ((v + 1.35) * tex.shape[1] / scale).astype(np.float32)
    ty = ((u + .1) * tex.shape[0] / scale).astype(np.float32)
    mapped = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mapped = cv2.GaussianBlur(mapped, (5, 5), .8)
    light = cv2.GaussianBlur(gray, (5, 5), 1.).astype(np.float32) / 238.
    # Approximate contact darkening on the desk side of solid object edges.
    contact = cv2.GaussianBlur((keyboard | foreground).astype(np.float32), (27, 27), 6.)
    light *= 1. - .44 * contact
    alpha = np.clip(cv2.distanceTransform(edit.astype(np.uint8), cv2.DIST_L2, 3) / 2., 0, 1)
    color = mapped[edit] * light[edit, None]
    result[edit] = np.clip(rgb[edit] + alpha[edit, None] * (color - rgb[edit]), 0, 255)
    return result, mask


def preview(clip, out, finish, require_depth, scene):
    sequence = list(frames(clip))
    if scene:
        matches = [cup_preview.locate(rgb, depth, pose, intr)
                   for _, rgb, depth, pose, intr in sequence]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (name, rgb, depth, pose, intr) in enumerate(sequence):
        image, mask = render(rgb, depth, pose, intr, finish, require_depth)
        protected = mask[:, :, 1] == 0 if require_depth else ~mask[:, :, 1:].any(axis=2)
        changed = np.any(image != rgb, axis=2)
        if np.any(protected & changed):
            raise RuntimeError(f"Unexpected edit outside desk in {name}")
        red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
        row = {"name": name, "occluded": red, "visible": green, "inferred": blue,
               "changed": int(changed.sum())}
        if scene:
            # Each locator sees the original capture. Overlay independent edits
            # onto the desk, never feeding the new finish back into segmentation.
            chair, _ = chair_preview.render(rgb, depth, pose, intr, finish="teal",
                                            pattern="plaid", require_depth=require_depth)
            cup, _ = cup_preview.render(rgb, depth, pose, intr, cup_preview.stabilized(matches, i),
                                        require_depth=require_depth)
            for key, layer in (("chair", chair), ("cup", cup)):
                overlay = np.any(layer != rgb, axis=2)
                image[overlay] = layer[overlay]
                row[key] = int(overlay.sum())
            if require_depth and np.any(image[depth == 0] != rgb[depth == 0]):
                raise RuntimeError(f"Unexpected edit in missing depth at {name}")
        for suffix, pixels in (("compare", np.hstack([rgb, image])), ("mask", mask)):
            cv2.imencode(".png", pixels[:, :, ::-1])[1].tofile(out / f"{name}-{suffix}.png")
        rows.append(row)
    report = {"finish": finish, "scene": scene, "require_depth": require_depth, "frames": rows}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Compared {len(rows)} frames, {sum(row['changed'] > 0 for row in rows)} desk edits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clip", type=Path, default=cup_preview.CLIP)
    parser.add_argument("--finish", choices=["oak", "slate"], default="oak")
    parser.add_argument("--require-depth", action="store_true")
    parser.add_argument("--scene", action="store_true", help="Also preview the chair and mug")
    args = parser.parse_args()
    preview(args.clip, args.out, args.finish, args.require_depth, args.scene)
