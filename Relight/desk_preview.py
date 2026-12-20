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
    if finish == "slate":
        # Fixed world-space mineral clouds, finer inclusions and grain. Avoid
        # magnifying the folds in the old nearly uniform albedo photograph.
        rng = np.random.default_rng(28)
        tone = np.zeros((1024, 1024), np.float32)
        for size, strength in ((14, 6), (55, 5), (180, 8), (480, 14), (1024, 23)):
            field = rng.standard_normal((size, size), dtype=np.float32)
            tone += strength * cv2.resize(field, tone.shape, interpolation=cv2.INTER_CUBIC)
        return (tone[:, :, None] + [127, 126, 125]).astype(np.float32)
    if finish != "oak":
        raise ValueError(f"Unknown finish {finish}")
    path = HERE / "tex_wood.png"
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    # Recover the grain without the orange cast and deep flooring joints.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    seams = cv2.dilate((gray < 75).astype(np.uint8), np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(gray, seams, 4, cv2.INPAINT_TELEA).astype(np.float32)
    grain = np.clip(clean - clean.mean(), -48, 48)
    return (grain[:, :, None] * .55 + [151, 123, 102]).astype(np.float32)


def render(rgb, depth_mm, pose, intr, finish="oak", require_depth=False):
    """Return RGB and a mask of foreground (red), supported (green) and inferred (blue)."""
    if depth_mm is None or depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Registered desk depth required")
    u, v, z, denom = desk_coordinates(depth_mm.shape, pose, intr)
    area = (z > .3) & (z < 2.3) & (u > -.04) & (u < .797) & (v > -1.24) & (v < .21)
    result, mask = rgb.copy(), np.zeros_like(rgb)
    if not area.any():
        return result, mask
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ridge = cv2.subtract(cv2.blur(gray, (13, 13)), gray)
    # Snap the near edge of the almost coplanar keyboard to its shadow.
    # The depth sensor alone cannot resolve the base or the pale keys.
    front = u + .085 * (v + 1.05)
    seam = (v > -1.036) & (v < -.61) & (abs(front - .594) < .013) & (ridge > 12)
    lip = np.median(front[seam]) if seam.sum() >= 100 else .594
    keyboard = ((u > .294) & (front < lip)
                & (v > -1.067 + .16 * (u - .6)) & (v < -.565 + .11 * (u - .55)))
    # The monitor sits on a diagonal stack of white paper. A depth-only veto
    # fragments this thin object along the right sensor border.
    paper = (v > -.593) & (u < .164 + .61 * (v + .593)) & (v < -.34 + .46 * (.32 - u))
    smooth = cv2.GaussianBlur(rgb, (5, 5), 1.)
    r, g, b = smooth.astype(np.int16).transpose(2, 0, 1)
    note = (v > -.31) & (g - b > 23) & (g > r - 5)
    note = cv2.medianBlur(note.astype(np.uint8), 5) > 0
    neutral = (np.ptp(smooth, axis=2) < 47) & (gray > 112)
    # Bright warm fringes below the keyboard can have a very weak blue
    # channel. Keep the saturated stationery and the cable itself protected.
    neutral |= (v < -.5) & (r > 155) & (g > 132) & (r > g) & (r - g < 45) & (b < g + 30)
    # Reject narrow dark wires and their softer edges before admitting any fill.
    wire = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), gray)
    under_lip = (front >= lip) & (front < lip + .025) & (v > -1.06) & (v < -.57)
    cable = ((wire >= 32) | (ridge >= 20)) & (~under_lip | (wire >= 60))
    objects = keyboard | paper | note | ~neutral | cable
    surface = area & ~objects
    error = (depth_mm * .001 - z) * denom
    # Estimate a small per-frame depth bias on the clear strip at the front.
    reference = surface & (u > .62) & (u < .76) & (abs(error) < .04)
    if reference.sum() < 150:
        return result, mask
    bias = np.clip(np.median(error[reference]), -.02, .02)
    foreground = area & (depth_mm > 0) & (error < bias - .022)
    core = surface & (depth_mm > 0) & ~foreground & (error - bias < .030)
    distance = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 3)
    # In motion the depth step at the rear seam can lag the RGB edge. Keep
    # the extension on the desk side and never cross a measured occluder.
    rear = ((v < -1.14) & (u < .77) & (error - bias >= .030)
            & (error - bias < .065) & (distance < 13))
    inferred = surface & (((depth_mm == 0) & (distance < 70)) | rear)
    allowed = core | inferred
    count, labels = cv2.connectedComponents(allowed.astype(np.uint8))
    supported = np.bincount(labels[core], minlength=count) >= 180
    allowed &= supported[labels]
    mask[foreground, 0] = 255
    mask[allowed & core, 1] = 255
    mask[allowed & inferred, 2] = 255
    # Reject partial slabs instead of painting up to a vertical sensor cutoff.
    # Count even holes too wide for the normal 70 px extension.
    measured = np.count_nonzero(allowed & core)
    if not measured:
        return result, mask
    if require_depth:
        missing = (depth_mm == 0) & surface
        if missing.sum() > .10 * measured or np.count_nonzero(allowed & missing) > .06 * measured:
            return result, mask
    edit = allowed & (core | (not require_depth))
    # Keep the recorded illumination and shadows of desk objects. Texture
    # orientation follows the long side of the desk, not the camera.
    tex = texture(finish)
    tx = ((v + 1.27) * tex.shape[1] / 1.52).astype(np.float32)
    ty = ((u + .1) * tex.shape[0] / .95).astype(np.float32)
    mapped = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mapped = cv2.GaussianBlur(mapped, (9, 9), 1.1 if finish == "oak" else .85)
    # Transfer low-frequency illumination, ambient tint and camera grain.
    base = cv2.GaussianBlur(gray, (9, 9), 2.).astype(np.float32)
    shade = base / 238.
    blockers = (area & (objects | foreground)).astype(np.float32)
    contact = cv2.GaussianBlur(blockers, (13, 13), 2.6)
    penumbra = cv2.GaussianBlur(blockers, (41, 41), 9.)
    shadow = np.maximum(.24, 1. - .66 * contact - .4 * penumbra)
    color = mapped[edit] * shade[edit, None]
    color += .45 * (smooth[edit].astype(np.float32) - base[edit, None])
    # Blur across the silhouette only towards the desk. Never modify props.
    layer = rgb.astype(np.float32)
    layer[edit] = color
    edge = cv2.GaussianBlur(layer, (11, 11), 2.1)
    feather = cv2.GaussianBlur((~edit).astype(np.float32), (13, 13), 2.6)
    blend = np.minimum(2.8 * feather[edit, None], .94)
    grain = (rgb[edit].astype(np.float32) - smooth[edit]).clip(-12, 12)
    shaded = (color + blend * (edge[edit] - color)) * shadow[edit, None]
    result[edit] = np.clip(shaded + .85 * grain, 0, 255)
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
               "changed": int(changed.sum()),
               "inferred_changes": int(np.count_nonzero(changed & (mask[:, :, 2] > 0))),
               "missing_depth_changes": int(np.count_nonzero(changed & (depth == 0))),
               "protected_changes": int(np.count_nonzero(protected & changed))}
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
