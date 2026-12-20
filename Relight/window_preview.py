"""Offline fr1_room window insert. Render the archived photos or an exported RGB-D clip."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FINISHES = {"ivory": (208, 202, 185), "graphite": (68, 77, 82)}
STYLES = ("single", "cross", "transom")


# Fixed fit to the sash, not the surrounding wall. Reproduce with calibrate_window.py.
# Columns are right, down and towards the room. Keep the full clip optional.
CENTER = np.array([.56026661, -1.25702719, 3.00863935])
AXES = np.array([[.99793450, .01683908, -.06199335],
                 [.00839521, .92257069, .38573675],
                 [-.06368870, .38546046, -.92052375]])
HALF_WIDTH, HALF_HEIGHT = .673, .652
THICKNESS = .055


def rails(style):
    """Local box centres and half-sizes. Leave the original blinds between rails."""
    w, h, edge = HALF_WIDTH, HALF_HEIGHT, .128
    for sign in (-1, 1):
        yield (sign * (w - edge / 2), 0), (edge / 2, h)
        yield (0, sign * (h - edge / 2)), (w - edge, edge / 2)
    if style == "cross":
        yield (0, 0), (.029, h - edge)
        yield (0, 0), (w - edge, .029)
    elif style == "transom":
        yield (0, -.255), (w - edge, .036)
    elif style != "single":
        raise ValueError(f"Unknown style {style}")


def trace(shape, pose, intr, style):
    """Intersect camera rays with the extruded frame and return hit pixels, z and shading."""
    fx, fy, cx, cy = intr
    # Ray parameter is camera z (not Euclidean distance), as in tum_to_scene.py.
    origin = (pose[:3, 3] - CENTER) @ AXES
    if origin[2] <= THICKNESS:
        return None
    rotation = pose[:3, :3].T @ AXES
    y, x = np.indices(shape, dtype=np.float32)
    rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(y)), -1) @ rotation

    # Intersect the front and back of the common extrusion first. This also
    # limits the per-rail work to the projected window, even in a grazing view.
    dz = np.minimum(rays[..., 2], -1e-8)
    front = (THICKNESS - origin[2]) / dz
    back = -origin[2] / dz
    xy = origin[:2] + front[..., None] * rays[..., :2]
    travel = (back - front)[..., None] * rays[..., :2]
    roi = (rays[..., 2] < -1e-8) & (front > .05) & np.all(
        np.abs(xy) <= [HALF_WIDTH, HALF_HEIGHT] + np.abs(travel), axis=-1)
    if not roi.any():
        return None

    xy, travel = xy[roi], travel[roi]
    nearest = np.full(len(xy), np.inf)
    shade = np.zeros(len(xy))
    # Slab intersection along the segment front -> back. Parallel rays must
    # lie inside the slab; keep the nearest hit where two rails overlap.
    parallel = np.abs(travel) < 1e-10
    inv = np.divide(1., travel, out=np.zeros_like(travel), where=~parallel)
    for center, size in rails(style):
        offset = xy - center
        a, b = (-offset - size) * inv, (-offset + size) * inv
        enter = np.where(parallel, 0., np.minimum(a, b))
        leave = np.where(parallel, 1., np.maximum(a, b))
        t = np.maximum(0., enter.max(axis=1))
        hit = (t <= np.minimum(1., leave.min(axis=1))) & (t < nearest)
        hit &= ~np.any(parallel & (abs(offset) > size), axis=1)
        nearest[hit] = t[hit]
        # Approximate the bevel, glazing gasket and side faces in display space.
        margin = size - abs(offset[hit])
        edge = margin.min(axis=1)
        bevel = np.where(margin[:, 1] < margin[:, 0], np.sign(offset[hit, 1]), .3)
        shade[hit] = np.select(
            [t[hit] > 0, edge < .006, edge < .016, edge < .023],
            [.60, .39, .81 + .25 * bevel, 1.06], default=.94)
        # Soften the seams where the trim meets the sash and glazing.
        # Confine this approximate contact shading to the new geometry.
        shade[hit] *= 1. - .32 * np.exp(-np.maximum(edge, 0.) / .018)

    hit = np.isfinite(nearest)
    yy, xx = np.nonzero(roi)
    yy, xx = yy[hit], xx[hit]
    z = front[yy, xx] + nearest[hit] * (back[yy, xx] - front[yy, xx])
    return yy, xx, z, shade[hit]


def render(rgb, depth_mm, pose, intr, style="cross", finish="ivory", require_depth=False):
    """Return RGB and a diagnostic mask: red occluded, green visible, blue unknown."""
    if depth_mm is not None and depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Depth must be registered to RGB")
    result, debug = rgb.copy(), np.zeros_like(rgb)
    hits = trace(rgb.shape[:2], pose, intr, style)
    if hits is None:
        return result, debug
    yy, xx, z, shade = hits
    measured = np.zeros_like(z) if depth_mm is None else depth_mm[yy, xx] / 1000.
    unknown = measured == 0
    occluded = ~unknown & (measured < z - .02)
    debug[yy, xx] = np.stack((occluded, ~occluded & ~unknown, unknown), axis=1) * 255
    # Use the surroundings as a soft exposure cue. Restrict optical blur to
    # the editable footprint so even a one-pixel foreground wire is preserved.
    editable = ~occluded & ~(unknown & require_depth)
    y, x = yy[editable], xx[editable]
    if not len(y):
        return result, debug
    ambient = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (41, 41), 9)
    gain = shade[editable] * (.74 + .35 * ambient[y, x] / 255.)
    result[y, x] = np.clip(gain[:, None] * FINISHES[finish], 0, 255)
    result[y, x] = cv2.GaussianBlur(result, (7, 7), 1.4)[y, x]
    return result, debug


def frames(clip):
    if clip is None:
        folder = HERE / "out/stream/v22"
        for seq in (1000, 1004, 1200, 1203):
            meta = json.loads((folder / f"{seq}.json").read_text())
            photo = cv2.imdecode(np.fromfile(folder / f"{seq}-c.jpg", np.uint8), 1)
            if photo is None or photo.shape[:2] != tuple(meta["intr"][4:6][::-1]):
                raise ValueError(f"Invalid or mismatched archived photo {seq}")
            yield f"v22-{seq}", photo[:, :, ::-1], None, np.array(meta["T"]), meta["intr"][:4]
        return
    with np.load(clip, allow_pickle=False) as data:
        # The published sample groups every non-training frame as "heldout".
        # Preserve that label: it includes both test and unused frames.
        sample = "frame_ids" in data
        keys = ("frame_ids", "depth_mm") if sample else ("idx", "depth")
        labels = ["train", "heldout"] if sample else ["train", "test", "unused"]
        ids, splits, rgb, depth, poses, intr = (
            data[key] for key in (keys[0], "split", "rgb", keys[1], "poses", "K"))
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
                or np.any(ids < 0) or len(np.unique(ids)) != len(ids) or splits.shape != ids.shape
                or rgb.ndim != 4 or rgb.shape[0] != len(ids) or rgb.shape[-1] != 3
                or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:3]
                or depth.dtype != np.uint16 or poses.shape != (len(ids), 4, 4)
                or intr.shape != (4,) or not np.isfinite(poses).all()
                or not np.isfinite(intr).all() or np.any(intr[:2] <= 0)
                or not np.isin(splits, labels).all()):
            raise ValueError("Expected a registered RGB-D clip with original frame labels")
        for i, frame in enumerate(ids):
            yield f"{int(frame)}-{splits[i]}", rgb[i], depth[i], poses[i], intr


def preview(clip, out, style, finish, require_depth=False):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, rgb, depth, pose, intr in frames(clip):
        start = perf_counter()
        image, mask = render(rgb, depth, pose, intr, style, finish, require_depth)
        elapsed = (perf_counter() - start) * 1000
        changed = np.any(image != rgb, axis=2)
        editable = mask[:, :, 1] > 0
        if not require_depth:
            editable |= mask[:, :, 2] > 0
        red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
        rows.append({"name": name, "render_ms": round(elapsed, 2), "occluded": red,
                     "visible": green, "unknown": blue, "changed": int(changed.sum()),
                     "protected_changes": int((changed & ~editable).sum())})
        for suffix, pixels in (("rgb", image), ("mask", mask), ("compare", np.hstack([rgb, image]))):
            cv2.imencode(".png", pixels[:, :, ::-1])[1].tofile(out / f"{name}-{suffix}.png")
        print(f"{name}  occluded={red}  visible={green}  unknown={blue}")
    report = {"style": style, "finish": finish, "require_depth": require_depth, "frames": rows}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if any(row["protected_changes"] for row in rows):
        raise RuntimeError("Modified protected pixels; see review.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, help="Published window sample or export_object_clip.py NPZ")
    parser.add_argument("--out", type=Path, required=True, help="New directory for PNG outputs")
    parser.add_argument("--style", choices=STYLES, default="cross")
    parser.add_argument("--finish", choices=FINISHES, default="ivory")
    parser.add_argument("--require-depth", action="store_true", help="Keep unknown pixels unchanged")
    args = parser.parse_args()
    preview(args.clip, args.out, args.style, args.finish, args.require_depth)
