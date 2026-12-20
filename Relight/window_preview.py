"""Offline fr1_room window insert. Render the archived photos or an exported RGB-D clip."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FINISHES = {"ivory": (240, 232, 221), "graphite": (75, 79, 87)}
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


def trace(shape, pose, intr, style, wood=None, fittings=None, dividers=None):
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
    bounds = np.abs(xy) <= [HALF_WIDTH, HALF_HEIGHT] + np.abs(travel)
    casing = np.zeros(shape, bool)
    if wood is not None:
        # The original jambs are shared by adjacent panes and extend much
        # farther than the sash. Refinish the actual wood, not a solid box
        # across the blind cords, latch or neighbouring glass.
        u, v = np.abs(xy).transpose(2, 0, 1)
        # Fit a continuous side moulding, then pick up narrow strips left by
        # the real, slightly uneven casing along its perimeter.
        casing = (u > .65) & (u < .926) & (v < HALF_HEIGHT)
        casing |= wood & (u < .949) & (v < .677) & ((u > .49) | (v > .49))
        if fittings is not None:
            casing &= ~fittings
    roi = (rays[..., 2] < -1e-8) & (front > .05) & (bounds.all(axis=-1) | casing)
    if not roi.any():
        return None

    xy, travel = xy[roi], travel[roi]
    nearest = np.full(len(xy), np.inf)
    shade = np.zeros(len(xy))
    bars = np.zeros(len(xy), bool)
    # Slab intersection along the segment front -> back. Parallel rays must
    # lie inside the slab; keep the nearest hit where two rails overlap.
    parallel = np.abs(travel) < 1e-10
    inv = np.divide(1., travel, out=np.zeros_like(travel), where=~parallel)
    for index, (center, size) in enumerate(rails(style)):
        offset = xy - center
        a, b = (-offset - size) * inv, (-offset + size) * inv
        enter = np.where(parallel, 0., np.minimum(a, b))
        leave = np.where(parallel, 1., np.maximum(a, b))
        t = np.maximum(0., enter.max(axis=1))
        hit = (t <= np.minimum(1., leave.min(axis=1))) & (t < nearest)
        hit &= ~np.any(parallel & (abs(offset) > size), axis=1)
        nearest[hit] = t[hit]
        bars[hit] = index >= 4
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

    trim = casing[roi] & ~np.isfinite(nearest)
    nearest[trim] = 0.
    trim_u = np.abs(xy[trim, 0])
    groove = np.exp(-((trim_u - .81) / .013) ** 2)
    bead = np.exp(-((trim_u - .83) / .016) ** 2)
    shade[trim] = .94 - .25 * groove + .14 * bead
    hit = np.isfinite(nearest)
    if dividers is not None:
        dividers[roi] = bars
    yy, xx = np.nonzero(roi)
    yy, xx = yy[hit], xx[hit]
    z = front[yy, xx] + nearest[hit] * (back[yy, xx] - front[yy, xx])
    return yy, xx, z, shade[hit]


def render(rgb, depth_mm, pose, intr, style="cross", finish="ivory", require_depth=False,
           diagnostics=None):
    """Return RGB and a diagnostic mask: red occluded, green visible, blue unknown."""
    if depth_mm is not None and depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Depth must be registered to RGB")
    result, debug = rgb.copy(), np.zeros_like(rgb)
    r, g, b = cv2.GaussianBlur(rgb, (5, 5), 1.).astype(np.int16).transpose(2, 0, 1)
    wood = (r > g + 17) & (r > b + 25) & (r < 220)
    wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    wood = cv2.medianBlur(wood, 5) > 0
    # Light, vertical blind cords pass in front of the dark left jamb.
    pale = ((b > r - 16) & (r > 76)).astype(np.uint8)
    vertical = np.ones((13, 1), np.uint8)
    cords = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, vertical)
    fittings = cv2.morphologyEx(cords, cv2.MORPH_OPEN, vertical) > 0
    dividers = np.zeros_like(wood)
    hits = trace(rgb.shape[:2], pose, intr, style, wood, fittings, dividers)
    if hits is None:
        return result, debug
    yy, xx, z, shade = hits
    if not len(z):
        return result, debug
    measured = np.zeros_like(z) if depth_mm is None else depth_mm[yy, xx] / 1000.
    unknown = measured == 0
    occluded = ~unknown & (measured < z - .02)
    debug[yy, xx] = np.stack((occluded, ~occluded & ~unknown, unknown), axis=1) * 255
    # The JPEG-only archive is a geometry preview. For RGB-D require real
    # support and reject cropped slivers as a unit instead of drawing fragments.
    editable = ~occluded & ~(unknown & require_depth)
    if depth_mm is not None:
        support = debug[:, :, 1] > 0
        away = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 3)
        far = unknown & (away[yy, xx] > 84)
        if support.sum() < .52 * len(z) or far.mean() > .035:
            if diagnostics is not None:
                diagnostics["skip"] = "insufficient_support"
            return result, debug
        editable &= ~far
        if require_depth:
            bars = dividers[yy, xx]
            # A broken cross is more distracting than retaining the open pane.
            # Treat the grille as one unit, and the surrounding sash as another.
            if (unknown & ~bars).sum() > .15 * (~bars).sum():
                if diagnostics is not None:
                    diagnostics["skip"] = "incomplete_sash"
                return result, debug
            if (unknown & bars).sum() > .025 * bars.sum():
                editable &= ~bars
                if diagnostics is not None:
                    diagnostics["grille_omitted"] = True
    y, x = yy[editable], xx[editable]
    if not len(y):
        return result, debug
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ambient = cv2.GaussianBlur(gray, (41, 41), 9)
    detail = gray - cv2.GaussianBlur(gray, (13, 13), 3)
    # Preserve recesses, joints and the direction of the captured gradients.
    # Use highlights on the glass to follow camera exposure, not the dark stain.
    exposure = np.clip(np.percentile(gray, 90) / 260., .78, .99)
    grain = np.clip(detail[y, x] / 100., -.35, .20)
    gain = shade[editable] * exposure * (.86 + .24 * ambient[y, x] / 255.)
    gain *= np.where(wood[y, x], np.clip(.78 + gray[y, x] / 345. + grain, .43, 1.10), 1.)
    result[y, x] = np.clip(gain[:, None] * FINISHES[finish], 0, 255)
    filtered = cv2.GaussianBlur(result, (7, 7), 1.55)
    residual = gray - cv2.GaussianBlur(gray, (5, 5), 1.)
    feather = np.zeros_like(gray)
    feather[y, x] = 1.
    opacity = cv2.GaussianBlur(feather, (7, 7), 1.6)[y, x, None]
    color = filtered[y, x] + .6 * np.clip(residual[y, x, None], -12, 12)
    result[y, x] = np.clip(rgb[y, x] * (1. - opacity) + color * opacity, 0, 255)
    if depth_mm is not None:
        # Cast a soft, downward contact shadow only onto measured neutral
        # surfaces just behind the frame. Never darken blind cords in front.
        zmap = np.zeros_like(gray)
        zmap[y, x] = z[editable]
        behind = depth_mm * .001 - cv2.dilate(zmap, np.ones((15, 7), np.uint8))
        shadow = cv2.GaussianBlur(feather, (13, 13), 3)
        shadow = cv2.warpAffine(shadow, np.array([[1, 0, 1], [0, 1, 4]], dtype=np.float32), gray.shape[::-1])
        wall = ((shadow > .03) & ~debug.any(axis=2) & (behind > 0) & (behind < .18)
                & (gray > 65) & (gray < 222) & (abs(r - b) < 32))
        result[wall] = rgb[wall] * (1. - .25 * shadow[wall, None])
        debug[wall, 1] = 255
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
        diagnostics: dict = {}
        image, mask = render(rgb, depth, pose, intr, style, finish, require_depth, diagnostics)
        elapsed = (perf_counter() - start) * 1000
        changed = np.any(image != rgb, axis=2)
        editable = mask[:, :, 1] > 0
        if not require_depth:
            editable |= mask[:, :, 2] > 0
        red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
        rows.append({"name": name, "render_ms": round(elapsed, 2), "occluded": red,
                     "visible": green, "unknown": blue, "changed": int(changed.sum()),
                     "protected_changes": int((changed & ~editable).sum()),
                     "inferred_changes": int((changed & (mask[:, :, 2] > 0)).sum()), **diagnostics})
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
