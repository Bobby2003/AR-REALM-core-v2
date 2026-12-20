"""Replace the fr1_room blue can with a procedural glazed mug in recorded RGB-D views."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from window_preview import frames

CLIP = Path(__file__).resolve().parents[1] / "temp/tum/samples/chair_666/chair_clip_640_700.npz"
# Approximate table contact and upright axis of the can in the shared TUM world.
BASE = np.array([.680, 1.117, -1.487])
UP = np.array([0., -.968, -.251])
UP /= np.linalg.norm(UP)
RIGHT = np.array([-1., 0., 0.])
RIGHT = .90 * RIGHT + .436 * np.cross(RIGHT, UP)
RIGHT /= np.linalg.norm(RIGHT)
AXES = np.column_stack((RIGHT, UP, np.cross(RIGHT, UP)))
GLAZES = {"jade": (81, 117, 111), "coral": (164, 101, 77)}
MAX_UNKNOWN_FRACTION = .04
LABEL_HEIGHT = .105


def locate(rgb, depth, pose, intr):
    """Refine the projected label centre against local chroma and depth evidence."""
    if depth is None or depth.shape != rgb.shape[:2]:
        raise ValueError("Registered depth is required")
    camera = (BASE + LABEL_HEIGHT * UP - pose[:3, 3]) @ pose[:3, :3]
    if not 1.0 < camera[2] < 2.0:
        return None
    expected = camera[:2] / camera[2] * intr[:2] + intr[2:]
    x, y = np.rint(expected).astype(int)
    if x < 40 or y < 28 or x + 40 > rgb.shape[1] or y + 28 > rgb.shape[0]:
        return None
    patch = np.s_[y-28:y+28, x-40:x+40]
    r, g, b = rgb[patch].astype(np.int16).transpose(2, 0, 1)
    blue = (b - r > 24) & (b - g > 15) & (b < 185) & (r < 105)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(blue.astype(np.uint8))
    for i in np.argsort(-stats[1:count, cv2.CC_STAT_AREA]) + 1:
        _, _, width, height, area = stats[i]
        offset = centers[i] + [x - 40, y - 28] - expected
        if not (100 <= area <= 850 and 10 <= width <= 35 and 10 <= height <= 40):
            continue
        if np.linalg.norm(offset) > 18:
            continue
        # The can must have some registered support. Never infer the entire
        # object from a similarly coloured patch elsewhere on the desk.
        measured = depth[patch][labels == i] / 1000.
        if np.count_nonzero(np.abs(measured - camera[2]) < .11) >= 25:
            return expected, offset
    return None


def stabilized(matches, index):
    """Smooth the small image-space residual, never the projected camera motion."""
    if matches[index] is None:
        return None
    expected, offset = matches[index]
    total, weight = offset * 3., 3
    for direction in (-1, 1):
        for step in (1, 2):
            j = index + direction * step
            if j < 0 or j >= len(matches) or matches[j] is None:
                break
            total += (3 - step) * matches[j][1]
            weight += 3 - step
    return expected, total / weight


def distance(points, handle):
    """Signed distances to the rounded ceramic shell, coffee and loop handle (metres)."""
    x, y, z = points.T
    radius = np.hypot(x, z)
    # Slight taper, round lip, recessed liquid surface.
    wall = np.abs(radius - (.042 + .007 * y)) - .0008
    ends = np.abs(y - .0745) - .072
    shell = np.hypot(np.maximum(wall, 0.), np.maximum(ends, 0.)) - .0025
    liquid = np.maximum(radius - .0405, np.abs(y - .065) - .062)
    surface = np.minimum(shell, liquid)
    if handle:
        loop = np.hypot(np.hypot(x - .039, y - .072) - .036, z) - .0075
        surface = np.minimum(surface, loop)
    return surface


def trace(origin, rays, handle):
    """March only rays crossing the model bound; return camera z for visibility."""
    scale = np.linalg.norm(rays, axis=1)
    directions = rays / scale[:, None]
    to_center = np.array([0., .077, 0.]) - origin
    mid = directions @ to_center
    squared = .112 ** 2 - (to_center @ to_center - mid * mid)
    half = np.sqrt(np.maximum(squared, 0.))
    t = mid - half
    active = np.flatnonzero((squared > 0) & (t > 0))
    depth = np.full(len(t), np.inf)
    for _ in range(55):
        if not len(active):
            break
        step = distance(origin + t[active, None] * directions[active], handle)
        hit = active[step < .00015]
        depth[hit] = t[hit] / scale[hit]
        t[active] += .95 * step
        active = active[(step >= .00015) & (t[active] < mid[active] + half[active])]
    return depth


def shade(points, origin, glaze, handle):
    """Approximate diffuse window light, ceramic reflections and foot darkening."""
    offsets = np.eye(3) * .0003
    normal = np.column_stack([distance(points + e, handle) - distance(points - e, handle)
                              for e in offsets])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-8)
    x, y, z = points.T
    radial = np.hypot(x, z)
    color = np.tile(np.array(GLAZES[glaze], dtype=float), (len(points), 1))
    # Keep mottling fixed to the ceramic rather than drawing new noise each frame.
    grain = np.sin(870 * x + 625 * z) * np.cos(917 * y - 340 * x)
    color *= (1. + .045 * grain)[:, None]
    inner = (y > .126) & (radial < .0405)
    color[inner] = [161, 146, 125]
    color[y > .145] = [193, 181, 162]
    color[(y > .018) & (y < .021)] = [176, 148, 107]
    coffee = (radial < .040) & (abs(y - .127) < .0003)
    color[coffee] = [69, 37, 23]
    light = np.array([-.68, .58, .45])
    view = origin - points
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    half = view + light
    half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1.e-8)
    diffuse = .53 + .52 * np.maximum(0., normal @ light)
    specular = np.maximum(0., (half * normal).sum(1)) ** 28
    # Reflect the vertical area light about the local surface normal.
    reflected = 2 * (view * normal).sum(1)[:, None] * normal - view
    specular += .52 * np.exp(-((reflected[:, 0] + .48) / .24) ** 2) * (reflected[:, 2] > .5)
    # Warm reflected desk light at the foot, darker near the contact patch.
    bounce = np.exp(-y / .029) * np.maximum(0., -reflected[:, 1])
    color += bounce[:, None] * [30, 26, 23]
    contact = .70 + .30 * np.clip(y / .025, 0., 1.)
    return np.clip(color * (diffuse * contact)[:, None] + 55 * specular[:, None], 0, 255)


def render(rgb, depth_mm, pose, intr, match, glaze="jade", handle=True, require_depth=False):
    """Return RGB and protected/observed/unknown mask for one aligned view."""
    result, mask = rgb.copy(), np.zeros_like(rgb)
    if match is None:
        return result, mask
    expected, offset = match
    # Keep model dimensions and orientation fixed. Adjust the principal point
    # locally for the residual RGB/pose registration error of this small target.
    x, y = np.rint(expected + offset).astype(int)
    left, top = max(0, x - 62), max(0, y - 55)
    roi = np.s_[top:y+75, left:x+65]
    measured = depth_mm[roi] * .001
    h, w = measured.shape
    fx, fy, cx, cy = intr
    yy, xx = np.indices((h, w))
    rays = np.stack(((xx + left - cx - offset[0]) / fx,
                     (yy + top - cy - offset[1]) / fy, np.ones_like(xx)), -1)
    rays = rays.reshape(-1, 3) @ pose[:3, :3].T @ AXES
    origin = (pose[:3, 3] - BASE) @ AXES
    z = trace(origin, rays, handle)
    hit = np.isfinite(z)
    points = origin + rays[hit] * z[hit, None]
    # Follow the recorded exposure using visible desk pixels outside the shadow.
    layer = rgb[roi].copy()
    pixels = layer.reshape(-1, 3)
    dy = rays[:, 1]
    table_z = np.divide(-origin[1], dy, out=np.zeros_like(dy), where=dy < -.05)
    plane = origin + rays * table_z[:, None]
    radius = np.hypot(plane[:, 0], plane[:, 2])
    table = ~hit & (table_z > 0) & (np.abs(table_z - measured.ravel()) < .045)
    reference = pixels[table & (radius > .086) & (radius < .18)]
    exposure = np.ones(3)
    if len(reference) > 100:
        exposure = np.clip(np.percentile(reference, 75, axis=0) / 205., .83, 1.12)
    pixels[hit] = np.clip(shade(points, origin, glaze, handle) * exposure, 0, 255)
    # Soft contact shadow only on depth-confirmed tabletop near the base.
    shadow = table & (radius < .084)
    gap = np.maximum(radius[shadow] - .041, 0.)
    contact = .43 * np.exp(-gap / .009)
    cast = .15 * np.clip(1. - gap / .043, 0., 1.) * np.clip(.6 + plane[shadow, 0] * 8, 0., 1.)
    reflection = .13 * np.exp(-gap / .017)
    pixels[shadow] = (pixels[shadow] * (1. - contact - cast - reflection)[:, None]
                      + reflection[:, None] * GLAZES[glaze])
    # Remove only the old can's measured volume from the depth test. Its lid
    # would otherwise cut through the hollow mouth of the replacement.
    source = origin + rays * measured.ravel()[:, None]
    old_can = ((np.hypot(source[:, 0], source[:, 2]) < .036)
               & (source[:, 1] > 0) & (source[:, 1] < .165))
    hit = hit.reshape(h, w)
    occluded = (hit & ~old_can.reshape(h, w) & (measured > 0)
                & (measured < z.reshape(h, w) - .02))
    unknown = hit & (measured == 0)
    visible = (hit & ~occluded & ~unknown) | shadow.reshape(h, w)
    mask[roi] = np.stack((occluded, visible, unknown), axis=-1) * 255
    # Leave both cup and shadow off when strict compositing would split the object.
    if require_depth and unknown.sum() > MAX_UNKNOWN_FRACTION * hit.sum():
        return result, mask
    edit = visible | (unknown & (not require_depth))
    layer[~edit] = rgb[roi][~edit]
    # Use local image sharpness and bounded high-frequency camera residuals.
    # Flip and clamp the residual to avoid imprinting the original label.
    photo = rgb[roi].astype(np.float32)
    detail = photo - cv2.GaussianBlur(photo, (5, 5), 1.)
    sigma = np.clip(1.95 - np.mean(np.abs(detail)) * .17, 1., 1.7)
    soft = cv2.GaussianBlur(layer.astype(np.float32), (9, 9), sigma)
    soft[hit] += .8 * np.clip(detail[::-1, ::-1][hit], -8., 8.)
    result[roi][edit] = np.clip(soft[edit], 0, 255).astype(np.uint8)
    return result, mask


def preview(clip, out, glaze, handle, require_depth):
    sequence = list(frames(clip))
    matches = [locate(rgb, d, pose, intr) for _, rgb, d, pose, intr in sequence]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (name, rgb, depth, pose, intr) in enumerate(sequence):
        match = stabilized(matches, i)
        image, mask = render(rgb, depth, pose, intr, match, glaze, handle, require_depth)
        changed = (image != rgb).any(axis=2)
        protected = mask[:, :, 1] == 0 if require_depth else ~mask[:, :, 1:].any(axis=2)
        if np.any(protected & changed):
            raise RuntimeError(f"Unexpected change outside cup or shadow in {name}")
        red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
        rows.append({"name": name, "strict_skipped": bool(require_depth and blue and not changed.any()),
                     "offset_px": None if match is None else match[1].round(2).tolist(),
                     "raw_offset_px": None if match is None else matches[i][1].round(2).tolist(),
                     "occluded": red, "visible": green, "unknown": blue, "changed": int(changed.sum())})
        for suffix, pixels in (("compare", np.hstack([rgb, image])), ("mask", mask)):
            cv2.imencode(".png", pixels[:, :, ::-1])[1].tofile(out / f"{name}-{suffix}.png")
    report = {"glaze": glaze, "handle": handle, "require_depth": require_depth, "frames": rows}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Matched {sum(m is not None for m in matches)} / {len(rows)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=CLIP)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--glaze", choices=GLAZES, default="jade")
    parser.add_argument("--no-handle", action="store_true")
    parser.add_argument("--require-depth", action="store_true")
    args = parser.parse_args()
    preview(args.clip, args.out, args.glaze, not args.no_handle, args.require_depth)
