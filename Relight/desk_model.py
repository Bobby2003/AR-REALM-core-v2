"""An offline pedestal desk fitted to the fr1_room keyboard desk RGB-D clip."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import desk_preview as desk

# Reuse the surface renderer's world x, z coordinates at the tabletop.
# The third coordinate measures distance below that plane in metres.
DOWN = desk.NORMAL / np.linalg.norm(desk.NORMAL)
BASIS = np.array([[1., -desk.NORMAL[0], 0.], [0., -desk.NORMAL[2], 1.], DOWN])
LOCAL = np.linalg.inv(BASIS)
TOP = np.array([0., desk.LEVEL, 0.])
HEIGHT = .733
FRONT = .765
THICKNESS = .055
PLINTH = ((.18, -1.041, .67), (.723, -.746, HEIGHT))
END_PANEL = ((.018, .102, THICKNESS), (.748, .152, HEIGHT))


def parts():
    # Leave space between the drawer unit and the power strip at the left end.
    yield "slab", (-.04, -1.24, 0.), (FRONT, .21, THICKNESS)
    yield "case", (.15, -1.065, THICKNESS), (.739, -.722, .670)
    yield "plinth", *PLINTH
    yield "leg", *END_PANEL
    for top, bottom in ((.066, .210), (.216, .383), (.389, .66)):
        yield "drawer", (.739, -1.057, top), (.753, -.730, bottom)
        yield "pull", (.753, -.950, top + .035), (.765, -.837, top + .044)


def hit_box(origin, rays, lo, hi):
    """Return camera z and entry face for each ray through a local box."""
    parallel = abs(rays) < 1.e-8
    inv = np.divide(1., rays, out=np.zeros_like(rays), where=~parallel)
    a, b = (lo - origin) * inv, (hi - origin) * inv
    enter = np.where(parallel, -np.inf, np.minimum(a, b))
    leave = np.where(parallel, np.inf, np.maximum(a, b))
    z = enter.max(1)
    outside = np.any(parallel & ((origin < lo) | (origin > hi)), axis=1)
    hit = (z > .05) & (z <= leave.min(1)) & ~outside
    return np.where(hit, z, np.inf), enter.argmax(1)


def shade(points, face, kind, lo, hi, finish):
    """Wrap the surface texture over the edge and shade the recessed hardware."""
    u, v, h = points.T
    gain = np.choose(face, [.86, .64, 1.])
    if kind == "slab":
        grain = desk.texture(finish)
        a = ((v + 1.27) * grain.shape[1] / 1.52).astype(int) % grain.shape[1]
        b = ((u + .10 + h) * grain.shape[0] / .95).astype(int) % grain.shape[0]
        color = grain[b, a]
        gain *= .74 + .33 * np.exp(-h / .006) - .32 * np.exp(-(THICKNESS - h) / .009)
    elif kind == "pull":
        color = [125, 95, 62] if finish == "oak" else [125, 134, 142]
        gain *= .62 + .75 * np.exp(-((h - lo[2] - .003) / .003)**2)
        gain *= .82 + .22 * np.cos(32 * (v + .88))
    else:
        color = [47, 62, 59] if finish == "oak" else [51, 52, 57]
        if kind in ("plinth", "case"):
            gain *= .68
        gain *= 1. - .66 * np.exp(-np.maximum(h - THICKNESS, 0.) / .06)
        gain *= 1. - .55 * np.exp(-(HEIGHT - h) / .055)
        gain *= .9 + .12 * np.cos(v * 8) + .05 * np.sin(v * 170 + h)
        if kind == "drawer":
            inset = np.minimum(points - lo, hi - points)
            inset[np.arange(len(inset)), face] = np.inf
            gain *= 1. - .48 * np.exp(-((h - lo[2] - .05) / .009)**2 - ((v + .895) / .076)**8)
            gain += .48 * np.exp(-inset.min(1) / .003)
    return gain[:, None] * color


def assembly(shape, pose, intr, finish, *, include_top=False):
    """Depth-test the solids. In real views desk.render handles rays entering the top."""
    fx, fy, cx, cy = intr
    origin = (pose[:3, 3] - TOP) @ LOCAL
    y, x = np.indices(shape, dtype=np.float32).reshape(2, -1)
    rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x)))) @ (pose[:3, :3].T @ LOCAL)
    result = np.zeros((len(x), 3), np.float32)
    depth = np.full(len(x), np.inf)
    enter, face = hit_box(origin, rays, (-.04, -1.24, 0.), (FRONT, .21, HEIGHT))
    idx = np.flatnonzero(np.isfinite(enter) & ((face != 2) | include_top))
    for kind, lo, hi in parts():
        z, face = hit_box(origin, rays[idx], lo, hi)
        hit = z < depth[idx]
        if not hit.any():
            continue
        pixels = idx[hit]
        depth[pixels] = z[hit]
        points = origin + z[hit, None] * rays[pixels]
        result[pixels] = shade(points, face[hit], kind, lo, hi, finish)
    return result.reshape(*shape, 3), depth.reshape(shape), rays.reshape(*shape, 3)


def ground_shadow(local, floor):
    """Soften the two ground contacts without extending beyond measured floor."""
    uv = local[floor, :2]
    shadow = np.zeros(floor.shape, np.float32)
    for lo, hi in (PLINTH, END_PANEL):
        delta = uv - np.clip(uv, lo[:2], hi[:2])
        gap = np.linalg.norm(delta, axis=1)
        shadow[floor] += .52 * np.exp(-gap / .025) + .24 * np.exp(-gap / .10)
    shadow = np.maximum(shadow - .015, 0.)
    return np.minimum(shadow, cv2.GaussianBlur(shadow, (9, 9), 2.))


def model_view(finish):
    """Isolated geometry check, independent of the RGB-D photos."""
    eye = TOP + np.array([2.35, -1.40, -.57]) @ BASIS
    look = TOP + np.array([.36, -.52, .32]) @ BASIS - eye
    look /= np.linalg.norm(look)
    right = np.cross(DOWN, look)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(look, right), look))
    pose[:3, 3] = eye
    intr = (1360., 1360., 640., 485.)
    image, z, rays = assembly((960, 1280), pose, intr, finish, include_top=True)
    origin = (eye - TOP) @ LOCAL
    ground_z = (HEIGHT - origin[2]) / np.maximum(rays[..., 2], .01)
    floor = ~np.isfinite(z)
    local = origin + rays * ground_z[..., None]
    shadow = ground_shadow(local, floor)
    # Broad ambient shade under the slab in the isolated model view.
    u, v = local[..., 0], local[..., 1]
    shadow += .13 * np.exp(-((u - .39) / .47)**2 - ((v + .52) / .81)**4)
    image[floor] = (1. - shadow[floor, None]) * [224, 220, 214]
    return cv2.resize(np.clip(image, 0, 255).astype(np.uint8), (640, 480), interpolation=cv2.INTER_AREA)


def render(rgb, depth_mm, pose, intr, finish="oak", require_depth=False, *, support=None):
    """Fit a thick slab and base under the original support plane, keeping props in place."""
    result, mask = desk.render(rgb, depth_mm, pose, intr, finish, require_depth, support=support)
    info = {"structure": 0, "shadow": 0, "old_edge": 0}
    if np.array_equal(result, rgb):
        return result, mask, info
    layer, z, rays = assembly(depth_mm.shape, pose, intr, finish)
    hit = np.isfinite(z)
    measured = depth_mm * .001
    local = (pose[:3, 3] - TOP) @ LOCAL + rays * measured[..., None]
    u, v, h = local.transpose(2, 0, 1)
    # Depth can lag the white lip. Only retire points in the old front edge
    # near the tabletop. Red foreground from the surface pass stays protected.
    near = hit & (measured > 0.) & (measured < z - .02)
    # The surface pass estimates the per-view plane bias. Reuse that evidence
    # at the lip where an uncorrected height can drift by several centimetres.
    aligned = (h > -.018) | ((mask[..., 1] > 0) & (h > -.041))
    old = (near & (u > FRONT - .012) & (u < .82) & (v > -1.24) & (v < .21)
           & aligned & (h < .032) & (mask[..., 0] == 0))
    front = hit & ((near & ~old) | (mask[..., 0] > 0))
    unknown = hit & (depth_mm == 0)
    inferred = unknown | old
    if require_depth and inferred.sum() > .04 * hit.sum():
        return result, mask, info
    edit = hit & ~front & ~(inferred & require_depth)
    if not edit.any():
        return result, mask, info
    mask[front] = [255, 0, 0]
    result[front] = rgb[front]
    mask[edit] = [0, 255, 0]
    mask[unknown] = [0, 0, 255]
    mask[old & edit] = [0, 0, 192]
    # Preserve depth holes, power leads and bright floor objects around the base.
    floor = (~hit & ~mask.any(axis=2) & (abs(h - HEIGHT) < .032)
             & (rgb[..., 0] > rgb[..., 2]) & (rgb.max(axis=2) < 170))
    shadow = ground_shadow(local, floor)
    contact = shadow > 0
    mask[contact] = [0, 255, 0]
    result[contact] = rgb[contact] * (1. - shadow[contact, None])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light = (gray > 150) & (gray < 240) & (np.ptp(rgb, axis=2) < 55)
    if light.sum() > 200:
        tint = rgb[light].mean(0)
        layer[edit] *= np.clip(tint / tint.mean(), .86, 1.12)
    layer[~edit] = result[~edit]
    soft = cv2.GaussianBlur(layer, (9, 9), 1.4)
    opacity = cv2.GaussianBlur(edit.astype(np.float32), (9, 9), 1.4)[edit, None]
    noise = np.random.default_rng(22).standard_normal(rgb.shape, dtype=np.float32)
    color = opacity * soft[edit] + (1. - opacity) * result[edit] + 2.6 * noise[edit]
    result[edit] = np.clip(color, 0, 255)
    info.update(structure=int(edit.sum()), shadow=int(contact.sum()), old_edge=int((old & edit).sum()))
    return result, mask, info


def preview(clip, out, finish="oak", require_depth=False):
    out.mkdir(parents=True, exist_ok=False)
    sequence = list(desk.frames(clip))
    support = desk.support_map(sequence)
    cv2.imencode(".png", model_view(finish)[:, :, ::-1])[1].tofile(out / "model.png")
    rows = []
    for name, rgb, depth, pose, intr in sequence:
        image, mask, info = render(rgb, depth, pose, intr, finish, require_depth, support=support)
        changed = np.any(image != rgb, axis=2)
        protected = mask[..., 1] == 0 if require_depth else ~mask[..., 1:].any(axis=2)
        rows.append({"name": name, **info, "changed": int(changed.sum()),
                     "occluded": int(np.count_nonzero(mask[..., 0])),
                     "inferred_changes": int((changed & (mask[..., 2] > 0)).sum()),
                     "missing_depth_changes": int((changed & (depth == 0)).sum()),
                     "protected_changes": int((changed & protected).sum())})
        for suffix, pixels in (("compare", np.hstack([rgb, image])), ("mask", mask)):
            cv2.imencode(".png", pixels[:, :, ::-1])[1].tofile(out / f"{name}-{suffix}.png")
    report = {"finish": finish, "require_depth": require_depth, "frames": rows}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if any(row["protected_changes"] for row in rows):
        raise RuntimeError("Modified protected pixels; see review.json")
    count = sum(row["structure"] > 0 for row in rows)
    print(f"Compared {len(rows)} frames, {count} with new desk structure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clip", type=Path, default=desk.cup_preview.CLIP)
    parser.add_argument("--finish", choices=["oak", "slate"], default="oak")
    parser.add_argument("--require-depth", action="store_true")
    args = parser.parse_args()
    preview(args.clip, args.out, args.finish, args.require_depth)
