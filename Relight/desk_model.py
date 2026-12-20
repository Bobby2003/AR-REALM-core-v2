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
    for top, bottom in ((.066, .205), (.216, .377), (.389, .66)):
        yield "drawer", (.739, -1.057, top), (.753, -.730, bottom)
        # A raised round bar on two recessed feet.
        axis = top + .039
        for v in (-.953, -.834):
            yield "foot", (.753, v - .009, axis - .009), (.76, v + .009, axis + .009)
        yield "pull", (.755, -.967, axis - .005), (.765, -.820, axis + .005)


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


def hit_pull(origin, rays, lo, hi):
    """Intersect a cylindrical bar and clip it against its two end caps."""
    center = (np.array(lo) + hi) * .5
    delta = origin - center
    radial = rays[:, ::2]
    a = np.maximum((radial * radial).sum(1), 1.e-15)
    b = radial @ delta[::2]
    radius = (hi[0] - lo[0]) * .5
    disc = b * b - a * (delta[::2] @ delta[::2] - radius**2)
    root = np.sqrt(np.maximum(disc, 0.))
    entry, face = hit_box(origin, rays, lo, hi)
    z = np.maximum(entry, (-b - root) / a)
    valid = np.isfinite(z) & (disc >= 0.) & (z <= (-b + root) / a)
    v = origin[1] + np.where(valid, z, 0.) * rays[:, 1]
    valid &= (v >= lo[1] - 1.e-8) & (v <= hi[1] + 1.e-8)
    return np.where(valid, z, np.inf), np.where((face == 1) & (z == entry), 1, 0)


def shade(points, face, kind, lo, hi, finish, eye):
    """Shade each material in local coordinates, using a broad window light."""
    u, v, h = points.T
    view = eye - points
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    gain = np.choose(face, [.86, .64, 1.])
    if kind == "slab":
        grain = desk.texture(finish)
        a = ((v + 1.27) * grain.shape[1] / 1.52).astype(int) % grain.shape[1]
        b = ((u + .10 + h) * grain.shape[0] / .95).astype(int) % grain.shape[0]
        color = grain[b, a]
        gain *= .71 + .34 * np.exp(-h / .006) - .32 * np.exp(-(THICKNESS - h) / .009)
        return gain[:, None] * color
    if kind == "foot":
        return gain[:, None] * [42, 36, 29]
    if kind == "pull":
        center = (np.array(lo) + hi) * .5
        normal = (points - center) / (hi[0] - center[0])
        normal[:, 1] = 0.
        normal[face == 1] = [0., 1., 0.]
        reflected = 2 * (normal * view).sum(1)[:, None] * normal - view
        glint = np.exp(-((reflected[:, 2] + .60) / .34)**2)
        ends = np.minimum(v - lo[1], hi[1] - v)
        gain = .30 + .40 * np.maximum(0., -normal[:, 2]) + .69 * glint
        gain *= .80 + .20 * np.sin(43 * (v + .90) + view[:, 1] * 3)
        gain += .18 * np.exp(-ends / .004)
        metal = [204, 158, 91] if finish == "oak" else [179, 188, 196]
        return gain[:, None] * metal + 25 * glint[:, None]
    if kind == "plinth":
        return gain[:, None] * [21, 19, 18]

    # Glazed ash fronts, with the grain rotated onto the vertical side panels.
    wood = desk.texture("oak")
    across = np.where(face == 0, v, h)
    along = np.where(face == 0, h, u)
    a = ((across + .10 * np.sin(6 * along)) * 500).astype(int) % wood.shape[1]
    b = (along * 670).astype(int) % wood.shape[0]
    grain = wood[b, a, 1] - 119.
    face_light = np.where(face == 0, 1., .65)
    gain = face_light * (.96 + .16 * np.sin(7 * across) + .008 * grain)
    # Reflected window stripe moves with the camera and fades into the toe kick.
    stripe = np.exp(-((view[:, 1] - .37) / .19)**2)
    gloss = face_light * stripe * (1. + .015 * grain) * np.exp(-((h - .31) / .34)**2)
    inset = np.minimum(points - lo, hi - points)
    inset[np.arange(len(inset)), face] = np.inf
    edge = inset.min(1)
    if kind == "drawer":
        # A shadow under the bar and a narrow bevel bordering each dark reveal.
        gain *= 1. - .62 * np.exp(-((h - lo[2] - .054) / .011)**2 - ((v + .895) / .078)**8)
        gain *= 1. - .74 * np.exp(-(h - lo[2]) / .012)
        gloss *= 1. - np.exp(-(h - lo[2]) / .014)
        gain += .47 * np.exp(-(hi[2] - h) / .003)
    elif kind == "case":
        gain[face == 0] *= .13
        gloss[face == 0] = 0.
    gain += .25 * np.exp(-edge / .005)
    occlusion = (1. - .73 * np.exp(-(h - THICKNESS) / .085)) * (1. - .59 * np.exp(-(HEIGHT - h) / .09))
    paint = [61, 88, 80] if finish == "oak" else [75, 77, 83]
    return (gain[:, None] * paint + gloss[:, None] * [23, 26, 31]) * occlusion[:, None]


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
        intersect = hit_pull if kind == "pull" else hit_box
        z, face = intersect(origin, rays[idx], lo, hi)
        hit = z < depth[idx]
        if not hit.any():
            continue
        pixels = idx[hit]
        depth[pixels] = z[hit]
        points = origin + z[hit, None] * rays[pixels]
        result[pixels] = shade(points, face[hit], kind, lo, hi, finish, origin)
    return result.reshape(*shape, 3), depth.reshape(shape), rays.reshape(*shape, 3)


def ground_shadow(local, floor):
    """Soften the two ground contacts without extending beyond measured floor."""
    uv = local[floor, :2]
    shadow = np.zeros(floor.shape, np.float32)
    # A tight contact plus a broad penumbra cast away from the window.
    cast = uv - [.065, -.085]
    for lo, hi in (PLINTH, END_PANEL):
        delta = uv - np.clip(uv, lo[:2], hi[:2])
        gap = np.linalg.norm(delta, axis=1)
        offset = cast - np.clip(cast, lo[:2], hi[:2])
        shade = .42 * np.exp(-np.sum(offset**2, axis=1) / .008)
        shadow[floor] += .57 * np.exp(-gap / .047) + .17 * np.exp(-gap / .13) + shade
    shadow = np.clip(shadow - .02, 0., .80)
    return np.minimum(shadow, cv2.GaussianBlur(shadow, (7, 7), 1.3))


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
    shadow = .78 * ground_shadow(local, floor)
    # Broad ambient shade under the slab in the isolated model view.
    u, v = local[..., 0], local[..., 1]
    shadow += .10 * np.exp(-((u - .39) / .47)**2 - ((v + .52) / .81)**4)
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
    # Use the same planar coordinate for measured and inferred pixels.
    # Taper near soft prop contours so the new light cannot trace a halo.
    top = ~hit & (result != rgb).any(axis=2)
    plane_v = v[top] - h[top] * rays[top, 1] / np.maximum(rays[top, 2], .18)
    falloff = .07 - .055 * np.tanh((plane_v + .68) / .35)
    coverage = cv2.GaussianBlur(top.astype(np.float32), (9, 9), 2.)[top]
    result[top] = result[top] * (1. - falloff * coverage)[:, None]
    mask[front] = [255, 0, 0]
    result[front] = rgb[front]
    mask[edit] = [0, 255, 0]
    mask[unknown] = [0, 0, 255]
    mask[old & edit] = [0, 0, 192]
    # Shade measured ground behind the blurred edge too. Mixing the original
    # bright floor back into the silhouette would put a halo at the plinth.
    floor = ((edit | (~hit & ~mask.any(axis=2))) & (abs(h - HEIGHT) < .032)
             & (rgb[..., 0] > rgb[..., 2]) & (rgb.max(axis=2) < 170))
    shadow = ground_shadow(local, floor)
    contact = (shadow > 0) & ~hit
    mask[contact] = [0, 255, 0]
    result[floor] = rgb[floor] * (1. - shadow[floor, None])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light = (gray > 150) & (gray < 240) & (np.ptp(rgb, axis=2) < 55)
    if light.sum() > 200:
        tint = rgb[light].mean(0)
        layer[edit] *= np.clip(tint / tint.mean(), .86, 1.12)
    layer[~edit] = result[~edit]
    soft = cv2.GaussianBlur(layer, (7, 7), .92)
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
