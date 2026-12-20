"""Offline full-size swivel chair insert for the two fr1_room RGB-D clips."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from chair_preview import CLIPS, PANELS, WIDTH, ease_coverage
from window_preview import frames

# Chair coordinates in metres: right, down and towards the backrest.
CENTER = PANELS[1][0]
DOWN = np.array([-.03, 1., .245])
DOWN /= np.linalg.norm(DOWN)
BACK = np.cross(-WIDTH, DOWN)
BACK /= np.linalg.norm(BACK)
AXES = np.column_stack((np.cross(DOWN, BACK), DOWN, BACK))
HUB = np.array([-.022, .405, .066])
ANGLES = 2.94 + np.arange(5) * 2 * np.pi / 5
LEATHER = {"saddle": (94, 57, 42), "moss": (52, 69, 54)}


def parts():
    """Rounded solids in chair space. The larger club shell encloses the old pads."""
    unit = np.eye(3)
    c, s = np.cos(.19), np.sin(.19)
    lean = np.array([[1., 0., 0.], [0., c, s], [0., -s, c]])
    yield "back", (0, -.274, .228), (.259, .296, .075), .069, lean
    yield "seat", (0, .007, -.025), (.27, .076, .274), .064, unit
    for side in (-1, 1):
        yield "side", (side * .284, -.066, .038), (.055, .169, .22), .053, unit
        yield "arm", (side * .284, -.219, .032), (.061, .035, .202), .032, unit
    yield "pan", (0, .086, 0), (.298, .035, .218), .034, unit
    yield "stem", (HUB[0], .255, HUB[2]), (.036, .168, .036), .036, unit
    for angle in ANGLES:
        c, s = np.cos(angle), np.sin(angle)
        radial = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
        direction = radial[:, 0]
        yield "spoke", HUB + .16 * direction, (.178, .024, .032), .018, radial
        yield "wheel", HUB + .338 * direction + [0, .077, 0], (.049, .059, .044), .044, radial


def distance(points, part, size, radius):
    """Rounded box with a bowed back and recessed stitched channels."""
    x, y, z = points.T
    if part == "back":
        z = z + .66 * x**2 - .008 * np.exp(-(np.cos(x * np.pi / .079) / .35)**2)
    dx = np.maximum(abs(x) - (size[0] - radius), 0.)
    dy = np.maximum(abs(y) - (size[1] - radius), 0.)
    dz = np.maximum(abs(z) - (size[2] - radius), 0.)
    return np.sqrt(dx * dx + dy * dy + dz * dz) - radius


def intersect(origin, rays, part, size, radius, bound):
    """Clip to a box and march only the candidate pixels. Ray parameter is camera z."""
    parallel = abs(rays) < 1.e-8
    inv = np.divide(1., rays, out=np.zeros_like(rays), where=~parallel)
    a, b = (-bound - origin) * inv, (bound - origin) * inv
    near = np.where(parallel, -np.inf, np.minimum(a, b)).max(1)
    far = np.where(parallel, np.inf, np.maximum(a, b)).min(1)
    valid = (near > .05) & (near <= far) & ~np.any(parallel & (abs(origin) > bound), axis=1)
    active = np.flatnonzero(valid)
    depth = np.full(len(rays), np.inf)
    step = (.76 if part == "back" else 1.) / np.linalg.norm(rays, axis=1)
    for _ in range(28):
        if not len(active):
            break
        delta = distance(origin + rays[active] * near[active, None], part, size, radius)
        hit = active[delta < .00025]
        depth[hit] = near[hit]
        near[active] += delta * step[active]
        active = active[(delta >= .00025) & (near[active] <= far[active] + .00025)]
    return depth


@lru_cache(maxsize=1)
def leather_grain():
    """Fixed, metre-scale mottling and fine pebbled texture."""
    rng = np.random.default_rng(47)
    texture = np.ones((512, 512), np.float32)
    for cells, strength in ((12, .042), (52, .039), (135, .07), (400, .15)):
        noise = rng.standard_normal((cells, cells), dtype=np.float32)
        texture += strength * cv2.resize(noise, texture.shape, interpolation=cv2.INTER_CUBIC)
    return texture


def shade(points, part, size, radius, rotation, origin, finish):
    """Window light, broad leather sheen, welting and an inset seam at the crown."""
    offsets = np.eye(3) * .001
    normal = np.column_stack([distance(points + e, part, size, radius)
                              - distance(points - e, part, size, radius) for e in offsets])
    normal = normal @ rotation.T
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-8)
    view = (origin - points) @ rotation.T
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1.e-8)
    light = np.array([-.40, -.83, -.39])
    half = view + light
    half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1.e-8)
    diffuse = .49 + .56 * np.maximum(0., normal @ light)
    glint = np.maximum(0., (normal * half).sum(1))
    x, y, z = points.T
    if part in ("stem", "spoke", "pan", "wheel"):
        if part == "wheel":
            rim = np.exp(-((y + .023) / .006)**2)
            return diffuse[:, None] * [23, 21, 24] + (24 * rim + 34 * glint**10)[:, None]
        metal = 47 + 28 * np.exp(-((normal[:, 0] - .46) / .18)**2)
        return (metal * diffuse + 92 * glint**22)[:, None] * [1., 1., 1.06]
    if part == "back":
        crease = np.cos(x * np.pi / .079)
        diffuse *= 1. - .39 * np.exp(-(crease / .17)**2)
        diffuse *= 1. - .48 * np.clip((y - .045) / .16, 0., 1.)
        welt = np.hypot(np.maximum(abs(x) - size[0] + radius, 0.),
                        np.maximum(abs(y) - size[1] + radius, 0.))
        diffuse *= 1. - .44 * np.exp(-((welt - .045) / .004)**2)
        diffuse *= 1. - .36 * np.clip((abs(x) - .14) / .09, 0., 1.) * np.clip((y + .04) / .08, 0., 1.)
    elif part == "seat":
        diffuse *= 1. - .63 * np.clip((z - .03) / .15, 0., 1.)
        diffuse *= 1. - .58 * np.clip((abs(x) - .10) / .14, 0., 1.)
        diffuse *= 1. - .56 * np.exp(-((y + .009) / .004)**2)
    elif part == "side":
        diffuse *= .79 - .34 * np.exp(-((y + .13) / .022)**2)
    else:
        diffuse *= 1. - .58 * np.exp(-((y - .009) / .003)**2)
    u, v = np.rint(np.array([x + .7 * z, y + z]) * 700).astype(int)
    grain = leather_grain()[(v + 256) % 512, (u + 256) % 512]
    return (diffuse * grain)[:, None] * LEATHER[finish] + (19 * glint**8 + 13 * glint**28)[:, None]


def project(shape, pose, intr, finish):
    """Rasterize the solids into one shared camera-depth buffer."""
    origin = (pose[:3, 3] - CENTER) @ AXES
    rotation = pose[:3, :3].T @ AXES
    fx, fy, cx, cy = intr
    h, w = shape
    image = np.zeros((h, w, 3), np.float32)
    depth = np.full(shape, np.inf)
    corners = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    for part, center, size, radius, local in parts():
        eye = (origin - center) @ local
        camera = rotation @ local
        bound = np.array(size)
        if part == "back":
            bound[2] += .06
        box = (corners * bound - eye) @ camera.T
        if box[:, 2].max() <= .05:
            continue
        uv = box[:, :2] / np.maximum(box[:, 2:], .05) * [fx, fy] + [cx, cy]
        x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [w, h])
        if x0 >= x1 or y0 >= y1:
            continue
        y, x = np.mgrid[y0:y1, x0:x1].reshape(2, -1)
        rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x)))) @ camera
        z = intersect(eye, rays, part, size, radius, bound)
        closer = z < depth[y, x]
        if not closer.any():
            continue
        y, x = y[closer], x[closer]
        depth[y, x] = z[closer]
        points = eye + rays[closer] * z[closer, None]
        image[y, x] = shade(points, part, size, radius, local, eye, finish)
    return image, depth


def floor_shadow(depth_mm, pose, intr, hit):
    """Attach the castors to measured floor pixels near the five contact points."""
    y, x = np.nonzero((depth_mm > 0) & ~hit)
    fx, fy, cx, cy = intr
    rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x))))
    local = (pose[:3, 3] - CENTER) @ AXES + rays @ (pose[:3, :3].T @ AXES) * depth_mm[y, x, None] * .001
    u, v, w = (local - HUB).T
    on_floor = (abs(v - .14) < .035) & (u*u + w*w < .48**2)
    u, w = u[on_floor], w[on_floor]
    shade = .15 * np.exp(-(u*u + w*w) / .09)
    for angle in ANGLES:
        r2 = (u - .338 * np.cos(angle))**2 + (w - .338 * np.sin(angle))**2
        shade += .52 * np.exp(-r2 / .0032)
    shadow = np.zeros_like(depth_mm, dtype=np.float32)
    shadow[y[on_floor], x[on_floor]] = np.where(shade > .025, shade, 0.)
    # Soften breaks at noisy depth boundaries without spreading onto cables.
    shadow = np.minimum(shadow, cv2.GaussianBlur(shadow, (9, 9), 2.))
    return shadow


def render(rgb, depth_mm, pose, intr, finish="saddle", require_depth=False):
    """Composite against camera z. A dark object near the chair must support the insert."""
    if depth_mm is None or depth_mm.shape != rgb.shape[:2]:
        raise ValueError("Registered chair depth required")
    result, mask = rgb.copy(), np.zeros_like(rgb)
    model, z = project(depth_mm.shape, pose, intr, finish)
    hit = np.isfinite(z)
    measured = depth_mm * .001
    unknown = hit & (depth_mm == 0)
    front = hit & ~unknown & (measured < z - .02)
    visible = hit & ~unknown & ~front
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    support = visible & (measured < z + .32) & (gray < 93)
    mask[front, 0] = 255
    mask[visible, 1] = 255
    mask[unknown, 2] = 255
    count = int(support.sum())
    weight = round(float(np.clip((count - 350) / 1200., 0., 1.)), 3)
    # An entire old armrest can fit through a small fraction of the image.
    # In strict mode reject contiguous gaps as well as widespread dropouts.
    if require_depth and cv2.distanceTransform(unknown.astype(np.uint8), cv2.DIST_L2, 5).max() > 7:
        weight = 0.
    if unknown.sum() > (.12 if require_depth else .80) * hit.sum():
        weight = 0.
    info = {"support": count, "coverage_weight": weight, "floor_shadow": 0}
    if not weight:
        return result, mask, info
    shadow = floor_shadow(depth_mm, pose, intr, hit)
    floor = shadow > 0
    info["floor_shadow"] = int(floor.sum())
    mask[floor, 1] = 255
    result[floor] = rgb[floor] * (1. - shadow[floor, None])
    # Saturated screens and blown-out windows are poor illuminant estimates.
    white = (gray > 140) & (gray < 237) & (np.ptp(rgb, axis=2) < 60)
    tint = np.ones(3)
    if white.sum() > 200:
        neutral = rgb[white].mean(0)
        tint = np.clip(neutral / neutral.mean(), .88, 1.16)
    edit = visible | (unknown & (not require_depth))
    model[edit] *= tint
    model[~edit] = result[~edit]
    # Match edge softness to the camera. Sample the noise distribution on
    # smooth patches without copying scene edges into the leather.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gradient = np.hypot(gx, gy)
    sigma = np.clip(3.45 - np.percentile(gradient, 99) / 142., .94, 2.35)
    soft = cv2.GaussianBlur(model, (13, 13), sigma)
    detail = rgb.astype(np.float32) - cv2.GaussianBlur(rgb, (5, 5), 1.)
    quiet = detail[gradient < 32]
    strength = np.clip(quiet.std(), 1., 3.8) if len(quiet) else 1.
    noise = np.random.default_rng(17).standard_normal(rgb.shape, dtype=np.float32)
    opacity = cv2.GaussianBlur(edit.astype(np.float32), (13, 13), sigma)[edit, None]
    color = opacity * soft[edit] + (1. - opacity) * rgb[edit] + strength * noise[edit]
    result[edit] = np.clip(color, 0, 255).astype(np.uint8)
    if weight < 1.:
        result = cv2.addWeighted(result, weight, rgb, 1. - weight, 0.)
    return result, mask, info


def preview(clips, out, finish="saddle", require_depth=False):
    out.mkdir(parents=True, exist_ok=False)
    rows = []

    def samples(clip):
        for name, rgb, depth, pose, intr in frames(clip):
            image, mask, info = render(rgb, depth, pose, intr, finish, require_depth)
            yield name, rgb, image, mask, info, info["coverage_weight"]

    for clip in clips:
        for (name, rgb, image, mask, info, coverage), weight in ease_coverage(samples(clip)):
            if (out / f"{name}-compare.png").exists():
                raise ValueError(f"Duplicate source frame {name}")
            if weight < coverage:
                ratio = weight / coverage
                image = cv2.addWeighted(image, ratio, rgb, 1. - ratio, 0.)
            changed = np.any(image != rgb, axis=2)
            protected = mask[..., 1] == 0 if require_depth else ~mask[..., 1:].any(axis=2)
            red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
            rows.append({"name": name, **info, "applied_weight": round(weight, 3),
                         "occluded": red, "visible": green, "unknown": blue,
                         "changed": int(changed.sum()),
                         "inferred_changed": int((changed & (mask[..., 2] > 0)).sum()),
                         "protected_changes": int((protected & changed).sum())})
            for suffix, pixels in (("compare", np.hstack([rgb, image])), ("mask", mask)):
                cv2.imencode(".png", pixels[:, :, ::-1])[1].tofile(out / f"{name}-{suffix}.png")
    report = {"finish": finish, "require_depth": require_depth, "frames": rows}
    (out / "review.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if any(row["protected_changes"] for row in rows):
        raise RuntimeError("Modified protected pixels; see review.json")
    print(f"Compared {len(rows)} frames, {sum(row['changed'] > 0 for row in rows)} chair inserts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--clip", type=Path, action="append", help="Default: both chair samples")
    parser.add_argument("--finish", choices=LEATHER, default="saddle")
    parser.add_argument("--require-depth", action="store_true", help="Preserve unknown depth")
    args = parser.parse_args()
    preview(args.clip or CLIPS, args.out, args.finish, args.require_depth)
