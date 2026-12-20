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


def desk_cells(u, v):
    """5 mm cells inside the calibrated tabletop footprint."""
    return ((u + .05) * 200).astype(int), ((v + 1.27) * 200).astype(int)


def support_map(sequence):
    """Count distinct training views that see a pale surface at desk height."""
    votes = np.zeros((200, 320), np.int32)
    for name, rgb, depth, pose, intr in sequence:
        if not name.endswith("-train"):
            continue
        u, v, z, denom = desk_coordinates(depth.shape, pose, intr)
        error = (depth * .001 - z) * denom
        pale = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 165) & (np.ptp(rgb, axis=2) < 54)
        surface = pale & (depth > 0) & (z > .3) & (z < 2.3) & (v > -1.24) & (v < .21)
        ref = surface & (u > .62) & (u < .76) & (abs(error) < .04)
        if ref.sum() < 150:
            continue
        bias = np.clip(np.median(error[ref]), -.02, .02)
        seen = surface & (u > -.04) & (u < .797) & (abs(error - bias) < .012)
        # Repeated samples within one view contribute one vote per cell.
        cells = np.zeros_like(votes, dtype=np.uint8)
        cells[desk_cells(u[seen], v[seen])] = 1
        votes += cv2.dilate(cells, np.ones((3, 3), np.uint8)).astype(votes.dtype)
    return votes


@lru_cache(maxsize=2)
def texture(finish):
    if finish == "slate":
        # Fixed world-space mineral clouds, finer inclusions and grain. Avoid
        # magnifying the folds in the old nearly uniform albedo photograph.
        rng = np.random.default_rng(28)
        tone = np.zeros((1024, 1024), np.float32)
        for size, strength in ((14, 6), (55, 5), (180, 6), (480, 12), (1024, 19)):
            field = rng.standard_normal((size, size), dtype=np.float32)
            tone += strength * cv2.resize(field, tone.shape, interpolation=cv2.INTER_CUBIC)
        # Thin mineral veins follow the contours of a warped, low-frequency
        # field. Use the same field at every pose so the features don't swim.
        rock = np.zeros_like(tone)
        for size, amplitude in ((6, 1.), (21, .23), (73, .065), (260, .025)):
            field = rng.standard_normal((size, size), dtype=np.float32)
            rock += amplitude * cv2.resize(field, tone.shape, interpolation=cv2.INTER_CUBIC)
        tone += 31 * np.exp(-np.square(rock / .082)) - 12 * np.exp(-np.square((rock - .17) / .12))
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
    # Short pores and streaks along the grain break up the smooth bands.
    rng = np.random.default_rng(14)
    for length, amount in ((19, 4.), (5, 7.)):
        fibers = rng.standard_normal((len(gray), gray.shape[1] // length), dtype=np.float32)
        grain += amount * cv2.resize(fibers, gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    return (grain[:, :, None] * .75 + [148, 119, 95]).astype(np.float32)


def reflected_props(rgb, depth_mm, pose, intr, foreground, offset):
    """Reflect measured points across the desk plane and project them back into the same view."""
    y, x = np.nonzero(foreground & (depth_mm > 0) & (offset > -.40))
    fx, fy, cx, cy = intr
    rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x))))
    normal = NORMAL @ pose[:3, :3]
    points = depth_mm[y, x, None] * .001 * rays - 2 * offset[y, x, None] * normal / (normal @ normal)
    uv = np.rint(points[:, :2] / np.maximum(points[:, 2:], .05) * [fx, fy] + [cx, cy]).astype(int)
    h, w = depth_mm.shape
    keep = (points[:, 2] > .05) & ((uv >= 0) & (uv < [w, h])).all(axis=1)
    col, row = uv[keep].T
    colors = rgb[y[keep], x[keep]].astype(np.float32)
    strength = np.exp(offset[y[keep], x[keep]] / .32)
    # Pool overlaps before blurring so dense depth edges cannot burn in.
    layer = np.zeros((h, w, 4), np.float32)
    np.add.at(layer, (row, col), np.column_stack((colors * strength[:, None], strength)))
    layer = cv2.GaussianBlur(layer, (37, 37), 8.)
    return layer[..., :3] / np.maximum(layer[..., 3:], .001), np.minimum(layer[..., 3], 1.)


def render(rgb, depth_mm, pose, intr, finish="oak", require_depth=False, *, support=None):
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
    error = (depth_mm * .001 - z) * denom
    side = v - .11 * (u - .55)
    shoulder = ((u > .33) & (u < .42) & (side > -.61) & (side < -.53)
                & (depth_mm > 0) & (error < -.022) & (gray > 150))
    extra = np.clip(np.percentile(side[shoulder], 95) + .565, 0., .015) if shoulder.sum() > 150 else 0.
    keyboard = ((u > .294) & (front < lip) & (v > -1.067 + .16 * (u - .6))
                & (side < -.565 + extra * np.clip((.55 - u) / .14, 0., 1.)))
    # The monitor sits on a diagonal stack of white paper. A depth-only veto
    # fragments this thin object along the right sensor border.
    paper = (v > -.593) & (u < .164 + .61 * (v + .593)) & (v < -.34 + .46 * (.32 - u))
    smooth = cv2.GaussianBlur(rgb, (5, 5), 1.)
    r, g, b = smooth.astype(np.int16).transpose(2, 0, 1)
    note = (v > -.31) & (g - b > 23) & (g > r - 5)
    note = cv2.medianBlur(note.astype(np.uint8), 5) > 0
    chroma = np.ptp(smooth, axis=2)
    neutral = (chroma < 47) & (gray > 112)
    # Bright warm fringes below the keyboard can have a very weak blue
    # channel. Keep the saturated stationery and the cable itself protected.
    neutral |= (v < -.5) & (r > 155) & (g > 132) & (r > g) & (r - g < 45) & (b < g + 30)
    # Reject narrow dark wires and their softer edges before admitting any fill.
    wire = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), gray)
    under_lip = (front >= lip) & (front < lip + .025) & (v > -1.06) & (v < -.57)
    cable = ((wire >= 32) | (ridge >= 20)) & (~under_lip | (wire >= 60))
    objects = keyboard | paper | note | ~neutral | cable
    surface = area & ~objects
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
    # Never use inferred corrections to establish support for another region.
    mouse = (u > .36) & (u < .56) & (v > -.575) & (v < -.43)
    fringe = np.zeros_like(surface)
    if support is not None:
        # Color and depth lag each other around the keyboard, mouse and paper.
        left = (u > .34) & (u < .61) & (v > -1.17) & (v < -1.067 + .16 * (u - .6))
        kernel = np.ones((31, 31), np.uint8)
        dark = cv2.dilate((mouse & (gray < 90)).astype(np.uint8), kernel)
        edge = (left & (cv2.dilate(keyboard.astype(np.uint8), kernel) > 0)) | (mouse & (dark > 0))
        # A small displaced paper corner can abut the depth sensor's cutoff.
        cutoff = cv2.dilate((depth_mm == 0).astype(np.uint8), np.ones((23, 23), np.uint8))
        corner = (cutoff > 0) & (u > .10) & (u < .215) & (v > -.66) & (v < -.58)
        pale = (edge & (gray > 150)) | (corner & (gray > 125))
        gap = cv2.distanceTransform((~(core & allowed)).astype(np.uint8), cv2.DIST_L2, 3)
        candidate = (surface & foreground & pale & (gap < 12) & (error - bias > -.065)
                     & (chroma < 43))
        fringe[candidate] = support[desk_cells(u[candidate], v[candidate])] >= 4
        allowed |= fringe
    mask[foreground & ~fringe, 0] = 255
    mask[allowed & core, 1] = 255
    mask[allowed & inferred, 2] = 255
    mask[fringe, 2] = 128
    # At a blurred silhouette one pixel contains both the dark object and
    # the old white desk. Keep the solid core, correct only that mixture.
    border = cv2.dilate(allowed.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    low = cv2.erode(gray, np.ones((9, 9), np.uint8))
    high = cv2.dilate(gray, np.ones((11, 11), np.uint8))
    partial = (area & border & ~allowed & ~foreground & ~note & (distance < 70)
               & ((depth_mm == 0) | (error - bias < .03)))
    warm_rim = mouse & (r > g) & (g > b) & (r - g < 48) & (g - b < 62)
    mixed = (partial & ~keyboard & ~paper & (low < 72) & (high > 140)
             & (gray > 60) & ((chroma < 58) | warm_rim))
    # The keyboard and white sheets have almost no contrast against the
    # original surface. Feather their geometric outline at camera scale.
    pale_edge = partial & (keyboard | paper) & (gray > 140) & (chroma < 42)
    mask[mixed | pale_edge, 2] = 64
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
    if finish == "oak":
        ty += 2.8 * np.sin(tx * .021 + ty * .032) + 1.3 * np.cos(tx * .038 - ty * .054)
    mapped = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mapped = cv2.GaussianBlur(mapped, (9, 9), 1.1 if finish == "oak" else .85)
    # Transfer low-frequency illumination, ambient tint and camera grain.
    base = cv2.GaussianBlur(gray, (9, 9), 2.).astype(np.float32)
    shade = base / 238.
    blockers = (area & (objects | (foreground & ~edit))).astype(np.float32)
    contact = cv2.GaussianBlur(blockers, (13, 13), 2.6)
    penumbra = cv2.GaussianBlur(blockers, (41, 41), 9.)
    shadow = np.maximum(.24, 1. - .66 * contact - .61 * penumbra)
    color = mapped[edit] * shade[edit, None]
    reflected, strength = reflected_props(rgb, depth_mm, pose, intr, foreground & ~fringe, error - bias)
    gloss = .17 if finish == "slate" else .08
    color += gloss * strength[edit, None] * (reflected[edit] - color)
    if finish == "slate":
        # A broad grazing highlight from the bright side of the room.
        camera = pose[:3, 3]
        distance_to_eye = np.hypot(u[edit] - camera[0], v[edit] - camera[2])
        sheen = np.clip((distance_to_eye - .4) / .9, 0., 1.)
        color += 12 * (sheen * shade[edit])[:, None]
    color += .45 * (smooth[edit].astype(np.float32) - base[edit, None])
    # Blur across the silhouette only towards the desk. Never modify props.
    layer = rgb.astype(np.float32)
    # Apply a portion before feathering to soften the contact without
    # reintroducing a bright cutout along the edge of pale objects.
    attenuation = np.sqrt(shadow[edit, None])
    layer[edit] = color * attenuation
    edge = cv2.GaussianBlur(layer, (11, 11), 2.1)
    feather = cv2.GaussianBlur((~edit).astype(np.float32), (13, 13), 2.6)
    blend = np.minimum(2.2 * feather[edit, None], .85)
    grain = (rgb[edit].astype(np.float32) - smooth[edit]).clip(-12, 12)
    shaded = (layer[edit] + blend * (edge[edit] - layer[edit])) * attenuation
    # Retain low-contrast cable detail even where motion blur spreads the
    # dark core over several pixels and it no longer passes the wire veto.
    mouse_wire = (u[edit] > .16) & (u[edit] < .43) & (v[edit] > -.64) & (v[edit] < -.46)
    shaded -= (mouse_wire * np.minimum(wire[edit], 36) * .85)[:, None]
    # A narrow bevel at the step down to the laptop desk. Soften the cut
    # on this side only, keeping the neighbouring white surface intact.
    inset = v[edit, None] + 1.24
    bevel = 1. - .46 * np.exp(-inset / .006) + .15 * np.exp(-((inset - .012) / .005)**2)
    fade = .5 * np.exp(-(inset / .005)**2)
    result[edit] = np.clip(shaded * bevel * (1. - fade) + rgb[edit] * fade + .85 * grain, 0, 255)
    if not require_depth:
        light_props = keyboard | paper | note
        rim = cv2.dilate(light_props.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        rim = edit & rim & (gray > 122)
        alpha = np.clip(1.12 * (1. - feather) - .06, 0., 1.)
        soften = (1. - alpha[rim, None]) * np.clip((low[rim, None].astype(float) - 62) / 50., 0., 1.)
        result[rim] = rgb[rim] * soften + result[rim] * (1. - soften)
        shadowed = mapped[pale_edge] * shade[pale_edge, None] * .65
        result[pale_edge] = np.clip(rgb[pale_edge] * (1. - alpha[pale_edge, None])
                                    + shadowed * alpha[pale_edge, None], 0, 255)
    if not require_depth and mixed.any():
        # Estimate the fraction of white desk in a mixed pixel from the
        # local intensity range. Replace just that contribution.
        fraction = (gray[mixed] - low[mixed]) / (high[mixed] - low[mixed])
        white = high[mixed, None].astype(np.float32)
        target = mapped[mixed] * (white / 238.) * .65
        # Narrow wires often have opposing red and blue fringes from the
        # sensor. Carry a bounded amount of the local foreground tint.
        tint = smooth[mixed].astype(np.float32)
        dark = low[mixed, None] + .5 * (tint - tint.mean(axis=1, keepdims=True)).clip(-30, 30)
        result[mixed] = np.clip(dark + fraction[:, None] * (target - dark), 0, 255)
    return result, mask


def preview(clip, out, finish, require_depth, scene):
    sequence = list(frames(clip))
    support = support_map(sequence)
    if scene:
        matches = [cup_preview.locate(rgb, depth, pose, intr)
                   for _, rgb, depth, pose, intr in sequence]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, (name, rgb, depth, pose, intr) in enumerate(sequence):
        image, mask = render(rgb, depth, pose, intr, finish, require_depth, support=support)
        protected = mask[:, :, 1] == 0 if require_depth else ~mask[:, :, 1:].any(axis=2)
        changed = np.any(image != rgb, axis=2)
        if np.any(protected & changed):
            raise RuntimeError(f"Unexpected edit outside desk in {name}")
        red, green, blue = map(int, np.count_nonzero(mask, axis=(0, 1)))
        row = {"name": name, "occluded": red, "visible": green, "inferred": blue,
               "changed": int(changed.sum()),
               "inferred_changes": int(np.count_nonzero(changed & (mask[:, :, 2] > 0))),
               "registration_changes": int(np.count_nonzero(changed & (mask[:, :, 2] == 128))),
               "mixed_changes": int(np.count_nonzero(changed & (mask[:, :, 2] == 64))),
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
