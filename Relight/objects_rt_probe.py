"""Automatic object anchors for a live RGB-D stream.

Every anchor comes from the current clip: gravity and floor from ADE floor and
ceiling normals, desks from horizontal planes, chairs from upright blobs near
the floor, windows from rectangles in a vertical plane and cups from small
upright blobs on a tracked desk. No frame numbers or world coordinates.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
GROUPS = dict(wall=(0,), floor=(3, 28), ceiling=(5,), window=(8, 63, 18), desk=(33, 15, 64, 45),
              chair=(19, 30, 75, 31), screen=(74, 141, 143, 130), small=(98, 125, 135, 147, 142))
NAMES = tuple(GROUPS)
STRIDE = 4
CELL, MAP_U, MAP_V = .03, 8., .3
MAP = (int((3.7 + MAP_V) / CELL), int(2 * MAP_U / CELL))


def direction(vectors):
    # A per-axis median would depend on the world frame.
    mean = vectors.mean(0)
    mean /= np.linalg.norm(mean)
    close = vectors @ mean > np.cos(np.radians(10))
    if close.sum() >= 3:
        mean = vectors[close].mean(0)
    return (mean / np.linalg.norm(mean)).astype('f')


def overlap(a, b):
    w = min(a[1], b[1]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[2], b[2])
    if w <= 0 or h <= 0:
        return 0.
    inter = w * h
    return inter / ((a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - inter)


class Semantics:
    """Group probabilities from the ADE-150 network used by the live stream."""

    def __init__(self, gpu=True):
        import onnxruntime as ort
        if gpu:
            # onnxruntime-gpu finds cuDNN only after torch has loaded it.
            import torch  # noqa: F401
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        providers = ['CPUExecutionProvider']
        if gpu and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'CUDAExecutionProvider')
        self.net = ort.InferenceSession(str(ROOT / 'RealityEdit/indoor_ade512.onnx'), options, providers=providers)
        self.index = [np.array(GROUPS[name]) for name in NAMES]

    def __call__(self, rgb, size=(160, 120)):
        x = cv2.resize(rgb, (512, 512)).astype('f')
        x -= np.float32([123.675, 116.28, 103.53])
        x /= np.float32([58.395, 57.12, 57.375])
        logits = self.net.run(None, {'pixel_values': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0]
        return split(logits, self.index, size)


def split(logits, index, size):
    e = np.exp(logits - logits.max(0))
    e /= e.sum(0)
    probs = np.stack([cv2.resize(e[i].sum(0), size, interpolation=cv2.INTER_LINEAR) for i in index])
    ids = cv2.resize(logits.argmax(0).astype('B'), size, interpolation=cv2.INTER_NEAREST)
    return (np.clip(probs, 0, 1) * 255).astype('B'), ids


def cloud(depth, T, intr, stride):
    fx, fy, cx, cy = intr
    o = stride // 2
    z = depth[o::stride, o::stride].astype('f') / 1000
    h, w = z.shape
    y, x = np.mgrid[:h, :w].astype('f') * stride + o
    pc = np.stack(((x - cx) / fx * z, (y - cy) / fy * z, z), 2)
    valid = (z > .3) & (z < 6)
    world = pc @ T[:3, :3].T.astype('f') + T[:3, 3].astype('f')
    return pc, world, valid


def normals(pc, valid, T):
    dx = np.zeros_like(pc)
    dy = np.zeros_like(pc)
    dx[:, 1:-1] = pc[:, 2:] - pc[:, :-2]
    dy[1:-1] = pc[2:] - pc[:-2]
    n = np.cross(dx, dy)
    length = np.linalg.norm(n, axis=2, keepdims=True)
    n /= np.maximum(length, 1e-9)
    n[(n * pc).sum(2) > 0] *= -1
    good = valid.copy()
    good[:, 1:-1] &= valid[:, 2:] & valid[:, :-2]
    good[1:-1] &= valid[2:] & valid[:-2]
    good[[0, -1]] = good[:, [0, -1]] = False
    # Depth steps give long difference vectors that do not lie on one surface.
    span = np.maximum(np.linalg.norm(dx, axis=2), np.linalg.norm(dy, axis=2))
    good &= span < .06 * pc[..., 2] + .02
    return n @ T[:3, :3].T.astype('f'), good


def line_fit(points, rng, tolerance=.035, rounds=96):
    best, count = None, 0
    if len(points) < 20:
        return None, 0
    for _ in range(rounds):
        a, b = points[rng.choice(len(points), 2, replace=False)]
        d = b - a
        if d @ d < .04 ** 2:
            continue
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        inliers = abs((points - a) @ n) < tolerance
        if inliers.sum() > count:
            best, count = inliers, int(inliers.sum())
    if best is None:
        return None, 0
    p = points[best]
    center = p.mean(0)
    _, _, v = np.linalg.svd(p - center, full_matrices=False)
    n = v[-1]
    return (n, float(n @ center)), count


class Track:
    serial = 0

    def __init__(self, kind, seq):
        Track.serial += 1
        self.id, self.kind = Track.serial, kind
        self.first = self.last = seq
        self.hits, self.misses, self.recent = 0, 0, []
        self.cells = {}

    def hit(self, seq):
        self.hits += 1
        self.last = seq
        self.misses = 0
        self.recent = [s for s in self.recent if seq - s < 40] + [seq]

    @property
    def confirmed(self):
        return self.hits >= 3 and getattr(self, 'ready', True)

    @property
    def confidence(self):
        return round(min(1., self.hits / 8) * max(0., 1 - self.misses / 3), 3)


class Engine:
    """Per-frame detection and tracking. Feed frames with ``update``."""

    def __init__(self, intr, seed=7):
        self.intr = np.asarray(intr, 'f')
        self.rays = np.zeros((0, 3), 'f')
        self.rng = np.random.default_rng(seed)
        self.reset()

    def ray_grid(self, shape):
        h, w = shape
        if len(self.rays) != len(range(4, h, 8)) * len(range(4, w, 8)):
            fx, fy, cx, cy = self.intr
            y, x = np.mgrid[4:h:8, 4:w:8].astype('f')
            self.rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), 2).reshape(-1, 3)
        return self.rays

    def reset(self):
        self.down = None
        self.floor = None
        self.ceiling = None
        self.gravity = []
        self.pool = []
        self.drift = []
        self.floors = []
        self.locked = False
        self.basis = None
        self.tracks = []
        self.previous = None
        self.resets = getattr(self, 'resets', -1) + 1

    # Calibration ---------------------------------------------------------
    def calibrate(self, T, world, n, good, probs):
        if self.down is None:
            self.down = T[:3, 1].astype('f')
        votes = []
        for name, sign in (('floor', -1), ('ceiling', 1)):
            mask = good & (probs[NAMES.index(name)] > 160)
            if mask.sum() < 150:
                continue
            m = n[mask] * sign
            close = m @ self.down > (.94 if self.locked else .6)
            if close.sum() < 120:
                continue
            votes.append((direction(m[close]), name, mask, close))
        for g, name, mask, close in votes:
            if self.locked:
                # Heights and the plane basis share this axis, so it stays
                # fixed once locked. Drift is only reported.
                self.drift.append(float(np.degrees(np.arccos(np.clip(g @ self.down, -1, 1)))))
                if g @ self.down < np.cos(np.radians(10)):
                    continue
            elif name == 'floor':
                self.gravity.append(g)
                self.down = direction(np.array(self.gravity[-8:]))
                self.pool = (self.pool + [world[mask][close][::3]])[-20:]
                continue
            else:
                continue
            if name == 'floor':
                level = world[mask][close] @ self.down
                self.floors.append(float(np.median(level)))
                self.floors = self.floors[-30:]
                self.floor = float(np.median(self.floors))
            else:
                level = float(np.median(world[mask][close] @ self.down))
                self.ceiling = level if self.ceiling is None else .9 * self.ceiling + .1 * level
        if not self.locked and len(self.pool) >= 8:
            # Pixel normals of one view carry a few degrees of depth bias.
            # A plane through floor points from several views does not.
            p = np.concatenate(self.pool)
            g = self.down
            for _ in range(5):
                level = np.median(p @ g)
                keep = abs(p @ g - level) < .03
                _, _, v = np.linalg.svd(p[keep] - p[keep].mean(0), full_matrices=False)
                g = v[-1] * np.sign(v[-1] @ self.down)
            span = np.ptp(p[keep] @ np.linalg.svd(p[keep] - p[keep].mean(0), full_matrices=False)[2][:2].T, 0)
            if keep.sum() < 2000 or span.min() < .8:
                return
            self.down = g.astype('f')
            self.floor = float(np.median(p[keep] @ self.down))
            self.floors = [self.floor]
            e1 = T[:3, 0] - (T[:3, 0] @ self.down) * self.down
            e1 /= np.linalg.norm(e1)
            self.basis = (T[:3, 3].astype('f'), e1.astype('f'), np.cross(self.down, e1).astype('f'))
            self.locked = True

    def plane2d(self, p):
        o, e1, e2 = self.basis
        return np.stack(((p - o) @ e1, (p - o) @ e2), -1)

    def height(self, p):
        return self.floor - p @ self.down

    def lift(self, uv, h):
        o, e1, e2 = self.basis
        uv = np.asarray(uv, 'f')
        return o + uv[..., :1] * e1 + uv[..., 1:2] * e2 + (self.floor - h - o @ self.down) * self.down

    # Detection -----------------------------------------------------------
    def desk_obs(self, world, n, good, probs):
        h = self.height(world)
        flat = good & (n @ -self.down > .95) & (h > .5) & (h < 1.15)
        if flat.sum() < 100:
            return None
        support = cv2.dilate(np.maximum(probs[NAMES.index('desk')], probs[NAMES.index('screen')]),
                             np.ones((5, 5), 'B')) > 90
        bins = np.round(h[flat] / .015)
        values, counts = np.unique(bins, return_counts=True)
        peak = values[np.argmax(np.convolve(counts, np.ones(3), 'same'))] * .015
        inlier = flat & (abs(h - peak) < .025)
        if inlier.sum() < 100 or support[inlier].mean() < .5:
            return None
        level = float(np.median(h[inlier]))
        cells = {tuple(c) for c in np.floor(self.plane2d(world[inlier]) / .02).astype(int)}
        if len(cells) * 4e-4 < .06:
            return None
        return dict(height=level, cells=cells)

    def chair_obs(self, world, n, good, valid, probs):
        # The upsampled labels bleed onto the background at depth edges.
        mask = cv2.erode((probs[NAMES.index('chair')] > 150).astype('B'), np.ones((3, 3), 'B')) > 0
        mask &= valid
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('B'), connectivity=8)
        found = []
        up = -self.down
        for i in range(1, count):
            if stats[i, 4] < 30:
                continue
            blob = labels == i
            p = world[blob]
            h = self.height(p)
            hs = self.height(world)
            flat = blob & good & (n @ up > .85) & (hs > .3) & (hs < .7)
            seat = len({tuple(c) for c in np.floor(self.plane2d(world[flat]) / .03).astype(int)}) >= 25
            top, bottom = np.percentile(h, 95), np.percentile(h, 5)
            uv = self.plane2d(p)
            center = np.median(uv, 0)
            extent = np.percentile(uv, 95, 0) - np.percentile(uv, 5, 0)
            spread = np.linalg.svd(p - p.mean(0), compute_uv=False) / np.sqrt(len(p))
            if not (.45 < top < 1.5 and top - bottom > .25 and bottom < .55 and
                    .2 < extent.max() < 1.4 and spread[-1] > .035):
                continue
            found.append(dict(center=center, uv=uv, h=h, top=float(top), seat=bool(seat)))
        return found

    def window_obs(self, world, valid, probs, T):
        window = probs[NAMES.index('window')] > 128
        count, labels, stats, _ = cv2.connectedComponentsWithStats(window.astype('B'), connectivity=8)
        if count < 2:
            return None
        i = 1 + int(np.argmax(stats[1:, 4]))
        if stats[i, 4] < 150:
            return None
        blob = labels == i
        ring = cv2.dilate(blob.astype('B'), np.ones((9, 9), 'B')) > 0
        # Only the surrounding wall: depth through the glass measures outdoors.
        wall = ring & ~blob & valid & (probs[NAMES.index('wall')] > 100)
        uv = self.plane2d(world[wall])
        line, inliers = line_fit(uv, self.rng)
        if line is None or inliers < 80 or inliers < .45 * len(uv):
            return None
        n2, d = line
        o, e1, e2 = self.basis
        normal = n2[0] * e1 + n2[1] * e2
        offset = d + o @ normal
        eye = T[:3, 3]
        if eye @ normal - offset < 0:
            normal, offset = -normal, -offset
        if not .3 < eye @ normal - offset < 6:
            return None
        return dict(normal=normal.astype('f'), offset=float(offset), weight=inliers)

    def cup_obs(self, desk, depth, T):
        _, world, valid = cloud(depth, T, self.intr, 2)
        h = self.height(world) - desk['height']
        near = valid & (h > .008) & (h < .25)
        if near.sum() < 10:
            return []
        uv = self.plane2d(world[near])
        rect = desk['rect']
        local = (uv - rect[0]) @ rect[2]
        inside = (abs(local) < np.array(rect[1]) / 2 + .03).all(1)
        uv, hh = uv[inside], h[near][inside]
        if len(uv) < 10:
            return []
        cell = np.floor(uv / .01).astype(int)
        lo = cell.min(0)
        size = cell.max(0) - lo + 1
        if size.prod() > 4e6:
            return []
        top = np.zeros(size, 'f')
        np.maximum.at(top, tuple((cell - lo).T), hh)
        found = []
        # Papers and cables beside a can join it at low cuts; a higher cut
        # leaves only the can standing.
        for cut in (.02, .045, .07):
            mask = cv2.morphologyEx((top > cut).astype('B'), cv2.MORPH_CLOSE, np.ones((3, 3), 'B'))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, count):
                area = stats[i, 4] * 1e-4
                if not .0012 < area < .012:
                    continue
                ys, xs = np.nonzero(labels == i)
                heights = top[ys, xs]
                peak = float(np.percentile(heights, 90))
                (_, _), (a, b), _ = cv2.minAreaRect(np.stack((ys, xs), 1).astype('f'))
                a, b = sorted((a * .01 + .01, b * .01 + .01))
                if not (.03 < a and b < .12 and b / a < 1.9 and .06 < peak < .2):
                    continue
                # A can or cup is about as tall everywhere on its footprint.
                if (heights > .55 * peak).mean() < .55:
                    continue
                centre = (np.array([ys.mean(), xs.mean()]) + lo + .5) * .01
                if all(np.linalg.norm(centre - f['center']) > .05 for f in found):
                    found.append(dict(center=centre, width=float(b), height=peak))
        return found

    # Tracking ------------------------------------------------------------
    def nearest(self, kind, test):
        for track in self.tracks:
            if track.kind == kind and test(track):
                return track
        return None

    def track_desk(self, obs, seq):
        if obs is None:
            return
        cells = obs['cells']
        t = self.nearest('desk', lambda t: abs(t.level - obs['height']) < .05 and
                         len(cells & t.cells.keys()) > .15 * len(cells))
        if t is None:
            t = Track('desk', seq)
            t.level = obs['height']
            self.tracks.append(t)
        t.level = .8 * t.level + .2 * obs['height'] if t.hits else obs['height']
        for c in cells:
            t.cells[c] = t.cells.get(c, 0) + 1
        t.hit(seq)
        # One desk seen from two ends starts as two tracks at the same height.
        grown = {(a + i, b + j) for a, b in cells for i in (-1, 0, 1) for j in (-1, 0, 1)}
        for other in [o for o in self.tracks if o.kind == 'desk' and o is not t]:
            if abs(other.level - t.level) < .035 and len(grown & other.cells.keys()) >= 10:
                for c, k in other.cells.items():
                    t.cells[c] = t.cells.get(c, 0) + k
                t.hits += other.hits
                t.first = min(t.first, other.first)
                self.tracks.remove(other)
        t.rect = rectangle(t.cells, .02)

    def track_chairs(self, found, seq):
        for obs in found:
            t = self.nearest('chair', lambda t: np.linalg.norm(t.center - obs['center']) < .5)
            if t is None:
                t = Track('chair', seq)
                t.center = obs['center']
                t.top = []
                # A chair shows its seat from some viewpoint. Fans, bins and
                # dark cabinet doors that the network calls chair do not.
                t.ready = False
                self.tracks.append(t)
            t.ready |= obs['seat']
            cells = np.floor(obs['uv'] / .03).astype(int)
            seen = set()
            for c, hh in zip(map(tuple, cells), obs['h']):
                n, m = t.cells.get(c, (0, 0.))
                t.cells[c] = (n + (c not in seen), max(m, float(hh)))
                seen.add(c)
            t.top = (t.top + [obs['top']])[-20:]
            t.hit(seq)
            most = max(v[0] for v in t.cells.values())
            keep = {c: v for c, v in t.cells.items() if v[0] >= max(2, .2 * most)} or t.cells
            t.rect = rectangle(keep, .03)
            t.center = np.array(t.rect[0])
            tall = [np.array(c) * .03 + .015 for c, v in keep.items() if v[1] > np.median(t.top) - .15]
            t.back = None
            if tall:
                d = np.mean(tall, 0) - t.center
                if np.linalg.norm(d) > .06:
                    t.back = d / np.linalg.norm(d)

    def track_window(self, obs, seq, depth, T, probs):
        if obs is not None:
            walls = [t for t in self.tracks if t.kind == 'wall' and t.normal @ obs['normal'] > .97
                     and abs(t.offset - obs['offset']) < .25]
            wall = max(walls, key=lambda t: t.weight) if walls else None
            if wall is None:
                wall = Track('wall', seq)
                wall.normal, wall.offset, wall.weight = obs['normal'], obs['offset'], 0
                right = np.cross(-self.down, obs['normal'])
                wall.right = (right / np.linalg.norm(right)).astype('f')
                wall.pos = np.zeros(MAP, 'f')
                wall.tot = np.zeros(MAP, 'f')
                wall.deep = np.zeros(MAP, 'f')
                self.tracks.append(wall)
            k = obs['weight'] / (wall.weight + obs['weight'])
            normal = wall.normal * (1 - k) + obs['normal'] * k
            wall.normal = (normal / np.linalg.norm(normal)).astype('f')
            wall.offset = wall.offset * (1 - k) + obs['offset'] * k
            wall.weight = min(wall.weight + obs['weight'], 5e4)
            wall.hit(seq)
            for other in [t for t in self.tracks if t.kind == 'wall' and t is not wall]:
                if other.normal @ wall.normal > .99 and abs(other.offset - wall.offset) < .15:
                    keep, drop = (wall, other) if wall.weight >= other.weight else (other, wall)
                    # Both maps measure u from the same calibration origin.
                    keep.pos += drop.pos
                    keep.tot += drop.tot
                    keep.deep += drop.deep
                    keep.weight = min(keep.weight + drop.weight, 5e4)
                    for pane in self.tracks:
                        if pane.kind == 'window' and pane.wall is drop:
                            pane.wall = keep
                    self.tracks.remove(drop)
                    wall = keep
        for wall in [t for t in self.tracks if t.kind == 'wall']:
            if self.vote(wall, depth, T, probs):
                wall.voted = seq
                self.panes(wall, seq)

    def vote(self, wall, depth, T, probs):
        # Votes accumulate on a grid in the wall plane. Glass returns no depth
        # or the scene outside, so a ray votes unless something is in front.
        eye = T[:3, 3]
        rays = self.ray_grid(depth.shape) @ T[:3, :3].T
        facing = rays @ wall.normal
        t = (wall.offset - eye @ wall.normal) / np.where(abs(facing) > 1e-6, facing, 1e-6)
        z = depth[4::8, 4::8].reshape(-1) / 1000.
        # Grazing rays spread one pixel over many cells.
        steep = abs(facing) > .35 * np.linalg.norm(rays, axis=1)
        ok = steep & (t > .3) & (t < 4.5) & ((z == 0) | (z > t - .1))
        # A plane fitted once to the wrong surface would otherwise collect
        # window votes from whatever lies behind it.
        on = ok & (abs(z - t) < .03 + .015 * t) & (probs[NAMES.index('wall'), ::2, ::2].reshape(-1) > 100)
        if wall.hits < 3 or on.sum() < 60 or ok.sum() < 50:
            return False
        hit = eye + rays[ok] * t[ok, None]
        col = np.floor(((hit - self.basis[0]) @ wall.right + MAP_U) / CELL).astype(int)
        row = np.floor((self.height(hit) + MAP_V) / CELL).astype(int)
        inside = (col >= 0) & (col < MAP[1]) & (row >= 0) & (row < MAP[0])
        if inside.sum() < 50:
            return False
        p = probs[NAMES.index('window'), ::2, ::2].reshape(-1)[ok][inside] / 255.
        # Glass, and blinds set back in the reveal, read as missing or behind
        # the wall. Bright paint that the network calls window lies on it.
        behind = ((z == 0) | (z > t + .04))[ok][inside]
        idx = (row[inside], col[inside])
        touched = np.zeros(MAP, bool)
        touched[idx] = True
        for grid in (wall.pos, wall.tot, wall.deep):
            grid[touched] *= .95
        np.add.at(wall.pos, idx, p)
        np.add.at(wall.tot, idx, 1)
        np.add.at(wall.deep, idx, behind.astype('f'))
        return True

    @staticmethod
    def ratio(wall):
        pos = cv2.blur(wall.pos, (3, 3))
        tot = cv2.blur(wall.tot, (3, 3))
        return np.where(tot > .6, pos / np.maximum(tot, 1e-6), 0)

    def boxes(self, wall):
        # No closing: the frame bars between panes are only two or three cells.
        # The bars sit on the wall plane while glass and blinds lie behind it,
        # which separates casements that the labels run together.
        deep = cv2.blur(wall.deep, (3, 3)) / np.maximum(cv2.blur(wall.tot, (3, 3)), 1e-6)
        mask = cv2.morphologyEx(((self.ratio(wall) > .5) & (deep > .5)).astype('B'), cv2.MORPH_OPEN,
                                np.ones((3, 3), 'B'))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for i in range(1, count):
            x, y, w, h, _ = stats[i]
            blob = labels[y:y + h, x:x + w] == i
            # Bright blinds can bridge the bar between two casements.
            column = blob.mean(0) >= .6
            edges = np.flatnonzero(np.diff(np.r_[0, column.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                part = blob[:, a:b]
                rows = np.flatnonzero(part.mean(1) >= .5)
                if len(rows) == 0:
                    continue
                r0, r1 = rows[0], rows[-1] + 1
                box = np.array([x + a, x + b, y + r0, y + r1]) * CELL - [MAP_U, MAP_U, MAP_V, MAP_V]
                cells = part[r0:r1]
                if (.3 < box[1] - box[0] < 3.6 and .3 < box[3] - box[2] < 2.6 and box[2] > .2
                        and cells.sum() * CELL ** 2 > .15 and cells.mean() > .55
                        and np.median(deep[y + r0:y + r1, x + a:x + b][cells]) > .5):
                    yield box

    def panes(self, wall, seq):
        for box in self.boxes(wall):
            mid = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
            t = self.nearest('window', lambda t: t.wall is wall and t.last != seq and (
                overlap(t.box, box) > .3 or (t.box[0] < mid[0] < t.box[1] and t.box[2] < mid[1] < t.box[3])))
            if t is None:
                t = Track('window', seq)
                t.wall = wall
                self.tracks.append(t)
            t.box = box
            t.hit(seq)

    def plane_point(self, wall, u, v):
        p = wall.normal * wall.offset
        p = p + wall.right * (u - (p - self.basis[0]) @ wall.right)
        return p + self.down * (self.floor - v - p @ self.down)

    def track_cups(self, found, desk, seq):
        for obs in found:
            t = self.nearest('cup', lambda t: np.linalg.norm(t.center - obs['center']) < .06)
            if t is None:
                t = Track('cup', seq)
                t.center, t.sizes = obs['center'], []
                self.tracks.append(t)
            w = 1 / (t.hits + 1)
            t.center = t.center * (1 - w) + obs['center'] * w
            t.sizes = (t.sizes + [(obs['width'], obs['height'])])[-20:]
            t.desk, t.level = desk.id, desk.level
            t.hit(seq)

    # Anchors and visibility ------------------------------------------------
    def anchor(self, t):
        if t.kind == 'desk':
            (cu, cv), (a, b), axis = t.rect
            axis = np.asarray(axis)
            e = self.lift(np.array([axis, [-axis[1], axis[0]]]) + np.array([cu, cv]), t.level) - self.lift((cu, cv), t.level)
            return dict(center=self.lift((cu, cv), t.level).tolist(), axes=e.tolist(), size=[a, b],
                        height=round(float(t.level), 4), up=(-self.down).tolist())
        if t.kind == 'chair':
            (cu, cv), (a, b), axis = t.rect
            top = float(np.median(t.top))
            out = dict(center=self.lift((cu, cv), 0.).tolist(), size=[a, b], top=round(top, 4),
                       axis=self.lift(np.array([cu, cv]) + axis, 0.).tolist(), up=(-self.down).tolist())
            if t.back is not None:
                out['back'] = (self.lift(np.array([cu, cv]) + t.back, 0.) - self.lift((cu, cv), 0.)).tolist()
            return out
        if t.kind == 'window':
            l, r, b, tp = t.box
            center = self.plane_point(t.wall, (l + r) / 2, (b + tp) / 2)
            return dict(center=center.tolist(), right=t.wall.right.tolist(), up=(-self.down).tolist(),
                        normal=t.wall.normal.tolist(), half=[float(r - l) / 2, float(tp - b) / 2],
                        sill=round(float(b), 3), wall=t.wall.id)
        w, h = np.median(np.array(t.sizes), 0)
        return dict(base=self.lift(t.center, t.level).tolist(), width=round(float(w), 4),
                    height=round(float(h), 4), up=(-self.down).tolist(), desk=t.desk)

    def samples(self, t, a):
        up = -self.down
        if t.kind == 'desk':
            c, (e1, e2), (sa, sb) = np.array(a['center']), np.array(a['axes']), a['size']
            g = np.array([(i, j) for i in (-.35, 0, .35) for j in (-.35, 0, .35)])
            return c + g[:, :1] * sa * e1 + g[:, 1:] * sb * e2
        if t.kind == 'chair':
            c = np.array(a['center'])
            return c + up * np.linspace(.45, a['top'] - .05, 4)[:, None]
        if t.kind == 'window':
            c, r, half = np.array(a['center']), np.array(a['right']), a['half']
            g = np.array([(i, j) for i in (-.5, 0, .5) for j in (-.5, 0, .5)])
            return c + g[:, :1] * half[0] * r + g[:, 1:] * half[1] * up
        return np.array(a['base']) + up * a['height'] * np.array([.3, .5, .7])[:, None]

    def visible(self, t, a, depth, T, probs):
        p = np.atleast_2d(self.samples(t, a))
        local = (p - T[:3, 3]) @ T[:3, :3]
        fx, fy, cx, cy = self.intr
        z = local[:, 2]
        front = z > .2
        x = np.where(front, local[:, 0] / np.maximum(z, .2) * fx + cx, -1)
        y = np.where(front, local[:, 1] / np.maximum(z, .2) * fy + cy, -1)
        h, w = depth.shape
        inside = front & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if not inside.any():
            return False, False
        xi, yi = x[inside].astype(int), y[inside].astype(int)
        seen = depth[yi, xi] / 1000.
        has = seen > 0
        if t.kind == 'window':
            gx = np.minimum(xi // STRIDE, probs.shape[2] - 1)
            gy = np.minimum(yi // STRIDE, probs.shape[1] - 1)
            support = probs[NAMES.index('window'), gy, gx]
            return True, bool(len(support) >= 4 and np.mean(support > 90) < .25)
        if t.kind == 'cup':
            # A few centimetres of anchor error put a narrow can's centre on
            # the wall behind it. Look for the can anywhere in its footprint.
            zc = float(z[inside].mean())
            r = int(fx * (a['width'] / 2 + .03) / max(zc, .2))
            cx_, cy_ = int(x[inside].mean()), int(y[inside].mean())
            patch = depth[max(cy_ - r, 0):cy_ + r + 1, max(cx_ - r, 0):cx_ + r + 1] / 1000.
            patch = patch[patch > 0]
            if len(patch) < 10:
                return False, False
            return True, bool((patch > zc + .1).all())
        # Without depth on the footprint nothing confirms the object is still
        # there, so it is hidden but kept.
        if has.sum() < min(3, len(p)):
            return False, False
        margin = dict(desk=.12, chair=.25)[t.kind]
        beyond = has & (seen > z[inside] + margin)
        against = has.sum() >= min(3, len(p)) and beyond.sum() > .6 * has.sum()
        return True, bool(against)

    def update(self, rgb, depth, T, seq, probs, reset=False):
        T = np.asarray(T, 'f')
        if reset:
            self.reset()
        elif self.previous is not None:
            jump = np.linalg.norm(T[:3, 3] - self.previous[:3, 3])
            turn = np.trace(self.previous[:3, :3].T @ T[:3, :3])
            # A relocalisation or a new clip moves the camera further than a
            # hand-held sensor can between two processed frames.
            if jump > .6 or turn < 2:
                self.reset()
        self.previous = T
        pc, world, valid = cloud(depth, T, self.intr, STRIDE)
        n, good = normals(pc, valid, T)
        self.calibrate(T, world, n, good, probs)
        if not self.locked:
            return dict(seq=seq, locked=False, objects=[])
        self.track_desk(self.desk_obs(world, n, good, probs), seq)
        self.track_chairs(self.chair_obs(world, n, good, valid, probs), seq)
        self.track_window(self.window_obs(world, valid, probs, T), seq, depth, T, probs)
        for desk in [t for t in self.tracks if t.kind == 'desk' and t.confirmed and t.last == seq]:
            info = dict(height=desk.level, rect=(np.array(desk.rect[0]), desk.rect[1],
                                                  np.array([desk.rect[2], [-desk.rect[2][1], desk.rect[2][0]]]).T))
            self.track_cups(self.cup_obs(info, depth, T), desk, seq)
        objects = []
        for t in list(self.tracks):
            if t.kind == 'wall':
                continue
            if t.kind == 'window' and t.last != seq and getattr(t.wall, 'voted', None) == seq:
                # The wall map was refreshed and no longer contains this pane.
                t.misses += 1
                if t.misses >= 3:
                    self.tracks.remove(t)
                    continue
            if not t.confirmed:
                if seq - t.last > 30:
                    self.tracks.remove(t)
                continue
            a = self.anchor(t)
            seen, against = self.visible(t, a, depth, T, probs)
            if against and t.last != seq:
                t.misses += 1
                if t.misses >= (5 if t.kind == 'cup' else 3):
                    self.tracks.remove(t)
                    continue
            elif seen and t.last == seq:
                t.misses = 0
            objects.append(dict(id=t.id, kind=t.kind, present=bool(seen and t.misses == 0),
                                confidence=t.confidence, hits=t.hits, first=t.first, last=t.last, anchor=a))
        # Nearly parallel wall tracks can both map the same pane.
        kept = []
        for o in sorted((o for o in objects if o['kind'] == 'window'), key=lambda o: -o['hits']):
            c, half = np.array(o['anchor']['center']), o['anchor']['half']
            if any(np.linalg.norm(c - np.array(k['anchor']['center'])) < max(.3, min(half[0], k['anchor']['half'][0]))
                   for k in kept):
                o['present'] = False
                o['duplicate'] = True
            else:
                kept.append(o)
        return dict(seq=seq, locked=True, objects=objects)

    def calibration(self):
        return dict(down=self.down.tolist() if self.down is not None else None, floor=self.floor,
                    ceiling=self.ceiling, locked=self.locked, resets=self.resets,
                    drift_deg=dict(median=round(float(np.median(self.drift)), 2),
                                   p90=round(float(np.percentile(self.drift, 90)), 2)) if self.drift else None,
                    basis=[b.tolist() for b in self.basis] if self.basis else None)


def rectangle(cells, size):
    keys = np.array(list(cells.keys()))
    grid_lo = keys.min(0)
    shape = keys.max(0) - grid_lo + 1
    image = np.zeros(shape, 'B')
    image[tuple((keys - grid_lo).T)] = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
    i = 1 + int(np.argmax(stats[1:, 4]))
    pts = (np.argwhere(labels == i) + grid_lo + .5).astype('f') * size
    (cu, cv), (a, b), angle = cv2.minAreaRect(pts)
    axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    if a < b:
        a, b, axis = b, a, np.array([-axis[1], axis[0]])
    return (float(cu), float(cv)), (float(a + size), float(b + size)), axis


# Offline driver -------------------------------------------------------------
def semantic_cache(clip, frames, cache):
    if cache.exists():
        data = np.load(cache)
        if len(data['probs']) == len(frames):
            return data['probs'], data['ids'], float(data['ms'])
    sem = Semantics()
    probs = np.zeros((len(frames), len(NAMES), 120, 160), 'B')
    ids = np.zeros((len(frames), 120, 160), 'B')
    times = []
    with np.load(clip) as data:
        rgb = data['rgb']
        for k, i in enumerate(frames):
            t0 = time.perf_counter()
            probs[k], ids[k] = sem(rgb[i])
            times.append(time.perf_counter() - t0)
    ms = float(np.median(times[5:] or times) * 1000)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, probs=probs, ids=ids, ms=ms)
    return probs, ids, ms


COLORS = dict(desk=(60, 200, 60), chair=(0, 140, 255), window=(255, 220, 0), cup=(255, 0, 255))


def overlay(rgb, frame, engine, T, intr):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    fx, fy, cx, cy = intr

    def project(p):
        local = (np.atleast_2d(p) - T[:3, 3]) @ T[:3, :3]
        z = np.maximum(local[:, 2], .05)
        return np.stack((local[:, 0] / z * fx + cx, local[:, 1] / z * fy + cy), 1).astype(np.int32), local[:, 2] > .05

    up = -engine.down
    for o in frame['objects']:
        if not o['present']:
            continue
        a, color = o['anchor'], COLORS[o['kind']]
        if o['kind'] == 'desk':
            c, (e1, e2), (sa, sb) = np.array(a['center']), np.array(a['axes']), a['size']
            polys = [c + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])[:, :1] * sa / 2 * e1 +
                     np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])[:, 1:] * sb / 2 * e2]
        elif o['kind'] == 'window':
            c, r, (hw, hh) = np.array(a['center']), np.array(a['right']), a['half']
            polys = [c + np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])[:, :1] * r +
                     np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])[:, 1:] * up]
        elif o['kind'] == 'chair':
            c, axis = np.array(a['center']), np.array(a['axis']) - np.array(a['center'])
            side = np.cross(up, axis)
            sa, sb = a['size']
            base = [c + i * sa / 2 * axis + j * sb / 2 * side for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            polys = [np.array(base), np.array(base) + up * a['top']]
            polys += [np.array([b, b + up * a['top']]) for b in base]
            if 'back' in a:
                polys.append(np.array([c + up * .5, c + up * .5 + np.array(a['back']) * .3]))
        else:
            base, w, h = np.array(a['base']), a['width'], a['height']
            ring = [base + w / 2 * (np.cos(t) * engine.basis[1] + np.sin(t) * engine.basis[2]) for t in np.linspace(0, 2 * np.pi, 13)]
            polys = [np.array(ring), np.array(ring) + up * h, np.array([base, base + up * h])]
        for poly in polys:
            pts, ok = project(poly)
            if ok.all():
                cv2.polylines(image, [pts], len(poly) > 2, color, 2, cv2.LINE_AA)
        pts, ok = project(np.array(a.get('center', a.get('base'))))
        if ok.all():
            cv2.putText(image, f"{o['kind']}#{o['id']} {o['confidence']:.2f}", tuple(pts[0] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, color, 1, cv2.LINE_AA)
    cv2.putText(image, f"seq {frame['seq']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def spans(seqs, gap):
    out = []
    for s in seqs:
        if out and s - out[-1][1] <= gap:
            out[-1][1] = s
        else:
            out.append([s, s])
    return out


def run(clip, out, step=2, start=0, stop=None, transform=None, render=(), cache=None):
    with np.load(clip) as data:
        intr, poses, total = data['K'].astype('f'), data['poses'].astype('f'), len(data['poses'])
        frames = np.arange(start, stop or total, step)
        cache = cache or ROOT / 'temp/cursor_debug' / f'ade_{Path(clip).stem}_{start}_{step}_{len(frames)}.npz'
        probs, ids, ade_ms = semantic_cache(clip, frames, cache)
        if transform is not None:
            poses = transform @ poses
        engine = Engine(intr)
        timeline, geo = [], []
        rgb, depth = data['rgb'], data['depth']
        out.mkdir(parents=True, exist_ok=True)
        for k, i in enumerate(frames):
            seq = int(i) + 1
            d = depth[i]
            t0 = time.perf_counter()
            frame = engine.update(None, d, poses[i], seq, probs[k])
            geo.append(time.perf_counter() - t0)
            timeline.append(frame)
            if seq in render:
                cv2.imencode('.jpg', overlay(rgb[i], frame, engine, poses[i], intr), [cv2.IMWRITE_JPEG_QUALITY, 88])[1] \
                    .tofile(str(out / f'{seq}-objects.jpg'))
    for wall in [t for t in engine.tracks if t.kind == 'wall' and t.hits >= 3]:
        seen = cv2.blur(wall.tot, (3, 3)) > .6
        image = np.where(seen, 60 + 195 * engine.ratio(wall), 0).astype('B')
        image = cv2.cvtColor(cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        for box in engine.boxes(wall):
            x0, x1, y0, y1 = ((box + [MAP_U, MAP_U, MAP_V, MAP_V]) / CELL * 2).astype(int)
            cv2.rectangle(image, (x0, y0), (x1, y1), (0, 200, 255), 1)
        deep = cv2.blur(wall.deep, (3, 3)) / np.maximum(cv2.blur(wall.tot, (3, 3)), 1e-6)
        deep = cv2.resize(np.where(seen, 60 + 195 * deep, 0).astype('B'), None, fx=2, fy=2,
                          interpolation=cv2.INTER_NEAREST)
        image = np.vstack((image[::-1], cv2.cvtColor(deep[::-1], cv2.COLOR_GRAY2BGR)))
        cv2.imencode('.png', image)[1].tofile(str(out / f'wall{wall.id}-map.png'))
    final = {o['id']: o for o in timeline[-1]['objects']}
    history = {}
    for frame in timeline:
        for o in frame['objects']:
            history[o['id']] = o
    present, kinds = {}, {}
    for frame in timeline:
        for o in frame['objects']:
            if o['present']:
                present.setdefault(o['id'], []).append(frame['seq'])
                kinds.setdefault(o['kind'], set()).add(frame['seq'])
    objects = [dict(id=o['id'], kind=o['kind'], hits=o['hits'], first=o['first'], last=o['last'],
                    confidence=o['confidence'], anchor=o['anchor'],
                    present=[list(map(int, s)) for s in spans(present.get(o['id'], []), 4 * step)])
               for o in final.values()]
    summary = dict(clip=str(clip), frames=len(frames), step=step, start=start,
                   ade_ms=round(ade_ms, 1), geometry_ms=round(float(np.median(geo) * 1000), 2),
                   geometry_p95_ms=round(float(np.percentile(geo, 95) * 1000), 2),
                   locked_at=next((f['seq'] for f in timeline if f['locked']), None),
                   calibration=engine.calibration(), created=Track.serial,
                   present={k: [list(map(int, s)) for s in spans(sorted(v), 4 * step)] for k, v in kinds.items()},
                   objects=objects,
                   history=[dict(id=o['id'], kind=o['kind'], hits=o['hits'], first=o['first'], last=o['last'],
                                 removed=o['id'] not in final, anchor=o['anchor'],
                                 present=[list(map(int, s)) for s in spans(present.get(o['id'], []), 4 * step)])
                            for o in history.values()])
    (out / 'calibration.json').write_text(json.dumps(summary, indent=1))
    (out / 'timeline.jsonl').write_text('\n'.join(json.dumps(dict(seq=f['seq'], locked=f['locked'],
        objects=[dict(id=o['id'], kind=o['kind'], present=o['present'], confidence=o['confidence'])
                 for o in f['objects']])) for f in timeline))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip', default=str(ROOT / 'temp/tum/fr1_room_52full.npz'))
    ap.add_argument('--out', default=str(ROOT / 'Relight/out/objects_rt/cursor_probe'))
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int)
    ap.add_argument('--seed', type=int, help='apply a random rigid transform to all poses')
    ap.add_argument('--render', default='', help='comma separated seqs to draw')
    a = ap.parse_args()
    transform = None
    if a.seed is not None:
        rng = np.random.default_rng(a.seed)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        transform = np.eye(4, dtype='f')
        transform[:3, :3] = q * np.sign(np.linalg.det(q))
        transform[:3, 3] = rng.uniform(-5, 5, 3)
    render = {int(s) for s in a.render.split(',') if s}
    summary = run(a.clip, Path(a.out), a.step, a.start, a.stop, transform, render)
    print(json.dumps({k: v for k, v in summary.items() if k != 'objects'}, indent=1))
    for o in summary['objects']:
        print(o['kind'], o['id'], 'hits', o['hits'], 'conf', o['confidence'], 'present', o['present'][:8])


if __name__ == '__main__':
    main()
