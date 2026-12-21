import unittest

import cv2
import numpy as np

from objects_rt_probe import NAMES, STRIDE, Engine

DESK = .75


def scene(w=640, h=480, frames=24):
    """A floor (world +y is down) with a desk top 0.75 m above it."""
    fx = fy = 525. * w / 640
    intr = [fx, fy, w / 2 - .5, h / 2 - .5]
    y, x = np.mgrid[:h, :w].astype('f')
    rays = np.stack(((x - intr[2]) / fx, (y - intr[3]) / fy, np.ones_like(x)), 2)
    out = []
    for i in range(frames):
        R = cv2.Rodrigues(np.array([-.75, .02 * i - .2, 0.]))[0]
        T = np.eye(4, dtype='f')
        T[:3, :3], T[:3, 3] = R, [.03 * i - .4, -1.5, 0]
        d = rays @ R.T
        t_floor = -T[1, 3] / np.where(d[..., 1] > 1e-6, d[..., 1], np.nan)
        t_desk = (-DESK - T[1, 3]) / np.where(d[..., 1] > 1e-6, d[..., 1], np.nan)
        hit = T[:3, 3] + d * t_desk[..., None]
        on_desk = (abs(hit[..., 0]) < .6) & (hit[..., 2] > 1.2) & (hit[..., 2] < 2.) & (t_desk > 0)
        t = np.where(on_desk, t_desk, t_floor)
        z = np.nan_to_num(t * rays[..., 2], nan=0.)
        depth = np.where((z > .3) & (z < 6), np.rint(z * 1000), 0).astype('H')
        probs = np.zeros((len(NAMES), h // STRIDE, w // STRIDE), 'B')
        g = np.s_[STRIDE // 2::STRIDE, STRIDE // 2::STRIDE]
        probs[NAMES.index('desk')][on_desk[g]] = 255
        probs[NAMES.index('floor')][~on_desk[g] & (depth[g] > 0)] = 255
        out.append((np.zeros((h, w, 3), 'B'), depth, T, probs))
    return intr, out


def run(intr, frames, transform=np.eye(4, dtype='f')):
    engine = Engine(intr)
    for seq, (rgb, depth, T, probs) in enumerate(frames, 1):
        info = engine.update(rgb, depth, transform @ T, seq, probs)
    return engine, info, seq


def desks(info):
    return [o for o in info['objects'] if o['kind'] == 'desk' and o['present']]


class ProbeTest(unittest.TestCase):
    def test_desk_height_and_blank_frame(self):
        intr, frames = scene()
        engine, info, seq = run(intr, frames)
        self.assertTrue(info['locked'])
        found = desks(info)
        self.assertTrue(found)
        self.assertAlmostEqual(found[0]['anchor']['height'], DESK, delta=.02)
        rgb, depth, T, probs = frames[-1]
        blank = engine.update(rgb, np.zeros_like(depth), T, seq + 1, np.zeros_like(probs))
        self.assertFalse([o for o in blank['objects'] if o['present']])

    def test_rigid_transform_and_resolution(self):
        intr, frames = scene()
        _, base, _ = run(intr, frames)
        move = np.eye(4, dtype='f')
        move[:3, :3] = cv2.Rodrigues(np.array([.7, -1., .4]))[0]
        move[:3, 3] = [2.4, -.7, -1.3]
        _, moved, _ = run(intr, frames, move)
        a, b = desks(base)[0]['anchor'], desks(moved)[0]['anchor']
        self.assertAlmostEqual(a['height'], b['height'], delta=1e-3)
        expect = move[:3, :3] @ np.array(a['center']) + move[:3, 3]
        self.assertLess(np.linalg.norm(expect - b['center']), .01)
        small_intr, small = scene(480, 360)
        _, info, _ = run(small_intr, small)
        self.assertAlmostEqual(desks(info)[0]['anchor']['height'], DESK, delta=.02)


if __name__ == '__main__':
    unittest.main()
