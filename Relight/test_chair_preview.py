"""Visibility and material anchoring for the fr1_room upholstery preview."""
import unittest

import numpy as np

from chair_preview import (
    CLIPS,
    PANELS,
    WIDTH,
    ease_coverage,
    frames,
    panel_coordinates,
    render,
)


class ChairTests(unittest.TestCase):
    def setUp(self):
        center, normal, _ = PANELS[0]
        forward = normal / np.linalg.norm(normal)
        self.pose = np.eye(4)
        self.pose[:3, :3] = np.column_stack((-WIDTH, np.cross(WIDTH, forward), forward))
        self.pose[:3, 3] = center - forward
        self.intr = np.array([160., 160., 50., 50.])
        self.rgb = np.full((101, 101, 3), [15, 18, 50], np.uint8)
        self.depth = np.full((101, 101), 1000, np.uint16)

    def test_world_coordinates_follow_camera_translation(self):
        center, normal, _ = PANELS[0]
        moved = self.pose.copy()
        moved[:3, 3] += .05 * WIDTH
        u, v, z = panel_coordinates(self.depth.shape, moved, self.intr, center, normal)
        np.testing.assert_allclose([u[50, 58], v[50, 58], z[50, 58]], [0., 0., 1.], atol=1e-6)

    def test_protect_foreground_and_distinguish_missing_measurements(self):
        self.depth[:, 50] = 480
        self.depth[40, 42] = 0
        self.depth[40, 43] = 1800
        original = self.rgb.copy()
        image, mask = render(self.rgb, self.depth, self.pose, self.intr)
        strict, diagnostic = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        np.testing.assert_array_equal(mask, diagnostic)
        np.testing.assert_array_equal(mask[50, 50], [255, 0, 0])
        np.testing.assert_array_equal(mask[40, 42], [0, 0, 255])
        np.testing.assert_array_equal(mask[40, 43], [0, 0, 255])
        np.testing.assert_array_equal(image[:, 50], original[:, 50])
        np.testing.assert_array_equal(strict[mask[:, :, 1] == 0], original[mask[:, :, 1] == 0])
        np.testing.assert_array_equal(self.rgb, original)
        self.assertFalse(np.array_equal(image[40, 42], original[40, 42]))

    def test_no_support_or_no_blue_returns_source(self):
        for rgb, depth in ((self.rgb, self.depth * 0), (self.rgb * 0 + 100, self.depth)):
            image, mask = render(rgb, depth, self.pose, self.intr)
            np.testing.assert_array_equal(image, rgb)
            self.assertFalse(mask.any())

    def test_change_pattern_without_changing_footprint(self):
        image, mask = render(self.rgb, self.depth, self.pose, self.intr)
        plaid, other = render(self.rgb, self.depth, self.pose, self.intr, pattern="plaid")
        np.testing.assert_array_equal(other, mask)
        self.assertGreater((image != plaid).any(axis=2).sum(), 300)

    def test_no_half_chair_when_depth_cuts_off(self):
        self.depth[:, 56:] = 0
        strict, mask = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        self.assertTrue(mask[:, :, 1].any() and mask[:, :, 2].any())
        np.testing.assert_array_equal(strict, self.rgb)
        self.depth[:, 42:] = 0
        preview, _ = render(self.rgb, self.depth, self.pose, self.intr)
        np.testing.assert_array_equal(preview, self.rgb)

    def test_plaid_tracks_local_shading(self):
        self.rgb[:50] = [7, 10, 23]
        image, _ = render(self.rgb, self.depth, self.pose, self.intr, "teal", pattern="plaid")
        dark = image[25:42, 30:70].mean()
        bright = image[58:75, 30:70].mean()
        self.assertGreater(bright, dark * 1.2)
        self.assertLess(bright, 55.)

    def test_transition_limits_both_directions_without_bridging_dropouts(self):
        samples = [(f"{i}-train", w)
                   for i, w in enumerate([0., 1., 1., .3, 1., 1., 0., 1.])]
        samples.append(("25-test", 1.))
        output = list(ease_coverage(samples))
        self.assertEqual(samples, [sample for sample, _ in output])
        np.testing.assert_allclose([weight for _, weight in output],
                                   [0., .2, .4, .3, .4, .2, 0., .2, 1.])

    def test_rust_has_dark_trim_and_muted_center(self):
        image, mask = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        row = image[50, mask[50, :, 1] > 0]
        middle = row[25:45].mean(axis=0)
        self.assertGreater(middle[0], middle[2] + 15)
        self.assertLess(middle[0] - middle[2], 45)
        self.assertLess(row[:4].mean(), middle.mean() * .8)

    @unittest.skipUnless(CLIPS[0].exists(), "chair sample unavailable")
    def test_real_depth_dropout_and_recovery(self):
        for name, rgb, depth, pose, intr in frames(CLIPS[0]):
            if name not in {"530-unused", "534-unused", "540-unused", "546-unused"}:
                continue
            image, mask = render(rgb, depth, pose, intr, "teal", pattern="plaid")
            strict, diagnostic = render(rgb, depth, pose, intr, require_depth=True)
            np.testing.assert_array_equal(mask, diagnostic)
            if name in {"530-unused", "534-unused"}:
                np.testing.assert_array_equal(image, rgb)
            if name == "546-unused":
                self.assertGreater((strict != rgb).any(axis=2).sum(), 40000)
            else:
                np.testing.assert_array_equal(strict, rgb)

    @unittest.skipUnless(all(p.exists() for p in CLIPS), "chair samples unavailable")
    def test_both_clips_protect_landmarks_and_share_world_support(self):
        occupied = []
        for clip, target, protected in zip(CLIPS, ("546-unused", "666-train"), (
            [(96, 135), (215, 230), (348, 360)],  # fan, cabinet, arm
            [(272, 339), (294, 200), (468, 200), (534, 190)],  # arm, laptop, can, plant
        )):
            name, rgb, depth, pose, intr = next(f for f in frames(clip) if f[0] == target)
            image, mask = render(rgb, depth, pose, intr)
            for x, y in protected:
                patch = np.s_[y-4:y+5, x-4:x+5]
                np.testing.assert_array_equal(image[patch], rgb[patch], err_msg=name)
            y, x = np.nonzero(mask[:, :, 1])
            self.assertGreater(len(y), 40000)
            fx, fy, cx, cy = intr
            rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x))))
            world = (rays * (depth[y, x, None] / 1000.)) @ pose[:3, :3].T + pose[:3, 3]
            cells, counts = np.unique(np.floor(world / .05).astype(int), axis=0, return_counts=True)
            occupied.append(set(map(tuple, cells[counts >= 20])))
        self.assertGreater(len(occupied[0] & occupied[1]), 50)
