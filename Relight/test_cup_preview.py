"""Analytic and recorded RGB-D checks for the offline mug replacement."""
import unittest

import numpy as np

from cup_preview import AXES, BASE, CLIP, UP, frames, locate, render, stabilized, trace


class CupTests(unittest.TestCase):
    def setUp(self):
        self.intr = np.array([517., 517., 90., 88.])
        self.pose = np.eye(4)
        self.pose[:3, :3] = AXES @ np.diag([1., -1., -1.])
        self.pose[:3, 3] = BASE + .101 * UP + 1.4 * AXES[:, 2]
        self.rgb = np.full((180, 180, 3), 185, np.uint8)
        self.rgb[78:99, 80:101] = [45, 52, 110]
        self.depth = np.full(self.rgb.shape[:2], 1550, np.uint16)
        self.depth[78:99, 80:101] = 1380

    def test_handle_hole_and_camera_z(self):
        rays = np.array([[0., 0., 1.]])
        body = trace(np.array([0., .078, -1.]), rays, True)
        self.assertAlmostEqual(body[0], .947, places=3)
        # The loop is real geometry: through its hole the scene remains visible.
        self.assertTrue(np.isinf(trace(np.array([.065, .078, -1.]), rays, True)[0]))
        side = np.array([.085, .078, -1.])
        self.assertAlmostEqual(trace(side, rays, True)[0], .991, places=3)
        self.assertTrue(np.isinf(trace(side, rays, False)[0]))
        np.testing.assert_allclose(trace(side, 2 * rays, True), [.4955], atol=.0002)

    def test_anchor_needs_color_depth_and_camera_support(self):
        match = locate(self.rgb, self.depth, self.pose, self.intr)
        self.assertIsNotNone(match)
        np.testing.assert_allclose(match[1], [0, 0], atol=1e-7)
        self.assertIsNone(locate(self.rgb * 0, self.depth, self.pose, self.intr))
        self.assertIsNone(locate(self.rgb, self.depth * 0, self.pose, self.intr))
        away = self.pose.copy()
        away[:3, :3] = away[:3, :3] @ np.diag([-1., 1., -1.])
        self.assertIsNone(locate(self.rgb, self.depth, away, self.intr))
        with self.assertRaises(ValueError):
            locate(self.rgb, self.depth[:-1], self.pose, self.intr)
        image, mask = render(self.rgb, self.depth, self.pose, self.intr, None)
        np.testing.assert_array_equal(image, self.rgb)
        self.assertFalse(mask.any())

    def test_stabilization_never_bridges_a_missed_detection(self):
        a = (np.array([10., 20.]), np.array([1., 2.]))
        b = (np.array([70., 30.]), np.array([7., 4.]))
        matches = [a, b, None, a]
        expected, correction = stabilized(matches, 0)
        np.testing.assert_array_equal(expected, a[0])
        np.testing.assert_allclose(correction, [3.4, 2.8])
        self.assertIsNone(stabilized(matches, 2))
        np.testing.assert_array_equal(stabilized(matches, 3)[1], a[1])

    def test_foreground_and_unknown_depth(self):
        self.depth[:, 90] = 700
        self.depth[:, 91] = 0
        original = self.rgb.copy()
        match = locate(self.rgb, self.depth, self.pose, self.intr)
        image, mask = render(self.rgb, self.depth, self.pose, self.intr, match)
        strict, diagnostic = render(self.rgb, self.depth, self.pose, self.intr,
                                    match, require_depth=True)
        np.testing.assert_array_equal(mask, diagnostic)
        np.testing.assert_array_equal(mask[88, 90], [255, 0, 0])
        np.testing.assert_array_equal(mask[88, 91], [0, 0, 255])
        np.testing.assert_array_equal(image[:, 90], original[:, 90])
        self.assertTrue(np.any(image[:, 91] != original[:, 91]))
        np.testing.assert_array_equal(strict[mask[:, :, 1] == 0], original[mask[:, :, 1] == 0])
        np.testing.assert_array_equal(original, self.rgb)

    @unittest.skipUnless(CLIP.exists(), "fr1_room development clip unavailable")
    def test_real_can_and_preserved_plant(self):
        sequence = list(frames(CLIP))
        matches = [locate(rgb, d, p, k) for _, rgb, d, p, k in sequence]
        self.assertEqual(len(matches), 61)
        self.assertTrue(all(m is not None for m in matches))
        for i in (0, 5, 24, 26, 32, 60):
            name, rgb, d, p, k = sequence[i]
            match = stabilized(matches, i)
            image, mask = render(rgb, d, p, k, match)
            self.assertGreater(np.any(image != rgb, axis=2).sum(), 2000, name)
            np.testing.assert_array_equal(image[~mask[:, :, 1:].any(axis=2)],
                                          rgb[~mask[:, :, 1:].any(axis=2)])
            if name == "666-train":
                self.assertTrue(np.any(image[188, 466] != rgb[188, 466]))
                np.testing.assert_array_equal(image[:, 515:565], rgb[:, 515:565])
                _, plain = render(rgb, d, p, k, match, handle=False)
                self.assertGreater((mask.any(axis=2) & ~plain.any(axis=2)).sum(), 150)
