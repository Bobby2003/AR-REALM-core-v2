"""Depth ordering, motion, conservative compositing and real chair clip regressions."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from chair_model import AXES, CENTER, floor_shadow, preview, project, render
from chair_preview import CLIPS
from chair_preview import render as upholstery
from window_preview import frames


class ChairModelTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.eye(4)
        self.pose[:3, :3] = AXES
        self.pose[:3, 3] = CENTER + AXES @ np.array([0., -.15, -1.5])
        self.intr = np.array([200., 200., 90., 90.])
        self.rgb = np.full((181, 181, 3), [25, 20, 42], dtype=np.uint8)
        _, self.z = project(self.rgb.shape[:2], self.pose, self.intr, "saddle")
        self.depth = (1000 * np.where(np.isfinite(self.z), self.z + .08, 3.)).astype(np.uint16)

    def test_frame_seat_and_base_have_independent_depth(self):
        self.assertAlmostEqual(self.z[115, 90], 1.201, places=3)
        self.assertGreater(self.z[65, 90], 1.60)
        self.assertLess(self.z[95, 48], self.z[95, 90])  # nearer arm
        self.assertTrue(np.isfinite(self.z[150, 90]))  # stem below the seat
        self.assertTrue(np.isfinite(self.z[165, 41]))  # outboard castor
        self.assertFalse(np.isfinite(self.z[150, 54]))
        moved = self.pose.copy()
        moved[:3, 3] += .12 * AXES[:, 0]
        _, z = project(self.depth.shape, moved, self.intr, "saddle")
        self.assertLess(np.flatnonzero(np.isfinite(z[65]))[0], 50)
        self.assertFalse(np.isfinite(z[65, 115]))

    def test_protect_foreground_and_audit_unknown_depth(self):
        self.depth[:, 83] = 400
        self.depth[95, 85] = 0
        original = self.rgb.copy()
        image, mask, info = render(self.rgb, self.depth, self.pose, self.intr)
        self.assertEqual(info["coverage_weight"], 1.)
        np.testing.assert_array_equal(image[:, 83], original[:, 83])
        np.testing.assert_array_equal(mask[95, 83], [255, 0, 0])
        np.testing.assert_array_equal(mask[95, 85], [0, 0, 255])
        self.assertTrue(np.any(image[95, 85] != original[95, 85]))
        strict, _, _ = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        np.testing.assert_array_equal(strict[95, 85], original[95, 85])
        self.assertGreater(np.any(strict != original, axis=2).sum(), 8000)
        np.testing.assert_array_equal(self.rgb, original)

    def test_unsupported_views_and_large_holes(self):
        with self.assertRaises(ValueError):
            render(self.rgb, self.depth[:-1], self.pose, self.intr)
        for depth in (self.depth * 0, self.depth * 0 + 4000):
            image, _, info = render(self.rgb, depth, self.pose, self.intr)
            self.assertEqual(info["coverage_weight"], 0.)
            np.testing.assert_array_equal(image, self.rgb)
        self.depth[:, 90:] = 0
        strict, _, _ = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        np.testing.assert_array_equal(strict, self.rgb)
        away = self.pose.copy()
        away[:3, :3] = AXES @ np.diag([-1., 1., -1.])
        image, mask, _ = render(self.rgb, self.depth, away, self.intr)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(image, self.rgb)

    def test_strict_rejects_an_arm_sized_hole_even_with_good_overall_depth(self):
        self.depth[82:102, 43:63] = 0
        strict, mask, info = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        self.assertGreater(info["support"], 5000)
        self.assertLess(np.count_nonzero(mask[..., 2]), .12 * np.count_nonzero(mask))
        np.testing.assert_array_equal(strict, self.rgb)

    def test_reproducible_finishes_and_output_report(self):
        image, mask, _ = render(self.rgb, self.depth, self.pose, self.intr)
        moss, other, _ = render(self.rgb, self.depth, self.pose, self.intr, "moss")
        np.testing.assert_array_equal(mask, other)
        self.assertGreater(np.any(moss != image, axis=2).sum(), 5000)
        with tempfile.TemporaryDirectory() as folder:
            clip, out = Path(folder) / "clip.npz", Path(folder) / "preview"
            np.savez(clip, idx=[531], split=["test"], K=self.intr, poses=self.pose[None],
                     rgb=self.rgb[None], depth=self.depth[None])
            preview([clip], out)
            pair = cv2.imdecode(np.fromfile(out / "531-test-compare.png", np.uint8), 1)
            if pair is None:
                self.fail("Could not decode the comparison")
            np.testing.assert_array_equal(pair[:, :181, ::-1], self.rgb)
            np.testing.assert_array_equal(pair[:, 181:, ::-1], image)
            row = json.loads((out / "review.json").read_text())["frames"][0]
            self.assertEqual(row["changed"], np.any(image != self.rgb, axis=2).sum())
            self.assertEqual(row["protected_changes"], 0)
            with self.assertRaises(FileExistsError):
                preview([clip], out)

    def test_shadow_needs_measured_ground_and_stays_outside_model(self):
        pose = self.pose.copy()
        # Look straight down onto the castors from 1 m above the floor.
        pose[:3, :3] = AXES @ np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        pose[:3, 3] = CENTER - .455 * AXES[:, 1]
        depth = np.full(self.depth.shape, 1000, dtype=np.uint16)
        hit = np.zeros_like(depth, dtype=bool)
        hit[90, 90] = True
        depth[90, 91:93] = [0, 850]
        shadow = floor_shadow(depth, pose, self.intr, hit)
        np.testing.assert_array_equal(shadow[90, 90:93], 0.)
        self.assertGreater(shadow[63, 19], .35)
        self.assertEqual(shadow[0, 0], 0.)

    @unittest.skipUnless(all(clip.exists() for clip in CLIPS), "chair RGB-D samples unavailable")
    def test_two_views_replace_the_arms_and_leave_room_landmarks(self):
        targets = {535: (396, 381), 546: (348, 360), 666: (272, 339)}
        seen = set()
        for clip in CLIPS:
            for name, rgb, depth, pose, intr in frames(clip):
                frame = int(name.split("-")[0])
                if frame not in targets and frame not in (570, 700):
                    continue
                seen.add(frame)
                image, mask, info = render(rgb, depth, pose, intr)
                if frame not in targets:
                    np.testing.assert_array_equal(image, rgb)
                    continue
                x, y = targets[frame]
                self.assertTrue(np.any(image[y, x] != rgb[y, x]))
                self.assertEqual(info["coverage_weight"], 1.)
                _, old = upholstery(rgb, depth, pose, intr)
                fabric = old[..., 1:].any(axis=2)
                self.assertGreater(fabric.sum(), 30000)
                self.assertTrue(np.all(mask[fabric, 1:].any(axis=1)))
                if frame == 535:
                    self.assertGreater(info["floor_shadow"], 500)
                protected = [(96, 135), (215, 230)] if frame < 600 else [(294, 200), (468, 200), (534, 190)]
                for x, y in protected:
                    patch = np.s_[y-4:y+5, x-4:x+5]
                    np.testing.assert_array_equal(image[patch], rgb[patch], err_msg=name)
                np.testing.assert_array_equal(image[~mask[..., 1:].any(2)], rgb[~mask[..., 1:].any(2)])
        self.assertEqual(seen, {535, 546, 570, 666, 700})
