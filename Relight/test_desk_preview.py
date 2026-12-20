"""Desk material and desk/prop composition regressions on the fr1_room scene."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from desk_preview import (
    LEVEL,
    NORMAL,
    cup_preview,
    desk_coordinates,
    frames,
    preview,
    reflected_props,
    render,
    support_map,
)


class DeskTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.array([[1., 0., 0., .685], [0., 0., 1., 0.],
                              [0., -1., 0., -.65], [0., 0., 0., 1.]])
        self.intr = np.array([525., 525., 50., 50.])
        self.rgb = np.full((101, 101, 3), 215, np.uint8)
        _, _, z, _ = desk_coordinates(self.rgb.shape[:2], self.pose, self.intr)
        self.depth = np.rint(z * 1000).astype(np.uint16)

    def test_anchored_texture(self):
        u, v, z, _ = desk_coordinates(self.depth.shape, self.pose, self.intr)
        moved = self.pose.copy()
        moved[0, 3] -= z[50, 50] * 10 / self.intr[0]
        u2, v2, _, _ = desk_coordinates(self.depth.shape, moved, self.intr)
        np.testing.assert_allclose([u[50, 50], v[50, 50]], [u2[50, 60], v2[50, 60]])

    def test_objects_wire_and_missing_depth(self):
        self.depth[:, 20] -= 85
        self.depth[:, 40] = 0
        self.rgb[:, 60] = 45
        self.rgb[30:60, 72:90] = [220, 240, 110]
        image, mask = render(self.rgb, self.depth, self.pose, self.intr)
        strict, strict_mask = render(self.rgb, self.depth, self.pose, self.intr, "slate", True)
        np.testing.assert_array_equal(mask, strict_mask)
        np.testing.assert_array_equal(mask[50, 20], [255, 0, 0])
        np.testing.assert_array_equal(mask[50, 40], [0, 0, 255])
        np.testing.assert_array_equal(image[:, 20], self.rgb[:, 20])
        np.testing.assert_array_equal(image[:, 60], self.rgb[:, 60])
        np.testing.assert_array_equal(image[36:55, 76:86], self.rgb[36:55, 76:86])
        np.testing.assert_array_equal(strict[:, 40], self.rgb[:, 40])
        self.assertTrue(np.any(image[50, 40] != self.rgb[50, 40]))
        self.assertTrue(np.any(image[50, 50] != strict[50, 50]))

    def test_without_depth_support_or_outside_desk(self):
        moved = self.pose.copy()
        moved[0, 3] += 2.
        for depth, pose in ((self.depth * 0, self.pose), (self.depth, moved)):
            image, mask = render(self.rgb, depth, pose, self.intr)
            self.assertFalse(mask.any())
            np.testing.assert_array_equal(image, self.rgb)
        with self.assertRaises(ValueError):
            render(self.rgb, self.depth[:-1], self.pose, self.intr)

    def test_soft_prop_contour_does_not_keep_a_white_desk_fringe(self):
        self.rgb[:, 39:62] = 102
        self.rgb[:, 40:61] = 24
        self.depth[:, 39] -= 80
        image, mask = render(self.rgb, self.depth, self.pose, self.intr)
        strict, diagnostic = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        np.testing.assert_array_equal(mask, diagnostic)
        np.testing.assert_array_equal(image[:, 39:61], self.rgb[:, 39:61])
        np.testing.assert_array_equal(strict[:, 61], self.rgb[:, 61])
        np.testing.assert_array_equal(mask[50, 61], [0, 0, 64])
        self.assertLess(image[50, 61].mean(), 81)
        self.assertGreater(image[50, 61].mean(), 24)

    def test_reflection_projects_the_virtual_point_behind_the_plane(self):
        # A measured red point above the desk projects to a different pixel
        # after reflection. Check against the world-space construction.
        y, x = 70, 22
        self.rgb[y, x] = [192, 30, 40]
        self.depth[y, x] -= 86
        _, _, z, denom = desk_coordinates(self.depth.shape, self.pose, self.intr)
        offset = (self.depth * .001 - z) * denom
        source = offset < -.05
        colors, weight = reflected_props(self.rgb, self.depth, self.pose, self.intr, source, offset)
        fx, fy, cx, cy = self.intr
        ray = np.array([(x - cx) / fx, (y - cy) / fy, 1.])
        rotation, eye = self.pose[:3, :3], self.pose[:3, 3]
        point = eye + rotation @ ray * self.depth[y, x] * .001
        reflected = point - 2 * (point @ NORMAL - LEVEL) / (NORMAL @ NORMAL) * NORMAL
        px, py, pz = rotation.T @ (reflected - eye)
        expected = (round(fy * py / pz + cy), round(fx * px / pz + cx))
        peak = np.unravel_index(weight.argmax(), weight.shape)
        self.assertEqual(peak, expected)
        self.assertNotEqual(peak, (y, x))
        np.testing.assert_allclose(colors[peak], self.rgb[y, x], atol=.01)
        self.depth[y, x] = 0
        _, empty = reflected_props(self.rgb, self.depth, self.pose, self.intr, source, offset)
        self.assertFalse(empty.any())

    def test_strict_skips_partial_desk(self):
        self.depth[:, 70:] = 0
        normal, mask = render(self.rgb, self.depth, self.pose, self.intr)
        strict, strict_mask = render(self.rgb, self.depth, self.pose, self.intr, "slate", True)
        np.testing.assert_array_equal(mask, strict_mask)
        self.assertTrue(np.any(normal[:, 80] != self.rgb[:, 80]))
        np.testing.assert_array_equal(strict, self.rgb)

    @unittest.skipUnless(cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_real_strict_sensor_cutoff(self):
        edited = []
        for name, rgb, depth, pose, intr in frames(cup_preview.CLIP):
            number = int(name.split("-")[0])
            if number not in (640, 650, 666) and not 678 <= number <= 690:
                continue
            image, mask = render(rgb, depth, pose, intr, "slate", True)
            changed = np.any(image != rgb, axis=2)
            self.assertFalse(np.any(changed & ((depth == 0) | (mask[:, :, 1] == 0))))
            if changed.any():
                edited.append(number)
        self.assertEqual(edited, list(range(679, 690)))

    def test_material_tone_and_contact_shadow(self):
        self.depth[35:65, 35:65] -= 80
        oak, _ = render(self.rgb, self.depth, self.pose, self.intr)
        slate, _ = render(self.rgb, self.depth, self.pose, self.intr, "slate")
        for image in (oak, slate):
            self.assertLess(image[35:65, 65:68].mean(), image[35:65, 81:91].mean() - 10)
            np.testing.assert_array_equal(image[35:65, 35:65], self.rgb[35:65, 35:65])
        self.assertLess(np.ptp(oak.mean(axis=(0, 1))), 55)
        self.assertLess(np.ptp(slate.mean(axis=(0, 1))), 12)
        self.assertGreater(slate[:25, :, 1].std(), 4)

    def test_one_vote_per_training_view_and_no_heldout_evidence(self):
        def view(name):
            return name, self.rgb, self.depth, self.pose, self.intr

        votes = support_map([view("0-train"), view("1-test"), view("2-unused")])
        self.assertEqual(votes.max(), 1)
        self.assertFalse(support_map([view("3-heldout")]).any())
        self.depth[:, 30:36] -= 80
        image, _ = render(self.rgb, self.depth, self.pose, self.intr, support=votes * 20)
        np.testing.assert_array_equal(image[:, 30:36], self.rgb[:, 30:36])

    @unittest.skipUnless(cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_registration_corrections_require_evidence_and_protect_props(self):
        sequence = list(frames(cup_preview.CLIP))
        support = support_map(sequence)
        for i in (6, 10, 60):
            name, rgb, depth, pose, intr = sequence[i]
            plain, raw = render(rgb, depth, pose, intr)
            image, mask = render(rgb, depth, pose, intr, support=support)
            corrected = mask[:, :, 2] == 128
            self.assertGreater(corrected.sum(), 25, name)
            self.assertTrue(np.all(raw[corrected, 0] == 255))
            self.assertTrue(np.all(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)[corrected] > 125))
            if i == 6:
                self.assertTrue(corrected[164, 589])  # displaced depth edge near paper
            self.assertLess(image[corrected].mean(), plain[corrected].mean() - 40)
            strict, diagnostic = render(rgb, depth, pose, intr, require_depth=True, support=support)
            np.testing.assert_array_equal(diagnostic, mask)
            np.testing.assert_array_equal(strict[corrected], rgb[corrected])
            np.testing.assert_array_equal(image[mask[:, :, 0] > 0], rgb[mask[:, :, 0] > 0])
            protected = (raw[:, :, 0] > 0) & ~corrected
            np.testing.assert_array_equal(image[protected], rgb[protected])

    @unittest.skipUnless(cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_real_mouse_rim_and_dark_core(self):
        targets = {640, 646, 650, 690, 700}
        sequence = list(frames(cup_preview.CLIP))
        support = support_map(sequence)
        for name, rgb, depth, pose, intr in sequence:
            number = int(name.split("-")[0])
            if number not in targets:
                continue
            targets.remove(number)
            image, mask = render(rgb, depth, pose, intr, support=support)
            u, v, _, _ = desk_coordinates(depth.shape, pose, intr)
            region = (u > .32) & (u < .59) & (v > -.595) & (v < -.44)
            dark = region & (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) < 60)
            np.testing.assert_array_equal(image[dark], rgb[dark], err_msg=name)
            near = cv2.dilate(dark.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            rim = region & near & (mask[..., 2] == 64)
            self.assertGreater(rim.sum(), 90, name)
            self.assertLess(image[rim].mean(), rgb[rim].mean() - 30, name)
            self.assertFalse(mask[rim, :2].any())
        self.assertFalse(targets)

    @unittest.skipUnless(cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_real_keyboard_mouse_and_composite(self):
        view = {name.split("-")[0]: data for name, *data in frames(cup_preview.CLIP)}
        for number, landmarks in (("640", [(320, 145), (425, 223), (395, 135), (541, 373),
                                           (587, 248), (590, 193)]),
                                  ("666", [(466, 188), (534, 190), (285, 200), (96, 310)]),
                                  ("699", [(364, 305), (480, 376), (466, 270)])):
            rgb, depth, pose, intr = view[number]
            image, mask = render(rgb, depth, pose, intr)
            self.assertGreater(np.count_nonzero(mask[:, :, 1]), 10000)
            for x, y in landmarks:
                patch = np.s_[y-4:y+5, x-4:x+5]
                np.testing.assert_array_equal(image[patch], rgb[patch], err_msg=number)
        rgb, depth, pose, intr = view["666"]
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.npz"
            out = Path(tmp) / "preview"
            np.savez(clip, idx=[666], split=["train"], rgb=rgb[None], depth=depth[None],
                     poses=pose[None], K=intr)
            preview(clip, out, "oak", False, True)
            row = json.loads((out / "review.json").read_text())["frames"][0]
            self.assertTrue(all(row[k] > 0 for k in ("chair", "cup", "changed")))
            self.assertEqual(row["protected_changes"], 0)
            self.assertGreaterEqual(row["inferred_changes"], row["missing_depth_changes"])
            pair = cv2.imdecode(np.fromfile(out / "666-train-compare.png", np.uint8), 1)
            if pair is None:
                self.fail("Missing comparison")
            np.testing.assert_array_equal(pair[:, :640, ::-1], rgb)
            with self.assertRaises(FileExistsError):
                preview(clip, out, "oak", False, True)
