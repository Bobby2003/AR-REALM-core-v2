"""World-space positioning, visibility and clip I/O without a GPU or model."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from calibrate_window import SAMPLE, calibrate
from window_preview import (
    AXES,
    CENTER,
    HALF_HEIGHT,
    HALF_WIDTH,
    RAIL_WIDTH,
    frames,
    preview,
    render,
    trace,
    window_rays,
)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.eye(4)
        # Look straight at the window from two metres away. Local +z points
        # towards the camera, whereas OpenCV +z points into the scene.
        self.pose[:3, :3] = AXES @ np.diag([1., 1., -1.])
        self.pose[:3, 3] = CENTER + 2 * AXES[:, 2]
        self.intr = np.array([100., 100., 50., 50.])
        self.rgb = np.full((101, 101, 3), [10, 20, 30], np.uint8)
        self.depth = np.full((101, 101), 3000, np.uint16)

    def test_camera_z_and_translation(self):
        y, x, z, _ = trace(self.depth.shape, self.pose, self.intr, "cross")
        np.testing.assert_allclose(z[(x == 50) & (y == 50)], [1.945])
        moved = self.pose.copy()
        moved[:3, 3] += .1945 * AXES[:, 0]
        _, mask = render(self.rgb, self.depth, moved, self.intr)
        np.testing.assert_array_equal(mask[40, 40], [0, 255, 0])
        np.testing.assert_array_equal(mask[40, 50], [0, 0, 0])

    def test_wire_and_missing_depth(self):
        self.depth[:, 50] = 1000
        self.depth[50, 51] = 0
        original = self.rgb.copy()
        image, mask = render(self.rgb, self.depth, self.pose, self.intr)
        np.testing.assert_array_equal(mask[50, 50], [255, 0, 0])
        np.testing.assert_array_equal(mask[50, 51], [0, 0, 255])
        np.testing.assert_array_equal(mask[50, 49], [0, 255, 0])
        protected = ~mask[..., 1:].any(axis=2)
        np.testing.assert_array_equal(image[protected], original[protected])
        np.testing.assert_array_equal(self.rgb, original)
        self.assertFalse(np.array_equal(image[50, 49], original[50, 49]))
        strict, strict_mask = render(self.rgb, self.depth, self.pose, self.intr, require_depth=True)
        np.testing.assert_array_equal(strict_mask, mask)
        np.testing.assert_array_equal(strict[50, 51], original[50, 51])
        self.assertFalse(np.array_equal(strict[50, 49], original[50, 49]))

    def test_styles_preserve_glass_and_finish_preserves_mask(self):
        single, mask = render(self.rgb, None, self.pose, self.intr, "single")
        np.testing.assert_array_equal(single[50, 50], self.rgb[50, 50])
        self.assertFalse(mask[..., :2].any())
        self.assertTrue(mask[..., 2].any())
        transom, bars = render(self.rgb, None, self.pose, self.intr, "transom")
        dark, dark_bars = render(self.rgb, None, self.pose, self.intr, "transom", "graphite")
        np.testing.assert_array_equal(bars, dark_bars)
        self.assertGreater(np.count_nonzero(bars), np.count_nonzero(mask))
        self.assertGreater(transom[37, 50, 0], dark[37, 50, 0])

    def test_blind_stays_behind_rails_and_respects_measured_foreground(self):
        self.depth[:, 42] = 1000
        self.depth[40, 41] = 0
        original = self.rgb.copy()
        _, frame_mask = render(self.rgb, self.depth, self.pose, self.intr)
        # The rigid frame is antialiased against the inserted material.
        # Its rails must exclude both blinds even when the glass is missing.
        frame = frame_mask.any(axis=2)
        for blind in ("walnut", "linen"):
            with self.subTest(blind=blind):
                info: dict = {}
                image, mask = render(self.rgb, self.depth, self.pose, self.intr,
                                     blind=blind, diagnostics=info)
                self.assertGreater(info["blind_changed"], 500)
                self.assertEqual(info["blind_inferred_changes"], 1)
                self.assertTrue(np.any(image[40, 41] != original[40, 41]))
                np.testing.assert_array_equal(mask[40, 41], [0, 0, 255])
                np.testing.assert_array_equal(mask[40, 42], [255, 0, 0])
                np.testing.assert_array_equal(image[:, 42], original[:, 42])
                np.testing.assert_array_equal(mask[frame], frame_mask[frame])
                self.assertEqual(info["blind_changed"],
                                 np.count_nonzero((image != original).any(axis=2) & ~frame))
                np.testing.assert_array_equal(image[:15], original[:15])
                strict, _ = render(self.rgb, self.depth, self.pose, self.intr,
                                   blind=blind, require_depth=True)
                np.testing.assert_array_equal(strict[40, 41], original[40, 41])
        np.testing.assert_array_equal(self.rgb, original)

    def test_strict_blind_skips_large_depth_holes_as_one_unit(self):
        self.depth[37:57, 33:67] = 0
        frame, _ = render(self.rgb, self.depth, self.pose, self.intr, "single", require_depth=True)
        info: dict = {}
        strict, _ = render(self.rgb, self.depth, self.pose, self.intr, "single",
                           require_depth=True, blind="linen", diagnostics=info)
        np.testing.assert_array_equal(strict, frame)
        self.assertEqual(info["blind_changed"], 0)
        self.assertEqual(info["blind_skip"], "incomplete_depth")
        empty, _ = render(self.rgb, self.depth * 0, self.pose, self.intr, blind="walnut")
        np.testing.assert_array_equal(empty, self.rgb)

    def test_unobserved_opening_with_a_fully_measured_frame(self):
        self.depth[23:78, 22:79] = 0
        info: dict = {}
        frame, _ = render(self.rgb, self.depth, self.pose, self.intr, "single")
        image, mask = render(self.rgb, self.depth, self.pose, self.intr, "single",
                             blind="walnut", diagnostics=info)
        self.assertTrue(np.any(frame != self.rgb))
        self.assertEqual(info["blind_skip"], "incomplete_depth")
        np.testing.assert_array_equal(mask[50, 50], [0, 0, 255])
        np.testing.assert_array_equal(image, self.rgb)

    def test_looking_away_and_misaligned_depth(self):
        back = self.pose.copy()
        back[:3, :3] = back[:3, :3] @ np.diag([-1., 1., -1.])
        image, mask = render(self.rgb, self.depth, back, self.intr)
        np.testing.assert_array_equal(image, self.rgb)
        self.assertFalse(mask.any())
        with self.assertRaises(ValueError):
            render(self.rgb, self.depth[:-1], self.pose, self.intr)

    def test_skip_unobserved_rgbd_and_preserve_validated_occluder(self):
        empty, mask = render(self.rgb, self.depth * 0, self.pose, self.intr)
        self.assertTrue(mask[:, :, 2].any())
        np.testing.assert_array_equal(empty, self.rgb)
        # The new side trim is outside the old calibrated sash.
        self.rgb[:, :17] = [108, 54, 20]
        self.depth[30:70, 11] = 900
        image, mask = render(self.rgb, self.depth, self.pose, self.intr)
        np.testing.assert_array_equal(mask[45, 11], [255, 0, 0])
        np.testing.assert_array_equal(image[30:70, 11], self.rgb[30:70, 11])
        self.assertTrue(np.any(image[45, 12] != self.rgb[45, 12]))

    def test_skip_broken_grille_as_a_unit(self):
        self.depth[42:50, 47:54] = 0
        info: dict = {}
        image, mask = render(self.rgb, self.depth, self.pose, self.intr,
                             require_depth=True, diagnostics=info)
        self.assertTrue(info["grille_omitted"])
        np.testing.assert_array_equal(image[35:65, 35:65], self.rgb[35:65, 35:65])
        self.assertTrue(mask[:, :, 2].any())
        self.assertTrue(np.any(image != self.rgb))

    def test_clip_pngs_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            clip, out = Path(folder) / "clip.npz", Path(folder) / "output"
            def write_clip(split):
                np.savez_compressed(clip, idx=[1200], split=[split], K=self.intr,
                                    poses=self.pose[None], rgb=self.rgb[None], depth=self.depth[None])

            write_clip("test")
            preview(clip, out, "cross", "ivory")
            report = json.loads((out / "review.json").read_text(encoding="utf-8"))
            self.assertEqual(report["frames"][0]["name"], "1200-test")
            self.assertEqual(report["frames"][0]["protected_changes"], 0)
            pair = cv2.imdecode(np.fromfile(out / "1200-test-compare.png", np.uint8), 1)
            if pair is None:
                self.fail("Invalid comparison PNG")
            np.testing.assert_array_equal(pair[:, :101, ::-1], self.rgb)
            self.assertFalse(np.array_equal(pair[:, 101:, ::-1], self.rgb))
            with self.assertRaises(FileExistsError):
                preview(clip, out, "cross", "ivory")
            write_clip("../../bad")
            with self.assertRaises(ValueError):
                list(frames(clip))

    def test_sample_requires_training_labels_for_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "sample.npz"
            np.savez(clip, frame_ids=[1191], split=["heldout"], K=self.intr,
                     poses=self.pose[None], rgb=np.zeros((1, 480, 640, 3), np.uint8),
                     depth_mm=np.zeros((1, 480, 640), np.uint16))
            with self.assertRaisesRegex(ValueError, "training"):
                calibrate(clip)

    @unittest.skipUnless(SAMPLE.exists(), "fr1_room development sample unavailable")
    def test_real_clip_plane_and_old_frame_occlusion(self):
        center, axes, half_size = calibrate(SAMPLE)
        np.testing.assert_allclose(CENTER, center, atol=1e-5)
        np.testing.assert_allclose(AXES, axes, atol=1e-5)
        np.testing.assert_allclose([HALF_WIDTH, HALF_HEIGHT], half_size, atol=.001)
        count = 0
        for name, rgb, depth, pose, intr in frames(SAMPLE):
            if name not in {"1198-train", "1200-heldout"}:
                continue
            count += 1
            image, mask = render(rgb, depth, pose, intr)
            red, green, blue = np.count_nonzero(mask, axis=(0, 1))
            # The v1 wall anchor wrongly rejected 13385 / 5320 pixels here.
            self.assertLess(red, 200)
            self.assertGreater(green, 15000)
            self.assertGreater(blue, 0)
            protected = ~mask[:, :, 1:].any(axis=2)
            np.testing.assert_array_equal(image[protected], rgb[protected])
            self.assertTrue(np.any(image != rgb))
            # Both original dark posts must be covered, not just the inner sash.
            for x in (103, 449):
                self.assertGreater(image[123, x].mean(), rgb[123, x].mean() + 40)
            info: dict = {}
            strict, diag = render(rgb, depth, pose, intr, require_depth=True, diagnostics=info)
            np.testing.assert_array_equal(strict[diag[:, :, 1] == 0], rgb[diag[:, :, 1] == 0])
            if name == "1200-heldout":
                self.assertEqual(info["skip"], "incomplete_sash")
                np.testing.assert_array_equal(strict, rgb)
            else:
                self.assertTrue(info["grille_omitted"])
                self.assertTrue(np.any(strict != rgb))
        self.assertEqual(count, 2)

    @unittest.skipUnless(SAMPLE.exists(), "fr1_room development sample unavailable")
    def test_real_blind_coverage_and_exit(self):
        weights = {}
        for name, rgb, depth, pose, intr in frames(SAMPLE):
            number = int(name.split("-")[0])
            if number not in (1181, 1182, 1198, 1200, 1205, 1206, 1207, 1212):
                continue
            origin = (pose[:3, 3] - CENTER) @ AXES
            rays = window_rays(depth.shape, pose, intr)
            back = -origin[2] / np.minimum(rays[..., 2], -1.e-8)
            u, v = (origin[:2] + back[..., None] * rays[..., :2]).transpose(2, 0, 1)
            opening = (abs(u) < HALF_WIDTH - RAIL_WIDTH) & (abs(v) < HALF_HEIGHT - RAIL_WIDTH)
            y, x, _, _ = trace(depth.shape, pose, intr, "single")
            opening[y, x] = False
            for blind in ("walnut", "linen"):
                info: dict = {}
                image, mask = render(rgb, depth, pose, intr, "single", blind=blind, diagnostics=info)
                changed = np.any(image != rgb, axis=2)
                self.assertEqual(info["blind_changed"], (changed & opening).sum())
                self.assertEqual(info["blind_inferred_changes"], (changed & opening & (depth == 0)).sum())
                self.assertFalse(np.any(changed & ~mask[..., 1:].any(axis=2)))
                if number in (1181, 1207, 1212):
                    np.testing.assert_array_equal(image, rgb)
                if number in (1198, 1200):
                    self.assertGreater(info["blind_changed"], 40000)
                    self.assertEqual(info["blind_weight"], 1.)
                weights[number, blind] = info["blind_weight"]
        for blind in ("walnut", "linen"):
            for number in (1181, 1182, 1205, 1206, 1207, 1212):
                self.assertEqual(weights[number, blind], float(1182 <= number <= 1206))

    @unittest.skipUnless(SAMPLE.exists(), "fr1_room development sample unavailable")
    def test_real_lintel_and_material_contrast(self):
        _, rgb, depth, pose, intr = next(item for item in frames(SAMPLE) if item[0] == "1200-heldout")
        for material, finish in (("walnut", "ivory"), ("linen", "graphite")):
            image, mask = render(rgb, depth, pose, intr, "single", finish, blind=material)
            # The centre of the old lintel is beyond the v3 distance limit.
            lintel = np.s_[4:13, 260:320]
            self.assertTrue(np.all(mask[lintel][..., 2] == 255))
            self.assertTrue(np.all(np.any(image[lintel] != rgb[lintel], axis=2)))
            patch = image[lintel].astype(float)
            self.assertLess((patch[..., 0] - patch[..., 2]).mean(), 20.)
            panel = image[42:206, 215:365].mean(axis=2)
            if material == "walnut":
                self.assertGreater(panel.std(), 24.)
                self.assertGreater(np.percentile(panel, 95), 133.)
            else:
                self.assertLess(panel.mean(), 155.)
                self.assertGreater(panel.std(), 14.)

    @unittest.skipUnless(SAMPLE.exists(), "fr1_room development sample unavailable")
    def test_no_floating_fragments_on_entry_or_exit(self):
        targets = {"1179", "1180", "1214", "1215"}
        for name, rgb, depth, pose, intr in frames(SAMPLE):
            number = name.split("-")[0]
            if number in targets:
                info: dict = {}
                image, _ = render(rgb, depth, pose, intr, diagnostics=info)
                self.assertEqual(info["skip"], "insufficient_support")
                np.testing.assert_array_equal(image, rgb)
                targets.remove(number)
        self.assertFalse(targets)
