"""Geometry, foreground, output and real-frame regressions for the pedestal desk."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import desk_preview as desk
from desk_model import (
    BASIS,
    DOWN,
    FRONT,
    HEIGHT,
    LOCAL,
    TOP,
    assembly,
    ground_shadow,
    hit_box,
    hit_pull,
    preview,
    render,
)


class DeskModelTests(unittest.TestCase):
    def test_camera_z_and_parallel_misses(self):
        origin = np.array([2., .5, .5])
        rays = np.array([[-1., .25, 0.], [-1., 1., 0.], [0., -1., 0.], [1., 0., 0.]])
        z, face = hit_box(origin, rays, (0., 0., 0.), (1., 1., 1.))
        self.assertAlmostEqual(z[0], 1.)
        self.assertEqual(face[0], 0)
        self.assertTrue(np.isinf(z[1:]).all())

    def test_pull_drawer_clearance_and_opposite_end(self):
        pose = np.eye(4)
        look = -BASIS[0] / np.linalg.norm(BASIS[0])
        pose[:3, :3] = np.column_stack((np.cross(DOWN, look), DOWN, look))
        intr = (200., 200., 25., 25.)

        def center(v, h):
            pose[:3, 3] = TOP + np.array([FRONT + 1., v, h]) @ BASIS
            _, z, _ = assembly((51, 51), pose, intr, "oak")
            return z[25, 25] / np.linalg.norm(BASIS[0])

        self.assertAlmostEqual(center(-.89, .255), 1.)  # metal pull
        self.assertAlmostEqual(center(-.89, .32), 1.012)  # recessed drawer
        self.assertTrue(np.isinf(center(-.45, .32)))  # room for the chair
        self.assertAlmostEqual(center(.12, .32), 1.017)  # end panel
        self.assertTrue(np.isinf(center(.12, HEIGHT + .01)))

    def test_top_matches_survey_plane_and_contact_is_bounded(self):
        np.testing.assert_allclose(BASIS @ LOCAL, np.eye(3), atol=1.e-8)
        corner = TOP + np.array([FRONT, -1.24, 0.]) @ BASIS
        self.assertAlmostEqual(corner @ desk.NORMAL, desk.LEVEL)
        local = np.zeros((21, 21, 3))
        local[:] = [.73, -.86, HEIGHT]
        local[4, 4] = [.73, -.44, HEIGHT]
        floor = np.ones((21, 21), bool)
        floor[13, 9] = False
        shadow = ground_shadow(local, floor)
        self.assertGreater(shadow[9, 9], .3)
        self.assertEqual(shadow[4, 4], 0)
        self.assertEqual(shadow[13, 9], 0)

    def test_bar_has_a_curved_profile_and_clipped_end_caps(self):
        lo, hi = (.755, -.967, .25), (.765, -.82, .26)
        origin = np.array([1.765, -.89, .255])
        rays = np.array([[-1., 0., 0.], [-1., 0., .004], [-1., 0., .006], [-1., .09, 0.]])
        z, _ = hit_pull(origin, rays, lo, hi)
        self.assertAlmostEqual(z[0], 1.)
        self.assertGreater(z[1], 1.001)
        self.assertLess(z[1], 1.003)
        self.assertTrue(np.isinf(z[2:]).all())
        cap, face = hit_pull(np.array([.76, -.68, .255]), np.array([[0., -1., 0.]]), lo, hi)
        self.assertAlmostEqual(cap[0], .14)
        self.assertEqual(face[0], 1)

    def test_soft_cast_is_directional_and_bounded(self):
        local = np.zeros((21, 21, 3))
        local[:] = [.73, -.86, HEIGHT]
        # Equidistant from the two sides of the pedestal, facing away
        # from the window and towards it respectively.
        local[:10, :, 1] = -1.15
        local[11:, :, 1] = -.637
        floor = np.ones((21, 21), bool)
        shadow = ground_shadow(local, floor)
        self.assertGreater(shadow[4, 10] - shadow[16, 10], .20)
        self.assertLessEqual(float(shadow.max()), .81)

    def test_drawer_seams_and_handle_glints_survive_both_finishes(self):
        pose = np.eye(4)
        look = -BASIS[0] / np.linalg.norm(BASIS[0])
        pose[:3, :3] = np.column_stack((np.cross(DOWN, look), DOWN, look))
        pose[:3, 3] = TOP + np.array([FRONT + 1., -.89, .255]) @ BASIS
        for finish in ("oak", "slate"):
            image, _, _ = assembly((161, 161), pose, (1000., 1000., 80., 80.), finish)
            level = image.mean(axis=2)
            self.assertGreater(level[76:85, 30:130].max(), level[115:130, 30:130].mean() + 55)
            self.assertLess(level[34:39, 30:130].mean(), level[57:64, 30:130].mean() * .55)
            self.assertGreater(level[115:130, 30:130].std(), 1.)

    def test_absent_support_does_not_create_a_floating_cabinet(self):
        rgb = np.full((100, 120, 3), 210, np.uint8)
        depth = np.zeros(rgb.shape[:2], np.uint16)
        intr = (100., 100., 60., 50.)
        result, mask, info = render(rgb, depth, np.eye(4), intr)
        self.assertEqual(info["structure"], 0)
        self.assertFalse(mask.any())
        np.testing.assert_array_equal(result, rgb)
        with self.assertRaises(ValueError):
            render(rgb, depth[:-1], np.eye(4), intr)

    @unittest.skipUnless(desk.cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_real_view_protects_foreground_and_desk_objects(self):
        name, rgb, depth, pose, intr = next(desk.frames(desk.cup_preview.CLIP))
        self.assertEqual(name, "640-test")
        image, mask, info = render(rgb, depth, pose, intr)
        self.assertGreater(info["structure"], 12000)
        self.assertGreater(info["shadow"], 1000)
        self.assertGreater(info["old_edge"], 500)
        self.assertEqual(info["old_edge"], np.count_nonzero(mask[..., 2] == 192))
        for x, y in [(320, 145), (425, 223), (541, 373), (587, 248), (65, 94), (57, 336)]:
            patch = np.s_[y-4:y+5, x-4:x+5]
            np.testing.assert_array_equal(image[patch], rgb[patch])
        patch = np.s_[314:325, 228:235]
        self.assertTrue(np.any(image[patch] != rgb[patch]))
        nearer = depth.copy()
        nearer[patch] = 490
        protected, diagnostic, _ = render(rgb, nearer, pose, intr)
        self.assertTrue(np.all(diagnostic[patch][..., 0] == 255))
        np.testing.assert_array_equal(protected[patch], rgb[patch])
        strict, _, _ = render(rgb, depth, pose, intr, require_depth=True)
        np.testing.assert_array_equal(strict[depth == 0], rgb[depth == 0])

    @unittest.skipUnless(desk.cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_edge_inference_cannot_overwrite_a_closer_prop(self):
        _, rgb, depth, pose, intr = next(desk.frames(desk.cup_preview.CLIP))
        _, mask, _ = render(rgb, depth, pose, intr)
        edge = mask[..., 2] == 192
        self.assertGreater(edge.sum(), 500)
        nearer = depth.copy()
        nearer[edge] -= 120
        result, mask, _ = render(rgb, nearer, pose, intr)
        self.assertTrue(np.all(mask[edge, 0] == 255))
        np.testing.assert_array_equal(result[edge], rgb[edge])

    @unittest.skipUnless(desk.cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_strict_does_not_leave_partial_supports(self):
        _, rgb, depth, pose, intr = next(item for item in desk.frames(desk.cup_preview.CLIP)
                                         if item[0].startswith("684-"))
        surface, _ = desk.render(rgb, depth, pose, intr, "slate", True)
        image, mask, info = render(rgb, depth, pose, intr, "slate", True)
        self.assertGreater(np.any(image != rgb, axis=2).sum(), 10000)
        self.assertEqual(info["structure"], 0)
        np.testing.assert_array_equal(image, surface)
        np.testing.assert_array_equal(image[mask[..., 1] == 0], rgb[mask[..., 1] == 0])

    @unittest.skipUnless(desk.cup_preview.CLIP.exists(), "fr1_room sample unavailable")
    def test_real_edge_and_comparison_files(self):
        name, rgb, depth, pose, intr = next(item for item in desk.frames(desk.cup_preview.CLIP)
                                             if item[0] == "652-unused")
        with tempfile.TemporaryDirectory() as folder:
            clip, out = Path(folder) / "clip.npz", Path(folder) / "out"
            np.savez(clip, idx=[652], split=["unused"], K=intr, poses=pose[None],
                     rgb=rgb[None], depth=depth[None])
            preview(clip, out, "slate")
            row = json.loads((out / "review.json").read_text())["frames"][0]
            self.assertEqual(row["protected_changes"], 0)
            self.assertGreater(row["structure"], 15000)
            for suffix in ("model", name + "-compare", name + "-mask"):
                data = cv2.imdecode(np.fromfile(out / f"{suffix}.png", np.uint8), 1)
                if data is None:
                    self.fail(f"Missing output {suffix}")
                if suffix.endswith("-compare"):
                    np.testing.assert_array_equal(data[:, :640, ::-1], rgb)
                    # The old lip showed through the front as a white wedge.
                    self.assertLess(data[163:174, 640+294:640+305].mean(), 160)
            with self.assertRaises(FileExistsError):
                preview(clip, out)
