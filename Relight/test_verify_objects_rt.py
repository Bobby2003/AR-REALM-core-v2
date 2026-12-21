"""Independent verifier checks. No weights, scene download or CUDA needed."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from check_objects_stability import factory, main, transition_checks
from verify_objects_rt import (
    baseline_motion,
    camera_centers,
    centroid_control,
    compare,
    evaluate,
    failures,
    load_clip,
    perturb,
    resized_intrinsics,
    schedules,
    semantic_summary,
    world_change,
)


def sample(n=9):
    rgb = np.zeros((n, 32, 48, 3), "B")
    rgb[:, :, :, 0] = np.arange(n)[:, None, None]
    depth = np.full(rgb.shape[:3], 1200, "H")
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = np.arange(n) * 0.04
    k = np.array([42, 44, 23.5, 15.5])
    return rgb, depth, poses, k, None


class VerificationTests(unittest.TestCase):
    def test_clip_formats_and_alignment(self):
        rgb, depth, poses, k, _ = sample()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.npz"
            for name in ("depth", "depth_mm"):
                np.savez(path, rgb=rgb, poses=poses, K=k, **{name: depth})
                np.testing.assert_array_equal(load_clip(path)[1], depth)
            np.savez(path, rgb=rgb, poses=poses, K=k, depth=depth[:-1])
            with self.assertRaisesRegex(ValueError, "aligned"):
                load_clip(path)

    def test_cold_starts_and_held_out_views(self):
        split = np.array(["heldout", "unused", "test", "train", "train", "test"])
        plan = dict(schedules(6, split))
        np.testing.assert_array_equal(plan["start_2"], [2, 3, 4, 5])
        np.testing.assert_array_equal(plan["start_4"], [4, 5])
        np.testing.assert_array_equal(plan["stride3"], [0, 3])
        np.testing.assert_array_equal(plan["reverse"], [5, 4, 3, 2, 1, 0])
        np.testing.assert_array_equal(plan["heldout"], [0, 2, 5])
        self.assertNotIn("heldout", dict(schedules(2, None)))

    def test_intrinsics_and_depth_units(self):
        k = [517.3, 516.5, 318.6, 255.3]
        fx, fy, cx, cy, w, h = resized_intrinsics(k, 640, 480)
        self.assertEqual((w, h), (480, 360))
        self.assertAlmostEqual((cx + 0.5) / fx, (k[2] + 0.5) / k[0])
        self.assertAlmostEqual((cy + 0.5) / fy, (k[3] + 0.5) / k[1])
        depth = np.full((100, 100), 1000, "H")
        depth[0] = 0
        noisy = perturb(depth, 7)
        np.testing.assert_array_equal(noisy, perturb(depth, 7))
        self.assertFalse(noisy[0].any())
        self.assertGreater((noisy[1:] == 0).sum(), 100)
        self.assertAlmostEqual(noisy[noisy > 0].std(), 5, delta=0.3)
        self.assertTrue((depth[1:] == 1000).all())

    def test_world_change_includes_rotation_and_translation(self):
        transform = world_change()
        point = np.array([0.4, 0.5, 1.8])
        world = transform[:3, :3] @ point + transform[:3, 3]
        np.testing.assert_allclose(camera_centers({"desk": world}, transform)["desk"], point)
        with self.assertRaisesRegex(ValueError, "anchor"):
            camera_centers({"desk": [0, 0, np.nan]}, transform)

    def test_errors_cannot_hide_missing_or_spurious_anchors(self):
        a = np.array([1.0, 2.0, 3.0])
        baseline = {0: {"desk": a}, 1: {"desk": a}, 2: {}, 3: {"chair": a}}
        trial = {1: {"desk": a + [0, 0, 0.014]}, 2: {"desk": a}, 3: {}}
        rows = compare(baseline, trial)
        self.assertEqual(rows["desk"]["both"], 1)
        self.assertEqual(rows["desk"]["added"], 1)
        self.assertEqual(rows["desk"]["center_p95_mm"], 14)
        self.assertEqual(rows["chair"]["missed"], 1)
        self.assertIsNone(rows["chair"]["center_p95_mm"])
        self.assertIsNone(rows["window"]["center_p95_mm"])

    def test_depth_control_excludes_holes_and_checks_camera_alignment(self):
        clip = sample()
        labels = np.full((9, 16, 24), 33, "B")
        report = evaluate(clip, labels, centroid_control)
        self.assertEqual(failures(report, ["desk"]), [])
        self.assertEqual(report["rigid"]["objects"]["desk"]["both"], 9)
        self.assertEqual(report["rigid"]["objects"]["desk"]["center_max_mm"], 0)
        self.assertTrue(report["base"]["blank_after_present"])
        clip[1].fill(0)
        report = evaluate(clip, labels, centroid_control)
        self.assertEqual(report["base"]["objects"]["desk"]["present"], 0)
        self.assertTrue(failures(report, ["desk"]))

    def test_no_pass_for_empty_clip_and_leaking_tracker(self):
        clip = sample()
        labels = np.zeros((9, 16, 24), "B")
        empty = evaluate(clip, labels, lambda intr: lambda *args: {})
        self.assertTrue(failures(empty, []))
        leaking = evaluate(clip, labels, lambda intr: lambda *args: {"desk": np.ones(3)})
        warnings = failures(leaking, ["window"])
        self.assertIn("window: no baseline detections", warnings)
        self.assertIn("base: visible object after empty input", warnings)
        self.assertIn("desk: changed under rigid transform", warnings)

    def test_motion_counts_adjacent_world_observations_only(self):
        _, _, poses, _, _ = sample(4)
        rows = {
            0: {"desk": np.array([0.1, 0, 1])},
            1: {"desk": np.array([0.06, 0, 1])},
            2: {},
            3: {"desk": np.array([0.6, 0, 1])},
        }
        motion = baseline_motion(rows, poses)["desk"]
        self.assertEqual(motion["indices"], [0, 1, 3])
        self.assertEqual(motion["adjacent_pairs"], 1)
        self.assertEqual(motion["step_p95_mm"], 0)

    @staticmethod
    def window_clip():
        rgb = np.full((4, 240, 320, 3), 45, "B")
        z = np.full(rgb.shape[:3], 2300, "H")
        rgb[:, 42:190, 74:244] = 210
        z[:, 42:190, 74:244] = 0
        ade = np.zeros((4, 120, 160), "B")
        ade[:, 21:95, 37:122] = 8
        clip = rgb, z, np.tile(np.eye(4), (4, 1, 1)), np.array([210, 210, 159.5, 119.5]), None
        return clip, ade

    def test_uncached_cli_writes_top_level_transitions(self):
        clip, ade = self.window_clip()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.npz"
            np.savez(path, rgb=clip[0], depth=clip[1], poses=clip[2], K=clip[3])
            args = ["check_objects_stability.py", "--clip", str(path), "--out", folder]
            with patch("sys.argv", args), patch("check_objects_stability.Structure") as model:
                model.return_value.predict.side_effect = [(None, labels) for labels in ade]
                self.assertEqual(main(), 0)
                self.assertEqual(model.return_value.predict.call_count, len(ade))
            result = json.loads((Path(folder) / "stability.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["transitions"]), 5)
            self.assertEqual(result["failures"], [])

    def test_real_tracker_blank_reset_and_scene_cut(self):
        clip, ade = self.window_clip()
        runs = evaluate(clip, ade, factory)
        self.assertEqual(runs["base"]["motion"]["window"]["indices"], [1, 2, 3])
        checks = transition_checks(clip, ade)
        self.assertEqual(
            {c["mode"] for c in checks}, {"reset", "lost", "scene_cut", "no_target", "no_depth"}
        )
        self.assertEqual(failures(runs, ["window"], checks), [])
        checks[0]["restarted"] = False
        self.assertTrue(failures(runs, ["window"], checks))
        checks[0]["restarted"] = True
        checks[0]["mask_pixels"] = 1
        self.assertTrue(failures(runs, ["window"], checks))

    def test_class_groups_exclude_sidewalk_and_booth(self):
        labels = np.array([[[11, 88, 33, 15], [75, 30, 8, 63]]], "B")
        counts = semantic_summary(labels)
        self.assertEqual(counts["desk"]["max_px"], 2)
        self.assertEqual(counts["bottle_glass_vase"]["max_px"], 0)
        self.assertEqual(counts["chair"]["max_px"], 2)
        self.assertEqual(counts["window"]["max_px"], 2)

    def test_replay_uses_fresh_trackers_aligned_frames_and_gravity(self):
        clip = sample()
        labels = np.zeros((9, 16, 24), "B")
        labels[:] = np.arange(9)[:, None, None]
        runs = []

        def factory(intr):
            seen: list[int] = []
            runs.append(seen)

            def track(image, depth, pose, ade, down, seq):
                seen.append(seq)
                self.assertEqual(image.shape[:2], (intr[5], intr[4]))
                self.assertEqual(depth.shape, image.shape[:2])
                self.assertEqual(ade.shape, (intr[5] // 2, intr[4] // 2))
                if not depth.any():
                    return {}
                self.assertEqual(ade[0, 0], image[0, 0, 0])
                return {"chair": pose[:3, 3] + 0.3 * down + pose[:3, 2]}

            return track

        report = evaluate(clip, labels, factory)
        self.assertTrue(all(run[0] == 1 for run in runs))
        self.assertIn([1, 4, 7, 8, 9, 19], runs)
        for row in report.values():
            self.assertEqual(row["objects"]["chair"]["center_max_mm"], 0)
            self.assertEqual(row["objects"]["chair"]["both"], row["frames"])
        with self.assertRaisesRegex(ValueError, "ADE"):
            evaluate(clip, labels[:-1], factory)
