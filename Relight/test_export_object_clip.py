"""Synthetic TUM scene and splat caches, no GPU required."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from export_object_clip import export_clip


class ExportClipTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "splat").mkdir()
        self.out = self.root / "clip.npz"
        self.scene = self.root / "fr1_room_52full.npz"
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, 0, 3] = np.arange(4) / 10
        self.data = {
            "poses": poses,
            "K": np.array([517.3, 516.5, 1., 1.]),
            "rgb": np.arange(72, dtype=np.uint8).reshape(4, 2, 3, 3),
            "depth": np.arange(24, dtype=np.uint16).reshape(4, 2, 3) * 100,
        }
        self.write_scene()
        self.cache("train", [0, 1])
        self.cache("test", [3])

    def write_scene(self):
        np.savez(self.scene, poses=self.data["poses"], K=self.data["K"],
                 rgb=self.data["rgb"], depth=self.data["depth"])

    def cache(self, name, ids):
        views = np.linalg.inv(self.data["poses"][ids]).astype(np.float32)
        np.savez(self.root / "splat" / f"{name}_cache.npz", idx=ids,
                 K=self.data["K"].astype(np.float32), viewmats=views)

    def test_inclusive_range_preserves_data_and_split(self):
        export_clip(self.root, self.out, 1, 3)
        with np.load(self.out, allow_pickle=False) as clip:
            np.testing.assert_array_equal(clip["idx"], [1, 2, 3])
            np.testing.assert_array_equal(clip["split"], ["train", "unused", "test"])
            np.testing.assert_array_equal(clip["K"], self.data["K"])
            for key in ("poses", "rgb", "depth"):
                np.testing.assert_array_equal(clip[key], self.data[key][1:], strict=True)
        with self.assertRaises(FileExistsError):
            export_clip(self.root, self.out, 0, 0)

    def test_invalid_ranges(self):
        for start, end in [(-1, 2), (2, 1), (1, 4)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                export_clip(self.root, self.out, start, end)
        self.assertFalse(self.out.exists())

    def test_reject_overlapping_splits(self):
        self.cache("test", [1])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            export_clip(self.root, self.out, 0, 3)

    def test_reject_misaligned_depth_and_stale_poses(self):
        depth = self.data["depth"]
        self.data["depth"] = depth[:, :, :2]
        self.write_scene()
        with self.assertRaisesRegex(ValueError, "depth"):
            export_clip(self.root, self.out, 0, 3)
        self.data["depth"] = depth
        self.data["poses"][1, 0, 3] += 0.1
        self.write_scene()
        with self.assertRaisesRegex(ValueError, "cache"):
            export_clip(self.root, self.out, 0, 3)
        self.assertFalse(self.out.exists())
