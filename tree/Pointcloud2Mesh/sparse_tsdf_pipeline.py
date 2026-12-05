"""稀疏块级 TSDF 管线（CPU）：相机 -> 轻量清洗 -> 点云 ICP -> 稀疏 TSDF -> 增量 MC。

与 TSDF(VBG)/Surfel 并存的第三条管线，特点：
- 纯 CPU numpy（无 CUDA），内存只随"有观测块"增长（户外长时间友好）；
- 每帧融合 ~几十 ms；脏块增量 MC（不随地图规模线性变慢）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import make_config  # noqa: E402
from pc_tracker import PointCloudTracker  # noqa: E402
from sparse_tsdf import SparseTSDFMap  # noqa: E402
from surfel_pipeline import normals_at_samples  # noqa: E402


class SparseTSDFBuilder:
    def __init__(self, voxel_size: float = 0.02, sdf_trunc: float = 0.05,
                 block_res: int = 16, stride: int = 2, clean_depth: bool = True,
                 depth_trunc_m: float = 20.0, mc_interval: int = 8,
                 mc_max_blocks: int = 128, align: str = "hw"):
        from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

        self.cfg = make_config(depth_trunc=depth_trunc_m)
        self.scanner = Gemini336LScanner(width=640, height=400, align=align)
        if not self.scanner.init():
            raise RuntimeError("相机初始化失败（被占用？）")
        self.cal = self.scanner.get_calibration()
        self.fx, self.fy = self.cal["fx"], self.cal["fy"]
        self.cx, self.cy = self.cal["cx"], self.cal["cy"]
        self.depth_trunc_mm = depth_trunc_m * 1000.0
        self.clean_depth = clean_depth
        self.stride = max(1, int(stride))
        self.mc_interval = max(1, int(mc_interval))
        self.mc_max_blocks = int(mc_max_blocks)
        self.tracker = PointCloudTracker()
        self.tsdf = SparseTSDFMap(voxel_size=voxel_size, block_res=block_res,
                                  sdf_trunc=sdf_trunc)
        self.processed = 0
        self.failed = 0
        self.clean_ms = []
        self.track_ms = []
        self.fuse_ms = []
        self.extract_ms = []
        self._frame_in_cycle = 0

    def _clean(self, depth: np.ndarray) -> np.ndarray:
        d = depth.astype(np.float32)
        d[(d < 170) | (d > self.depth_trunc_mm)] = 0.0
        if not self.clean_depth:
            return d
        import cv2
        dx = np.abs(np.diff(d, axis=1, append=0))
        dy = np.abs(np.diff(d, axis=0, append=0))
        bad = ((dx > 100.0) | (dy > 100.0)).astype(np.uint8)
        bad = cv2.dilate(bad, np.ones((3, 3), np.uint8))
        d[bad > 0] = 0.0
        return d

    def step(self) -> bool:
        pkt = self.scanner.get_rgb_and_depth()
        if pkt is None:
            return True
        t0 = time.perf_counter()
        depth = self._clean(pkt["depth"])
        sel = depth > 0
        s = self.stride
        if s > 1:
            sel[1::s, :] = False
            sel[:, 1::s] = False
        if int(sel.sum()) < 200:
            self.processed += 1
            return True
        pts_c, n_c = normals_at_samples(depth, sel, self.fx, self.fy, self.cx, self.cy)
        self.clean_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        tr = self.tracker.track(pts_c, n_c, int(pkt["frame_id"]), float(pkt["timestamp"]) / 1e6)
        self.track_ms.append((time.perf_counter() - t0) * 1000.0)
        if not getattr(tr, "success", True):
            self.failed += 1
            self.processed += 1
            return True
        # 相机系 -> 世界系
        T_cw = np.linalg.inv(tr.T_wc)
        R = T_cw[:3, :3]
        t = T_cw[:3, 3]
        pts_w = pts_c @ R.T + t
        n_w = n_c @ R.T
        # 法线朝向（与世界点相对相机位置）
        cam_center = -R.T @ t
        view = cam_center[None, :] - pts_w
        flip = np.sign(np.sum(n_w * view, axis=1))
        n_w = n_w * flip[:, None]
        t0 = time.perf_counter()
        self.tsdf.integrate(pts_w, n_w)
        self.fuse_ms.append((time.perf_counter() - t0) * 1000.0)
        self._frame_in_cycle += 1
        if self._frame_in_cycle >= self.mc_interval:
            self._frame_in_cycle = 0
            t0 = time.perf_counter()
            self.tsdf.extract_dirty(max_blocks=self.mc_max_blocks)
            self.extract_ms.append((time.perf_counter() - t0) * 1000.0)
        self.processed += 1
        return True

    def run(self, seconds: float | None = None, max_frames: int | None = None) -> dict:
        t0 = time.perf_counter()
        while True:
            if seconds is not None and time.perf_counter() - t0 >= seconds:
                break
            if max_frames is not None and self.processed >= max_frames:
                break
            if not self.step():
                break
        # 收尾：把所有脏块提取完
        for _ in range(20):
            if self.tsdf.extract_dirty(max_blocks=self.mc_max_blocks) == 0:
                break
        wall = time.perf_counter() - t0
        st = self.tsdf.stats()
        ms = lambda v: round(float(np.percentile(v, 50)), 2) if v else 0.0
        return {
            "processed_frames": self.processed,
            "failed_frames": self.failed,
            "wall_s": round(wall, 2),
            "fps": round(self.processed / max(wall, 1e-9), 2),
            "clean_ms_p50": ms(self.clean_ms),
            "track_ms_p50": ms(self.track_ms),
            "fuse_ms_p50": ms(self.fuse_ms),
            "extract_ms_p50": ms(self.extract_ms),
            **st,
        }

    def export_mesh(self, path: str | Path) -> dict:
        import open3d as o3d

        mesh = self.tsdf.merged_mesh()
        if mesh is None or len(mesh.triangles) == 0:
            return {"ok": False, "reason": "no mesh"}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_normals=True)
        return {"ok": bool(ok), "path": str(path),
                "vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    def close(self) -> None:
        try:
            self.scanner.close()
        except Exception:
            pass
