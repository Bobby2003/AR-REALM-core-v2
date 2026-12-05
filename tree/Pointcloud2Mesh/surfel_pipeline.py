"""Surfel Fusion 管线（CPU）：相机 -> 轻量清洗 -> 位姿 -> surfel 融合。

两种跟踪模式：
- "pcd"  ：直接用第一步清洗后的点云做多尺度 ICP（PointCloudTracker，最快）；
- "orig" ：用工作区 RGBD tracker（cpu_rgbd，质量更稳但慢）。

性能优化：
- 法线只在采样像素上计算（不再全图差分/叉积）；
- stride 采样控制每帧融合点数。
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

from Pointcloud2mesh.common.types import RGBDFrame  # noqa: E402

from config import make_config  # noqa: E402
from surfel import VoxelSurfelMap  # noqa: E402


def normals_at_samples(depth_mm: np.ndarray, sel: np.ndarray,
                       fx: float, fy: float, cx: float, cy: float):
    """只在采样像素上计算相机系点与法线（省掉全图差分）。"""
    H, W = depth_mm.shape
    ys, xs = np.nonzero(sel)
    z = depth_mm.astype(np.float32) / 1000.0
    zz = z[ys, xs]
    p = np.stack([(xs.astype(np.float32) - cx) * zz / fx,
                  -(ys.astype(np.float32) - cy) * zz / fy,
                  zz], axis=-1)
    x1 = np.clip(xs + 1, 0, W - 1)
    y1 = np.clip(ys + 1, 0, H - 1)
    zr = z[ys, x1]
    zd = z[y1, xs]
    pr = np.stack([(x1.astype(np.float32) - cx) * zr / fx,
                   -(ys.astype(np.float32) - cy) * zr / fy,
                   zr], axis=-1)
    pd = np.stack([(xs.astype(np.float32) - cx) * zd / fx,
                   -(y1.astype(np.float32) - cy) * zd / fy,
                   zd], axis=-1)
    n = np.cross(pr - p, pd - p)
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nl, 1e-9)
    # 朝向相机（Z 正）
    flip = np.sign(n[:, 2] + 1e-9)
    n = n * flip[:, None]
    return p.astype(np.float32), n.astype(np.float32)


class SurfelBuilder:
    def __init__(self, voxel_size: float = 0.01, clean_depth: bool = True,
                 depth_trunc_m: float = 20.0, align: str = "hw", stride: int = 2,
                 tracker_mode: str = "pcd"):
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
        self.tracker_mode = str(tracker_mode)
        if self.tracker_mode == "orig":
            from Pointcloud2mesh.pipeline_api import build_tracker
            self.tracker = build_tracker(self.cfg)
        else:
            from pc_tracker import PointCloudTracker
            self.tracker = PointCloudTracker()
        self.surfel = VoxelSurfelMap(voxel_size=voxel_size)
        self.processed = 0
        self.failed = 0
        self.clean_ms = []
        self.track_ms = []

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

    def _sample_sel(self, depth: np.ndarray) -> np.ndarray:
        sel = depth > 0
        s = self.stride
        if s > 1:
            sel[1::s, :] = False
            sel[:, 1::s] = False
        return sel

    def step(self) -> bool:
        pkt = self.scanner.get_rgb_and_depth()
        if pkt is None:
            return True
        t0 = time.perf_counter()
        depth = self._clean(pkt["depth"])
        sel = self._sample_sel(depth)
        if int(sel.sum()) < 200:
            self.processed += 1
            return True
        pts_c, n_c = normals_at_samples(depth, sel, self.fx, self.fy, self.cx, self.cy)
        self.clean_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        try:
            if self.tracker_mode == "orig":
                color = pkt.get("color_rgb")
                if color is None:
                    color = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
                frame = RGBDFrame(
                    frame_id=int(pkt["frame_id"]),
                    device_timestamp=float(pkt["timestamp"]) / 1e6,
                    host_timestamp=None, color=color, depth=depth,
                    mask=(depth > 0).astype(np.uint8),
                    extras={"imu_samples": pkt.get("imu_samples") or []},
                )
                tracking = self.tracker.track(frame)
            else:
                tracking = self.tracker.track(pts_c, n_c,
                                              int(pkt["frame_id"]),
                                              float(pkt["timestamp"]) / 1e6)
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            self.processed += 1
            print(f"[surfel] track failed: {exc!r}", flush=True)
            return True
        self.track_ms.append((time.perf_counter() - t0) * 1000.0)

        if not getattr(tracking, "success", True):
            self.failed += 1
            self.processed += 1
            return True
        color = pkt.get("color_rgb")
        if color is None:
            color = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
        col_s = color[sel].astype(np.float64) / 255.0
        try:
            self.surfel.integrate(pts_c, n_c, col_s, tracking.T_wc)
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            self.processed += 1
            print(f"[surfel] integrate failed: {exc!r}", flush=True)
            return True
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
        wall = time.perf_counter() - t0
        st = self.surfel.stats()
        stats = {
            "processed_frames": self.processed,
            "failed_frames": self.failed,
            "wall_s": round(wall, 2),
            "fps": round(self.processed / max(wall, 1e-9), 2),
            "clean_ms_p50": round(float(np.percentile(self.clean_ms, 50)), 2) if self.clean_ms else 0.0,
            "track_ms_p50": round(float(np.percentile(self.track_ms, 50)), 2) if self.track_ms else 0.0,
            "tracker": self.tracker_mode,
            **st,
        }
        return stats

    def close(self) -> None:
        try:
            self.scanner.close()
        except Exception:
            pass
