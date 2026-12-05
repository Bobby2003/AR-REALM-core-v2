"""点云可视化接口（Open3D 窗口）。

关键点：
- 窗口里保持**同一个 PointCloud 对象**（只更新 points/colors），
  否则每次 update 传入新对象时 Open3D 不会替换场景里的旧几何，画面卡住不动。
- 标题栏显示帧号 / 帧率 / 点数；控制台由 main.py 打印状态。
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ALL_DIR = ROOT / "ALL"
if str(ALL_DIR) not in sys.path:
    sys.path.insert(0, str(ALL_DIR))

import open3d as o3d  # noqa: E402


class PointcloudVisualizer:
    def __init__(self, window_name: str = "Realtime Pointcloud", width: int = 1280, height: int = 800):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name=window_name, width=width, height=height)
        self._pcd = o3d.geometry.PointCloud()
        self._added = False
        self._label = None
        # 标题栏帧率：Open3D 0.19 legacy Visualizer 没有 update_window_title，
        # 直接用 Win32 API 改窗口标题。
        self._initial_title = window_name
        self._hwnd = None
        opt = self.vis.get_render_option()
        try:
            opt.background_color = np.array([0.12, 0.12, 0.15])
            opt.point_size = 2.0
        except Exception:
            pass

    def update(self, pcd, frame_no: int | None = None, fps: float | None = None) -> None:
        if pcd is None or len(pcd.points) == 0:
            return
        pts = np.asarray(pcd.points)
        self._pcd.points = o3d.utility.Vector3dVector(pts)
        try:
            if pcd.has_colors():
                self._pcd.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors))
        except Exception:
            pass

        if not self._added:
            self.vis.add_geometry(self._pcd, reset_bounding_box=True)
            self._added = True
        else:
            self.vis.update_geometry(self._pcd)
            # 点数变化较大时重置取景，避免点被视锥裁掉
            try:
                self.vis.reset_bounding_box()
            except Exception:
                pass

        title = "Realtime Pointcloud"
        if frame_no is not None:
            title += f" | frame={frame_no}"
        if fps is not None:
            title += f" | {fps:.1f} fps"
        title += f" | pts={len(pts)}"
        self._set_title(title)

    def _set_title(self, title: str) -> None:
        """用 Win32 SetWindowText 实时更新窗口标题（显示帧率/帧号/点数）。"""
        try:
            if self._hwnd is None:
                self._hwnd = ctypes.windll.user32.FindWindowW(None, self._initial_title)
                if not self._hwnd:
                    self._hwnd = ctypes.windll.user32.FindWindowW(None, "Realtime Pointcloud")
            if self._hwnd:
                ctypes.windll.user32.SetWindowTextW(self._hwnd, title)
        except Exception:
            pass

    def poll(self) -> bool:
        """返回 False 表示窗口被关闭。"""
        if not self.vis.poll_events():
            return False
        self.vis.update_renderer()
        return True

    def close(self) -> None:
        try:
            self.vis.destroy_window()
        except Exception:
            pass
