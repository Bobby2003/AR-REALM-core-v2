# -*- coding: utf-8 -*-
"""
相机运动可视化（板块一：相机移动）。

职责：
    1) 记录 tracking 线程输出的每一帧位姿，落盘为 CSV（全量、逐帧、不打折）；
    2) 为渲染线程提供轨迹 LineSet + 当前相机锥体，用于在 TSDF 地图里直观看相机怎么走；
    3) 用颜色区分 tracking 成功 / 失败段，失败位置一眼可见。

坐标约定（与本工程 tracker 一致）：
    TrackingResult.T_wc == tracker.T_c_w == world -> camera（T_cam_from_world），
    它作为 TSDF extrinsic 使用，即把世界点变到相机系。
    相机在世界系下的位姿   T_cam_in_world = inv(T_wc)
    相机光心世界坐标       c = inv(T_wc)[:3, 3]
    相机姿态（世界系）     R = inv(T_wc)[:3, :3]

线程模型：
    push()  由 tracking 线程调用（极轻量：几个 ndarray 写入 + 一行 CSV）；
    update() / geometries() 由 render 线程调用（持有锁，不阻塞 tracking 太久）。

抽稀策略：
    可视化轨迹按 min_point_dist 抽稀（默认 1cm），避免静止时堆点；
    CSV 不做任何抽稀，逐帧全量记录，离线分析用 CSV。
"""

import csv
import os
import threading
import time

import numpy as np
import open3d as o3d


# ---------------------------------------------------------------- 数学工具

def _R_to_quat(R):
    """旋转矩阵 -> 四元数 (w, x, y, z)，数值稳健分支。"""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]

    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    q = np.asarray([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _camera_frustum_arrays(size=0.12):
    """相机系下（光心在原点、看向 +Z）的锥体线框 + 前向轴，返回 (points, lines, colors)。"""
    ax = float(max(size, 1e-4))
    w = ax * 0.60
    h = ax * 0.45
    z = ax

    pts = np.asarray(
        [
            [0.0, 0.0, 0.0],       # 0 光心
            [-w, -h, z],           # 1 左上
            [w, -h, z],            # 2 右上
            [w, h, z],             # 3 右下
            [-w, h, z],            # 4 左下
            [0.0, 0.0, z * 1.8],   # 5 前向轴末端
        ],
        dtype=np.float64,
    )

    lines = np.asarray(
        [
            [0, 1], [0, 2], [0, 3], [0, 4],   # 光心 -> 四角
            [1, 2], [2, 3], [3, 4], [4, 1],   # 像平面四边
            [0, 5],                            # 前向轴
        ],
        dtype=np.int32,
    )

    colors = np.tile(np.asarray([[1.0, 0.62, 0.10]], dtype=np.float64), (len(lines), 1))
    colors[-1] = np.asarray([1.0, 0.25, 0.25], dtype=np.float64)  # 前向轴偏红
    return pts, lines, colors


def _make_camera_frustum(size=0.12):
    """构造一个单位位姿下的相机锥体 LineSet。"""
    pts, lines, colors = _camera_frustum_arrays(size)
    geo = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(pts),
        lines=o3d.utility.Vector2iVector(lines),
    )
    geo.colors = o3d.utility.Vector3dVector(colors)
    return geo


# ---------------------------------------------------------------- 主类

class CameraTrail:
    """相机轨迹记录 + Open3D 可视化几何。

    Parameters
    ----------
    max_points : 可视化轨迹最多保留的点数（满了做一次抽稀，CSV 不受影响）
    min_point_dist : 可视化抽稀阈值（米）；静止不动时不新增点
    axis_size : 当前相机锥体尺寸（米）
    show_camera : 是否显示当前相机锥体
    save_csv : 是否逐帧落盘 CSV
    csv_path : CSV 完整路径；None 时自动在 csv_dir 下按时间戳生成
    csv_dir : CSV 目录；None 时不落盘
    logger : ModuleLogger 兼容对象，可为 None
    """

    COLOR_OK = np.asarray([0.15, 0.90, 0.35], dtype=np.float64)    # 绿：tracking 正常
    COLOR_FAIL = np.asarray([0.95, 0.20, 0.15], dtype=np.float64)  # 红：tracking 失败

    def __init__(
        self,
        max_points=6000,
        min_point_dist=0.01,
        axis_size=0.12,
        show_camera=True,
        save_csv=False,
        csv_path=None,
        csv_dir=None,
        logger=None,
        # 2026-11-15：输出系旋转（构造时注入，push 时作为默认值）
        output_rotation=None,
    ):
        self.max_points = int(max(2, max_points))
        self.min_point_dist = float(max(0.0, min_point_dist))
        self.axis_size = float(max(1e-4, axis_size))
        self.show_camera = bool(show_camera)
        self.logger = logger

        self._lock = threading.RLock()

        # --- 轨迹缓冲（预分配，避免每帧 realloc）
        self._pts = np.zeros((self.max_points, 3), dtype=np.float64)
        self._ok = np.zeros((self.max_points,), dtype=bool)
        self._fid = np.full((self.max_points,), -1, dtype=np.int64)
        self._count = 0
        self._last_frame_id = -1
        self._last_pt = None          # 上一个被采纳的可视化点
        self._geo_dirty = True

        # --- 当前相机位姿
        self._cur_T = np.eye(4, dtype=np.float64)
        self._has_cur = False
        self._cur_fid = -1
        self._cur_ok = False
        self._cur_mode = ""
        self._cur_updates = 0

        # --- 统计
        self.total_pushes = 0
        self.total_dropped = 0
        self.total_decimated = 0
        self._output_rot_logged = False
        self._R_output = (
            None
            if output_rotation is None
            else np.asarray(output_rotation, dtype=np.float64).reshape(3, 3)
        )

        # --- 几何
        self._frustum_pts, self._frustum_lines, self._frustum_colors = _camera_frustum_arrays(
            self.axis_size
        )
        self._frustum = None
        self._lineset = None
        self._geo_ready = False
        self._lines_ready_count = 0

        # --- CSV
        self._csv_fp = None
        self._csv_writer = None
        self._csv_path = None
        if save_csv:
            path = csv_path
            if path is None and csv_dir:
                os.makedirs(csv_dir, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                path = os.path.join(csv_dir, f"camera_trail_{stamp}.csv")
            if path:
                self._open_csv(path)

    # ------------------------------------------------------------ CSV

    def _open_csv(self, path):
        try:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            self._csv_fp = open(path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_fp)
            self._csv_writer.writerow(
                [
                    "frame_id", "timestamp", "success", "mode", "score",
                    "cam_x", "cam_y", "cam_z",
                    "qw", "qx", "qy", "qz",
                    # 相机系三轴在世界系下的方向（便于核查朝向）
                    "x_axis_x", "x_axis_y", "x_axis_z",
                    "y_axis_x", "y_axis_y", "y_axis_z",
                    "z_axis_x", "z_axis_y", "z_axis_z",
                ]
            )
            self._csv_fp.flush()
            self._csv_path = path
            self._log(f"camera_trail csv -> {path}", force=True)
        except Exception as exc:  # noqa: BLE001
            self._csv_fp = None
            self._csv_writer = None
            self._log(f"camera_trail csv open failed: {exc}", level="warning", force=True)

    @property
    def csv_path(self):
        return self._csv_path

    # ------------------------------------------------------------ 日志

    def _log(self, msg, level="status", force=False):
        if self.logger is None:
            return
        try:
            if level == "warning":
                self.logger.warning(msg, force=force)
            elif level == "debug":
                self.logger.debug(msg, force=force)
            else:
                self.logger.status(msg, force=force)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ 写入（tracking 线程）

    def push(self, tracking, R_output=None):
        """记录一帧 TrackingResult。要求 frame_id 单调递增，重复/回退帧直接忽略。

        R_output: 可选 3x3 输出系旋转。mesh 在输出系（默认 diag(1,-1,-1)）时，
        轨迹也必须转到同一系，否则窗口里轨迹相对模型会"左右正、上下翻、前后反"。
        """
        if tracking is None:
            return False

        try:
            fid = int(tracking.frame_id)
        except Exception:  # noqa: BLE001
            return False

        T_wc = getattr(tracking, "T_wc", None)
        if T_wc is None:
            return False

        T_wc = np.asarray(T_wc, dtype=np.float64).copy()
        if T_wc.shape != (4, 4):
            return False

        # 构造时注入的旋转作为默认值，显式传参优先。
        if R_output is None:
            R_output = self._R_output

        if R_output is not None:
            try:
                R_out = np.asarray(R_output, dtype=np.float64).reshape(3, 3)
                # p_cam = T_wc @ p_recon = T_wc @ R_out^T @ p_out
                T_wc[:3, :3] = T_wc[:3, :3] @ R_out.T
                if not self._output_rot_logged:
                    self._output_rot_logged = True
                    if self.logger is not None:
                        self.logger.status(
                            "output_rotation applied to camera trail: diag(%s)"
                            % ",".join("%.2f" % v for v in np.diag(R_out)),
                            force=True,
                        )
            except Exception as exc:  # noqa: BLE001
                if self.logger is not None:
                    self.logger.warning(
                        f"output_rotation apply failed: {exc!r}", force=True
                    )

        with self._lock:
            if fid <= self._last_frame_id:
                return False

            self._last_frame_id = fid
            self.total_pushes += 1

            success = bool(getattr(tracking, "success", False))
            mode = str(getattr(tracking, "mode", "") or "")
            score = float(getattr(tracking, "score", 0.0) or 0.0)
            ts = float(getattr(tracking, "timestamp", 0.0) or 0.0)

            # world->camera 取逆得到相机在世界系下的位姿
            try:
                T_cam_in_world = np.linalg.inv(T_wc)
            except np.linalg.LinAlgError:
                T_cam_in_world = np.eye(4, dtype=np.float64)

            pos = T_cam_in_world[:3, 3].copy()
            R = T_cam_in_world[:3, :3].copy()

            self._cur_T = T_cam_in_world
            self._has_cur = True
            self._cur_fid = fid
            self._cur_ok = success
            self._cur_mode = mode
            self._cur_updates += 1

            # 可视化抽稀
            accept = False
            if self._count == 0:
                accept = True
            else:
                last_ok_state = bool(self._ok[self._count - 1])
                # tracking 状态翻转时必须落点，否则颜色分段会丢失边界
                if last_ok_state != success:
                    accept = True
                elif self.min_point_dist <= 0.0:
                    accept = True
                elif self._last_pt is not None:
                    if float(np.linalg.norm(pos - self._last_pt)) >= self.min_point_dist:
                        accept = True

            if accept:
                if self._count >= self.max_points:
                    self._decimate_locked()
                idx = self._count
                self._pts[idx] = pos
                self._ok[idx] = success
                self._fid[idx] = fid
                self._last_pt = pos
                self._count += 1
                self._geo_dirty = True

            # CSV 全量
            if self._csv_writer is not None:
                try:
                    q = _R_to_quat(R)
                    self._csv_writer.writerow(
                        [
                            fid, f"{ts:.6f}", int(success), mode, f"{score:.6f}",
                            f"{pos[0]:.6f}", f"{pos[1]:.6f}", f"{pos[2]:.6f}",
                            f"{q[0]:.8f}", f"{q[1]:.8f}", f"{q[2]:.8f}", f"{q[3]:.8f}",
                            f"{R[0, 0]:.6f}", f"{R[1, 0]:.6f}", f"{R[2, 0]:.6f}",
                            f"{R[0, 1]:.6f}", f"{R[1, 1]:.6f}", f"{R[2, 1]:.6f}",
                            f"{R[0, 2]:.6f}", f"{R[1, 2]:.6f}", f"{R[2, 2]:.6f}",
                        ]
                    )
                    # 每 30 行 flush 一次，兼顾实时落盘与 IO 开销
                    if self.total_pushes % 30 == 0:
                        self._csv_fp.flush()
                except Exception:  # noqa: BLE001
                    pass

            return True

    def _decimate_locked(self):
        """缓满时隔点抽稀，保持轨迹形状与颜色分段。"""
        n = self._count
        if n < 4:
            return
        keep = np.arange(0, n, 2)
        if keep[-1] != n - 1:
            keep = np.append(keep, n - 1)
        m = len(keep)
        self._pts[:m] = self._pts[keep]
        self._ok[:m] = self._ok[keep]
        self._fid[:m] = self._fid[keep]
        self._count = m
        self.total_decimated += 1
        self._geo_dirty = True

    # ------------------------------------------------------------ 几何（render 线程）

    def geometries(self):
        """返回需要加入 Visualizer 的几何列表（首次调用时构建）。"""
        with self._lock:
            self._ensure_geo_locked()
            out = [self._lineset]
            if self.show_camera and self._frustum is not None:
                out.append(self._frustum)
            return out

    def _ensure_geo_locked(self):
        if self._geo_ready:
            return

        pts = np.asarray(self._pts, dtype=np.float64).copy()
        n = self._count
        if n == 0:
            # 用一条不可见的退化线段占位，保持结构固定
            pts[:] = 0.0

        lines = np.empty((self.max_points - 1, 2), dtype=np.int32)
        lines[:, 0] = np.arange(self.max_points - 1)
        lines[:, 1] = np.arange(1, self.max_points)

        colors = np.tile(self.COLOR_OK, (self.max_points - 1, 1))

        self._lineset = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(pts),
            lines=o3d.utility.Vector2iVector(lines),
        )
        self._lineset.colors = o3d.utility.Vector3dVector(colors)

        if self.show_camera:
            self._frustum = _make_camera_frustum(self.axis_size)

        self._geo_ready = True
        self._lines_ready_count = 0

    def update(self, vis):
        """把最新轨迹/位姿写进 Open3D 几何并提交 update_geometry。"""
        with self._lock:
            if vis is None:
                return False
            self._ensure_geo_locked()

            changed = False

            # --- 轨迹
            if self._geo_dirty:
                n = self._count
                pts = np.asarray(self._pts[:n], dtype=np.float64)

                full_pts = np.asarray(self._lineset.points)
                seg_count = self.max_points - 1

                if n > 0:
                    full_pts[:n] = pts
                    if n < self.max_points:
                        full_pts[n:] = pts[-1]
                    self._lineset.points = o3d.utility.Vector3dVector(full_pts)

                    colors = np.tile(self.COLOR_OK, (seg_count, 1))
                    valid = max(0, n - 1)
                    if valid > 0:
                        seg_ok = self._ok[1:n]
                        colors[:valid] = np.where(
                            seg_ok[:, None], self.COLOR_OK[None, :], self.COLOR_FAIL[None, :]
                        )
                    self._lineset.colors = o3d.utility.Vector3dVector(colors)

                vis.update_geometry(self._lineset)
                self._geo_dirty = False
                self._lines_ready_count = n
                changed = True

            # --- 当前相机锥体
            if self.show_camera and self._frustum is not None and self._has_cur:
                T = np.asarray(self._cur_T, dtype=np.float64)
                R = T[:3, :3]
                t = T[:3, 3]
                world_pts = self._frustum_pts @ R.T + t[None, :]
                self._frustum.points = o3d.utility.Vector3dVector(world_pts)
                vis.update_geometry(self._frustum)
                changed = True

            return changed

    # ------------------------------------------------------------ 状态

    def snapshot(self):
        """返回一份状态快照，供日志/诊断用。"""
        with self._lock:
            pos = None
            if self._has_cur:
                pos = np.asarray(self._cur_T[:3, 3], dtype=np.float64).copy()
            return {
                "frames": self.total_pushes,
                "trail_points": self._count,
                "decimated": self.total_decimated,
                "cur_frame_id": self._cur_fid,
                "cur_ok": self._cur_ok,
                "cur_mode": self._cur_mode,
                "cur_pos": None if pos is None else [round(float(v), 4) for v in pos],
                "csv": self._csv_path,
            }

    def summary_text(self):
        s = self.snapshot()
        p = s["cur_pos"]
        p_txt = "None" if p is None else "(" + ", ".join(f"{v:.3f}" for v in p) + ")"
        return (
            f"[CAMTRAIL] frames={s['frames']} trail_pts={s['trail_points']} "
            f"decim={s['decimated']} cur_frame={s['cur_frame_id']} "
            f"ok={s['cur_ok']} mode={s['cur_mode']} cam_pos={p_txt}"
        )

    def close(self):
        with self._lock:
            if self._csv_fp is not None:
                try:
                    self._csv_fp.flush()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    self._csv_fp.close()
                except Exception:  # noqa: BLE001
                    pass
                self._csv_fp = None
                self._csv_writer = None
            self._log(f"camera_trail closed ({self.summary_text()})", force=True)
