"""点云实时处理（第一步：只做点云）——处理链参考 ALL/PCAC/UnifiedDepthScanner.py。

参考算法链路（PCAC）：
    原始深度
      -> 深度范围裁剪
      -> 形态学开运算（去孤立噪点）
      -> 去飞点（相邻像素深度差 > 阈值，膨胀后清零）
      -> 小洞填充（连通域面积 <= max_hole_px，最近邻有效值填充）
      -> EMA 时间平滑（跨帧，alpha 可配）
      -> 引导滤波（保边缘平滑，guide=归一化深度）
      -> final_mask（范围 + 原始有效区域限制）
      -> 逐像素反投影成点云（带深度伪彩，近红远蓝）

本步骤**不做**：ICP、位姿跟踪、TSDF 融合、网格提取。

接口：
    src = DatasetSource(dataset_dir)      # 或 CameraSource()
    proc = PointcloudProcessor(src, on_points=cb, on_status=cb2)
    stats = proc.run(seconds=30, max_frames=None)
    proc.save_last(path)                  # 保存最近一帧点云（带颜色）
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ALL_DIR = ROOT / "ALL"
if str(ALL_DIR) not in sys.path:
    sys.path.insert(0, str(ALL_DIR))

try:
    from scipy.spatial import cKDTree
    from scipy.ndimage import distance_transform_edt
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    cKDTree = None
    distance_transform_edt = None
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# 深度滤波函数（参考 PCAC/UnifiedDepthScanner.py）
# --------------------------------------------------------------------------- #
def guided_filter(guide_u8: np.ndarray, src: np.ndarray, r: int = 4, eps: float = 50.0) -> np.ndarray:
    """引导滤波：保边缘平滑深度（boxFilter 实现）。"""
    I = guide_u8.astype(np.float32)
    p = src.astype(np.float32)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, (r, r))
    mean_p = cv2.boxFilter(p, cv2.CV_32F, (r, r))
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, (r, r))
    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, (r, r))
    cov_Ip = mean_Ip - mean_I * mean_p
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (r, r))
    return mean_a * I + mean_b


def nearest_neighbor_fill(roi: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    """局部空洞用最近邻有效值填充（不插值，不造中间深度层）。"""
    result = roi.copy()
    valid_mask = (roi > 0) & (~hole_mask)
    if not valid_mask.any():
        return result
    valid_coords = np.argwhere(valid_mask)
    hole_coords = np.argwhere(hole_mask)
    if len(hole_coords) == 0:
        return result
    if _HAS_SCIPY:
        tree = cKDTree(valid_coords)
        _, idx = tree.query(hole_coords)
        nearest_vals = roi[valid_coords[idx, 0], valid_coords[idx, 1]]
    else:  # 无 scipy 时退回全图最近邻（慢但可用）
        for hx, hy in hole_coords:
            d2 = (valid_coords[:, 0] - hx) ** 2 + (valid_coords[:, 1] - hy) ** 2
            vy, vx = valid_coords[int(np.argmin(d2))]
            nearest_vals = [roi[vy, vx]]
            result[hx, hy] = nearest_vals[0]
        return result
    result[hole_coords[:, 0], hole_coords[:, 1]] = nearest_vals
    return result


def fill_small_holes(depth: np.ndarray, max_hole_px: int = 100) -> np.ndarray:
    """只填充面积较小的空洞，大空洞保持 0（防止边缘被污染）。"""
    mask_invalid = (depth == 0).astype(np.uint8)
    if int(mask_invalid.sum()) == 0:
        return depth
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_invalid, connectivity=8)
    filled = depth.copy()
    h_max, w_max = depth.shape[:2]
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area > max_hole_px:
            continue
        hole_mask = labels == label_id
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        pad = 4
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, w_max), min(y + h + pad, h_max)
        roi_depth = filled[y0:y1, x0:x1].copy()
        roi_hole = hole_mask[y0:y1, x0:x1]
        roi_filled = nearest_neighbor_fill(roi_depth, roi_hole)
        roi_depth[roi_hole] = roi_filled[roi_hole]
        filled[y0:y1, x0:x1] = roi_depth
    return filled


def fill_all_holes_for_filter(depth: np.ndarray) -> np.ndarray:
    """引导滤波前临时补全 0 值（避免 boxFilter 均值被 0 污染）。

    实时优化：在 1/2 分辨率上做最近邻索引（scipy EDT 全分辨率太慢），
    再把填充值上采样回原尺寸。引导滤波只是拿它做临时填充，精度够用。
    """
    if (depth > 0).all():
        return depth
    result = depth.copy()
    invalid = result == 0
    if not invalid.any():
        return result
    if _HAS_SCIPY:
        h, w = depth.shape
        hh, ww = max(2, h // 2), max(2, w // 2)
        small = cv2.resize(depth, (ww, hh), interpolation=cv2.INTER_NEAREST)
        small_invalid = small == 0
        if small_invalid.any():
            _, idx = distance_transform_edt(
                small_invalid, return_distances=True, return_indices=True
            )
            small_filled = small.copy()
            small_filled[small_invalid] = small[idx[0][small_invalid], idx[1][small_invalid]]
        else:
            small_filled = small
        filled = cv2.resize(small_filled, (w, h), interpolation=cv2.INTER_NEAREST)
        result[invalid] = filled[invalid]
    else:
        # 无 scipy：行/列插值近似
        filled = result.copy()
        for i in range(filled.shape[0]):
            row = filled[i]
            nz = np.nonzero(row)[0]
            if len(nz) == 0:
                continue
            idx_row = np.interp(np.arange(row.shape[0]), nz, row[nz]).astype(np.float32)
            row[invalid[i]] = idx_row[invalid[i]]
            filled[i] = row
        result = filled
    return result


# --------------------------------------------------------------------------- #
# 数据源
# --------------------------------------------------------------------------- #
@dataclass
class FrameData:
    frame_id: int
    timestamp_us: int
    color: np.ndarray | None
    depth: np.ndarray
    imu_samples: list = field(default_factory=list)


class DatasetSource:
    """离线数据集数据源（color/*.jpg + depth/*.png + frames.json + camera_primesense.json）。"""

    def __init__(self, dataset_dir: str | Path, realtime: bool = False):
        self.dir = Path(dataset_dir)
        self.frames = json.loads((self.dir / "frames.json").read_text(encoding="utf-8"))
        self.realtime = bool(realtime)
        meta = json.loads((self.dir / "camera_primesense.json").read_text(encoding="utf-8"))
        m = meta["intrinsic_matrix"]
        self.K = np.array(
            [[m[0], m[3], m[6]], [m[1], m[4], m[7]], [m[2], m[5], m[8]]], dtype=np.float64
        )
        self.width = int(meta["width"])
        self.height = int(meta["height"])
        self._cursor = 0
        self._t0 = time.perf_counter()

    def get_calibration(self):
        return {
            "width": self.width, "height": self.height,
            "fx": float(self.K[0, 0]), "fy": float(self.K[1, 1]),
            "cx": float(self.K[0, 2]), "cy": float(self.K[1, 2]),
        }

    @staticmethod
    def _read_jpg(p: Path) -> np.ndarray:
        return cv2.cvtColor(
            cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR),
            cv2.COLOR_BGR2RGB,
        )

    @staticmethod
    def _read_png(p: Path) -> np.ndarray:
        return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    def next_frame(self) -> FrameData | None:
        if self._cursor >= len(self.frames):
            return None
        fr = self.frames[self._cursor]
        idx = int(fr["index"])
        ts_us = int(fr["timestamp_us"])
        if self.realtime:
            due = self._t0 + (ts_us - int(self.frames[0]["timestamp_us"])) / 1e6
            now = time.perf_counter()
            if due > now:
                time.sleep(min(due - now, 0.5))
        color = self._read_jpg(self.dir / "color" / f"{idx:05d}.jpg")
        depth = self._read_png(self.dir / "depth" / f"{idx:05d}.png")
        self._cursor += 1
        return FrameData(frame_id=int(fr["frame_id"]), timestamp_us=ts_us,
                         color=color, depth=depth)

    def close(self) -> None:
        pass


class CameraSource:
    """Gemini 336L 相机数据源（需要相机空闲）。"""

    def __init__(self, width: int = 640, height: int = 400, align: str = "hw"):
        """2026-11-16：改用 640x400 + 硬件对齐（HW_MODE），减少 SW 对齐造成的边缘飞点。"""
        from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

        self._scanner = Gemini336LScanner(width=int(width), height=int(height), align=align)
        if not self._scanner.init():
            raise RuntimeError("相机初始化失败（被占用或未连接？）")

    def get_calibration(self):
        return self._scanner.get_calibration()

    def next_frame(self) -> FrameData | None:
        pkt = self._scanner.get_rgb_and_depth()
        if pkt is None:
            return None
        return FrameData(frame_id=int(pkt["frame_id"]), timestamp_us=int(pkt["timestamp"]),
                         color=pkt["color_rgb"], depth=pkt["depth"],
                         imu_samples=pkt.get("imu_samples") or [])

    def close(self) -> None:
        try:
            self._scanner.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# 点云处理（PCAC 算法链路）
# --------------------------------------------------------------------------- #
class PointcloudProcessor:
    """原始深度 -> PCAC 风格清洗（去飞点/填洞/EMA/引导滤波）-> 反投影点云。"""

    def __init__(
        self,
        source,
        on_points: Callable | None = None,
        on_status: Callable | None = None,
        min_depth_mm: int = 170,
        # 2026-11-16：相机最远 20m，不再按 6m/8m 裁剪远处墙面。
        max_depth_mm: int = 20000,
        edge_filter: bool = True,
        edge_threshold_mm: float = 100.0,
        # 放大阈值 / 缩小膨胀半径，减少白墙边缘被整片削掉。
        erode_px: int = 1,
        # 默认 200：白墙边缘常有较大回波缺失，100 只补小洞会留下大缺口；
        # 200px 覆盖更多边缘洞，延迟仍可接受。
        max_hole_px: int = 200,
        gf_radius: int = 4,
        gf_eps: float = 50.0,
        ema_alpha: float = 0.5,
        # 边缘抗闪烁：当前帧无效时先保留 EMA 旧值，连续无效超过该帧数才清零。
        ema_hold_frames: int = 5,
        # 以下两项是相对 PCAC 原版新增的过滤，可开关（--pcac-original 会关掉）
        use_median_residual: bool = True,
        refly_after_fill: bool = True,
        # 贝叶斯滤波（二阶卡尔曼，常速度模型）：压"海浪"式深度晃动。
        use_kalman: bool = True,
        kf_q_pos: float = 0.05,
        kf_q_vel: float = 0.001,
        kf_r: float = 2.25,
        kf_hold_frames: int = 5,
        # 空间驻波模板（相机固有伪影，运行时逐帧减去）；"auto"=自动找同目录 npy
        template_path: str | None = "auto",
        # 动态模板：静止时用去平面残差滚动更新模板，跟踪驻波随温度/校准的漂移
        dynamic_template: bool = True,
        template_update_beta: float = 0.15,
        template_static_thresh_mm: float = 2.0,
        template_plane_downsample: int = 4,
        # 每帧空间低通偏移（压动态跳动的低频驻波；0=关闭）
        lowpass_sigma: float = 10.0,
        # 运动自适应：快速移动时跳过低通偏移、关闭 EMA 平滑（避免拖尾）
        motion_adaptive: bool = True,
        motion_thresh_mm: float = 2.0,
        voxel_size: float = 0.0,
        estimate_normals: bool = False,
        process_scale: float = 0.5,
    ):
        import open3d as o3d

        self.o3d = o3d
        self.source = source
        self.on_points = on_points
        self.on_status = on_status
        self.min_depth_mm = int(min_depth_mm)
        self.max_depth_mm = int(max_depth_mm)
        self.edge_filter = bool(edge_filter)
        self.edge_threshold_mm = float(edge_threshold_mm)
        self.erode_px = int(erode_px)
        self.max_hole_px = int(max_hole_px)
        self.gf_radius = int(gf_radius)
        self.gf_eps = float(gf_eps)
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 1.0))
        self.ema_hold_frames = max(0, int(ema_hold_frames))
        self.use_median_residual = bool(use_median_residual)
        self.refly_after_fill = bool(refly_after_fill)
        self.use_kalman = bool(use_kalman)
        self.kf_q_pos = float(kf_q_pos)
        self.kf_q_vel = float(kf_q_vel)
        self.kf_r = float(kf_r)
        self.kf_hold_frames = max(0, int(kf_hold_frames))
        self._kf_x = None
        self._kf_v = None
        self._kf_P00 = None
        self._kf_P01 = None
        self._kf_P11 = None
        self._kf_miss = None
        self._wave_template = None
        self._wave_template_meta = None
        self.dynamic_template = bool(dynamic_template)
        self.template_update_beta = float(np.clip(template_update_beta, 0.01, 1.0))
        self.template_static_thresh_mm = float(template_static_thresh_mm)
        self.template_plane_downsample = max(1, int(template_plane_downsample))
        self.lowpass_sigma = max(0.0, float(lowpass_sigma))
        self.motion_adaptive = bool(motion_adaptive)
        self.motion_thresh_mm = float(motion_thresh_mm)
        self._prev_raw_depth = None
        self.voxel_size = float(voxel_size)
        self.estimate_normals = bool(estimate_normals)
        # 处理分辨率缩放：PCAC 链在 640x400 上跑，实时性足够；
        # 点云反投影用缩放后的内参，世界坐标不变。
        self.process_scale = float(np.clip(process_scale, 0.25, 1.0))

        cal = source.get_calibration()
        self.fx, self.fy = float(cal["fx"]), float(cal["fy"])
        self.cx, self.cy = float(cal["cx"]), float(cal["cy"])
        self.width, self.height = int(cal["width"]), int(cal["height"])
        self.pw = max(2, int(round(self.width * self.process_scale)))
        self.ph = max(2, int(round(self.height * self.process_scale)))
        self.pfx = self.fx * self.process_scale
        self.pfy = self.fy * self.process_scale
        self.pcx = self.cx * self.process_scale
        self.pcy = self.cy * self.process_scale
        yy = np.arange(self.ph)
        xx = np.arange(self.pw)
        self._u, self._v = np.meshgrid(xx, yy)

        self.ema_depth: np.ndarray | None = None
        self._ema_miss: np.ndarray | None = None
        self.processed = 0
        self.last_pcd = None
        self.last_frame: FrameData | None = None
        self.last_depth: np.ndarray | None = None
        self.last_mask: np.ndarray | None = None
        self._t_start = 0.0
        self._fps_window: list[float] = []
        self.depth_ms = 0.0
        self.pcd_ms = 0.0
        # 空间驻波模板加载（相机固有伪影；放在 ph/pw 定义之后）
        try:
            tpl_path = None
            if template_path == "auto":
                tpl_path = Path(__file__).resolve().parent / "wave_template_640x400.npy"
            elif template_path:
                tpl_path = Path(template_path)
            if tpl_path is not None and tpl_path.exists():
                tpl = np.load(str(tpl_path)).astype(np.float32)
                if tpl.shape != (self.ph, self.pw):
                    tpl = cv2.resize(tpl, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)
                if tpl.shape == (self.ph, self.pw):
                    self._wave_template = tpl
                    meta_p = tpl_path.with_name("wave_template_meta.json")
                    if meta_p.exists():
                        self._wave_template_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    print(
                        "[pointcloud] wave template loaded: %s (z_ref=%s mm)"
                        % (tpl_path.name, (self._wave_template_meta or {}).get("z_ref_mm", "?")),
                        flush=True,
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"[pointcloud] wave template load failed: {exc!r}", flush=True)

    # ---- 单帧深度清洗（PCAC process_depth）----
    def remove_flying_pixels(self, depth: np.ndarray) -> np.ndarray:
        """去飞点：邻域差分（PCAC 原版）+ 中值残差（孤立飞点）。

        - 邻域差分：相邻像素深度差 > 阈值 -> 膨胀 -> 清零（清深度不连续边缘）；
        - 中值残差：|d - 3x3 中值| > 阈值 -> 清零（只清孤立飞点，不整片削边缘，
          这样 erode_px 小时也能压住飞点）。
        """
        # 1) 邻域差分
        diff_x = np.abs(np.diff(depth, axis=1, append=0))
        diff_y = np.abs(np.diff(depth, axis=0, append=0))
        edge = ((diff_x > self.edge_threshold_mm) | (diff_y > self.edge_threshold_mm)).astype(np.uint8)
        if self.erode_px > 0:
            edge = cv2.dilate(
                edge, np.ones((self.erode_px * 2 + 1, self.erode_px * 2 + 1), np.uint8)
            )
        # 2) 中值残差（孤立飞点）——PCAC 原版没有，可关
        residual = None
        if self.use_median_residual:
            d32 = depth.astype(np.float32)
            try:
                med = cv2.medianBlur(d32, 3)
                residual = np.abs(d32 - med) > self.edge_threshold_mm
                residual = cv2.dilate(residual.astype(np.uint8), np.ones((3, 3), np.uint8))
            except Exception:
                residual = None
        bad = (edge > 0) | ((residual > 0) if residual is not None else False)
        depth_out = depth.copy()
        depth_out[bad] = 0.0
        return depth_out

    def _kalman_update(self, obs: np.ndarray) -> np.ndarray:
        """二阶卡尔曼（常速度模型）压深度晃动，全像素向量化。

        观测：r = x + noise（kf_r 观测噪声方差）
        过程：x' = x + v, v' = v + w（位置噪声 kf_q_pos、速度噪声 kf_q_vel）
        无效观测（0）不更新，保持 kf_hold_frames 帧后清除，防止幽灵点。
        """
        valid = obs > 0
        if self._kf_x is None or self._kf_x.shape != obs.shape:
            self._kf_x = np.where(valid, obs, 0.0).astype(np.float32)
            self._kf_v = np.zeros_like(self._kf_x)
            self._kf_P00 = np.full_like(self._kf_x, 100.0)
            self._kf_P01 = np.zeros_like(self._kf_x)
            self._kf_P11 = np.full_like(self._kf_x, 1.0)
            self._kf_miss = np.zeros(obs.shape, dtype=np.uint8)
            return self._kf_x.copy()
        # 预测
        x_pred = np.where(valid, self._kf_x + self._kf_v, self._kf_x)
        P00p = self._kf_P00 + 2 * self._kf_P01 + self._kf_P11 + self.kf_q_pos
        P01p = self._kf_P01 + self._kf_P11
        P11p = self._kf_P11 + self.kf_q_vel
        # 更新（仅有效像素）
        S = P00p + self.kf_r
        K0 = P00p / S
        K1 = P01p / S
        innov = obs - x_pred
        self._kf_x = np.where(valid, x_pred + K0 * innov, x_pred).astype(np.float32)
        self._kf_v = np.where(valid, self._kf_v + K1 * innov, self._kf_v).astype(np.float32)
        self._kf_P00 = np.where(valid, (1 - K0) * P00p, P00p).astype(np.float32)
        self._kf_P01 = np.where(valid, (1 - K0) * P01p, P01p).astype(np.float32)
        self._kf_P11 = np.where(valid, P11p - K1 * P01p, P11p).astype(np.float32)
        # 连续无效 -> 清除
        self._kf_miss = np.where(
            valid, 0, np.minimum(self._kf_miss.astype(np.int32) + 1, 255)
        ).astype(np.uint8)
        expired = (~valid) & (self._kf_miss > self.kf_hold_frames)
        self._kf_x[expired] = 0.0
        self._kf_v[expired] = 0.0
        self._kf_P00[expired] = 100.0
        self._kf_P01[expired] = 0.0
        self._kf_P11[expired] = 1.0
        return np.where(self._kf_x > 0, self._kf_x, 0.0).astype(np.float32)

    def _maybe_update_template(self, raw_d: np.ndarray) -> None:
        """动态模板更新：静止 + 平面场景时，用去平面残差 EMA 跟踪驻波漂移。

        - 静止判断：与上一帧有效深度差的中位数 < template_static_thresh_mm；
        - 降采样做鲁棒平面拟合（省时），只在内点区域更新模板；
        - 模板是"残差"（mm），更新后下一帧参与 depth -= template。
        """
        prev = self._prev_raw_depth
        self._prev_raw_depth = raw_d.copy()
        if prev is None or prev.shape != raw_d.shape:
            return
        both = (prev > 0) & (raw_d > 0)
        if int(both.sum()) < 5000:
            return
        diff = np.abs(raw_d[both] - prev[both])
        if float(np.median(diff)) > self.template_static_thresh_mm:
            return  # 相机在动，不更新模板
        step = self.template_plane_downsample
        d_s = raw_d[::step, ::step]
        m = (d_s > 0) & (d_s >= self.min_depth_mm) & (d_s <= self.max_depth_mm)
        if int(m.sum()) < 500:
            return
        vv, uu = np.meshgrid(
            np.arange(d_s.shape[0]) * step, np.arange(d_s.shape[1]) * step, indexing="ij"
        )
        A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
        try:
            coef, *_ = np.linalg.lstsq(A, d_s[m], rcond=None)
        except Exception:
            return
        resid = d_s - (coef[0] * uu + coef[1] * vv + coef[2])
        inl = m & (np.abs(resid) < 15.0)
        if int(inl.sum()) < int(0.4 * m.sum()):
            return
        if float(resid[inl].std()) > 30.0:
            return  # 残差异常（平面拟合失败），跳过本帧
        # 只对有效内点残差升采样，避免把 0/离群值插进模板
        r_valid = np.where(inl, resid, 0.0).astype(np.float32)
        r_full = cv2.resize(r_valid, (self.pw, self.ph), interpolation=cv2.INTER_LINEAR)
        inl_full = (
            cv2.resize(inl.astype(np.uint8), (self.pw, self.ph), interpolation=cv2.INTER_NEAREST)
            > 0
        )
        beta = self.template_update_beta
        t = self._wave_template
        # 只在模板原本非零（初始采集的内点区域）更新，避免把边缘/物体残差写进模板
        update_mask = inl_full & (t != 0)
        if not update_mask.any():
            return
        # 限制单帧更新幅度，防止异常残差污染模板
        delta = np.clip(r_full - t, -30.0, 30.0)
        t[update_mask] = t[update_mask] + beta * delta[update_mask]

    def _plane_residual_full(self, d: np.ndarray):
        """降采样鲁棒平面拟合 -> 全分辨率残差与内点 mask（失败返回 None, None）。"""
        step = self.template_plane_downsample
        ds = d[::step, ::step]
        m = (ds > 0) & (ds >= self.min_depth_mm) & (ds <= self.max_depth_mm)
        if int(m.sum()) < 500:
            return None, None
        vv, uu = np.meshgrid(
            np.arange(ds.shape[0]) * step, np.arange(ds.shape[1]) * step, indexing="ij"
        )
        A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
        try:
            coef, *_ = np.linalg.lstsq(A, ds[m], rcond=None)
        except Exception:
            return None, None
        resid_ds = ds - (coef[0] * uu + coef[1] * vv + coef[2])
        inl_ds = m & (np.abs(resid_ds) < 15.0)
        if int(inl_ds.sum()) < int(0.4 * m.sum()):
            return None, None
        H, W = d.shape
        vvf, uuf = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        resid_full = d - (coef[0] * uuf + coef[1] * vvf + coef[2])
        inl_full = (
            cv2.resize(inl_ds.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        )
        return resid_full, inl_full

    def _apply_lowpass_offset(self, d: np.ndarray) -> None:
        """每帧空间低通偏移：估计当前帧残差的低频部分并从深度中减去（原地）。

        只在平面主导场景生效（内点占比 >40%），非内点区域（物体/边缘）不减，
        避免削掉真实物体细节。
        """
        resid, inl = self._plane_residual_full(d)
        if resid is None:
            return
        m = (d > 0) & inl
        if int(m.sum()) < 1000:
            return
        mf = m.astype(np.float32)
        num = cv2.GaussianBlur(
            (resid * mf).astype(np.float32), (0, 0), sigmaX=self.lowpass_sigma, sigmaY=self.lowpass_sigma
        )
        den = cv2.GaussianBlur(mf, (0, 0), sigmaX=self.lowpass_sigma, sigmaY=self.lowpass_sigma)
        low = num / np.maximum(den, 1e-6)
        d[m] = d[m] - low[m]
        d[d < 0] = 0.0

    def process_depth(self, raw_depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (清洗后的 float32 毫米深度, final_mask uint8)。"""
        t0 = time.perf_counter()
        if raw_depth.shape[1] != self.pw or raw_depth.shape[0] != self.ph:
            raw_depth = cv2.resize(
                raw_depth, (self.pw, self.ph), interpolation=cv2.INTER_NEAREST
            )
        d = raw_depth.astype(np.float32)

        # 1. 范围裁剪（保留原始副本用于动态模板更新）
        raw_for_template = d.copy()
        # 运动检测（帧间深度差中位数）：快速移动时跳过依赖静止假设的处理
        motion = False
        if self.motion_adaptive:
            prev = self._prev_raw_depth
            if prev is not None and prev.shape == raw_for_template.shape:
                both = (prev > 0) & (raw_for_template > 0)
                if int(both.sum()) > 1000:
                    motion = float(np.median(np.abs(raw_for_template[both] - prev[both]))) > self.motion_thresh_mm
        d[(d < self.min_depth_mm) | (d > self.max_depth_mm)] = 0.0

        # 1b. 空间驻波模板校正（相机固有伪影；模板内点区域非 0）
        if self._wave_template is not None and d.shape == self._wave_template.shape:
            d = d - self._wave_template
            d[d < 0] = 0.0

        # 1c. 动态模板更新（静止 + 平面场景时用去平面残差滚动跟踪驻波漂移）
        if self._wave_template is not None and self.dynamic_template:
            self._maybe_update_template(raw_for_template)

        # 1d. 每帧空间低通偏移（压动态跳动的低频驻波；仅平面主导且静止时生效）
        if self.lowpass_sigma > 0 and self._wave_template is not None and not motion:
            self._apply_lowpass_offset(d)

        # 2. 形态学开运算去孤立噪点
        valid = (d > 0).astype(np.uint8)
        valid = cv2.morphologyEx(valid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        d[valid == 0] = 0.0

        # 3. 去飞点
        if self.edge_filter:
            d = self.remove_flying_pixels(d)

        # 4. 只填小空洞 + 填洞后复检（填出来的伪深度若与邻域差太大也会变飞点）
        if self.max_hole_px > 0:
            d_filled = fill_small_holes(d, self.max_hole_px)
            if self.refly_after_fill:
                d_filled = self.remove_flying_pixels(d_filled)
        else:
            d_filled = d

        # 5. 时序平滑：默认二阶卡尔曼（贝叶斯）；--no-kf 时回退 EMA
        if self.use_kalman:
            d_ema = self._kalman_update(d_filled)
        else:
            if self.ema_depth is None or self.ema_depth.shape != d_filled.shape:
                self.ema_depth = d_filled.copy()
                self._ema_miss = np.zeros(d_filled.shape, dtype=np.uint8)
            else:
                if getattr(self, "_ema_miss", None) is None or self._ema_miss.shape != d_filled.shape:
                    self._ema_miss = np.zeros(d_filled.shape, dtype=np.uint8)
                ema_a = 1.0 if motion else self.ema_alpha
                both_valid = (d_filled > 0) & (self.ema_depth > 0)
                self.ema_depth[both_valid] = (
                    ema_a * d_filled[both_valid]
                    + (1.0 - ema_a) * self.ema_depth[both_valid]
                )
                new_valid = (d_filled > 0) & (self.ema_depth == 0)
                self.ema_depth[new_valid] = d_filled[new_valid]
                self._ema_miss[d_filled > 0] = 0
                invalid_now = (d_filled == 0) & (self.ema_depth > 0)
                if invalid_now.any():
                    self._ema_miss[invalid_now] = np.minimum(
                        self._ema_miss[invalid_now].astype(np.int32) + 1, 255
                    ).astype(np.uint8)
                    expired = invalid_now & (self._ema_miss > self.ema_hold_frames)
                    self.ema_depth[expired] = 0.0
                    self._ema_miss[expired] = 0
            d_ema = self.ema_depth.copy()

        # 6. 引导滤波（先临时补全 0，避免均值污染）
        d_temp = fill_all_holes_for_filter(d_ema)
        guide = cv2.normalize(d_temp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        d_gf = guided_filter(guide, d_temp, r=self.gf_radius, eps=self.gf_eps)

        # 7. final_mask：范围 + 原始有效区域限制
        final_mask = (
            (d_gf > self.min_depth_mm) & (d_gf < self.max_depth_mm) & (d > 0)
        ).astype(np.uint8)
        d_gf[final_mask == 0] = 0.0
        self.depth_ms = (time.perf_counter() - t0) * 1000.0
        return d_gf.astype(np.float32), final_mask

    # ---- 点云反投影（PCAC depth_to_pointcloud，带深度伪彩）----
    def depth_to_pointcloud(self, depth: np.ndarray, final_mask: np.ndarray):
        sel = (depth > 0) & (final_mask > 0)
        if not sel.any():
            return None, None
        z = depth[sel] / 1000.0
        u = self._u[sel]
        v = self._v[sel]
        x = (u - self.pcx) * z / self.pfx
        y = -(v - self.pcy) * z / self.pfy
        pts = np.stack([x, y, z], axis=-1).astype(np.float64)
        t = np.clip(z / (self.max_depth_mm / 1000.0), 0.0, 1.0)
        col = np.zeros_like(pts)
        col[:, 0] = 1.0 - t   # 近红
        col[:, 2] = t         # 远蓝
        return pts, col

    # ---- 单帧 ----
    def process_frame(self, frame: FrameData):
        t0 = time.perf_counter()
        depth, mask = self.process_depth(frame.depth)
        self.last_depth, self.last_mask = depth, mask
        pts, col = self.depth_to_pointcloud(depth, mask)
        if pts is None or len(pts) == 0:
            self.last_pcd = None
            self.pcd_ms = (time.perf_counter() - t0) * 1000.0
            self.processed += 1
            self.last_frame = frame
            return None
        pcd = self.o3d.geometry.PointCloud()
        pcd.points = self.o3d.utility.Vector3dVector(pts)
        pcd.colors = self.o3d.utility.Vector3dVector(col)
        if self.voxel_size > 0:
            pcd = pcd.voxel_down_sample(self.voxel_size)
        if self.estimate_normals:
            pcd.estimate_normals(
                self.o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=20)
            )
        self.last_pcd = pcd
        self.last_frame = frame
        self.processed += 1
        self.pcd_ms = (time.perf_counter() - t0) * 1000.0
        return pcd

    def step(self) -> bool:
        frame = self.source.next_frame()
        if frame is None:
            return False
        pcd = self.process_frame(frame)
        if self.on_points is not None:
            try:
                self.on_points(pcd, frame)
            except Exception:
                pass
        if self.on_status is not None:
            try:
                self.on_status({
                    "processed": self.processed,
                    "points": 0 if pcd is None else len(pcd.points),
                    "fps": self._fps(),
                    "depth_ms": round(self.depth_ms, 1),
                    "pcd_ms": round(self.pcd_ms, 1),
                })
            except Exception:
                pass
        return True

    def _fps(self) -> float:
        now = time.perf_counter()
        self._fps_window.append(now)
        if len(self._fps_window) > 30:
            self._fps_window = self._fps_window[-30:]
        if len(self._fps_window) < 2:
            return 0.0
        dt = self._fps_window[-1] - self._fps_window[0]
        return (len(self._fps_window) - 1) / dt if dt > 0 else 0.0

    # ---- 主循环 ----
    def run(self, seconds: float | None = None, max_frames: int | None = None) -> dict:
        self._t_start = time.perf_counter()
        self._fps_window = []
        while True:
            if seconds is not None and time.perf_counter() - self._t_start >= seconds:
                break
            if max_frames is not None and self.processed >= max_frames:
                break
            if not self.step():
                break
        elapsed = time.perf_counter() - self._t_start
        stats = {
            "processed_frames": self.processed,
            "elapsed_s": round(elapsed, 2),
            "fps": round(self.processed / elapsed, 2) if elapsed > 0 else 0.0,
            "last_points": 0 if self.last_pcd is None else len(self.last_pcd.points),
            "depth_ms_last": round(self.depth_ms, 1),
            "width": self.width, "height": self.height,
            "min_depth_mm": self.min_depth_mm, "max_depth_mm": self.max_depth_mm,
            "edge_filter": self.edge_filter,
            "max_hole_px": self.max_hole_px,
            "gf_radius": self.gf_radius, "gf_eps": self.gf_eps,
            "ema_alpha": self.ema_alpha,
            "process_scale": self.process_scale,
            "process_size": [self.pw, self.ph],
        }
        if self.on_status is not None:
            try:
                self.on_status({**stats, "done": True})
            except Exception:
                pass
        return stats

    # ---- 落盘 ----
    def save_last(self, path: str | Path) -> bool:
        if self.last_pcd is None or len(self.last_pcd.points) == 0:
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(self.o3d.io.write_point_cloud(str(path), self.last_pcd))

    def close(self) -> None:
        try:
            if hasattr(self.source, "close"):
                self.source.close()
        except Exception:
            pass










