"""球压平点云（Ball Press）原型：给小球"压力"压过表面，抹平小起伏。

原理：
- "球在表面滚动"的逆操作 = 用球面结构元做形态学滤波：
  球压过的地方，表面变成球的包络 —— 半径 r 的球压不平、只能滚过的
  小起伏被压平；比球大的真实物体保留（球卡在边缘）。
- 深度图 z 中"凸起（朝相机）"= 局部极小值 → 压平凸起 = 形态学 **闭运算**
  （先膨胀填谷，再腐蚀恢复），球核半径 r 决定"能被压平的起伏尺度"。

用法（离线测试，自带相机）：
  python ball_press.py [--radius-mm 40] [--frames 30]
输出：前后点云 PLY + 峰高/峰数统计（对比）。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def ball_kernel_2d(r_px: int) -> np.ndarray:
    """圆盘核（球在 2D 深度图上的投影，近似）。"""
    r = int(max(1, r_px))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    d2 = xx * xx + yy * yy
    return (d2 <= r * r).astype(np.uint8)


def ball_press_depth(depth_mm: np.ndarray, radius_mm: float, fx: float,
                     depth_ref_mm: float = 1500.0) -> np.ndarray:
    """球压平：球核闭运算（压平朝相机的凸起 = 填深度图的谷）。"""
    import cv2

    mm_per_px = depth_ref_mm / max(fx, 1.0)
    r_px = int(round(radius_mm / max(mm_per_px, 1e-3)))
    if r_px < 1:
        return depth_mm.copy()
    kernel = ball_kernel_2d(r_px)
    z = depth_mm.astype(np.float32)
    valid = z > 0
    if not valid.any():
        return z.copy()
    # 无效区用最近邻填充（避免 1e6/0 经闭运算扩散到有效区边缘导致"空一片"）
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    zf = z[tuple(idx)]  # 每个无效像素取最近有效像素的深度
    # 闭运算 = 球滚过表面的包络：凸起（z 小）被抬平，凹（z 大）不动
    closed = cv2.morphologyEx(zf, cv2.MORPH_CLOSE, kernel)
    out = z.copy()
    # 只对有效区用球压结果，且限制变化幅度（球压只压平凸起：closed>=z，取 closed）
    out[valid] = closed[valid]
    out[~valid] = 0.0
    return out


def _peak_stats(frames):
    from scipy.ndimage import gaussian_filter, maximum_filter

    H, W = frames[0].shape
    cy0, cx0 = H // 2, W // 2
    hs, ws = 100, 140
    peaks_per, heights, gaps = [], [], []
    mm_per_px = 1500.0 / 305.0
    for d in frames:
        zone = d[cy0 - hs:cy0 + hs, cx0 - ws:cx0 + ws].astype(np.float64)
        valid = zone > 0
        if valid.sum() < 1000:
            continue
        ys, xs = np.nonzero(valid)
        A = np.stack([xs * xs, ys * ys, xs * ys, xs, ys, np.ones_like(xs)], axis=1)
        coef, *_ = np.linalg.lstsq(A, zone[ys, xs], rcond=None)
        trend = A @ coef
        resid = np.full(zone.shape, np.nan)
        resid[ys, xs] = zone[ys, xs] - trend
        r = np.nan_to_num(resid)
        sm = gaussian_filter(r, 1.5)
        mx = maximum_filter(sm, size=11)
        peaks = (sm == mx) & (sm > 1.0)
        n = int(peaks.sum())
        if n >= 2:
            py, px = np.nonzero(peaks)
            pts = np.stack([px, py], axis=1).astype(float)
            d2 = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
            np.fill_diagonal(d2, 1e9)
            nn = d2.min(axis=1)
            gaps.extend((nn * mm_per_px).tolist())
            heights.extend(sm[py, px].tolist())
            peaks_per.append(n)
    stat = lambda a: (float(np.percentile(a, 10)), float(np.percentile(a, 50)),
                      float(np.percentile(a, 90))) if len(a) else (0, 0, 0)
    return np.median(peaks_per) if peaks_per else 0, stat(heights), stat(gaps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--radius-mm", type=float, default=40.0, help="球半径（mm）")
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()

    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from pointcloud import PointcloudProcessor
    import open3d as o3d

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("camera init failed")
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]

    class Src:
        def get_calibration(self):
            return cal

    proc = PointcloudProcessor(Src(), template_path="auto", dynamic_template=False,
                               lowpass_sigma=0.0, process_scale=1.0, use_kalman=False,
                               use_median_residual=False, refly_after_fill=False,
                               max_hole_px=0, gf_radius=2)
    raw_frames, pressed_frames = [], []
    try:
        t0 = time.time()
        while len(raw_frames) < args.frames and time.time() - t0 < 10:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            d, _m = proc.process_depth(pkt["depth"].astype(np.float32))
            raw_frames.append(d.copy())
            pressed_frames.append(ball_press_depth(d, args.radius_mm, fx))
    finally:
        sc.close()
    raw_frames = np.stack(raw_frames)
    pressed_frames = np.stack(pressed_frames)

    print(f"frames={len(raw_frames)} radius={args.radius_mm}mm")
    for tag, fr in (("原始", raw_frames), ("球压平", pressed_frames)):
        n, h, g = _peak_stats(fr)
        print(f"[{tag}] 峰数/帧: {n:.0f} | 峰高 mm p10/p50/p90: {h[0]:.1f}/{h[1]:.1f}/{h[2]:.1f}"
              f" | 峰间距 mm p10/p50/p90: {g[0]:.1f}/{g[1]:.1f}/{g[2]:.1f}")

    # 导出前后点云（第一帧，伪彩）
    def to_cloud(d):
        H, W = d.shape
        vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        sel = d > 0
        z = d[sel] / 1000.0
        x = (uu[sel] - cx) * z / fx
        y = -(vv[sel] - cy) * z / fy
        pts = np.stack([x, y, z], axis=-1)
        t = np.clip(z / 6.0, 0.0, 1.0)
        col = np.zeros_like(pts)
        col[:, 0] = 1.0 - t
        col[:, 2] = t
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(col)
        return pcd

    outdir = ROOT / "temp" / "research_data" / "ball_press"
    outdir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(outdir / "raw.ply"), to_cloud(raw_frames[0]))
    o3d.io.write_point_cloud(str(outdir / "pressed.ply"), to_cloud(pressed_frames[0]))
    print("saved:", outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

def ball_press_normal(depth_mm: np.ndarray, radius_mm: float, fx: float, fy: float,
                      cx: float, cy: float, angle_deg: float = 10.0):
    """沿表面法线的球压（平面区域掩码版）。

    思路：
    - 估计每个像素的表面法线（相邻像素 3D 点叉积）；
    - 法线一致性掩码：像素法线与邻域主法线夹角 < angle_deg（平面区域）才压；
    - 平面区域内：球压（闭运算）压平小起伏；
    - 物体/边界（法线变化大）不压 -> 保留真实物体。

    在"平面区域"里，表面法线≈视线方向，因此球压方向等效沿局部法线。
    """
    import cv2
    from scipy.ndimage import median_filter

    z = depth_mm.astype(np.float32)
    valid = z > 0
    if not valid.any():
        return z.copy()
    H, W = z.shape
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    zm = z / 1000.0
    x = (uu - cx) * zm / fx
    y = -(vv - cy) * zm / fy
    px = np.stack([x, y, zm], axis=-1)
    # 3x3 邻域差分法线
    dx = np.zeros_like(px)
    dy = np.zeros_like(px)
    dx[:, :-1] = px[:, 1:] - px[:, :-1]
    dy[:-1, :] = px[1:, :] - px[:-1, :]
    n = np.cross(dx, dy)
    nn = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(nn, 1e-12)
    # 法线朝向相机（+Z）
    flip = np.sign(n[..., 2] + 1e-9)
    n = n * flip[..., None]
    # 邻域主法线（中值滤波，3x3）-> 法线一致性掩码
    n_med = np.stack([median_filter(n[..., i], size=5) for i in range(3)], axis=-1)
    nm = np.linalg.norm(n_med, axis=-1, keepdims=True)
    n_med = n_med / np.maximum(nm, 1e-12)
    cosang = np.sum(n * n_med, axis=-1)
    # 平面区域：法线与邻域主法线一致；且法线朝相机（dot(n, [0,0,1]) > cos(60°)）
    plane_mask = (cosang > np.cos(np.radians(angle_deg))) & (n[..., 2] > 0.5) & valid
    # 球压（闭运算）只在平面掩码内生效
    mm_per_px = 1500.0 / max(fx, 1.0)
    r_px = int(round(radius_mm / max(mm_per_px, 1e-3)))
    if r_px < 1 or not plane_mask.any():
        return z.copy()
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    zf = z[tuple(idx)]
    kernel = np.zeros((2 * r_px + 1, 2 * r_px + 1), dtype=np.uint8)
    yy, xx = np.mgrid[-r_px:r_px + 1, -r_px:r_px + 1]
    kernel[(xx * xx + yy * yy) <= r_px * r_px] = 1
    closed = cv2.morphologyEx(zf, cv2.MORPH_CLOSE, kernel)
    out = z.copy()
    out[plane_mask] = closed[plane_mask]
    out[~valid] = 0.0
    return out

def ball_press_plane(depth_mm: np.ndarray, radius_mm: float, fx: float,
                     grad_thresh_mm_per_px: float = 4.0, max_delta_mm: float = 4.0,
                     strength: float = 0.5, protect_edge_px: int = 3,
                     edge_thresh_mm_per_px: float = 6.0,
                     color: np.ndarray | None = None,
                     color_edge_thresh: float = 8.0):
    """平面区域球压（快速版，实时）：只压"深度缓变（平面）"区域。

    - 平面区域（墙）：深度梯度小 -> 球压（压平小起伏）；
    - 物体/边界/斜面：梯度大 -> 不压 -> 保留真实物体。
    平面区域内表面法线≈视线方向，因此等效于"沿局部法线压"。
    """
    import cv2
    from scipy.ndimage import distance_transform_edt

    z = depth_mm.astype(np.float32)
    valid = z > 0
    if not valid.any():
        return z.copy()
    # 深度梯度（Sobel 归一化到 mm/px）
    zx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    zy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(zx, zy)
    mask = (grad < float(grad_thresh_mm_per_px)) & valid
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # 边缘保护：物体边缘/转角（深度梯度大）及其邻域完全不动
    if protect_edge_px > 0:
        edge = (grad > float(edge_thresh_mm_per_px)).astype(np.uint8)
        k = 2 * int(protect_edge_px) + 1
        edge = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        mask = mask & (edge == 0)
    # 彩色相机辅助：颜色边缘（物体/空调/窗帘纹理）也保护 -> 只压"颜色也平坦"的纯墙区域
    if color is not None and color_edge_thresh > 0:
        cg = color.astype(np.float32)
        if cg.ndim == 3:
            gray = cg[..., 0] * 0.299 + cg[..., 1] * 0.587 + cg[..., 2] * 0.114
        else:
            gray = cg
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        cgrad = np.hypot(gx, gy)
        cedge = (cgrad > float(color_edge_thresh)).astype(np.uint8)
        k = 2 * max(1, int(protect_edge_px)) + 1
        cedge = cv2.dilate(cedge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        mask = mask & (cedge == 0)
    mm_per_px = 1500.0 / max(fx, 1.0)
    r_px = int(round(radius_mm / max(mm_per_px, 1e-3)))
    if r_px < 1 or int(mask.sum()) == 0:
        return z.copy()
    idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    zf = z[tuple(idx)]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    closed = cv2.morphologyEx(zf, cv2.MORPH_CLOSE, kernel)
    out = z.copy()
    m = mask > 0
    # 压平幅度限制 + 强度（只部分压平，避免"太狠"）
    delta = np.clip(closed - z, 0.0, float(max_delta_mm)) * float(np.clip(strength, 0.0, 1.0))
    out[m] = z[m] + delta[m]
    out[~valid] = 0.0
    return out

def edge_sharpen(depth_mm: np.ndarray, strength: float = 1.0, max_mm: float = 5.0,
                 grad_thresh_mm_per_px: float = 5.0):
    """边缘/转角锐化（"反向压"）：只在棱线/转角处把过渡带推陡，让直角更明显。

    - 检测深度梯度大的像素（棱线/转角/物体边缘）；
    - 在这些像素上用"原值 - 中值平滑值"外推（限幅 max_mm，防过冲成飞点）；
    - 平坦墙面不动（不会影响已经压平的噪声）。
    """
    import cv2

    z = depth_mm.astype(np.float32)
    valid = z > 0
    if not valid.any() or strength <= 0:
        return z.copy()
    zx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    zy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(zx, zy)
    edge = (grad > float(grad_thresh_mm_per_px)) & valid
    edge = cv2.dilate(edge.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    if not edge.any():
        return z.copy()
    blur = cv2.medianBlur(z, 5)
    diff = z - blur
    add = np.clip(float(strength) * diff, -float(max_mm), float(max_mm))
    out = z.copy()
    out[edge] = z[edge] + add[edge]
    out[~valid] = 0.0
    return out
