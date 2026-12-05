"""实验：固定曝光/增益 + HW 噪声滤波 对深度波纹的影响。

流程：
1. 打开相机，读当前属性；
2. 采 30 帧（自动曝光基线）→ 指标；
3. 关自动曝光、固定曝光/增益 → 采 30 帧 → 指标；
4. 开 HW 噪声滤波（+ 可选 noise removal filter）→ 采 30 帧 → 指标；
5. 打印对比。

指标（毫米）：
- plane_std: 中心区域平面拟合残差 std（波纹/噪声幅度）
- frame_std: 同一像素 30 帧时间 std 的均值（时间稳定性）
- row_ptp/col_ptp: 行/列剖面去趋势后峰峰值（空间波纹）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pyorbbecsdk as ob  # noqa: E402

P = ob.OBPropertyID


def _metrics(frames):
    """frames: list of (H,W) float mm（有效像素）。"""
    arr = np.stack(frames, axis=0)  # (F,H,W)
    F, H, W = arr.shape
    # 中心区域
    cy, cx = H // 2, W // 2
    hs, ws = min(120, H // 3), min(120, W // 3)
    zone = arr[:, cy - hs:cy + hs, cx - ws:cx + ws]
    zone = zone[:, zone[0] > 0]
    # 平面拟合残差 std
    yy, xx = np.mgrid[0:zone.shape[1], 0:2]
    # 简化：去一阶平面（用行/列均值拟合）
    if zone.shape[1] < 100:
        return {"plane_std": 0.0, "frame_std": 0.0, "row_ptp": 0.0, "col_ptp": 0.0}
    # 用一帧的中心区域拟合平面
    f0 = arr[0, cy - hs:cy + hs, cx - ws:cx + ws]
    m = (f0 > 0)
    ys, xs = np.nonzero(m)
    if len(ys) < 100:
        return {"plane_std": 0.0, "frame_std": 0.0, "row_ptp": 0.0, "col_ptp": 0.0}
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, f0[ys, xs].astype(np.float64), rcond=None)
    zf = (coef[0] * xs + coef[1] * ys + coef[2])
    resid = f0[ys, xs].astype(np.float64) - zf
    plane_std = float(np.std(resid))
    # 时间 std
    stack = arr[:, cy - hs:cy + hs, cx - ws:cx + ws]
    valid = (stack > 0).all(axis=0)
    frame_std = float(np.mean(np.std(stack[:, valid], axis=0))) if valid.any() else 0.0
    # 行/列剖面去趋势 ptp（用一帧）
    row_prof = np.nanmedian(np.where(f0 > 0, f0, np.nan), axis=1) if m.any() else np.array([0.0])
    row_prof = row_prof[np.isfinite(row_prof)]
    col_prof = np.nanmedian(np.where(f0 > 0, f0, np.nan), axis=0) if m.any() else np.array([0.0])
    col_prof = col_prof[np.isfinite(col_prof)]

    def _detrend_ptp(v):
        if len(v) < 10:
            return 0.0
        t = np.arange(len(v), dtype=np.float64)
        c = np.polyfit(t, v, 1)
        r = v - np.polyval(c, t)
        return float(r.max() - r.min())

    return {"plane_std": plane_std, "frame_std": frame_std,
            "row_ptp": _detrend_ptp(row_prof), "col_ptp": _detrend_ptp(col_prof)}


def _grab(sc, n=30, skip=3):
    frames = []
    got = 0
    while got < n:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            time.sleep(0.005)
            continue
        if skip > 0:
            skip -= 1
            continue
        d = pkt["depth"].astype(np.float32)
        d[(d < 170) | (d > 20000)] = 0
        frames.append(d)
        got += 1
    return frames


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("camera init failed")
        return 1
    dev = sc._device if hasattr(sc, "_device") else None
    if dev is None:
        # 通过 SDK 重新打开设备读属性
        ctx = ob.Context()
        dev = ctx.query_devices()[0]
    try:
        auto = dev.get_bool_property(P.OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL)
        exp = dev.get_int_property(P.OB_PROP_DEPTH_EXPOSURE_INT)
        gain = dev.get_int_property(P.OB_PROP_DEPTH_GAIN_INT)
        print(f"[baseline] auto_exp={auto} exp={exp} gain={gain}", flush=True)

        base = _metrics(_grab(sc, 30))
        print(f"[A 自动曝光] {base}", flush=True)

        # 固定曝光/增益（深度 + IR）
        try:
            dev.set_bool_property(P.OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL, False)
        except Exception as e:
            print("set depth auto exp failed:", e)
        try:
            dev.set_int_property(P.OB_PROP_DEPTH_EXPOSURE_INT, 3000)
            dev.set_int_property(P.OB_PROP_DEPTH_GAIN_INT, 16)
        except Exception as e:
            print("set depth exp/gain failed:", e)
        try:
            dev.set_bool_property(P.OB_PROP_IR_AUTO_EXPOSURE_BOOL, False)
            dev.set_int_property(P.OB_PROP_IR_EXPOSURE_INT, 3000)
            dev.set_int_property(P.OB_PROP_IR_GAIN_INT, 16)
        except Exception as e:
            print("set ir exp/gain failed:", e)
        print("[fixed] exp=", dev.get_int_property(P.OB_PROP_DEPTH_EXPOSURE_INT),
              "gain=", dev.get_int_property(P.OB_PROP_DEPTH_GAIN_INT), flush=True)
        fixed = _metrics(_grab(sc, 30))
        print(f"[B 固定曝光] {fixed}", flush=True)

        # HW 噪声滤波
        try:
            dev.set_bool_property(P.OB_PROP_HW_NOISE_REMOVE_FILTER_ENABLE_BOOL, True)
            hw_on = True
        except Exception as e:
            print("hw filter failed:", e)
            hw_on = False
        hwf = _metrics(_grab(sc, 30))
        print(f"[C 固定曝光+HW滤波(on={hw_on})] {hwf}", flush=True)

        # 噪声去除滤波（软）
        try:
            dev.set_bool_property(P.OB_PROP_DEPTH_NOISE_REMOVAL_FILTER_BOOL, True)
        except Exception as e:
            print("noise removal filter failed:", e)
        nr = _metrics(_grab(sc, 30))
        print(f"[D +噪声去除滤波] {nr}", flush=True)
    finally:
        try:
            sc.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
