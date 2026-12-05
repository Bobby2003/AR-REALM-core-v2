"""采集空间驻波模板：平坦墙面静止多帧 -> 鲁棒平面内点 -> 残差平均 -> npy。

改进点：
- 鲁棒平面拟合（迭代剔除离群），只保留所有帧都是平面内点的像素；
- 非平面/物体区域置 0（减模板时不动真实物体）；
- 质量门：内点比例与内点残差 std 不达标时提示重采。

输出：tree/RealtimePointcloud/wave_template_640x400.npy + wave_template_meta.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ALL"))
HERE = Path(__file__).resolve().parent
OUT_NPY = HERE / "wave_template_640x400.npy"
OUT_META = HERE / "wave_template_meta.json"
N_FRAMES = 40
ROBUST_THR_MM = 15.0   # 平面内点阈值
MIN_INLIER_RATIO = 0.45
MAX_INLIER_STD_MM = 15.0


def robust_plane(depth, iters=3, thr=ROBUST_THR_MM):
    d = depth.astype(np.float32)
    valid = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    inl = valid.copy()
    coef = None
    for _ in range(iters):
        if int(inl.sum()) < 500:
            return None, None, None
        A = np.stack([uu[inl], vv[inl], np.ones(int(inl.sum()))], axis=1)
        coef, *_ = np.linalg.lstsq(A, d[inl], rcond=None)
        plane = coef[0] * uu + coef[1] * vv + coef[2]
        resid = d - plane
        new_inl = valid & (np.abs(resid) < thr)
        if new_inl.sum() == inl.sum():
            inl = new_inl
            break
        inl = new_inl
    if int(inl.sum()) < 500:
        return None, None, None
    resid = d - (coef[0] * uu + coef[1] * vv + coef[2])
    return inl, resid, coef


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    print("保持相机对着平坦墙面静止约 1.5 秒...")
    frames = []
    while len(frames) < N_FRAMES:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        frames.append(pkt["depth"].astype(np.float32))
    sc.close()
    print(f"captured {len(frames)} frames")

    res_list, inl_list, z_refs = [], [], []
    for d in frames:
        inl, r, coef = robust_plane(d)
        if r is None:
            continue
        res_list.append(r)
        inl_list.append(inl)
        z_refs.append(float(np.median(d[inl])))
    if not res_list:
        print("没有可用帧（场景不平/深度无效），请对着平坦墙面重试")
        return 1

    # 所有帧都是内点的像素
    common_inl = np.logical_and.reduce(inl_list)
    ratio = float(common_inl.sum()) / max(int(inl_list[0].sum()), 1)
    template = np.mean(np.stack(res_list), axis=0).astype(np.float32)
    template[~common_inl] = 0.0
    inl_std = float(template[common_inl].std())
    inl_ptp = float(np.ptp(template[common_inl]))
    z_ref = float(np.median(z_refs))
    print(f"common inliers: {int(common_inl.sum())} px ({ratio*100:.1f}%), "
          f"inlier resid std={inl_std:.2f}mm ptp={inl_ptp:.2f}mm, z_ref={z_ref:.0f}mm")
    if ratio < MIN_INLIER_RATIO or inl_std > MAX_INLIER_STD_MM:
        print(f"[WARN] 模板质量不足（内点比例 {ratio*100:.1f}% < {MIN_INLIER_RATIO*100:.0f}% "
              f"或 std {inl_std:.1f}mm > {MAX_INLIER_STD_MM}mm），请对着平坦白墙重采")
        # 仍然保存，但 meta 标记质量
    np.save(OUT_NPY, template)
    meta = {
        "frames": len(res_list),
        "z_ref_mm": z_ref,
        "inlier_ratio": ratio,
        "inlier_pixels": int(common_inl.sum()),
        "template_std_mm": inl_std,
        "template_ptp_mm": inl_ptp,
        "width": int(template.shape[1]),
        "height": int(template.shape[0]),
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "good": bool(ratio >= MIN_INLIER_RATIO and inl_std <= MAX_INLIER_STD_MM),
    }
    OUT_META.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"template saved: {OUT_NPY}")
    print(f"meta saved: {OUT_META}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
