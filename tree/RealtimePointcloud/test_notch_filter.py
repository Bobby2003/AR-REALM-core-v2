"""验证空间驻波频域陷波（notch filter）：2D FFT 去掉驻波频率成分再 IFFT。

对每帧深度图（去平面残差）做 2D FFT，找到驻波峰（从平均频谱取 top 峰），
在频谱上对峰（含对称点）附近做衰减/置零，然后 IFFT 恢复。
输出：temp/research_data/spatial_wave/notch_*.png + 报告
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ALL"))
OUT = ROOT / "temp" / "research_data" / "spatial_wave"
OUT.mkdir(parents=True, exist_ok=True)
N_FRAMES = 40


def plane_residual(depth):
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if int(m.sum()) < 1000:
        return m, np.zeros_like(d)
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    r = np.where(m, d - (coef[0] * uu + coef[1] * vv + coef[2]), 0.0)
    return m, r


def notch_filter(r, m, peaks, radius=2.5):
    """对残差图做频域陷波：峰值频率及其共轭对称点附近置零（不碰直流/极低频）。

    注意：不做窗函数除法，避免边界放大；只衰减峰值附近 radius 半径内的频点。
    """
    H, W = r.shape
    F = np.fft.fft2(r)
    fy = np.fft.fftfreq(H)
    fx = np.fft.fftfreq(W)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    mask = np.ones_like(F, dtype=np.float64)
    for (pfy, pfx) in peaks:
        for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            cy, cx = sy * pfy, sx * pfx
            d2 = (FY - cy) ** 2 + (FX - cx) ** 2
            mask *= np.where(d2 < radius ** 2, 0.0, 1.0)
    F2 = F * mask
    return np.real(np.fft.ifft2(F2))


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？）")
        return 1
    frames = []
    while len(frames) < N_FRAMES:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        frames.append(pkt["depth"].astype(np.float32))
    sc.close()
    print(f"captured {len(frames)} frames")

    # 平均频谱找驻波峰
    res_list, m_ref = [], None
    for d in frames:
        m, r = plane_residual(d)
        res_list.append(r)
        if m_ref is None:
            m_ref = m
    avg_r = np.mean(np.stack(res_list), axis=0)
    H, W = avg_r.shape
    wy = np.hanning(H)[:, None]; wx = np.hanning(W)[None, :]
    F_avg = np.fft.fftshift(np.abs(np.fft.fft2(avg_r * wy * wx)))
    fy = np.fft.fftshift(np.fft.fftfreq(H)); fx = np.fft.fftshift(np.fft.fftfreq(W))
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    rad = np.hypot(FY, FX)
    # 忽略极低频（周期 > 1/4 图幅）
    F_search = np.where(rad > 4.0 / min(H, W), F_avg, 0.0)
    flat = F_search.ravel()
    idxs = np.argsort(flat)[::-1]
    peaks = []
    for k in idxs:
        iy, ix = np.unravel_index(int(k), F_avg.shape)
        p = (float(fy[iy]), float(fx[ix]))
        # 去重：太近的峰只留第一个
        if any(abs(p[0] - q[0]) < 0.02 and abs(p[1] - q[1]) < 0.02 for q in peaks):
            continue
        peaks.append(p)
        if len(peaks) >= 4:
            break
    print("top spatial peaks (fy,fx) [1/px]:")
    for p in peaks:
        per = 1.0 / max(np.hypot(*p), 1e-9)
        print(f"  fy={p[0]:+.4f} fx={p[1]:+.4f}  period={per:.1f}px  dir={np.degrees(np.arctan2(p[1],p[0])):+.1f}deg")

    # 每帧陷波前后残差统计
    before_std, after_std, before_ptp, after_ptp = [], [], [], []
    for d in frames[len(frames)//2:]:
        m, r = plane_residual(d)
        r_n = notch_filter(r, m, peaks)
        before_std.append(float(r[m].std())); after_std.append(float(r_n[m].std()))
        before_ptp.append(float(np.ptp(r[m]))); after_ptp.append(float(np.ptp(r_n[m])))
    bs, as_ = float(np.mean(before_std)), float(np.mean(after_std))
    bp, ap = float(np.mean(before_ptp)), float(np.mean(after_ptp))
    print(f"before notch: std={bs:.2f}mm ptp={bp:.2f}mm")
    print(f"after  notch: std={as_:.2f}mm ptp={ap:.2f}mm")
    print(f"reduction: std {100*(1-as_/max(bs,1e-9)):.1f}%  ptp {100*(1-ap/max(bp,1e-9)):.1f}%")

    report = [
        "peaks:",
        *[f"  fy={p[0]:+.4f} fx={p[1]:+.4f} period={1/max(np.hypot(*p),1e-9):.1f}px" for p in peaks],
        f"before: std={bs:.2f}mm ptp={bp:.2f}mm",
        f"after : std={as_:.2f}mm ptp={ap:.2f}mm",
        f"reduction: std={100*(1-as_/max(bs,1e-9)):.1f}% ptp={100*(1-ap/max(bp,1e-9)):.1f}%",
    ]
    (OUT / "notch_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m, r0 = plane_residual(frames[len(frames)//2])
        r1 = notch_filter(r0, m, peaks)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        vmax = max(float(np.abs(r0[m]).max()), 1e-9)
        im = axes[0].imshow(r0, cmap="jet", vmin=-vmax, vmax=vmax)
        axes[0].set_title(f"before (std {np.std(r0[m]):.1f}mm)"); fig.colorbar(im, ax=axes[0])
        im = axes[1].imshow(r1, cmap="jet", vmin=-vmax, vmax=vmax)
        axes[1].set_title(f"after notch (std {np.std(r1[m]):.1f}mm)"); fig.colorbar(im, ax=axes[1])
        # 频谱对比
        F0 = np.fft.fftshift(np.abs(np.fft.fft2(r0 * wy * wx)))
        F1 = np.fft.fftshift(np.abs(np.fft.fft2(r1 * wy * wx)))
        axes[2].imshow(np.log1p(F0) - np.log1p(F1), cmap="bwr")
        axes[2].set_title("removed spectrum (before-after)")
        fig.tight_layout()
        fig.savefig(OUT / "notch_filter.png", dpi=110)
        print(f"saved {OUT / 'notch_filter.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


