"""对比两种空间驻波压制方案：动态模板校正 vs 频域陷波。

- 模板法：多帧去平面残差平均 = 驻波模板，每帧减去；
- 陷波法：对每帧残差做 2D FFT，在驻波峰值频率附近置零后 IFFT。
比较：残差 std/pp 压制效果 + 每帧耗时（帧率）。
输出：temp/research_data/spatial_wave/compare_correction.png + report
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
    return m, np.where(m, d - (coef[0] * uu + coef[1] * vv + coef[2]), 0.0)


def notch_filter(r, peaks, radius_px=3.0):
    """频域陷波：峰值频率及其共轭对称点附近 radius_px 个频点置零。"""
    H, W = r.shape
    F = np.fft.fft2(r)
    fy = np.fft.fftfreq(H)
    fx = np.fft.fftfreq(W)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    mask = np.ones_like(F, dtype=np.float64)
    for (pfy, pfx) in peaks:
        for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            cy, cx = sy * pfy, sx * pfx
            # 换算成频点距离（像素）
            dy = (FY - cy) * H
            dx = (FX - cx) * W
            d2 = dy ** 2 + dx ** 2
            mask *= np.where(d2 < radius_px ** 2, 0.0, 1.0)
    return np.real(np.fft.ifft2(F * mask))


def find_peaks(avg_r, n_peaks=4):
    H, W = avg_r.shape
    F = np.abs(np.fft.fft2(avg_r))
    fy = np.fft.fftfreq(H)
    fx = np.fft.fftfreq(W)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    rad = np.hypot(FY, FX)
    F = np.where(rad > 4.0 / min(H, W), F, 0.0)
    flat = F.ravel()
    idxs = np.argsort(flat)[::-1]
    peaks = []
    for k in idxs:
        iy, ix = np.unravel_index(int(k), F.shape)
        p = (float(fy[iy]), float(fx[ix]))
        if any(abs(p[0] - q[0]) < 0.02 and abs(p[1] - q[1]) < 0.02 for q in peaks):
            continue
        peaks.append(p)
        if len(peaks) >= n_peaks:
            break
    return peaks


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

    half = len(frames) // 2
    # 模板 = 前半帧平均残差
    res_ref, m_ref, fit_ms = [], None, []
    for d in frames[:half]:
        t0 = time.perf_counter()
        m, r = plane_residual(d)
        fit_ms.append((time.perf_counter() - t0) * 1000)
        res_ref.append(r)
        if m_ref is None:
            m_ref = m
    template = np.mean(np.stack(res_ref), axis=0)
    peaks = find_peaks(template)
    print("template std=%.2fmm ptp=%.2fmm" % (template[m_ref].std(), np.ptp(template[m_ref])))
    print("peaks:", [(round(p[0], 4), round(p[1], 4)) for p in peaks])

    # 后半帧：两法对比
    tpl_std, nt_std = [], []
    tpl_ptp, nt_ptp = [], []
    t_plane, t_tpl, t_notch = [], [], []
    img_tpl, img_nt, img_before = None, None, None
    for d in frames[half:]:
        t0 = time.perf_counter()
        m, r = plane_residual(d)
        t_plane.append((time.perf_counter() - t0) * 1000)
        # 模板法
        t1 = time.perf_counter()
        r_tpl = r - template
        t_tpl.append((time.perf_counter() - t1) * 1000)
        # 陷波法
        t1 = time.perf_counter()
        r_nt = notch_filter(r, peaks)
        t_notch.append((time.perf_counter() - t1) * 1000)
        if img_before is None:
            img_before = r.copy()
            img_tpl = r_tpl.copy()
            img_nt = r_nt.copy()
        tpl_std.append(float(r_tpl[m].std())); tpl_ptp.append(float(np.ptp(r_tpl[m])))
        nt_std.append(float(r_nt[m].std())); nt_ptp.append(float(np.ptp(r_nt[m])))
    raw_std = float(np.mean([np.std(plane_residual(d)[1][plane_residual(d)[0]]) for d in frames[half:]]))
    raw_ptp = float(np.mean([np.ptp(plane_residual(d)[1][plane_residual(d)[0]]) for d in frames[half:]]))
    ms = lambda v: float(np.mean(v)) if v else 0.0
    print(f"\nraw            : std={raw_std:.2f}mm ptp={raw_ptp:.2f}mm")
    print(f"template corr  : std={ms(tpl_std):.2f}mm ptp={ms(tpl_ptp):.2f}mm  "
          f"(plane {ms(t_plane):.2f}ms + tpl-sub {ms(t_tpl):.2f}ms)")
    print(f"notch corr     : std={ms(nt_std):.2f}mm ptp={ms(nt_ptp):.2f}mm  "
          f"(plane {ms(t_plane):.2f}ms + notch {ms(t_notch):.2f}ms)")
    print(f"template reduction: std {100*(1-ms(tpl_std)/max(raw_std,1e-9)):.1f}% ptp {100*(1-ms(tpl_ptp)/max(raw_ptp,1e-9)):.1f}%")
    print(f"notch    reduction: std {100*(1-ms(nt_std)/max(raw_std,1e-9)):.1f}% ptp {100*(1-ms(nt_ptp)/max(raw_ptp,1e-9)):.1f}%")

    report = [
        f"raw: std={raw_std:.2f}mm ptp={raw_ptp:.2f}mm",
        f"template: std={ms(tpl_std):.2f}mm ptp={ms(tpl_ptp):.2f}mm cost={ms(t_tpl):.2f}ms",
        f"notch   : std={ms(nt_std):.2f}mm ptp={ms(nt_ptp):.2f}mm cost={ms(t_notch):.2f}ms",
        f"plane fit cost={ms(t_plane):.2f}ms",
        "peaks: " + str([(round(p[0], 4), round(p[1], 4)) for p in peaks]),
    ]
    (OUT / "compare_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        vmax = max(float(np.abs(img_before[m_ref]).max()), 1e-9)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for ax, img, title in (
            (axes[0], img_before, f"before (std {np.std(img_before[m_ref]):.1f}mm)"),
            (axes[1], img_tpl, f"template (std {np.std(img_tpl[m_ref]):.1f}mm)"),
            (axes[2], img_nt, f"notch (std {np.std(img_nt[m_ref]):.1f}mm)"),
        ):
            im = ax.imshow(img, cmap="jet", vmin=-vmax, vmax=vmax)
            ax.set_title(title); fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(OUT / "compare_correction.png", dpi=110)
        print(f"saved {OUT / 'compare_correction.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
