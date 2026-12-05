"""验证"每帧空间低通偏移场"压制驻波（替代固定 npy 模板的动态方案）。

每帧：去平面残差 r -> 低通 low=GaussianBlur(r) -> r_corr = r - low（保留真实细节）。
对比：原始 / 固定模板 / 每帧低通（不同 sigma）/ 模板+低通；含耗时（实时性）。
输出：temp/research_data/spatial_wave/lowpass_report.txt + lowpass_analysis.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ALL"))
OUT = ROOT / "temp" / "research_data" / "spatial_wave"
OUT.mkdir(parents=True, exist_ok=True)
N_FRAMES = 60
SIGMAS = (10, 20, 30, 40, 60)


def plane_residual(depth):
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if int(m.sum()) < 1000:
        return m, None
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    return m, np.where(m, d - (coef[0] * uu + coef[1] * vv + coef[2]), 0.0)


def normalized_lowpass(r, m, sigma):
    """归一化卷积低通（避免无效区 0 污染）。"""
    rf = r.astype(np.float32)
    mf = m.astype(np.float32)
    num = cv2.GaussianBlur(rf * mf, (0, 0), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(mf, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return num / np.maximum(den, 1e-6)


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？）")
        return 1
    print("保持相机对着白墙静止约 2.5 秒...")
    frames = []
    while len(frames) < N_FRAMES:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        frames.append(pkt["depth"].astype(np.float32))
    sc.close()
    print(f"captured {len(frames)} frames")

    res_list, m_list = [], []
    for d in frames:
        m, r = plane_residual(d)
        if r is None:
            continue
        res_list.append(r)
        m_list.append(m)
    n = len(res_list)
    m_ref = m_list[0]
    raw_std = float(np.mean([r[m_list[i]].std() for i, r in enumerate(res_list)]))
    raw_ptp = float(np.mean([np.ptp(r[m_list[i]]) for i, r in enumerate(res_list)]))
    print(f"raw: std={raw_std:.2f}mm ptp={raw_ptp:.2f}mm")

    # 固定模板（前一半平均）
    half = n // 2
    tmpl = np.mean(np.stack(res_list[:half]), axis=0)
    t_std = float(np.mean([(r - tmpl)[m_list[i]].std() for i, r in enumerate(res_list[half:], start=half)]))

    results = {}
    times = {}
    for sigma in SIGMAS:
        t0 = time.perf_counter()
        lows = [normalized_lowpass(r, m_list[i], sigma) for i, r in enumerate(res_list)]
        times[sigma] = (time.perf_counter() - t0) * 1000 / n
        corr = [r - low for r, low in zip(res_list, lows)]
        std = float(np.mean([c[m_list[i]].std() for i, c in enumerate(corr)]))
        ptp = float(np.mean([np.ptp(c[m_list[i]]) for i, c in enumerate(corr)]))
        results[sigma] = (std, ptp)
        print(f"lowpass sigma={sigma:2d}px: std={std:.2f}mm ptp={ptp:.2f}mm "
              f"cost={times[sigma]:.2f}ms/frame")

    # 模板 + 低通组合
    best_sigma = min(results, key=lambda s: results[s][0])
    combo_std = float(np.mean([
        ((r - tmpl) - normalized_lowpass(r - tmpl, m_list[i], best_sigma))[m_list[i]].std()
        for i, r in enumerate(res_list[half:], start=half)
    ]))
    print(f"template + lowpass(sigma={best_sigma}): std={combo_std:.2f}mm")

    report = [
        f"raw: std={raw_std:.2f}mm ptp={raw_ptp:.2f}mm",
        f"fixed template: std={t_std:.2f}mm ({100*(1-t_std/raw_std):.1f}% lower)",
        *[f"lowpass sigma={s}: std={results[s][0]:.2f}mm "
          f"({100*(1-results[s][0]/raw_std):.1f}% lower), cost={times[s]:.2f}ms" for s in SIGMAS],
        f"template+lowpass: std={combo_std:.2f}mm ({100*(1-combo_std/raw_std):.1f}% lower)",
    ]
    (OUT / "lowpass_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(19, 5))
        vmax = max(float(np.abs(res_list[half][m_ref]).max()), 1e-9)
        ax = axes[0]
        im = ax.imshow(res_list[half], cmap="jet", vmin=-vmax, vmax=vmax)
        ax.set_title(f"raw residual (std {res_list[half][m_ref].std():.1f}mm)")
        fig.colorbar(im, ax=ax)
        ax = axes[1]
        low = normalized_lowpass(res_list[half], m_ref, best_sigma)
        im = ax.imshow(low, cmap="jet", vmin=-vmax, vmax=vmax)
        ax.set_title(f"estimated low-freq offset (sigma {best_sigma})")
        fig.colorbar(im, ax=ax)
        ax = axes[2]
        corr = res_list[half] - low
        im = ax.imshow(corr, cmap="jet", vmin=-vmax, vmax=vmax)
        ax.set_title(f"after low-freq removal (std {corr[m_ref].std():.1f}mm)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(OUT / "lowpass_analysis.png", dpi=110)
        print(f"saved {OUT / 'lowpass_analysis.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
