"""空间驻波源分解 + 贝叶斯实时偏移估计。

1) 波源分解：对平均残差做 2D FFT，取 top-K 空间峰，最小二乘拟合多分量 2D 正弦波
   （幅度/频率/相位/方向）——找出"两个以上的固定振动源"形成的合波；
2) 贝叶斯实时偏移：每帧把残差投影到这组波源基函数上（瞬时幅度/相位），
   再用一阶卡尔曼跟踪每个波源的系数，重建偏移场并减去——可跟踪动态跳动的波峰波谷；
3) 对比：无校正 / 平均模板 / 贝叶斯多分量，包含中心到边缘的径向幅度分布。

用法：python tree\\RealtimePointcloud/bayes_offset_field.py
输出：temp/research_data/spatial_wave/bayes_* 报告 + 图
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
N_FRAMES = 60
K_SOURCES = 8  # 波源数量（含共轭对应频率，实际独立分量 K/2）


def plane_residual(depth):
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if int(m.sum()) < 1000:
        return m, None
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    r = np.where(m, d - (coef[0] * uu + coef[1] * vv + coef[2]), 0.0)
    return m, r


def radial_profile(r, m):
    """残差幅度随"到画面中心距离"的变化（验证中心小、边缘大）。"""
    H, W = r.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    cy, cx = H / 2.0, W / 2.0
    rad = np.hypot((uu - cx) / cx, (vv - cy) / cy)
    bins = np.linspace(0, 1.4, 8)
    prof = []
    for i in range(len(bins) - 1):
        sel = m & (rad >= bins[i]) & (rad < bins[i + 1])
        if sel.sum() > 200:
            prof.append((float((bins[i] + bins[i + 1]) / 2), float(r[sel].std())))
    return prof


def find_peaks(avg_r, n_peaks):
    H, W = avg_r.shape
    wy = np.hanning(H)[:, None]
    wx = np.hanning(W)[None, :]
    F = np.abs(np.fft.fft2(avg_r * wy * wx))
    fy = np.fft.fftfreq(H)
    fx = np.fft.fftfreq(W)
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    rad = np.hypot(FY, FX)
    F = np.where(rad > 2.5 / min(H, W), F, 0.0)  # 忽略极低频/直流
    idxs = np.argsort(F.ravel())[::-1]
    peaks = []
    for k in idxs:
        iy, ix = np.unravel_index(int(k), F.shape)
        p = (float(fy[iy]), float(fx[ix]))
        if any(abs(p[0] - q[0]) < 0.01 and abs(p[1] - q[1]) < 0.01 for q in peaks):
            continue
        peaks.append(p)
        if len(peaks) >= n_peaks:
            break
    return peaks


def basis(peaks, H, W):
    """由空间峰生成基函数矩阵 B (Npix, 2K) 及对应像素掩码。"""
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    cols, names = [], []
    for (pfy, pfx) in peaks:
        ph = 2 * np.pi * (pfy * vv + pfx * uu)
        cols.append(np.cos(ph).ravel())
        names.append(f"cos(fy={pfy:+.4f},fx={pfx:+.4f})")
        cols.append(np.sin(ph).ravel())
        names.append(f"sin(fy={pfy:+.4f},fx={pfx:+.4f})")
    return np.stack(cols, axis=1), names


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

    H, W = frames[0].shape
    res_list, m_list, m_ref = [], [], None
    for d in frames:
        m, r = plane_residual(d)
        if r is None:
            continue
        res_list.append(r)
        m_list.append(m)
        if m_ref is None:
            m_ref = m
    avg_r = np.mean(np.stack(res_list), axis=0)

    # ---- 1. 波源分解 ----
    peaks = find_peaks(avg_r, K_SOURCES)
    B, names = basis(peaks, H, W)
    sel = m_ref.ravel()
    Bm = B[sel]
    coef, *_ = np.linalg.lstsq(Bm, avg_r.ravel()[sel], rcond=None)
    print("\n[波源分解] 拟合出的 2D 空间波分量（平均残差）：")
    sources = []
    for k in range(len(peaks)):
        a_c = coef[2 * k]
        a_s = coef[2 * k + 1]
        amp = float(np.hypot(a_c, a_s))
        phi = float(np.degrees(np.arctan2(-a_s, a_c)))
        (pfy, pfx) = peaks[k]
        per = 1.0 / max(np.hypot(pfy, pfx), 1e-9)
        ang = float(np.degrees(np.arctan2(pfx, pfy)))
        sources.append((pfy, pfx, per, ang, amp, phi))
        print(f"  源{k+1}: 周期={per:6.1f}px (~{per*1.55:6.0f}mm) 方向={ang:+7.1f}deg "
              f"幅度={amp:5.2f}mm 相位={phi:+6.1f}deg")
    # 重建平均偏移场 & 校正效果
    recon_avg = (B @ coef).reshape(H, W)
    raw_std = float(avg_r[m_ref].std())
    rec_std = float((avg_r - recon_avg)[m_ref].std())
    print(f"[波源拟合] 平均残差可被 {len(peaks)} 个分量解释: std {raw_std:.2f} -> {rec_std:.2f}mm "
          f"(解释 {100*(1-rec_std/max(raw_std,1e-9)):.1f}%)")

    # 径向分布
    prof = radial_profile(avg_r, m_ref)
    print("[径向分布] 到中心距离 -> 残差 std(mm):")
    print("   " + "  ".join(f"r={r:.2f}:{s:.2f}" for r, s in prof))

    # ---- 2. 贝叶斯实时偏移（卡尔曼跟踪每个波源系数）----
    # 观测：每帧残差在基函数上的最小二乘投影；状态：系数（慢变）
    q, r_obs = 0.02, 1.0
    P = np.ones(2 * len(peaks)) * 100.0
    x_state = np.zeros(2 * len(peaks))
    raw_stds, bayes_stds, raw_ptps, bayes_ptps = [], [], [], []
    last_corr = None
    for i, r in enumerate(res_list):
        m = m_list[i]
        sel_i = m.ravel()
        if sel_i.sum() < 1000:
            continue
        z, *_ = np.linalg.lstsq(B[sel_i], r.ravel()[sel_i], rcond=None)
        # 一阶卡尔曼（随机游走）
        P = P + q
        K = P / (P + r_obs)
        x_state = x_state + K * (z - x_state)
        P = (1 - K) * P
        offset = (B @ x_state).reshape(H, W)
        r_corr = r - offset
        raw_stds.append(float(r[m].std())); bayes_stds.append(float(r_corr[m].std()))
        raw_ptps.append(float(np.ptp(r[m]))); bayes_ptps.append(float(np.ptp(r_corr[m])))
        last_corr = r_corr
    bs, bcorr = float(np.mean(raw_stds)), float(np.mean(bayes_stds))
    bp, bptp = float(np.mean(raw_ptps)), float(np.mean(bayes_ptps))
    print(f"\n[贝叶斯实时偏移] 逐帧残差: raw std={bs:.2f}mm ptp={bp:.2f}mm -> "
          f"bayes std={bcorr:.2f}mm ptp={bptp:.2f}mm (降 {100*(1-bcorr/max(bs,1e-9)):.1f}%)")

    # 对比：平均模板
    tmpl_std = float(np.mean([np.std((r - avg_r)[m_list[i]]) for i, r in enumerate(res_list)]))
    print(f"[对比] 平均固定模板: std={tmpl_std:.2f}mm "
          f"(降 {100*(1-tmpl_std/max(bs,1e-9)):.1f}%)")

    report = [
        "sources:",
        *[f"  per={per:.1f}px dir={ang:+.1f}deg amp={amp:.2f}mm phi={phi:+.1f}" for (_, _, per, ang, amp, phi) in sources],
        f"avg fit: raw std={raw_std:.2f} -> {rec_std:.2f}mm ({100*(1-rec_std/max(raw_std,1e-9)):.1f}%)",
        "radial: " + "  ".join(f"r={r:.2f}:{s:.2f}" for r, s in prof),
        f"per-frame raw: std={bs:.2f}mm ptp={bp:.2f}mm",
        f"bayes offset: std={bcorr:.2f}mm ptp={bptp:.2f}mm ({100*(1-bcorr/max(bs,1e-9)):.1f}% lower)",
        f"avg template: std={tmpl_std:.2f}mm ({100*(1-tmpl_std/max(bs,1e-9)):.1f}% lower)",
    ]
    (OUT / "bayes_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(19, 10))
        vmax = max(float(np.abs(avg_r[m_ref]).max()), 1e-9)
        im = axes[0, 0].imshow(avg_r, cmap="jet", vmin=-vmax, vmax=vmax)
        axes[0, 0].set_title("average residual (wave)"); fig.colorbar(im, ax=axes[0, 0])
        im = axes[0, 1].imshow(recon_avg, cmap="jet", vmin=-vmax, vmax=vmax)
        axes[0, 1].set_title(f"multi-wave reconstruction ({len(peaks)} sources)")
        fig.colorbar(im, ax=axes[0, 1])
        if last_corr is not None:
            im = axes[0, 2].imshow(last_corr, cmap="jet", vmin=-vmax, vmax=vmax)
            axes[0, 2].set_title("last frame after bayes offset")
            fig.colorbar(im, ax=axes[0, 2])
        axes[1, 0].plot([p[0] for p in prof], [p[1] for p in prof], "-o")
        axes[1, 0].set_title("radial std (center->edge)"); axes[1, 0].grid(alpha=0.3)
        axes[1, 1].plot(raw_stds, label="raw", lw=0.8)
        axes[1, 1].plot(bayes_stds, label="bayes corrected", lw=0.8)
        axes[1, 1].set_title("per-frame residual std"); axes[1, 1].legend(); axes[1, 1].grid(alpha=0.3)
        axes[1, 2].bar(["raw", "avg template", "bayes offset"], [bs, tmpl_std, bcorr])
        axes[1, 2].set_title("correction comparison (std mm)"); axes[1, 2].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "bayes_analysis.png", dpi=110)
        print(f"saved {OUT / 'bayes_analysis.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
