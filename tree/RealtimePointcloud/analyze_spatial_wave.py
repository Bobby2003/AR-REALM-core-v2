"""空间驻波分析：整幅深度图的多帧平均 + 2D FFT + 左右/上下/斜向剖面。

目的：用户观察点云表面有稳定"驻波"（两个波叠加、明显波峰波谷）。
分析空间频率（波纹周期）、方向（水平/垂直/斜向）、幅度、时间稳定性。

用法：python tree\\RealtimePointcloud\\analyze_spatial_wave.py
输出：temp/research_data/spatial_wave/{report.txt, avg_depth.npy, spatial_*.png}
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
N_FRAMES = 60  # 约 2 秒


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    frames = []
    t0 = time.time()
    while len(frames) < N_FRAMES:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        frames.append(pkt["depth"].astype(np.float32))
    sc.close()
    print(f"captured {len(frames)} frames in {time.time()-t0:.1f}s")

    arr = np.stack(frames)  # (N, H, W)
    valid = (arr > 0) & (arr >= 170) & (arr <= 20000)
    # 平均深度图（驻波稳定 -> 平均保留波纹；随机噪声被平均掉）
    avg = np.where(valid, arr, np.nan)
    avg = np.nanmean(avg, axis=0)
    avg = np.nan_to_num(avg, nan=0.0)
    np.save(OUT / "avg_depth.npy", avg)

    # 拟合局部平面（墙面），去平面看残差波纹
    H, W = avg.shape
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    m = avg > 0
    A = np.stack([uu[m], vv[m], np.ones(m.sum())], axis=1)  # (Npix,3)
    z = avg[m]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    plane = coef[0] * uu + coef[1] * vv + coef[2]
    resid = np.where(m, avg - plane, 0.0)
    resid_ptp = float(np.ptp(resid[m]))
    resid_std = float(resid[m].std())
    print(f"plane fit: z={coef[0]:.4f}*u + {coef[1]:.4f}*v + {coef[2]:.1f} (mm)")
    print(f"residual wave: std={resid_std:.3f}mm ptp={resid_ptp:.3f}mm")

    # ---- 2D FFT（对残差图，仅有效区域做窗）----
    win = np.where(m, 1.0, 0.0)
    # 用有效区域减去其均值，乘汉宁窗
    r = resid * win
    r = r - r[win > 0].mean()
    r_win = r * np.outer(np.hanning(H), np.hanning(W))
    F = np.fft.fftshift(np.abs(np.fft.fft2(r_win)))
    F[F.shape[0] // 2, F.shape[1] // 2] = 0.0
    fy = np.fft.fftshift(np.fft.fftfreq(H))
    fx = np.fft.fftshift(np.fft.fftfreq(W))
    # 峰值（忽略极低频：半径 < 8 像素）
    FY, FX = np.meshgrid(fy, fx, indexing="ij")
    rad = np.sqrt(FY ** 2 + FX ** 2)
    F_masked = np.where(rad > 8.0 / max(H, W), F, 0.0)
    peak = np.unravel_index(int(np.argmax(F_masked)), F.shape)
    py, px = peak
    peak_f = (float(fy[py]), float(fx[px]))
    peak_ang = np.degrees(np.arctan2(peak_f[1], peak_f[0]))
    # 空间周期（像素）
    pf = np.hypot(*peak_f)
    period_px = 1.0 / pf if pf > 0 else 0.0
    # 近似 mm（像素 mm 比例 = 深度/焦距）
    z_med = float(np.median(avg[m]))
    mm_per_px = z_med / 610.0
    print(f"[2D FFT] strongest spatial peak: fx={peak_f[1]:+.4f}/px fy={peak_f[0]:+.4f}/px "
          f"| dir={peak_ang:.1f}deg | period={period_px:.1f}px (~{period_px*mm_per_px:.1f}mm)")

    # 取前 6 个空间峰
    flat = F_masked.ravel()
    idxs = np.argsort(flat)[::-1][:6]
    peaks = []
    for k in idxs:
        iy, ix = np.unravel_index(int(k), F.shape)
        f = (float(fy[iy]), float(fx[ix]))
        p = 1.0 / max(np.hypot(*f), 1e-9)
        peaks.append((f, np.degrees(np.arctan2(f[1], f[0])), p, p * mm_per_px, float(F_masked[iy, ix])))
    print("[2D FFT] top spatial peaks:")
    for f, ang, p_px, p_mm, amp in peaks:
        print(f"   dir={ang:+7.1f}deg  period={p_px:7.1f}px (~{p_mm:6.1f}mm)  amp={amp:.1f}")

    # ---- 1D 剖面前（左右/上下/斜向）----
    cy, cx = H // 2, W // 2
    rows = {}
    rows["horizontal (X)"] = resid[cy, :].copy()
    rows["vertical (Y)"] = resid[:, cx].copy()
    # 斜向 45°：从左上到右下取线（覆盖 45° 方向）
    diag_len = min(H, W)

    def diag_line(angle_deg, length):
        a = np.radians(angle_deg)
        yy = cy + np.arange(length) - length // 2
        xx = cx + np.arange(length) - length // 2
        # 沿方向采样：x = cx + t*cos(a), y = cy + t*sin(a)
        t = np.arange(length) - length // 2
        xs = np.clip((cx + t * np.cos(a)).astype(int), 0, W - 1)
        ys = np.clip((cy + t * np.sin(a)).astype(int), 0, H - 1)
        return resid[ys, xs]

    rows["diag +45deg"] = diag_line(45, diag_len)
    rows["diag -45deg"] = diag_line(-45, diag_len)

    print("\n[1D profiles] dominant period per direction:")
    prof_stats = {}
    for name, line in rows.items():
        line = line - np.nanmean(line[np.isfinite(line)]) if np.any(np.isfinite(line)) else line
        line = np.nan_to_num(line)
        line = line - line.mean()
        if np.std(line) < 1e-6:
            continue
        sp = np.abs(np.fft.rfft(line))
        fr = np.fft.rfftfreq(len(line))
        sp[0] = 0.0
        # 忽略极低频（>5 像素周期）
        sp[: max(1, len(sp) // len(line) * 5)] = 0.0
        i = int(np.argmax(sp))
        per_px = 1.0 / max(fr[i], 1e-9) if fr[i] > 0 else 0.0
        prof_stats[name] = (per_px, per_px * mm_per_px, float(np.std(line)), float(np.ptp(line)))
        print(f"   {name:16s}: period={per_px:6.1f}px (~{per_px*mm_per_px:6.1f}mm) "
              f"amp_std={np.std(line):.3f}mm ptp={np.ptp(line):.3f}mm")

    # ---- 时间稳定性：每帧残差与平均残差的相关 ----
    corrs = []
    for i in range(0, len(frames), 5):
        d = frames[i]
        vm = (d > 0) & (d >= 170) & (d <= 20000)
        if vm.sum() < 1000:
            continue
        A2 = np.stack([uu[vm], vv[vm], np.ones(int(vm.sum()))], axis=1)
        c2, *_ = np.linalg.lstsq(A2, d[vm], rcond=None)
        r2 = np.where(vm, d - (c2[0] * uu + c2[1] * vv + c2[2]), 0.0)
        msk = vm & (np.abs(resid) > 0)
        if msk.sum() > 1000:
            a = r2[msk].ravel()
            b = resid[msk].ravel()
            if a.std() > 1e-9 and b.std() > 1e-9:
                corrs.append(float(np.corrcoef(a, b)[0, 1]))
    corr_mean = float(np.mean(corrs)) if corrs else 0.0
    print(f"\n[stability] per-frame residual vs mean residual corr={corr_mean:.2f} "
          f"(1=驻波完全稳定)")

    # ---- 报告 ----
    lines = [
        f"frames={len(frames)} size={W}x{H}",
        f"plane_fit: z={coef[0]:.4f}*u + {coef[1]:.4f}*v + {coef[2]:.1f}",
        f"residual: std={resid_std:.3f}mm ptp={resid_ptp:.3f}mm",
        f"2D FFT strongest peak: fx={peak_f[1]:+.4f} fy={peak_f[0]:+.4f} "
        f"dir={peak_ang:.1f}deg period={period_px:.1f}px (~{period_px*mm_per_px:.1f}mm)",
        "top spatial peaks:",
    ]
    for f, ang, p_px, p_mm, amp in peaks:
        lines.append(f"  dir={ang:+7.1f}deg period={p_px:7.1f}px (~{p_mm:6.1f}mm) amp={amp:.1f}")
    lines.append("1D profiles:")
    for name, (p_px, p_mm, amp_std, amp_ptp) in prof_stats.items():
        lines.append(f"  {name}: period={p_px:.1f}px (~{p_mm:.1f}mm) std={amp_std:.3f}mm ptp={amp_ptp:.3f}mm")
    lines.append(f"temporal stability corr={corr_mean:.2f}")
    (OUT / "report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved {OUT / 'report.txt'}")

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(19, 10))
        ax = axes[0, 0]
        im = ax.imshow(avg, cmap="viridis")
        ax.set_title("average depth (mm)"); fig.colorbar(im, ax=ax)
        ax = axes[0, 1]
        im = ax.imshow(resid, cmap="jet", vmin=-resid_ptp / 2, vmax=resid_ptp / 2)
        ax.set_title(f"residual after plane fit (ptp {resid_ptp:.2f}mm)"); fig.colorbar(im, ax=ax)
        ax = axes[0, 2]
        im = ax.imshow(np.log1p(F), cmap="inferno")
        ax.scatter(px, py, s=40, c="cyan", marker="x")
        ax.set_title("2D FFT log-magnitude (cyan=peak)")
        ax = axes[1, 0]
        for name, line in rows.items():
            ax.plot(line, lw=0.8, label=name)
        ax.set_title("residual profiles (X / Y / diagonals)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax = axes[1, 1]
        for name, line in rows.items():
            line = np.nan_to_num(line - np.nanmean(line[np.isfinite(line)]))
            sp = np.abs(np.fft.rfft(line))
            fr = np.fft.rfftfreq(len(line))
            ax.plot(fr[:80], sp[:80], lw=0.8, label=name)
        ax.set_title("1D profile spectra (low-freq)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax = axes[1, 2]
        ax.hist(corrs, bins=10)
        ax.set_title(f"temporal stability corr (mean {corr_mean:.2f})")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "spatial_wave_analysis.png", dpi=110)
        print(f"saved {OUT / 'spatial_wave_analysis.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
