"""分析 5 秒 20x20 深度数据：主频规律性 + 单像素稳定性。

读 temp/research_data/depth_diag/depth_20x20_5s.csv，回答：
1. 主频波动是否有规律（FFT 峰值/谐波/自相关），能否用全局偏移校正压制；
2. 哪些像素比较稳定（std 排序），给出 stable_pixels.csv + 图。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "temp" / "research_data" / "depth_diag"
CSV = DIAG / "depth_20x20_5s.csv"
REG = 20


def main() -> int:
    rows = []
    with CSV.open("r", encoding="utf-8") as fh:
        r = csv.reader(fh)
        header = next(r)
        for row in r:
            if len(row) < 3 + REG * REG:
                continue
            rows.append(row)
    n = len(rows)
    ts = np.array([int(row[2]) for row in rows], dtype=np.float64)
    arr = np.array([[int(x) for x in row[3:3 + REG * REG]] for row in rows], dtype=np.float64)
    fps = (n - 1) / max((ts[-1] - ts[0]) / 1e6, 1e-9)
    dt = 1.0 / fps if fps > 0 else 1.0 / 30.0
    print(f"frames={n} fps={fps:.2f} dt={dt*1000:.1f}ms")

    # ---- 1. 全局偏移信号（区域均值 / 中位数）----
    global_mean = arr.mean(axis=1)
    global_median = np.median(arr, axis=1)
    sig = global_mean - global_mean.mean()

    freqs = np.fft.rfftfreq(n, d=dt)
    spec = np.abs(np.fft.rfft(sig))
    spec[0] = 0.0
    peak_i = int(np.argmax(spec))
    f_peak = float(freqs[peak_i])
    period = 1.0 / f_peak if f_peak > 0 else 0.0
    energy_ratio = float(spec[peak_i] ** 2 / max(np.sum(spec ** 2), 1e-12))
    # 谐波
    harmonics = []
    for k in (2, 3, 4):
        if f_peak * k < freqs[-1]:
            ii = int(np.argmin(np.abs(freqs - f_peak * k)))
            harmonics.append((k, float(freqs[ii]), float(spec[ii] / max(spec[peak_i], 1e-12))))
    # 自相关（找周期）
    x = sig - sig.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / max(ac[0], 1e-12)
    lag_peak = int(np.argmax(ac[1:])) + 1 if len(ac) > 1 else 0
    print(f"[主频] f={f_peak:.3f}Hz period={period:.2f}s energy_ratio={energy_ratio*100:.1f}% "
          f"autocorr_lag={lag_peak} frames ({lag_peak*dt:.2f}s, corr={ac[lag_peak]:.2f})")
    print(f"[谐波] {harmonics}")

    # ---- 2. 全局偏移是否同步（能否用减均值压制）----
    raw_std_mean = float(arr.std(axis=0).mean())
    resid = arr - global_mean[:, None]
    resid_std_mean = float(resid.std(axis=0).mean())
    print(f"[压制效果] per-pixel std: raw={raw_std_mean:.2f}mm -> 减全局均值后={resid_std_mean:.2f}mm "
          f"(-{100*(1-resid_std_mean/max(raw_std_mean,1e-9)):.1f}%)")
    # 相关系数：所有像素与全局信号的同步性
    corrs = [float(np.corrcoef(arr[:, i], global_mean)[0, 1]) for i in range(arr.shape[1])]
    corrs = np.array(corrs)
    print(f"[同步性] 像素-全局均值相关系数: p50={np.percentile(corrs,50):.2f} "
          f"p90={np.percentile(corrs,90):.2f} 高相关(>0.5)像素={int((corrs>0.5).sum())}/{len(corrs)}")

    # ---- 3. 稳定像素 ----
    raw_std = arr.std(axis=0)
    resid_std = resid.std(axis=0)
    order = np.argsort(resid_std)
    stable = []
    for i in order:
        stable.append({
            "pixel": int(i), "r": int(i // REG), "c": int(i % REG),
            "raw_std_mm": round(float(raw_std[i]), 2),
            "resid_std_mm": round(float(resid_std[i]), 2),
            "mean_mm": round(float(arr[:, i].mean()), 2),
            "ptp_mm": round(float(np.ptp(arr[:, i])), 2),
        })
    out = DIAG / "stable_pixels.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stable[0].keys()))
        w.writeheader()
        w.writerows(stable)
    print(f"[稳定像素] 最稳 10 个（resid_std 最小）:")
    for s in stable[:10]:
        print(f"  px{s['pixel']:3d} (r{s['r']},c{s['c']}) raw_std={s['raw_std_mm']}mm "
              f"resid_std={s['resid_std_mm']}mm ptp={s['ptp_mm']}mm")
    print(f"  resid_std 分布: p10={np.percentile(resid_std,10):.2f} p50={np.percentile(resid_std,50):.2f} "
          f"p90={np.percentile(resid_std,90):.2f} max={resid_std.max():.2f} mm")
    print(f"  <1.0mm 的稳定像素数: {int((resid_std < 1.0).sum())}/{len(resid_std)}")
    print(f"saved {out}")

    # ---- 4. 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t = np.arange(n) * dt
        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        ax = axes[0, 0]
        ax.plot(t, sig, "-o", ms=2, lw=0.8)
        # 拟合主频正弦
        A = np.stack([np.cos(2 * np.pi * f_peak * t), np.sin(2 * np.pi * f_peak * t)], axis=1)
        coef, *_ = np.linalg.lstsq(A, sig, rcond=None)
        fit = A @ coef
        ax.plot(t, fit, "r--", lw=1.2, label=f"fit {f_peak:.2f}Hz")
        ax.set_title("global mean depth (wave) + fundamental fit")
        ax.set_xlabel("t (s)"); ax.set_ylabel("offset (mm)"); ax.legend(); ax.grid(alpha=0.3)
        ax = axes[0, 1]
        ax.plot(freqs[1:], spec[1:])
        ax.set_xlim(0, min(5, freqs[-1]))
        ax.set_title(f"FFT of global wave (peak {f_peak:.2f}Hz, {energy_ratio*100:.0f}% energy)")
        ax.set_xlabel("Hz"); ax.grid(alpha=0.3)
        ax = axes[1, 0]
        im = ax.imshow(resid_std.reshape(REG, REG), cmap="jet")
        ax.set_title("per-pixel std AFTER global-offset removal (mm)")
        fig.colorbar(im, ax=ax)
        ax = axes[1, 1]
        ax.plot(np.arange(len(order)), np.sort(resid_std), "-")
        ax.set_yscale("log")
        ax.set_title("sorted per-pixel std (after offset removal)")
        ax.set_xlabel("pixel rank"); ax.set_ylabel("std (mm)"); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(DIAG / "wave_regularity_analysis.png", dpi=110)
        print("saved", DIAG / "wave_regularity_analysis.png")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

