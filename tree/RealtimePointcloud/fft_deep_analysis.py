"""对 5 秒 20x20 深度 CSV 做深入频谱/规律分析（傅里叶 + PCA + 相位平均）。

回答：主频波动有没有规律、能否从算法上压制。
输出：报告文字 + fft_deep_analysis.png
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "temp" / "research_data" / "depth_diag"
CSV = DIAG / "depth_20x20_5s.csv"
REG = 20


def load():
    rows = []
    with CSV.open("r", encoding="utf-8") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            rows.append([float(x) for x in row[3:403]])
    return np.array(rows, dtype=np.float64)


def report(lines, s):
    print(s)
    lines.append(s)


def main() -> int:
    arr = load()
    n, m = arr.shape
    dt = 5.0 / (n - 1) if n > 1 else 1 / 30.0
    fps = 1.0 / dt
    lines = []
    report(lines, f"frames={n} px={m} fps={fps:.1f}")

    # ---------- 1. 区域均值频谱（细峰）----------
    sig = arr.mean(axis=1)
    sig = sig - sig.mean()
    freqs = np.fft.rfftfreq(n, d=dt)
    spec = np.abs(np.fft.rfft(sig))
    spec[0] = 0.0
    top = np.argsort(spec)[::-1][:12]
    report(lines, "\n[1] region-mean spectrum top peaks (Hz, rel-power):")
    for i in top:
        report(lines, f"   f={freqs[i]:6.3f}Hz  amp={spec[i]:8.2f}  rel={spec[i]**2/np.sum(spec**2)*100:5.1f}%")
    # 频段能量占比
    def band(f0, f1):
        msk = (freqs >= f0) & (freqs < f1)
        return float(np.sum(spec[msk] ** 2) / max(np.sum(spec ** 2), 1e-12) * 100)
    report(lines, f"[1b] band energy: 0-0.5Hz={band(0,0.5):.1f}%  0.5-2Hz={band(0.5,2):.1f}%  "
                    f"2-5Hz={band(2,5):.1f}%  5-15Hz={band(5,15):.1f}%")

    # ---------- 2. 每个像素的主频/一致性 ----------
    pf = np.empty(m)
    pamp = np.empty(m)
    for i in range(m):
        x = arr[:, i] - arr[:, i].mean()
        sp = np.abs(np.fft.rfft(x))
        sp[0] = 0.0
        pf[i] = freqs[int(np.argmax(sp))]
        pamp[i] = np.max(sp)
    uniq, cnt = np.unique(np.round(pf, 3), return_counts=True)
    order = np.argsort(cnt)[::-1]
    report(lines, "\n[2] per-pixel dominant frequency (top 6 bins):")
    for j in order[:6]:
        report(lines, f"   f={uniq[j]:6.3f}Hz  pixels={int(cnt[j])}/{m} ({100*cnt[j]/m:.1f}%)")
    # 主频一致性：圆形均值（相位）
    ang = 2 * np.pi * pf / fps
    R = np.abs(np.mean(np.exp(1j * ang)))
    report(lines, f"[2b] dominant-freq concentration R={R:.2f} (1=完全一致, 0=分散)")

    # ---------- 3. 线性趋势（热漂移）----------
    t = np.arange(n) * dt
    # 用有效像素均值拟合趋势（剔除整帧无效/异常帧，避免把 0 值当深度）
    frame_mean = np.array([d[d > 0].mean() if np.any(d > 0) else np.nan for d in arr])
    ok = np.isfinite(frame_mean) & (frame_mean > 100)
    coef = np.polyfit(t[ok], frame_mean[ok], 1) if int(ok.sum()) > 2 else np.array([0.0, 0.0])
    report(lines, f"\n[3] linear drift slope={coef[0]:.4f} mm/s "
                    f"(total {coef[0]*t[-1]:.2f} mm over 5s, valid_frames={int(ok.sum())}/{n})")

    # ---------- 4. PCA 共模分析 ----------
    X = arr - arr.mean(axis=0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var_ratio = (S ** 2) / np.sum(S ** 2)
    report(lines, f"\n[4] PCA variance ratios: pc1={var_ratio[0]*100:.1f}% "
                    f"pc2={var_ratio[1]*100:.1f}% pc3={var_ratio[2]*100:.1f}%")
    # 用第一主成分重建共模并减去（压制实验）
    pc1 = np.outer(U[:, 0] * S[0], Vt[0])
    resid = arr - pc1
    raw_std = arr.std(axis=0).mean()
    pc_std = resid.std(axis=0).mean()
    report(lines, f"[4b] remove PC1: per-pixel std {raw_std:.3f} -> {pc_std:.3f}mm "
                    f"(-{100*(1-pc_std/raw_std):.1f}%)")
    # 第一主成分时间序列的频谱（找共模周期）
    pc1_sig = U[:, 0] * S[0]
    sp1 = np.abs(np.fft.rfft(pc1_sig - pc1_sig.mean()))
    sp1[0] = 0.0
    report(lines, f"[4c] PC1 dominant f={freqs[int(np.argmax(sp1))]:.3f}Hz")

    # ---------- 5. 相位平均（2.24s 周期叠加）----------
    f0 = 0.447
    period_frames = 1.0 / (f0 * dt)
    nbins = 24
    phase = (np.arange(n) * dt * f0) % 1.0
    binidx = np.minimum((phase * nbins).astype(int), nbins - 1)
    sig_norm = (sig - sig.mean()) / (sig.std() + 1e-9)
    prof = np.zeros(nbins)
    for b in range(nbins):
        msk = binidx == b
        prof[b] = sig_norm[msk].mean() if msk.any() else 0.0
    report(lines, f"\n[5] phase-folded profile (period {1/f0:.2f}s, {nbins} bins, normalized):")
    report(lines, "   " + " ".join(f"{v:+.2f}" for v in prof))
    report(lines, f"   profile ptp={prof.max()-prof.min():.2f} (相对幅度, 1=一个 sigma)")

    # ---------- 图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        ax = axes[0, 0]
        msk = freqs <= 15
        ax.plot(freqs[msk], spec[msk])
        for i in top[:5]:
            if freqs[i] <= 15:
                ax.axvline(freqs[i], color="r", ls=":", lw=0.8)
        ax.set_title("region-mean spectrum (0-15Hz)")
        ax.set_xlabel("Hz"); ax.set_ylabel("amp"); ax.grid(alpha=0.3)
        ax = axes[0, 1]
        ax.bar(uniq[:12], cnt[:12])
        ax.set_title("per-pixel dominant frequency histogram")
        ax.set_xlabel("Hz"); ax.set_ylabel("pixels"); ax.grid(alpha=0.3)
        ax = axes[0, 2]
        ax.plot(t, arr.mean(axis=1), label="mean depth")
        ax.plot(t, np.polyval(coef, t), "r--", label=f"linear {coef[0]*1000:.2f}mm/s")
        ax.set_title("region mean depth + linear drift")
        ax.set_xlabel("t(s)"); ax.legend(); ax.grid(alpha=0.3)
        ax = axes[1, 0]
        ax.bar(np.arange(1, 6), var_ratio[:5] * 100)
        ax.set_title("PCA explained variance (%)")
        ax.set_xlabel("PC"); ax.grid(alpha=0.3)
        ax = axes[1, 1]
        ax.plot(t, pc1_sig, lw=0.8)
        ax.set_title("PC1 (common-mode wave) over time")
        ax.set_xlabel("t(s)"); ax.grid(alpha=0.3)
        ax = axes[1, 2]
        ax.plot(np.arange(nbins) / nbins * (1 / f0), prof, "-o")
        ax.set_title(f"phase-folded wave (period {1/f0:.2f}s)")
        ax.set_xlabel("t in period (s)"); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(DIAG / "fft_deep_analysis.png", dpi=110)
        report(lines, f"\nsaved {DIAG / 'fft_deep_analysis.png'}")
    except Exception as exc:
        report(lines, f"\nplot failed: {exc!r}")

    (DIAG / "fft_deep_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nreport saved: {DIAG / 'fft_deep_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


