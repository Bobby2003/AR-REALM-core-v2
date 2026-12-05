"""真机诊断：采集 5 秒，记录图像中心 20x20 区域的 400 个像素深度，输出 CSV + 波动分析。

用法：python tree\\RealtimePointcloud\\diagnose_depth_burst.py
输出（temp/research_data/depth_diag/）：
  depth_20x20_5s.csv     宽格式：每帧一行，400 列深度（mm）
  depth_20x20_stats.csv  每像素统计：mean/std/ptp/min/max
  depth_wave_analysis.png 区域均值时间序列 + 示例像素曲线 + 波动热图
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ALL"))
sys.path.insert(0, str(ROOT / "tree" / "RealtimePointcloud"))

OUT = ROOT / "temp" / "research_data" / "depth_diag"
OUT.mkdir(parents=True, exist_ok=True)
SECONDS = 5.0
REGION = 20  # 20x20


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    # 选图像中心 20x20 区域
    cx, cy = int(round(323.66)), int(round(200.79))
    u0 = max(0, min(640 - REGION, cx - REGION // 2))
    v0 = max(0, min(400 - REGION, cy - REGION // 2))
    print(f"region: u=[{u0},{u0+REGION}) v=[{v0},{v0+REGION}) center=({cx},{cy})")
    frames = []  # (frame_index, frame_id, timestamp_us, depth_flat[400])
    t0 = time.time()
    while time.time() - t0 < SECONDS:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        d = pkt["depth"][v0:v0 + REGION, u0:u0 + REGION].astype(np.int32).reshape(-1)
        frames.append((len(frames), int(pkt["frame_id"]), int(pkt["timestamp"]), d))
    sc.close()
    n = len(frames)
    print(f"captured {n} frames in {SECONDS}s ({n/SECONDS:.1f} fps)")

    # 宽格式 CSV
    wide = OUT / "depth_20x20_5s.csv"
    with wide.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_index", "frame_id", "timestamp_us"] +
                   [f"d_r{i//REGION:02d}_c{i%REGION:02d}" for i in range(REGION * REGION)])
        for (fi, fid, ts, dv) in frames:
            w.writerow([fi, fid, ts] + [int(x) for x in dv])
    print("saved", wide)

    arr = np.stack([dv for (_, _, _, dv) in frames]).astype(np.float64)  # (N, 400)
    valid = arr > 0
    mean_ts = np.array([np.mean(dv[dv > 0]) if np.any(dv > 0) else np.nan for dv in arr])

    # 每像素统计
    stats = OUT / "depth_20x20_stats.csv"
    with stats.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pixel", "r", "c", "mean_mm", "std_mm", "ptp_mm", "min_mm", "max_mm", "valid_ratio"])
        for i in range(REGION * REGION):
            col = arr[:, i]
            v = col[col > 0]
            w.writerow([i, i // REGION, i % REGION,
                        round(float(v.mean()), 2) if len(v) else "",
                        round(float(v.std()), 2) if len(v) else "",
                        round(float(v.max() - v.min()), 2) if len(v) else "",
                        int(v.min()) if len(v) else "",
                        int(v.max()) if len(v) else "",
                        round(float(len(v) / len(col)), 3)])
    print("saved", stats)

    # 文字分析
    txt = OUT / "depth_wave_report.txt"
    lines = []
    lines.append(f"captured_frames={n}  seconds={SECONDS}  fps={n/SECONDS:.1f}")
    lines.append(f"region u={u0}..{u0+REGION} v={v0}..{v0+REGION}")
    lines.append(f"region_mean_depth: mean={np.nanmean(mean_ts):.1f}mm "
                 f"std={np.nanstd(mean_ts):.2f}mm ptp={np.nanmax(mean_ts)-np.nanmin(mean_ts):.1f}mm")
    # 整帧均值差分（波浪跳动幅度）
    dm = np.diff(mean_ts)
    dm = dm[np.isfinite(dm)]
    lines.append(f"frame-to-frame mean delta: p50={np.percentile(np.abs(dm),50):.2f}mm "
                 f"p90={np.percentile(np.abs(dm),90):.2f}mm max={np.max(np.abs(dm)):.2f}mm")
    # 每像素 std 分布
    stds = arr.std(axis=0)
    stds = stds[np.isfinite(stds)]
    lines.append(f"per-pixel std: p50={np.percentile(stds,50):.2f}mm p90={np.percentile(stds,90):.2f}mm "
                 f"max={np.max(stds):.2f}mm")
    # 周期性（区域均值 FFT，找主频）
    try:
        x = mean_ts - np.nanmean(mean_ts)
        x = np.nan_to_num(x)
        spec = np.abs(np.fft.rfft(x))
        if len(spec) > 2:
            freqs = np.fft.rfftfreq(len(x), d=1.0 / max(n / SECONDS, 1e-6))
            peak_i = int(np.argmax(spec[1:]) + 1)
            lines.append(f"dominant_freq={freqs[peak_i]:.2f}Hz (period={1.0/max(freqs[peak_i],1e-6):.2f}s)")
    except Exception:
        pass
    lines.append("")
    lines.append("region_mean_depth time series (mm, one line per frame):")
    lines.extend([f"{v:.2f}" for v in mean_ts])
    txt.write_text("\n".join(lines), encoding="utf-8")
    print("saved", txt)

    # 图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        ax = axes[0, 0]
        ax.plot(np.arange(n), mean_ts, "-o", ms=2, lw=1)
        ax.set_title("region mean depth over time (wave check)")
        ax.set_xlabel("frame"); ax.set_ylabel("depth (mm)"); ax.grid(alpha=0.3)
        ax = axes[0, 1]
        for i in (0, 100, 200, 300, 399):
            ax.plot(np.arange(n), arr[:, i], lw=0.8, label=f"px{i}")
        ax.set_title("sample pixel depth over time")
        ax.legend(fontsize=7); ax.set_xlabel("frame"); ax.set_ylabel("depth (mm)"); ax.grid(alpha=0.3)
        ax = axes[1, 0]
        im = ax.imshow(stds.reshape(REGION, REGION), cmap="jet")
        ax.set_title("per-pixel std (mm) over 5s")
        fig.colorbar(im, ax=ax)
        ax = axes[1, 1]
        ax.hist(stds, bins=40)
        ax.set_title("per-pixel std distribution (mm)")
        ax.set_xlabel("std (mm)"); ax.set_ylabel("pixels"); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "depth_wave_analysis.png", dpi=110)
        print("saved", OUT / "depth_wave_analysis.png")
    except Exception as exc:
        print("plot failed:", repr(exc))
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

