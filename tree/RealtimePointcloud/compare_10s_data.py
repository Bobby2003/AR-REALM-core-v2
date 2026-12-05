"""各跑 10 秒采集，量化对比 RAW（完全未处理） vs PROCESSED（模板+低通+fast）。

指标（10 秒内逐帧统计后取平均）：
- 有效点数（点云规模）
- 去平面残差 std / ptp（表面平整度，越小越好）
- 深度边缘飞点比例（深度图 3x3 内深度差 >50mm 的像素占比，越小越好）
- 区域均值帧间波动（时间稳定性）
- 帧率 / 每帧处理耗时
输出：temp/research_data/compare_10s/{report.txt, compare_10s.png}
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
sys.path.insert(0, str(ROOT / "tree" / "RealtimePointcloud"))
OUT = ROOT / "temp" / "research_data" / "compare_10s"
OUT.mkdir(parents=True, exist_ok=True)
SECONDS = 10.0


def plane_stats(depth):
    """去平面残差 std/ptp（有效区域）。"""
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if int(m.sum()) < 1000:
        return None
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    r = d[m] - (coef[0] * uu[m] + coef[1] * vv[m] + coef[2])
    return {"std": float(r.std()), "ptp": float(np.ptp(r)), "n": int(m.sum()),
            "mean": float(d[m].mean())}


def edge_fly_ratio(depth, thresh=50.0):
    """深度图 3x3 邻域深度差 > thresh 的像素比例（边缘飞点/混合像素粗指标）。"""
    d = depth.astype(np.float32)
    m = d > 0
    k = np.ones((3, 3), np.uint8)
    mx = cv2.dilate(d, k)
    mn = cv2.erode(np.where(m, d, 1e9).astype(np.float32), k)
    bad = m & ((mx - mn) > thresh) & (mn < 1e8)
    return float(bad.sum()) / max(int(m.sum()), 1)


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from pointcloud import PointcloudProcessor

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？）")
        return 1
    cal = sc.get_calibration()

    class _Src:
        def get_calibration(self):
            return cal

        def close(self):
            pass

    proc = PointcloudProcessor(
        _Src(), template_path="auto", dynamic_template=True, lowpass_sigma=10.0,
        process_scale=1.0, use_kalman=False, use_median_residual=False, refly_after_fill=False,
    )
    print("template:", proc._wave_template is not None, "| running", SECONDS, "s...", flush=True)

    rec = {"raw": {"npts": [], "std": [], "ptp": [], "fly": [], "mean": []},
           "proc": {"npts": [], "std": [], "ptp": [], "fly": [], "mean": []},
           "raw_ms": [], "proc_ms": []}
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < SECONDS:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        d = pkt["depth"].astype(np.float32)
        # RAW
        t1 = time.perf_counter()
        sel = d > 0
        if sel.sum() > 1000:
            s = plane_stats(d)
            if s:
                rec["raw"]["npts"].append(int(sel.sum()))
                rec["raw"]["std"].append(s["std"])
                rec["raw"]["ptp"].append(s["ptp"])
                rec["raw"]["mean"].append(s["mean"])
                rec["raw"]["fly"].append(edge_fly_ratio(d))
        rec["raw_ms"].append((time.perf_counter() - t1) * 1000)
        # PROCESSED
        t1 = time.perf_counter()
        d_p, m_p = proc.process_depth(d)
        rec["proc_ms"].append((time.perf_counter() - t1) * 1000)
        selp = d_p > 0
        if selp.sum() > 1000:
            s = plane_stats(d_p)
            if s:
                rec["proc"]["npts"].append(int(selp.sum()))
                rec["proc"]["std"].append(s["std"])
                rec["proc"]["ptp"].append(s["ptp"])
                rec["proc"]["mean"].append(s["mean"])
                rec["proc"]["fly"].append(edge_fly_ratio(d_p))
        n += 1
    sc.close()
    wall = time.perf_counter() - t0
    print(f"captured {n} frames in {wall:.1f}s ({n/wall:.1f} fps, RAW+PROC both)")

    ms = lambda v: float(np.mean(v)) if v else float("nan")
    report = []
    report.append(f"frames={n} seconds={wall:.1f} fps={n/wall:.1f}")
    report.append("")
    report.append(f"{'metric':22s} {'RAW':>12s} {'PROCESSED':>12s} {'change':>10s}")
    rows = [
        ("valid points", ms(rec["raw"]["npts"]), ms(rec["proc"]["npts"])),
        ("plane resid std(mm)", ms(rec["raw"]["std"]), ms(rec["proc"]["std"])),
        ("plane resid ptp(mm)", ms(rec["raw"]["ptp"]), ms(rec["proc"]["ptp"])),
        ("edge fly ratio(%)", 100 * ms(rec["raw"]["fly"]), 100 * ms(rec["proc"]["fly"])),
        ("mean depth(mm)", ms(rec["raw"]["mean"]), ms(rec["proc"]["mean"])),
    ]
    for name, a, b in rows:
        chg = (b - a) / a * 100 if a and not np.isnan(a) else float("nan")
        report.append(f"{name:22s} {a:12.2f} {b:12.2f} {chg:+9.1f}%")
    report.append("")
    report.append(f"raw frame-to-frame mean-depth std: "
                  f"{float(np.std(np.diff(rec['raw']['mean']))):.3f}mm")
    report.append(f"proc frame-to-frame mean-depth std: "
                  f"{float(np.std(np.diff(rec['proc']['mean']))):.3f}mm")
    report.append(f"raw  depth cost: {ms(rec['raw_ms']):.2f}ms/frame")
    report.append(f"proc depth cost: {ms(rec['proc_ms']):.2f}ms/frame")
    text = "\n".join(report)
    print(text)
    (OUT / "report.txt").write_text(text, encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        ax = axes[0, 0]
        ax.plot(rec["raw"]["std"], label="RAW", lw=0.8)
        ax.plot(rec["proc"]["std"], label="PROCESSED", lw=0.8)
        ax.set_title("plane residual std per frame (mm)"); ax.legend(); ax.grid(alpha=0.3)
        ax = axes[0, 1]
        ax.plot(rec["raw"]["ptp"], label="RAW", lw=0.8)
        ax.plot(rec["proc"]["ptp"], label="PROCESSED", lw=0.8)
        ax.set_title("plane residual ptp per frame (mm)"); ax.legend(); ax.grid(alpha=0.3)
        ax = axes[1, 0]
        ax.plot(np.array(rec["raw"]["fly"]) * 100, label="RAW", lw=0.8)
        ax.plot(np.array(rec["proc"]["fly"]) * 100, label="PROCESSED", lw=0.8)
        ax.set_title("edge fly ratio (%)"); ax.legend(); ax.grid(alpha=0.3)
        ax = axes[1, 1]
        ax.plot(rec["raw"]["npts"], label="RAW", lw=0.8)
        ax.plot(rec["proc"]["npts"], label="PROCESSED", lw=0.8)
        ax.set_title("valid points per frame"); ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "compare_10s.png", dpi=110)
        print(f"saved {OUT / 'compare_10s.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
