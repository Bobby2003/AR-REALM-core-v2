"""验证动态模板 + template-fast（停掉 KF/中值/复检）的效果与帧率。

相机白墙场景采集 60 帧，对比：
  A 无模板（KF+中值+复检全开）
  B 静态模板（不做动态更新；KF 等仍开）
  C 动态模板 + template-fast（KF/中值/复检关）
指标：去平面残差 std/pp、每帧深度链耗时。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ALL"))
sys.path.insert(0, str(ROOT / "tree" / "RealtimePointcloud"))
OUT = ROOT / "temp" / "research_data" / "spatial_wave"
OUT.mkdir(parents=True, exist_ok=True)
N_FRAMES = 60


def plane_std(depth):
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if int(m.sum()) < 1000:
        return None
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    r = d[m] - (coef[0] * uu[m] + coef[1] * vv[m] + coef[2])
    return {"std": float(r.std()), "ptp": float(np.ptp(r)), "n": int(m.sum())}


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from pointcloud import PointcloudProcessor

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

    class _Src:
        def get_calibration(self):
            return {"width": 640, "height": 400, "fx": 304.95, "fy": 305.06, "cx": 323.66, "cy": 200.79}

        def close(self):
            pass

    procs = {
        "A_no_template": PointcloudProcessor(_Src(), template_path=None, process_scale=1.0),
        "B_static": PointcloudProcessor(
            _Src(), template_path="auto", dynamic_template=False, process_scale=1.0
        ),
        "C_dynamic_fast": PointcloudProcessor(
            _Src(), template_path="auto", dynamic_template=True, process_scale=1.0,
            use_kalman=False, use_median_residual=False, refly_after_fill=False,
        ),
        "D_dyn_lowpass": PointcloudProcessor(
            _Src(), template_path="auto", dynamic_template=True, process_scale=1.0,
            lowpass_sigma=10.0,
            use_kalman=False, use_median_residual=False, refly_after_fill=False,
        ),
    }
    for k, p in procs.items():
        print(f"{k}: template={'yes' if p._wave_template is not None else 'no'} "
              f"dynamic={p.dynamic_template} kf={p.use_kalman} median={p.use_median_residual}")

    stats = {k: {"std": [], "ptp": [], "ms": []} for k in procs}
    last = {}
    for d in frames:
        for k, p in procs.items():
            t0 = time.perf_counter()
            d_out, _ = p.process_depth(d)
            stats[k]["ms"].append((time.perf_counter() - t0) * 1000)
            s = plane_std(d_out)
            if s is not None:
                stats[k]["std"].append(s["std"])
                stats[k]["ptp"].append(s["ptp"])
                last[k] = d_out

    ms = lambda v: float(np.mean(v)) if v else 0.0
    report = []
    for k in procs:
        report.append(
            f"{k:16s} std={ms(stats[k]['std']):.2f}mm ptp={ms(stats[k]['ptp']):.2f}mm "
            f"depth_ms={ms(stats[k]['ms']):.1f}"
        )
    print("\n".join(report))
    (OUT / "dynamic_template_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 5, figsize=(26, 5))
        for ax, k in zip(axes[:4], ("A_no_template", "B_static", "C_dynamic_fast", "D_dyn_lowpass")):
            im = ax.imshow(last[k], cmap="viridis")
            ax.set_title(f"{k}\nstd {ms(stats[k]['std']):.1f}mm, {ms(stats[k]['ms']):.1f}ms")
            fig.colorbar(im, ax=ax)
        axes[4].bar(range(len(procs)), [ms(stats[k]["ms"]) for k in procs])
        axes[4].set_xticks(range(len(procs)))
        axes[4].set_xticklabels(["no tpl", "static", "dyn+fast", "dyn+lp"], rotation=20)
        axes[4].set_title("depth chain ms/frame")
        axes[4].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "dynamic_template_validate.png", dpi=110)
        print(f"saved {OUT / 'dynamic_template_validate.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

