"""运行时验证：相机采集 30 帧，对比"开/关空间驻波模板"的残差与耗时。

用法：python tree\\RealtimePointcloud\\validate_template_runtime.py
输出：temp/research_data/spatial_wave/runtime_validate.png + report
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
N_FRAMES = 30


def plane_std(depth):
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    if int(m.sum()) < 1000:
        return np.nan, np.nan
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    r = d[m] - (coef[0] * uu[m] + coef[1] * vv[m] + coef[2])
    return float(r.std()), float(np.ptp(r))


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

    proc_on = PointcloudProcessor(_Src(), template_path="auto", process_scale=1.0)
    proc_off = PointcloudProcessor(_Src(), template_path=None, process_scale=1.0)
    print("template loaded:", proc_on._wave_template is not None)

    res_std = {"on": [], "off": []}
    res_ptp = {"on": [], "off": []}
    tms = {"on": [], "off": []}
    last = {}
    for d in frames:
        t0 = time.perf_counter()
        d_on, _ = proc_on.process_depth(d)
        tms["on"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        d_off, _ = proc_off.process_depth(d)
        tms["off"].append((time.perf_counter() - t0) * 1000)
        s_on, p_on = plane_std(d_on)
        s_off, p_off = plane_std(d_off)
        if np.isfinite(s_on):
            res_std["on"].append(s_on); res_ptp["on"].append(p_on)
        if np.isfinite(s_off):
            res_std["off"].append(s_off); res_ptp["off"].append(p_off)
        last["on"], last["off"] = d_on, d_off

    ms = lambda v: float(np.mean(v)) if v else 0.0
    print(f"without template: std={ms(res_std['off']):.2f}mm ptp={ms(res_ptp['off']):.2f}mm  "
          f"depth_cost={ms(tms['off']):.1f}ms")
    print(f"with template   : std={ms(res_std['on']):.2f}mm ptp={ms(res_ptp['on']):.2f}mm  "
          f"depth_cost={ms(tms['on']):.1f}ms")
    red = 100 * (1 - ms(res_std['on']) / max(ms(res_std['off']), 1e-9))
    print(f"wave reduction (std): {red:.1f}%")

    report = [
        f"without: std={ms(res_std['off']):.2f}mm ptp={ms(res_ptp['off']):.2f}mm cost={ms(tms['off']):.1f}ms",
        f"with   : std={ms(res_std['on']):.2f}mm ptp={ms(res_ptp['on']):.2f}mm cost={ms(tms['on']):.1f}ms",
        f"std reduction={red:.1f}%",
        f"template loaded={proc_on._wave_template is not None}",
    ]
    (OUT / "runtime_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, key, title in (
            (axes[0], "off", f"no template (std {ms(res_std['off']):.1f}mm)"),
            (axes[1], "on", f"with template (std {ms(res_std['on']):.1f}mm)"),
        ):
            im = ax.imshow(last[key], cmap="viridis")
            ax.set_title(title); fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(OUT / "runtime_validate.png", dpi=110)
        print(f"saved {OUT / 'runtime_validate.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

