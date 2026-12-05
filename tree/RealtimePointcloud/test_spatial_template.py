"""验证空间驻波模板校正：平坦墙多帧 -> 平均残差模板 -> 每帧减去。

验证：前一半帧建模板，后一半帧做校正，比较残差 std/pp 是否降到噪声级。
输出：temp/research_data/spatial_wave/template_correction.png + 报告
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


def fit_plane_residual(depth):
    """返回 (valid_mask, residual)。"""
    d = depth.astype(np.float32)
    m = (d > 0) & (d >= 170) & (d <= 20000)
    if int(m.sum()) < 1000:
        return m, np.zeros_like(d)
    H, W = d.shape
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    A = np.stack([uu[m], vv[m], np.ones(int(m.sum()))], axis=1)
    coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    resid = np.where(m, d - (coef[0] * uu + coef[1] * vv + coef[2]), 0.0)
    return m, resid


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
    # 模板：前半帧平均残差（平坦墙）
    res_list = []
    m_ref = None
    for d in frames[:half]:
        m, r = fit_plane_residual(d)
        res_list.append(r)
        if m_ref is None:
            m_ref = m
    template = np.mean(np.stack(res_list), axis=0)
    print(f"template: std={template[m_ref].std():.2f}mm ptp={np.ptp(template[m_ref]):.2f}mm")

    # 校正后帧：后半帧
    raw_stds, cor_stds, raw_ptps, cor_ptps = [], [], [], []
    corr_frames = []
    for d in frames[half:]:
        m, r = fit_plane_residual(d)
        r_corr = r - template
        raw_stds.append(float(r[m].std()))
        cor_stds.append(float(r_corr[m].std()))
        raw_ptps.append(float(np.ptp(r[m])))
        cor_ptps.append(float(np.ptp(r_corr[m])))
        corr_frames.append(r_corr)
    raw_std = float(np.mean(raw_stds)); cor_std = float(np.mean(cor_stds))
    raw_ptp = float(np.mean(raw_ptps)); cor_ptp = float(np.mean(cor_ptps))
    print(f"before correction: std={raw_std:.2f}mm ptp={raw_ptp:.2f}mm")
    print(f"after  correction: std={cor_std:.2f}mm ptp={cor_ptp:.2f}mm")
    print(f"reduction: std {100*(1-cor_std/max(raw_std,1e-9)):.1f}%  ptp {100*(1-cor_ptp/max(raw_ptp,1e-9)):.1f}%")

    # 时间稳定性（校正后）
    if len(corr_frames) > 2:
        a = corr_frames[0][m]
        b = corr_frames[-1][m]
        if a.std() > 1e-9 and b.std() > 1e-9:
            print(f"corrected frame-to-frame corr={np.corrcoef(a, b)[0,1]:.3f}")

    report = [
        f"template std={template[m_ref].std():.2f}mm ptp={np.ptp(template[m_ref]):.2f}mm",
        f"before: std={raw_std:.2f}mm ptp={raw_ptp:.2f}mm",
        f"after : std={cor_std:.2f}mm ptp={cor_ptp:.2f}mm",
        f"reduction: std={100*(1-cor_std/max(raw_std,1e-9)):.1f}% ptp={100*(1-cor_ptp/max(raw_ptp,1e-9)):.1f}%",
    ]
    (OUT / "template_report.txt").write_text("\n".join(report), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m, r0 = fit_plane_residual(frames[half])
        rc = r0 - template
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        im = axes[0].imshow(template, cmap="jet")
        axes[0].set_title(f"template (std {template[m_ref].std():.1f}mm)")
        fig.colorbar(im, ax=axes[0])
        vmax = max(np.abs(r0[m]).max(), 1e-9)
        im = axes[1].imshow(r0, cmap="jet", vmin=-vmax, vmax=vmax)
        axes[1].set_title(f"before (std {np.std(r0[m]):.1f}mm)")
        fig.colorbar(im, ax=axes[1])
        im = axes[2].imshow(rc, cmap="jet", vmin=-vmax, vmax=vmax)
        axes[2].set_title(f"after template correction (std {np.std(rc[m]):.1f}mm)")
        fig.colorbar(im, ax=axes[2])
        fig.tight_layout()
        fig.savefig(OUT / "template_correction.png", dpi=110)
        print(f"saved {OUT / 'template_correction.png'}")
    except Exception as exc:
        print("plot failed:", repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
