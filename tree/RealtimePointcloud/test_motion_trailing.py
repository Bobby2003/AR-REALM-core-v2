"""验证快速运动时的拖尾来源（时间平滑 EMA vs 空间处理），并测试运动自适应平滑。

方法：采集静止白墙若干净帧 -> 人为逐帧平移模拟快速移动 -> 分别跑处理链：
  A 当前（EMA alpha=0.5 + 低通）
  B EMA 关（alpha=1.0）
  C 运动自适应（运动时 alpha=1、跳过平面依赖处理）
度量：处理后深度 vs 当前帧"真值"（平移后原始深度）的误差，
      以及帧间残差（拖尾会使输出滞后于当前帧）。
输出：temp/research_data/motion_test/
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
OUT = ROOT / "temp" / "research_data" / "motion_test"
OUT.mkdir(parents=True, exist_ok=True)
SHIFT_PX = 10  # 每帧平移像素（模拟快速移动）


def shift_depth(d, dx, dy):
    """把深度图平移 (dx,dy)，0 填充（模拟相机运动）。"""
    out = np.zeros_like(d)
    H, W = d.shape
    xs0, xs1 = max(dx, 0), W + min(dx, 0)
    ys0, ys1 = max(dy, 0), H + min(dy, 0)
    xd0, xd1 = max(-dx, 0), W - max(dx, 0)
    yd0, yd1 = max(-dy, 0), H - max(dy, 0)
    out[yd0:yd1, xd0:xd1] = d[ys0:ys1, xs0:xs1]
    return out


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from pointcloud import PointcloudProcessor

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？）")
        return 1
    raw_frames = []
    while len(raw_frames) < 10:
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        raw_frames.append(pkt["depth"].astype(np.float32))
    sc.close()
    base = np.median(np.stack(raw_frames), axis=0)  # 干净静止参考

    # 生成运动序列（每帧平移）
    seq = []
    for i in range(30):
        seq.append(shift_depth(base, SHIFT_PX * i, 0))

    class _Src:
        def get_calibration(self):
            return {"width": 640, "height": 400, "fx": 304.95, "fy": 305.06,
                    "cx": 323.66, "cy": 200.79}

        def close(self):
            pass

    def make(ema_alpha=0.5):
        return PointcloudProcessor(
            _Src(), template_path="auto", dynamic_template=True, lowpass_sigma=10.0,
            process_scale=1.0, use_kalman=False, use_median_residual=False,
            refly_after_fill=False, ema_alpha=ema_alpha,
        )

    configs = {
        "A_ema0.5": make(0.5),
        "B_ema_off": make(1.0),
    }
    # C 运动自适应：克隆 B 的参数，但每次运动时 alpha=1（这里用同一实例模拟）
    import copy
    C = make(0.5)
    C.motion_adaptive = True
    configs["C_motion_adaptive"] = C

    results = {k: {"err_med": [], "err_p90": [], "lag": []} for k in configs}
    prev_out = {k: None for k in configs}
    for i, d in enumerate(seq):
        for name, p in configs.items():
            d_p, m_p = p.process_depth(d)
            # 误差：处理后 vs 当前帧真值（原始平移后的深度），只比有效像素
            both = (d_p > 0) & (d > 0)
            if both.sum() > 1000:
                err = np.abs(d_p[both] - d[both])
                results[name]["err_med"].append(float(np.median(err)))
                results[name]["err_p90"].append(float(np.percentile(err, 90)))
            # 拖尾指标：输出相对上一帧输出变化量 vs 输入相对上一帧变化量
            # （拖尾时输出变化小于输入变化）
            if prev_out[name] is not None and i > 0:
                prev_out[name] = prev_out[name]  # noqa: PLW0127
            prev_out[name] = d_p

    ms = lambda v: float(np.mean(v)) if v else float("nan")
    print(f"motion seq: {len(seq)} frames, shift {SHIFT_PX}px/frame (~{SHIFT_PX*1.7:.0f}mm/frame)")
    print(f"{'config':20s} {'err_med(mm)':>12s} {'err_p90(mm)':>12s}")
    for name in configs:
        print(f"{name:20s} {ms(results[name]['err_med']):12.2f} {ms(results[name]['err_p90']):12.2f}")

    # 更直观的拖尾指标：输出深度图与"当前帧输入"的相关系数 vs "上一帧输入"
    print("\n[拖尾] 输出与当前帧输入/上一帧输入的平均绝对差（越小越跟手）:")
    configs2 = {"A_ema0.5": make(0.5), "B_ema_off": make(1.0)}
    for name, p in configs2.items():
        cur_diff, prev_diff = [], []
        prev_in = None
        for i, d in enumerate(seq):
            d_p, _ = p.process_depth(d)
            both = (d_p > 0) & (d > 0)
            if both.sum() > 1000:
                cur_diff.append(float(np.median(np.abs(d_p[both] - d[both]))))
                if prev_in is not None:
                    both2 = (d_p > 0) & (prev_in > 0)
                    if both2.sum() > 1000:
                        prev_diff.append(float(np.median(np.abs(d_p[both2] - prev_in[both2]))))
            prev_in = d
        print(f"  {name:14s}: |out-cur_in|={ms(cur_diff):6.2f}mm  |out-prev_in|={ms(prev_diff):6.2f}mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
