"""离线测试贝叶斯滤波（卡尔曼）对深度晃动/噪声的压制效果。

读 5 秒 20x20 深度 CSV，比较：
- 原始 / EMA(alpha=0.5) / 滑窗平均 / 一阶卡尔曼（随机游走） / 二阶卡尔曼（常速度）
指标：单像素 std、帧间跳变 std、阶跃响应延迟（达到 90% 的帧数）。
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "temp" / "research_data" / "depth_diag" / "depth_20x20_5s.csv"


def load():
    rows = []
    with CSV.open("r", encoding="utf-8") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            rows.append([float(x) for x in row[3:403]])
    return np.array(rows, dtype=np.float64)


def ema(arr, alpha):
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def moving_avg(arr, win):
    cs = np.cumsum(np.vstack([np.zeros((1, arr.shape[1])), arr]), axis=0)
    sm = (cs[win:] - cs[:-win]) / win
    return sm


def kalman1(arr, q, r, p0=100.0):
    """一阶卡尔曼（随机游走模型），向量化全像素。"""
    n, m = arr.shape
    x = arr[0].copy()
    P = np.full(m, p0)
    out = np.empty_like(arr)
    out[0] = x
    for i in range(1, n):
        P = P + q
        K = P / (P + r)
        x = x + K * (arr[i] - x)
        P = (1 - K) * P
        out[i] = x
    return out


def kalman2(arr, q_pos, q_vel, r, p0=100.0):
    """二阶卡尔曼（常速度模型），向量化全像素。"""
    n, m = arr.shape
    x = arr[0].copy()
    v = np.zeros(m)
    P00 = np.full(m, p0)
    P01 = np.zeros(m)
    P11 = np.full(m, 1.0)
    out = np.empty_like(arr)
    out[0] = x
    for i in range(1, n):
        # 预测
        x_pred = x + v
        P00p = P00 + 2 * P01 + P11 + q_pos
        P01p = P01 + P11
        P11p = P11 + q_vel
        S = P00p + r
        K0 = P00p / S
        K1 = P01p / S
        innov = arr[i] - x_pred
        x = x_pred + K0 * innov
        v = v + K1 * innov
        # 更新
        P00 = (1 - K0) * P00p
        P01 = (1 - K0) * P01p
        P11 = P11p - K1 * P01p
        out[i] = x
    return out


def step_latency(filt_first_frame_value, step_size=50.0, n=30):
    """用滤波参数模拟阶跃响应：返回达到 90% 的帧数。"""
    raise NotImplementedError


def metrics(orig, filt, label):
    std = float(filt.std(axis=0).mean())
    dff = float(np.diff(filt, axis=0).std())
    print(f"{label:26s} per-pixel std={std:.3f}mm  frame-delta std={dff:.3f}mm  "
          f"(orig std={orig.std(axis=0).mean():.3f})")


def main() -> int:
    arr = load()
    print(f"data: {arr.shape[0]} frames x {arr.shape[1]} px")
    raw_std = float(arr.std(axis=0).mean())
    print(f"raw per-pixel std={raw_std:.3f}mm frame-delta std={np.diff(arr,axis=0).std():.3f}mm")

    metrics(arr, arr, "raw")
    metrics(arr, ema(arr, 0.5), "ema a=0.5")
    metrics(arr, ema(arr, 0.3), "ema a=0.3")
    metrics(arr, moving_avg(arr, 5), "moving avg 5")

    print("\n--- 一阶卡尔曼（随机游走）q=过程噪声方差, r=观测噪声方差 ---")
    for q, r in ((0.01, 2.25), (0.05, 2.25), (0.1, 2.25), (0.02, 1.0), (0.005, 2.25)):
        metrics(arr, kalman1(arr, q, r), f"kf1 q={q} r={r}")

    print("\n--- 二阶卡尔曼（常速度） ---")
    for qp, qv, r in ((0.05, 0.001, 2.25), (0.1, 0.002, 2.25), (0.2, 0.01, 2.25)):
        metrics(arr, kalman2(arr, qp, qv, r), f"kf2 qp={qp} qv={qv} r={r}")

    # 延迟评估：对第一帧信号加 50mm 阶跃，看响应 90% 的帧数（用实测第一列像素轨迹）
    print("\n--- 阶跃响应延迟（模拟 +50mm，90% 用时） ---")
    trace = arr[:, 0].copy()
    for label, filt_fn in (
        ("ema 0.5", lambda a: ema(a[:, None], 0.5)[:, 0]),
        ("ema 0.3", lambda a: ema(a[:, None], 0.3)[:, 0]),
        ("kf1 q=0.05", lambda a: kalman1(a[:, None], 0.05, 2.25)[:, 0]),
        ("kf1 q=0.01", lambda a: kalman1(a[:, None], 0.01, 2.25)[:, 0]),
        ("kf2 qp=0.05", lambda a: kalman2(a[:, None], 0.05, 0.001, 2.25)[:, 0]),
    ):
        sig = trace.copy()
        sig[20:] += 50.0
        f = filt_fn(sig)
        base = np.median(f[:15])
        target = base + 50.0
        reached = None
        for i in range(15, len(f)):
            if abs(f[i] - target) <= 5.0:  # 90%
                reached = i - 20
                break
        print(f"{label:14s} 90% reach in {reached} frames (~{(reached or 0)*33.4:.0f}ms)" if reached is not None
              else f"{label:14s} not reached")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
