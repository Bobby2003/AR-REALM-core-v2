# -*- coding: utf-8 -*-
"""
离线分析 camera_trail.csv —— 判断“相机到底是怎么走的”。

用法：
    python tools/analyze_camera_trail.py <camera_trail_*.csv> [--out 输出目录]
                                       [--jump-trans 0.03] [--jump-rot 5.0]

输出：
    1) 控制台摘要（路径长度、时长、平均/峰值速度、max 帧间跳变、失败段）
    2) 四联诊断图 camera_trail_report.png
    3) 跳变帧清单 camera_trail_jumps.csv（若存在跳变）

判读要点：
    - 轨迹若应在房间内绕行一圈，3D 图里应沿房间内壁闭合，不应穿墙、不应原地打转；
    - 相邻帧 Δtrans 应连续平滑；出现尖峰说明位姿链有突跳；
    - Δrot 长时间贴着某个固定值（例如 ~20°）说明姿态在被反复推翻；
    - success=False 的红色段若跟随轨迹乱跳，说明丢失期间的位姿不可信。
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def quat_to_R(qw, qx, qy, qz):
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n <= 0:
        return np.eye(3)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_angle_deg(R):
    tr = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    return math.degrees(math.acos(tr))


def load_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "frame_id": int(r["frame_id"]),
                        "timestamp": float(r["timestamp"]),
                        "success": bool(int(float(r["success"]))),
                        "mode": r.get("mode", ""),
                        "score": float(r.get("score", 0.0) or 0.0),
                        "pos": np.asarray(
                            [float(r["cam_x"]), float(r["cam_y"]), float(r["cam_z"])],
                            dtype=np.float64,
                        ),
                        "R": quat_to_R(
                            float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])
                        ),
                    }
                )
            except (KeyError, ValueError):
                continue
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="camera_trail_*.csv 路径")
    ap.add_argument("--out", default=None, help="输出目录，默认与 csv 同级")
    ap.add_argument("--jump-trans", type=float, default=0.05, help="帧间位移告警阈值(米)")
    ap.add_argument("--jump-rot", type=float, default=6.0, help="帧间转角告警阈值(度)")
    ap.add_argument("--gate-trans", type=float, default=0.08, help="mapper 跳变门控位移阈值(米)")
    ap.add_argument("--gate-rot", type=float, default=12.0, help="mapper 跳变门控转角阈值(度)")
    ap.add_argument("--assume-fps", type=float, default=30.0, help="timestamp 无效时的假定帧率")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        print(f"[ERROR] csv not found: {args.csv}")
        return 2

    rows = load_csv(args.csv)
    n = len(rows)
    if n < 2:
        print(f"[ERROR] not enough rows: {n}")
        return 2

    out_dir = args.out or os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(out_dir, exist_ok=True)

    pos = np.vstack([r["pos"] for r in rows])
    ok = np.asarray([r["success"] for r in rows], dtype=bool)
    ts = np.asarray([r["timestamp"] for r in rows], dtype=np.float64)
    fids = np.asarray([r["frame_id"] for r in rows], dtype=np.int64)

    # 帧间隔
    dt = np.diff(ts)
    default_dt = 1.0 / max(args.assume_fps, 1e-6)
    dt_ok = np.isfinite(dt) & (dt > 1e-6) & (dt < 1.0)
    dt_used = np.where(dt_ok, dt, default_dt)

    # 帧间增量
    d_trans = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    d_rot = np.asarray(
        [rot_angle_deg(rows[i]["R"].T @ rows[i + 1]["R"]) for i in range(n - 1)],
        dtype=np.float64,
    )

    speed = d_trans / dt_used
    ang_speed = d_rot / dt_used

    span = pos.max(axis=0) - pos.min(axis=0)
    path_len = float(d_trans.sum())
    duration = float(ts[-1] - ts[0]) if ts[-1] > ts[0] else float(n * default_dt)

    fail_idx = np.where(~ok)[0]
    fail_ratio = float(len(fail_idx)) / n

    jump_mask = (d_trans > args.jump_trans) | (d_rot > args.jump_rot)
    jump_idx = np.where(jump_mask)[0]

    # 用 mapper 的跳变门控口径再统计一遍（> gate 的帧会被 mapper 拒收）
    gate_mask = (d_trans > args.gate_trans) | (d_rot > args.gate_rot)
    gate_idx = np.where(gate_mask)[0]

    print("=" * 70)
    print(f"csv            : {args.csv}")
    print(f"frames         : {n}   (frame_id {fids[0]} .. {fids[-1]})")
    print(f"duration       : {duration:.2f} s   est_fps={n / max(duration,1e-6):.2f}")
    print(f"path length    : {path_len:.3f} m")
    print(f"bbox span(m)   : x={span[0]:.3f}  y={span[1]:.3f}  z={span[2]:.3f}")
    print(f"start pos      : {np.round(pos[0], 3).tolist()}")
    print(f"end   pos      : {np.round(pos[-1], 3).tolist()}")
    print(f"speed  m/s     : mean={speed.mean():.3f}  p95={np.percentile(speed,95):.3f}  max={speed.max():.3f}")
    print(f"rot    deg/s   : mean={ang_speed.mean():.2f}  p95={np.percentile(ang_speed,95):.2f}  max={ang_speed.max():.2f}")
    print(f"d_trans(m)     : mean={d_trans.mean():.4f}  p95={np.percentile(d_trans,95):.4f}  max={d_trans.max():.4f}")
    print(f"d_rot(deg)     : mean={d_rot.mean():.2f}  p95={np.percentile(d_rot,95):.2f}  max={d_rot.max():.2f}")
    print(f"fail frames    : {len(fail_idx)}  ({fail_ratio * 100:.1f}%)")
    print(f"jump frames    : {len(jump_idx)}  (d_trans>{args.jump_trans}m or d_rot>{args.jump_rot}deg)")
    print(f"mapper-gate    : {len(gate_idx)}  (d_trans>{args.gate_trans}m or d_rot>{args.gate_rot}deg -> 会被 mapper 拒收)")
    if len(gate_idx):
        for i in gate_idx[:10]:
            print(
                f"    gate {fids[i]}->{fids[i+1]}  d_trans={d_trans[i]:.4f}m  d_rot={d_rot[i]:.2f}deg  "
                f"ok={bool(ok[i])}->{bool(ok[i+1])}  pos={np.round(pos[i+1],3).tolist()}"
            )
    if len(jump_idx):
        head = jump_idx[:12]
        print("  first jumps  :")
        for i in head:
            print(
                f"    frame {fids[i]}->{fids[i+1]}  d_trans={d_trans[i]:.4f}m  "
                f"d_rot={d_rot[i]:.2f}deg  ok={bool(ok[i])}->{bool(ok[i+1])}"
            )
        if len(jump_idx) > len(head):
            print(f"    ... ({len(jump_idx) - len(head)} more, see jumps csv)")

    modes = {}
    for r in rows:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    print(f"modes          : {modes}")
    print("=" * 70)

    # 连续失败段
    segs = []
    i = 0
    while i < n:
        if not ok[i]:
            j = i
            while j + 1 < n and not ok[j + 1]:
                j += 1
            segs.append((int(fids[i]), int(fids[j]), j - i + 1))
            i = j + 1
        else:
            i += 1
    if segs:
        print(f"fail segments  : {len(segs)}")
        for a, b, c in segs[:15]:
            print(f"    frame {a}..{b}  ({c} frames)")
        if len(segs) > 15:
            print(f"    ... ({len(segs) - 15} more)")

    # ---------------------------------------------------------------- 出图
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(
        "Camera trail diagnostic  |  frames=%d  path=%.2fm  dur=%.1fs  fail=%.1f%%  jumps=%d"
        % (n, path_len, duration, fail_ratio * 100, len(jump_idx)),
        fontsize=11,
    )

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.plot(pos[:, 0], pos[:, 1], pos[:, 2], color="tab:green", lw=1.2, label="trail")
    if len(fail_idx):
        ax1.scatter(
            pos[fail_idx, 0], pos[fail_idx, 1], pos[fail_idx, 2],
            c="tab:red", s=8, label="tracking fail",
        )
    ax1.scatter(*pos[0], c="blue", s=40, marker="o", label="start")
    ax1.scatter(*pos[-1], c="black", s=40, marker="s", label="end")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("camera center in world (3D)")
    ax1.legend(fontsize=7, loc="upper left")

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(pos[:, 0], pos[:, 1], color="tab:green", lw=1.2)
    if len(fail_idx):
        ax2.scatter(pos[fail_idx, 0], pos[fail_idx, 1], c="tab:red", s=8)
    ax2.scatter(pos[0, 0], pos[0, 1], c="blue", s=40, marker="o")
    ax2.scatter(pos[-1, 0], pos[-1, 1], c="black", s=40, marker="s")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_title("top view XY")
    ax2.axis("equal")
    ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    x = fids[1:]
    ax3.plot(x, d_trans, color="tab:blue", lw=0.9, label="d_trans (m)")
    ax3.axhline(args.jump_trans, color="tab:red", ls="--", lw=0.8, label="trans threshold")
    ax3.set_xlabel("frame_id")
    ax3.set_ylabel("d_trans (m)")
    ax3b = ax3.twinx()
    ax3b.plot(x, d_rot, color="tab:orange", lw=0.9, label="d_rot (deg)")
    ax3b.axhline(args.jump_rot, color="tab:purple", ls="--", lw=0.8, label="rot threshold")
    ax3b.set_ylabel("d_rot (deg)")
    for i in fail_idx:
        ax3.axvspan(fids[i], fids[i], color="tab:red", alpha=0.12)
    ax3.set_title("per-frame delta (trans / rot)")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    ax3.grid(alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(x, speed, color="tab:blue", lw=0.9, label="speed (m/s)")
    ax4.set_xlabel("frame_id")
    ax4.set_ylabel("speed (m/s)")
    ax4b = ax4.twinx()
    ax4b.plot(x, ang_speed, color="tab:orange", lw=0.9, label="ang speed (deg/s)")
    ax4b.set_ylabel("ang speed (deg/s)")
    ax4.set_title("speed / angular speed")
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4b.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    ax4.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png = os.path.join(out_dir, "camera_trail_report.png")
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(f"[OK] report image -> {png}")

    if len(jump_idx):
        jcsv = os.path.join(out_dir, "camera_trail_jumps.csv")
        with open(jcsv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["frame_from", "frame_to", "d_trans_m", "d_rot_deg", "ok_from", "ok_to",
                 "x_from", "y_from", "z_from", "x_to", "y_to", "z_to"]
            )
            for i in jump_idx:
                w.writerow(
                    [
                        int(fids[i]), int(fids[i + 1]),
                        f"{d_trans[i]:.6f}", f"{d_rot[i]:.4f}",
                        int(ok[i]), int(ok[i + 1]),
                        *[f"{v:.4f}" for v in pos[i]],
                        *[f"{v:.4f}" for v in pos[i + 1]],
                    ]
                )
        print(f"[OK] jumps csv    -> {jcsv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
