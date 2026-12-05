# -*- coding: utf-8 -*-
"""
离线分析 odo_*.csv —— 只看 VO / IMU 融合里程本身，不涉及拼接、面片、纹理。

数据来源：tracking/odo_log.py 在 tracking 线程逐帧写的 CSV（每帧一行，不抽稀）。

用法：
    python tools/analyze_odo_log.py <odo_*.csv> [--out 输出目录]

输出：
    1) 控制台摘要：帧数/时长、mode 分布、lost 段、门控事件计数、轨迹对比
    2) 六联诊断图 odo_report.png
    3) 事件清单 odo_events.csv（lost 段、残差超限、hold 帧、参考帧复位点）

判读要点（对应此前的异常线索）：
    - fused 与 vo_only 两条轨迹应基本重合；分叉说明门控接受了 IMU/桥接旋转，
      却拒绝了视觉平移，位姿链被撕开；
    - gyro_n / imu_window_gyro 为 0 而 imu_rot_deg > 0 的帧，是"样本数为 0 却报出
      转角"的矛盾帧，必须先修数据口径再看融合；
    - vo_imu_rot_abs_diff_deg 贴着 imu_residual_limit_deg 走，说明视觉与陀螺长期
      互相否定，此时任何"融合"结果都不可信；
    - translation_norm 长期为 0 而 odom_t_norm 很大，说明平移被门控整体吞掉。
"""

import argparse
import csv
import math
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FLOAT_COLS = (
    "ts", "cam_x", "cam_y", "cam_z", "cam_qw", "cam_qx", "cam_qy", "cam_qz",
    "score", "vo_rot_deg", "vo_tx", "vo_ty", "vo_tz", "vo_rvx", "vo_rvy", "vo_rvz",
    "vo_t_norm",
    "icp_fitness", "icp_rmse", "icp_quality", "info_trace", "min_info_trace",
    "obs_ratio", "obs_min_eig_ratio", "trans_normal_ratio", "odom_t_norm",
    "imu_rot_deg", "imu_init_rot_deg", "imu_init_samples", "imu_init_gyro_samples",
    "imu_init_accel_samples", "gyro_n", "accel_n", "gyro_max_rad_s",
    "accel_mean_norm", "vo_imu_rot_abs_diff_deg", "imu_residual_limit_deg",
    "fused_rot_deg", "translation_norm", "gravity_lock_deg",
    "vo_fail_streak", "vo_reference_resets", "vo_reference_resets_visual",
    "imu_offset_us", "imu_log_n", "imu_window_n", "imu_window_gyro",
)
INT_COLS = ("frame_id",)
BOOL_COLS = (
    "success", "vo_ok", "vo_rot_ok", "vo_info_ok", "trans_suppressed",
    "accepted_t", "imu_delta_available", "prior_ok", "serial_ok", "imu_init_used",
    "stationary", "imu_samples_sufficient", "imu_residual_warn",
    "imu_residual_skip", "vo_rot_used", "gyro_bridge", "zupt", "vo_degraded",
    "vo_recovered", "imu_diag_alert",
)
STR_COLS = ("mode", "reason", "trans_decision", "trans_zeroed_by", "imu_init_source", "imu_now")


def _to_float(text):
    text = (text or "").strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _to_bool(text):
    text = (text or "").strip().lower()
    if text in ("", "nan", "none"):
        return False
    if text in ("1", "true", "yes"):
        return True
    if text in ("0", "false", "no"):
        return False
    return _to_float(text) > 0.0


def load_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        first = f.readline()
        names = [c.lstrip("#").strip() for c in first.rstrip("\r\n").split(",")]
        reader = csv.reader(f)
        raw = [dict(zip(names, row + [""] * (len(names) - len(row)))) for row in reader if row]
    if not raw:
        return None
    data = {}
    for col in names:
        values = [row.get(col, "") for row in raw]
        if col in INT_COLS:
            data[col] = np.asarray([_to_float(v) for v in values])  # 保号，nan 允许
        elif col in BOOL_COLS:
            data[col] = np.asarray([_to_bool(v) for v in values], dtype=bool)
        elif col in FLOAT_COLS:
            data[col] = np.asarray([_to_float(v) for v in values], dtype=np.float64)
        else:
            data[col] = np.asarray([("" if v is None else str(v)) for v in values], dtype=object)
    data["_n"] = len(raw)
    return data


def quat_to_R(qw, qx, qy, qz):
    if not np.all(np.isfinite([qw, qx, qy, qz])):
        return np.eye(3)
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n <= 1e-12:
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


def rot_deg_of(R):
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def rotvec_to_R(v):
    """SO(3) 指数映射：小角度优先，避免全零时除零。"""
    v = np.asarray(v, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if not np.isfinite(theta) or theta < 1e-12:
        return np.eye(3)
    k = v / theta
    K = np.asarray([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def build_poses(data):
    """融合位姿与"仅用 VO 增量重积分"的位姿序列。

    定义对齐 tracker：T_wc 是 world -> camera，CSV 存的是它的逆（camera -> world）。
    delta_refined 把 prev 相机坐标系映射到 cur 相机坐标系，故
        T_cur = T_prev @ inv(delta)
    初始位姿取首帧融合位姿，两条曲线共用同一个起点，才有可比性。
    """
    n = data["_n"]
    T_fused = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        R = quat_to_R(
            data["cam_qw"][i], data["cam_qx"][i], data["cam_qy"][i], data["cam_qz"][i]
        )
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [data["cam_x"][i], data["cam_y"][i], data["cam_z"][i]]
        if not np.all(np.isfinite(T)):
            T = T_fused[i - 1].copy() if i > 0 else np.eye(4)
        T_fused[i] = T

    T_vo = np.tile(np.eye(4), (n, 1, 1))
    T_vo[0] = T_fused[0]
    for i in range(1, n):
        prev = T_vo[i - 1].copy()
        tx, ty, tz = data["vo_tx"][i], data["vo_ty"][i], data["vo_tz"][i]
        rvx, rvy, rvz = data["vo_rvx"][i], data["vo_rvy"][i], data["vo_rvz"][i]
        rot = data["vo_rot_deg"][i]
        delta_ok = np.all(np.isfinite([tx, ty, tz]))
        if delta_ok:
            if np.all(np.isfinite([rvx, rvy, rvz])):
                # 优先用落盘的旋转向量：完全由 VO 自身的增量重建，不借融合位姿。
                rv = np.asarray([rvx, rvy, rvz], dtype=np.float64)
            else:
                # 老 CSV 没有旋转向量列：退化为"用融合旋转轴 × VO 转角模长"，
                # 轴不独立的近似解，只够判断平移有没有被吃掉。
                axis_R = T_fused[i][:3, :3] @ T_fused[i - 1][:3, :3].T
                theta = math.radians(rot) if np.isfinite(rot) else rot_deg_of(axis_R)
                rv = _axis_from_R(axis_R) * theta
            D = np.eye(4)
            D[:3, :3] = rotvec_to_R(rv)
            D[:3, 3] = [tx, ty, tz]
            try:
                T_vo[i] = prev @ np.linalg.inv(D)
            except Exception:
                T_vo[i] = prev
        else:
            T_vo[i] = prev
    return T_fused, T_vo


def _axis_from_R(R):
    """旋转矩阵 -> 单位旋转轴（退化时回退为 +z）。"""
    w = np.asarray(
        [
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(w))
    if not np.isfinite(n) or n < 1e-9:
        return np.asarray([0.0, 0.0, 1.0])
    return w / n


def path_length(poses):
    if poses is None or len(poses) < 2:
        return 0.0
    d = np.diff(poses[:, :3, 3], axis=0)
    return float(np.sum(np.linalg.norm(d, axis=1)))


def lost_segments(data):
    """把连续的 mode=lost 帧合并成段。"""
    frames = data["frame_id"]
    modes = data["mode"]
    segs = []
    start = None
    for i, m in enumerate(modes):
        if m == "lost":
            if start is None:
                start = i
        else:
            if start is not None:
                segs.append((start, i - 1))
                start = None
    if start is not None:
        segs.append((start, len(modes) - 1))
    out = []
    for a, b in segs:
        reasons = [r for r in data["reason"][a : b + 1] if r]
        out.append(
            {
                "start_frame": int(frames[a]),
                "end_frame": int(frames[b]),
                "n": int(b - a + 1),
                "reason": reasons[0] if reasons else "",
                "reason_set": "/".join(sorted(set(reasons))),
            }
        )
    return out


def summarize(data, T_fused, T_vo, events_path):
    n = data["_n"]
    ts = data["ts"]
    valid_ts = ts[np.isfinite(ts)]
    dur = float(valid_ts[-1] - valid_ts[0]) if len(valid_ts) >= 2 else float("nan")
    fps = (n - 1) / dur if (dur and dur > 0) else float("nan")

    modes = data["mode"]
    mode_counts = {}
    for m in modes:
        mode_counts[m] = mode_counts.get(m, 0) + 1

    segs = lost_segments(data)
    fused_len = path_length(T_fused)
    vo_len = path_length(T_vo)
    end_gap = float(np.linalg.norm(T_fused[-1][:3, 3] - T_vo[-1][:3, 3]))

    def _count(key):
        return int(np.count_nonzero(data[key])) if key in data else 0

    # 陀螺样本为 0 却报出转角：数据口径矛盾的直接证据。
    gyro_n = data["imu_init_gyro_samples"]
    imu_rot = data["imu_rot_deg"]
    contradictory = int(
        np.count_nonzero(
            np.isfinite(gyro_n) & np.isfinite(imu_rot) & (gyro_n <= 0) & (imu_rot > 0.01)
        )
    )
    no_imu_rot = int(
        np.count_nonzero(
            np.isfinite(imu_rot) & (imu_rot <= 0.01) & np.isfinite(gyro_n) & (gyro_n > 0)
        )
    )
    win_zero = int(np.count_nonzero(np.isfinite(data["imu_window_gyro"]) & (data["imu_window_gyro"] <= 0)))

    trans_norm = data["translation_norm"]
    odom_norm = data["odom_t_norm"]
    frozen = int(
        np.count_nonzero(
            data["accepted_t"] & np.isfinite(trans_norm) & (np.abs(trans_norm) < 1e-9)
        )
    )
    swallowed = int(
        np.count_nonzero(
            np.isfinite(odom_norm) & (odom_norm > 1e-3) & (~data["accepted_t"])
        )
    )

    lines = []
    lines.append("=== odo CSV 摘要 ===")
    lines.append(f"frames            : {n}")
    lines.append(f"duration (s)      : {dur:.3f}")
    lines.append(f"effective fps     : {fps:.2f}")
    lines.append(f"modes             : " + ", ".join(f"{k}={v}" for k, v in sorted(mode_counts.items())))
    lines.append(f"success 帧占比     : {np.count_nonzero(data['success']) / n:.1%}")
    lines.append(f"vo_ok 帧占比       : {_count('vo_ok') / n:.1%}")
    lines.append(f"vo_degraded 帧数   : {_count('vo_degraded')}")
    lines.append(f"gyro_bridge 帧数   : {_count('gyro_bridge')}")
    lines.append(f"imu_residual_skip  : {_count('imu_residual_skip')}")
    lines.append(f"imu_residual_warn  : {_count('imu_residual_warn')}")
    lines.append(f"zupt 帧数          : {_count('zupt')}")
    lines.append(f"trans suppress 帧数: {_count('trans_suppressed')}")
    src = data.get("imu_init_source")
    if src is not None:
        dist = {}
        for v in np.asarray(src).tolist():
            key = str(v).strip() or "（空）"
            dist[key] = dist.get(key, 0) + 1
        lines.append("IMU 增量来源分布   : " + ", ".join(f"{k}={c}" for k, c in sorted(dist.items())))
        # interval_too_long 是最危险的一类：IMU 完全不参与，且残差门因
        # imu_samples_sufficient=0 被静默跳过，看上去一切正常。
        too_long = dist.get("interval_too_long", 0)
        if n:
            lines.append(f"  其中帧间隔>0.5s  : {too_long} 帧（{100.0 * too_long / n:.1f}%）→ IMU 缺席、残差门静默失效")
    zeroed = data.get("trans_zeroed_by")
    if zeroed is not None:
        vals = [str(v) for v in np.asarray(zeroed).tolist()]
        dist = {}
        for v in vals:
            key = v.strip() if v and v.strip() not in ("nan", "None") else "（已采纳）"
            dist[key] = dist.get(key, 0) + 1
        lines.append("平移未采纳原因     : " + ", ".join(f"{k}={c}" for k, c in sorted(dist.items())))
    lines.append(f"参考帧复位次数     : {int(np.nanmax(data['vo_reference_resets'])) if n else 0}"
                 f"（纯视觉兜底 {int(np.nanmax(data['vo_reference_resets_visual'])) if n else 0}）")
    lines.append("")
    lines.append("--- 轨迹对比 ---")
    lines.append(f"fused 路径长度     : {fused_len:.4f} m")
    lines.append(f"vo_only 路径长度   : {vo_len:.4f} m")
    lines.append(f"两端点距离差       : {end_gap:.4f} m")
    lines.append("")
    lines.append("--- 异常计数 ---")
    lines.append(f"gyro_samples=0 却有 imu_rot>0 : {contradictory}")
    lines.append(f"imu_rot=0 却有 gyro_samples>0 : {no_imu_rot}")
    lines.append(f"imu_window_gyro<=0 的帧        : {win_zero}")
    lines.append(f"accepted_t 但位移为 0（空推）  : {frozen}")
    lines.append(f"odom 有位移但未被采纳          : {swallowed}")
    lines.append("")
    lines.append(f"--- lost 段（共 {len(segs)} 段）---")
    for s in segs[:40]:
        lines.append(
            f"  frame {s['start_frame']:>6} ~ {s['end_frame']:>6}  n={s['n']:>4}  {s['reason_set']}"
        )
    if len(segs) > 40:
        lines.append(f"  ... 其余 {len(segs) - 40} 段见 odo_events.csv")

    text = "\n".join(lines)
    print(text)

    # 事件清单
    with open(events_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "frame_id", "detail"])
        for s in segs:
            w.writerow(["lost_segment", s["start_frame"], f"{s['reason_set']} n={s['n']}"])
        for i in range(n):
            if data["imu_residual_skip"][i]:
                w.writerow(
                    [
                        "imu_residual_skip",
                        int(data["frame_id"][i]) if np.isfinite(data["frame_id"][i]) else i,
                        f"vo={data['vo_rot_deg'][i]:.2f} imu={data['imu_rot_deg'][i]:.2f} "
                        f"diff={data['vo_imu_rot_abs_diff_deg'][i]:.2f} "
                        f"limit={data['imu_residual_limit_deg'][i]:.2f}",
                    ]
                )
        for i in range(1, n):
            a, b = data["vo_reference_resets"][i - 1], data["vo_reference_resets"][i]
            if np.isfinite(a) and np.isfinite(b) and b > a:
                w.writerow(["reference_reset", int(data["frame_id"][i]), f"{int(a)} -> {int(b)}"])
    return text


def plot(data, T_fused, T_vo, out_png):
    n = data["_n"]
    idx = np.arange(n)
    fig, axes = plt.subplots(2, 3, figsize=(19.0, 9.6))
    fig.suptitle("VO / IMU odometry diagnostics (each frame, no thinning)", fontsize=12)

    # --- 1) XY 俯视轨迹 ---
    ax = axes[0, 0]
    ax.plot(T_fused[:, 0, 3], T_fused[:, 1, 3], "-", lw=1.2, label="fused pose")
    ax.plot(T_vo[:, 0, 3], T_vo[:, 1, 3], "--", lw=1.0, alpha=0.85, label="VO-only reintegrated")
    lost = data["mode"] == "lost"
    ax.scatter(
        T_fused[lost, 0, 3], T_fused[lost, 1, 3], s=6, c="red", alpha=0.5, label="lost frame"
    )
    ax.scatter([T_fused[0, 0, 3]], [T_fused[0, 1, 3]], s=40, marker="o", c="green", label="start")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", "datalim")
    ax.set_title("XY trajectory")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    # --- 2) VO 转角 vs IMU 转角 ---
    ax = axes[0, 1]
    ax.plot(idx, data["vo_rot_deg"], lw=0.9, label="vo_rot_deg")
    ax.plot(idx, data["imu_rot_deg"], lw=0.9, label="imu_rot_deg")
    ax.plot(idx, data["fused_rot_deg"], lw=0.7, alpha=0.7, label="fused_rot_deg")
    skip = data["imu_residual_skip"]
    if np.any(skip):
        ax.scatter(idx[skip], data["vo_rot_deg"][skip], s=10, c="red", label="residual skip")
    ax.set_xlabel("row index")
    ax.set_ylabel("deg / frame")
    ax.set_title("rotation per frame")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    # --- 3) VO/IMU 残差 ---
    ax = axes[0, 2]
    ax.plot(idx, data["vo_imu_rot_abs_diff_deg"], lw=0.9, color="tab:purple", label="|vo-imu| deg")
    ax.plot(idx, data["imu_residual_limit_deg"], lw=0.9, ls="--", color="gray", label="limit deg")
    warn = data["imu_residual_warn"]
    if np.any(warn):
        ax.fill_between(
            idx, 0, 1, where=warn, transform=ax.get_xaxis_transform(),
            color="red", alpha=0.12, label="warn",
        )
    ax.set_xlabel("row index")
    ax.set_ylabel("deg")
    ax.set_title("VO / IMU residual")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    # --- 4) 状态时间线 ---
    ax = axes[1, 0]
    success = data["success"]
    ax.fill_between(idx, 0, 1, where=data["gyro_bridge"], color="tab:orange", alpha=0.35, label="gyro_bridge")
    ax.fill_between(idx, 0, 1, where=data["vo_degraded"], color="tab:red", alpha=0.25, label="vo_degraded")
    ax.fill_between(idx, 0, 1, where=~success, color="black", alpha=0.25, label="success=False")
    ax.plot(idx, data["vo_fail_streak"] / max(1.0, np.nanmax(data["vo_fail_streak"]) or 1.0),
            lw=0.8, color="tab:blue", label="vo_fail_streak (scaled)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("row index")
    ax.set_title("state timeline")
    ax.legend(fontsize=7, loc="upper left")

    # --- 5) 平移：原始 vs 采纳 ---
    ax = axes[1, 1]
    ax.plot(idx, data["odom_t_norm"], lw=0.8, label="odom_t_norm (raw VO)")
    ax.plot(idx, data["translation_norm"], lw=0.8, label="translation_norm (fused)")
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_xlabel("row index")
    ax.set_ylabel("m / frame")
    ax.set_title("translation per frame")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    # --- 6) IMU 样本口径 ---
    ax = axes[1, 2]
    ax.plot(idx, data["imu_init_gyro_samples"], lw=0.9, label="imu_init_gyro_samples")
    ax.plot(idx, data["gyro_n"], lw=0.9, alpha=0.8, label="gyro_n (summary)")
    ax.plot(idx, data["imu_window_gyro"], lw=0.9, alpha=0.8, label="imu_window_gyro (scanner)")
    ax.plot(idx, data["imu_rot_deg"], lw=0.8, ls="--", alpha=0.7, label="imu_rot_deg")
    ax.set_xlabel("row index")
    ax.set_title("IMU sample counts vs reported rotation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="odo_*.csv 路径")
    ap.add_argument("--out", default=None, help="输出目录，默认与 csv 同级")
    args = ap.parse_args()

    if not os.path.isfile(args.csv):
        print(f"[ERROR] csv not found: {args.csv}")
        return 2
    data = load_csv(args.csv)
    if data is None or data["_n"] < 2:
        print("[ERROR] not enough rows")
        return 2

    out_dir = args.out or os.path.dirname(os.path.abspath(args.csv))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.csv))[0]
    png = os.path.join(out_dir, f"{stem}_report.png")
    events = os.path.join(out_dir, f"{stem}_events.csv")
    summary_path = os.path.join(out_dir, f"{stem}_summary.txt")

    T_fused, T_vo = build_poses(data)
    text = summarize(data, T_fused, T_vo, events)
    plot(data, T_fused, T_vo, png)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("")
    print(f"[OK] png     : {png}")
    print(f"[OK] events  : {events}")
    print(f"[OK] summary : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
