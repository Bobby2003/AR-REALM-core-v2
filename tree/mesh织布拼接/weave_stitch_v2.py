"""Mesh 织布拼接 v2 —— 完全独立实现（不 import 旧织布代码，避免复用带来的 bug）。

步骤（每帧）：
1. 深度图 -> 相机系点云（全图或 stride 采样）
2. 行/列连边：相邻像素深度差 < 阈值才连（断边 = 布片边界）
3. 2x2 有效 quad -> 2 三角
4. c2w 变换到世界系（自写：p_world = R @ p_cam + t）
5. 顶点体素哈希去重（自写：round(v/voxel) 合并）
6. 导出 STL（三角绕序保证法线向外：按相机朝向翻转）
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))


def load_frames(max_frames=150):
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_async" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p.get("index", p.get("frame_id", -1))): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    out = []
    for k in range(min(max_frames, len(frames))):
        idx = int(frames[k]["index"])
        if k not in poses:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        c = cv2.imdecode(np.fromfile(str(ds / "color" / f"{idx:05d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        out.append((d, c, poses[k]))   # c2w
    return out, (itr["fx"], itr["fy"], itr["cx"], itr["cy"])


def frame_to_quads(depth, K, T_c2w, stride=3, diff_thresh=0.05):
    """深度图 -> 世界系 quad 列表（每 quad 4 顶点，2 三角）。"""
    fx, fy, cx, cy = K
    H, W = depth.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    z = depth
    valid = z > 0.15
    x = (xx - cx) * z / fx
    y = (yy - cy) * z / fy
    # 相机系点 (H,W,3)
    P = np.stack([x, y, z], axis=-1)
    # 行/列连边（深度差阈值）
    row_ok = np.abs(z[:, :-1] - z[:, 1:]) < diff_thresh
    col_ok = np.abs(z[:-1, :] - z[1:, :]) < diff_thresh
    row_ok &= valid[:, :-1] & valid[:, 1:]
    col_ok &= valid[:-1, :] & valid[1:, :]
    quad_ok = (row_ok[:-1, :] & row_ok[1:, :] & col_ok[:, :-1] & col_ok[:, 1:]
               & valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:])
    # stride 采样
    quad_ok_s = np.zeros_like(quad_ok)
    quad_ok_s[::stride, ::stride] = quad_ok[::stride, ::stride]
    iy, ix = np.nonzero(quad_ok_s)
    if len(iy) == 0:
        return None
    # 四角点（相机系）
    p00 = P[iy, ix]
    p10 = P[iy, ix + 1]
    p01 = P[iy + 1, ix]
    p11 = P[iy + 1, ix + 1]
    # 相机系 -> 世界系：p_world = R @ p_cam + t
    R = T_c2w[:3, :3]
    t = T_c2w[:3, 3]
    def to_world(p):
        return p @ R.T + t     # (N,3) @ (3,3)^T = (R @ p^T)^T ✓
    w00, w10, w01, w11 = to_world(p00), to_world(p10), to_world(p01), to_world(p11)
    # 每 quad 4 顶点 + 2 三角；绕序：从相机看是逆时针（p00->p10->p11）
    quads = np.stack([w00, w10, w11, w01], axis=1)   # (N,4,3)
    # 三角 (w00,w11,w10) + (w00,w01,w11)  —— 绕序翻转：法线朝外（从物体外面看逆时针）
    tri_a = quads[:, [0, 2, 1]]
    tri_b = quads[:, [0, 3, 2]]
    tris = np.concatenate([tri_a, tri_b], axis=0)   # (2N,3,3)
    return tris


def accumulate_quads(all_tris, voxel=0.02):
    """顶点体素哈希去重 + 三角重建。"""
    t0 = time.perf_counter()
    # 展平所有三角顶点
    pts = all_tris.reshape(-1, 3)
    # 体素哈希
    key = np.round(pts / voxel).astype(np.int64)
    # 用唯一键找唯一顶点
    uniq_keys, inv = np.unique(key, axis=0, return_inverse=True)
    # 每个唯一键取平均位置（更好地合并）
    n_uniq = len(uniq_keys)
    # 平均：用 np.add.at
    acc = np.zeros((n_uniq, 3), np.float64)
    cnt = np.zeros(n_uniq, np.int64)
    np.add.at(acc, inv, pts)
    np.add.at(cnt, inv, 1)
    V = (acc / cnt[:, None]).astype(np.float64)
    F = inv.reshape(-1, 3).astype(np.int64)
    # 去退化三角（重复索引）
    degen = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    F = F[~degen]
    # 面去重（相同顶点组合 + 顶点顺序视为同一面）-> 消除多帧重复织布
    if len(F) > 0:
        _, keep = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
        F = F[np.sort(keep)]
        print(f"  面去重后: {len(F)} 三角", flush=True)
    print(f"  去重: {len(pts)} 顶点 -> {n_uniq} 唯一, {len(F)} 三角 ({time.perf_counter()-t0:.1f}s)", flush=True)
    return V, F


def main() -> int:
    ap = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--diff", type=float, default=0.05)
    args = ap.parse_args()
    pairs, K = load_frames(args.frames)
    print(f"[weave2] {len(pairs)} 帧", flush=True)
    out_dir = ROOT / "tree" / "mesh织布拼接" / ("weave2_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    all_tris = []
    n_ok = 0
    for i, (d, c, T_c2w) in enumerate(pairs):
        tris = frame_to_quads(d, K, T_c2w, stride=args.stride, diff_thresh=args.diff)
        if tris is None:
            continue
        all_tris.append(tris)
        n_ok += 1
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(pairs)} 帧, quads={len(tris)//2}, 累计三角={sum(len(x) for x in all_tris)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"[weave2] 拼接 {n_ok} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    all_tris = np.concatenate(all_tris, axis=0)
    print(f"[weave2] 总三角 {len(all_tris)}", flush=True)
    V, F = accumulate_quads(all_tris, voxel=args.voxel)
    print(f"[weave2] 合并: {len(V)} 顶点 {len(F)} 三角", flush=True)
    # 导出 STL
    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "weave_stitched_v2.stl", V, F)
    print(f"[weave2] STL: {out_dir / 'weave_stitched_v2.stl'}", flush=True)
    (out_dir / "stats.json").write_text(json.dumps(dict(
        frames=n_ok, verts=int(len(V)), tris=int(len(F)),
        stride=args.stride, voxel=args.voxel, diff_thresh=args.diff), indent=2), encoding="utf-8")
    print(f"[weave2] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
