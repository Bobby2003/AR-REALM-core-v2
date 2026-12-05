"""时序记忆（特斯拉式）：物体级多视角补全 —— 用历史关键帧累积家具点云（补扫描不全/遮挡）。

用法: python rt3d_temporal.py --pack output/scan_loopba_xxx [--semantic output/semantic_xxx/semantic.json]
输出: 每个家具的补全点云 PLY + 统计
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--semantic", default=None)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    import cv2

    pack = Path(args.pack)
    meta_p = pack / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    else:
        meta = dict(fx=304.95, fy=305.06, cx=323.66, cy=200.79, width=640, height=400)
    fx, fy, cx, cy = meta["fx"], meta["fy"], meta["cx"], meta["cy"]
    kfd = pack / "keyframes_depth"
    if not kfd.exists():
        print("[temporal] 需要 keyframes_depth/（扫描包）", flush=True)
        return 1
    dep_files = sorted(kfd.glob("*.png"))
    # 位姿（c2w）
    traj_p = pack / "traj_ba.json"
    if not traj_p.exists():
        traj_p = pack / "traj_raw.json"
    traj = json.loads(traj_p.read_text(encoding="utf-8"))
    poses = [np.asarray(p["T_wc"], dtype=np.float64) for p in traj]
    n_use = min(len(dep_files), len(poses))
    print(f"[temporal] {n_use} 关键帧, stride={args.stride}", flush=True)

    # 语义家具（可选）
    prims = []
    if args.semantic:
        sem = json.loads(Path(args.semantic).read_text(encoding="utf-8"))
        prims = sem.get("furniture", [])
    if not prims:
        # 默认：全场景累积
        prims = [dict(label="scene", lo=[-5, -3, 0], hi=[5, 3, 6])]

    # 每物体点云累积
    obj_pts = [np.zeros((0, 3)) for _ in prims]
    t0 = time.perf_counter()
    for i in range(n_use):
        d = cv2.imdecode(np.fromfile(str(dep_files[i]), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        if d is None:
            continue
        if d.max() > 20:
            d /= 1000.0
        H, W = d.shape
        d = d[::args.stride, ::args.stride]
        yy, xx = np.mgrid[0:H:args.stride, 0:W:args.stride]
        m = (d > 0.2) & (d < 4.0)
        if not m.any():
            continue
        z = d[m]
        pc = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1)
        T = poses[i]
        pw = pc @ T[:3, :3].T + T[:3, 3]
        # 分配到物体
        for k, p in enumerate(prims):
            lo = np.asarray(p["lo"], dtype=np.float64)
            hi = np.asarray(p["hi"], dtype=np.float64)
            inside = np.all(pw >= lo, axis=1) & np.all(pw <= hi, axis=1)
            if inside.any():
                obj_pts[k] = np.vstack([obj_pts[k], pw[inside]])
    dt = time.perf_counter() - t0
    out_dir = pack / "temporal"
    out_dir.mkdir(exist_ok=True)
    summary = []
    for k, p in enumerate(prims):
        pts = obj_pts[k]
        if len(pts) == 0:
            summary.append(dict(label=p["label"], points=0))
            continue
        # 体素下采样（2cm）
        q = np.round(pts / 0.02).astype(np.int64)
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        pts = pts[inv]  # 保留首现（简单）
        # 存 PLY
        import struct
        ply = out_dir / f"obj_{k}_{p['label']}.ply"
        with open(ply, "wb") as f:
            f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                    b"property float x\nproperty float y\nproperty float z\n"
                    b"element face 0\nproperty list uchar int vertex_indices\nend_header\n" % len(pts))
            f.write(pts.astype(np.float32).tobytes())
        summary.append(dict(label=p["label"], points=int(len(pts)), ply=str(ply.name)))
        print(f"  {p['label']}: {len(pts)} 点 -> {ply.name}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(dict(frames=n_use, objects=summary), indent=2), encoding="utf-8")
    print(f"[temporal] 完成 ({dt:.1f}s) -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
