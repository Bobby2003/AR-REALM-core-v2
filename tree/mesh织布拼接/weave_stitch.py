"""Mesh 织布拼接（退回到织布阶段，重点解决拼接）：
深度图行/列连边 -> 每帧织布网格 -> 体素顶点去重 + 多帧拼接 -> 完整 STL。

复用 tree/Pointcloud2Mesh 的织布核心：
  depthmesh_pipeline.build_frame_mesh  （行/列连边 + 2x2 quad -> 三角，世界系）
  depth_mesh.DepthMeshAccumulator      （体素顶点去重 + 多帧累加 + 合并）
但位姿用数据集正确轨迹（bench_async traj），不用实时 tracker（避免漂移）。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P2M = ROOT / "tree" / "Pointcloud2Mesh"
sys.path.insert(0, str(P2M))
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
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
        out.append((d, c, poses[k]))   # c2w（build_frame_mesh 需要 c2w：R@p_cam+t = p_world）
    return out, (itr["fx"], itr["fy"], itr["cx"], itr["cy"])


def main() -> int:
    ap = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.015)
    ap.add_argument("--depth-diff", type=float, default=35.0)
    args = ap.parse_args()

    from depthmesh_pipeline import build_frame_mesh
    from depth_mesh import DepthMeshAccumulator

    pairs, (fx, fy, cx, cy) = load_frames(args.frames)
    print(f"[weave] {len(pairs)} 帧（数据 + 正确位姿）", flush=True)
    out_dir = ROOT / "tree" / "mesh织布拼接" / ("weave_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    acc = DepthMeshAccumulator(voxel=args.voxel)
    t0 = time.perf_counter()
    n_ok = 0
    for i, (d, color, T_c2w) in enumerate(pairs):
        # 深度 -> 相机系点（H,W,3）
        H, W = d.shape
        yy, xx = np.mgrid[0:H, 0:W]
        z = d
        x = (xx - cx) * z / fx
        y = (yy - cy) * z / fy
        pts_cam = np.stack([x, y, z], axis=-1).astype(np.float32)
        res = build_frame_mesh(d, pts_cam, T_c2w, depth_diff_mm=args.depth_diff, stride=args.stride,
                               color=color)
        if res is None or len(res) < 3 or res[0] is None:
            continue
        verts, quads, cols = res[0], res[1], res[2]
        if quads is None or len(quads) == 0:
            continue
        acc.add_frame(verts, quads, cols)
        n_ok += 1
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(pairs)} 帧, quads={len(quads)}, 累计顶点={acc.stats().get('verts', '?')} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"[weave] 拼接 {n_ok} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"[weave] 统计: {acc.stats()}", flush=True)

    # 导出合并 mesh（三角化 + 去重面）
    t0 = time.perf_counter()
    mesh = acc.merged_mesh(dedupe_faces=True, merge_tol=0.02)
    if mesh is None:
        print("[weave] 无网格", flush=True)
        return 1
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    print(f"[weave] 合并: {len(V)} 顶点 {len(F)} 面 ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 导出 STL
    sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
    from pointcloud_to_mesh import _write_stl
    if len(F) > 0:
        _write_stl(out_dir / "weave_stitched.stl", V, F)
        print(f"[weave] STL: {out_dir / 'weave_stitched.stl'}", flush=True)
    # 保存 JSON 统计
    (out_dir / "stats.json").write_text(json.dumps(dict(
        frames_used=n_ok, verts=int(len(V)), faces=int(len(F)),
        stride=args.stride, voxel=args.voxel, depth_diff_mm=args.depth_diff), indent=2), encoding="utf-8")
    print(f"[weave] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
