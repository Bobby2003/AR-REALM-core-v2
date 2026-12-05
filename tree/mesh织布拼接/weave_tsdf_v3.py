"""织布 v3（方案 A）：多帧 TSDF 融合（单层）-> 提取 mesh -> 织布化（规整网格/平面合并）。

关键：多帧先融合成单层表面（TSDF 的强项），避免"每帧一层"的多层叠加。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))


def load_frames(max_frames=151):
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
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        out.append((d, np.linalg.inv(poses[k])))   # w2c for VBG
    return out, (itr["fx"], itr["fy"], itr["cx"], itr["cy"])


def tsdf_fuse(pairs, K, voxel=0.02):
    """Open3D VBG 融合（多帧 -> 单层 TSDF）。返回 mesh (V, F)。"""
    import open3d as o3d
    fx, fy, cx, cy = K
    trunc = 0.06
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"), attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)), voxel_size=voxel, block_resolution=8, block_count=400000)
    intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    t0 = time.perf_counter()
    for d, T_w2c in pairs:
        dt = o3d.t.geometry.Image(o3d.core.Tensor(d))
        Tc = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        bc = vbg.compute_unique_block_coordinates(dt, intr, Tc, 1.0, 4.0, trunc / voxel)
        vbg.integrate(bc, dt, intr, Tc, 1.0, 4.0, trunc / voxel)
    t_i = time.perf_counter() - t0
    t0 = time.perf_counter()
    mesh = vbg.extract_triangle_mesh()
    V = np.asarray(mesh.vertex.positions.numpy()).astype(np.float64)
    F = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    t_m = time.perf_counter() - t0
    print(f"[weave3] TSDF 融合 {len(pairs)} 帧 ({t_i:.1f}s), MC: {len(V)} 顶点 {len(F)} 三角 ({t_m:.1f}s)", flush=True)
    return V, F


def weave_regularize(V, F, voxel=0.03):
    """织布化：用体素网格（世界系）行/列连边代替 MC 三角 -> 规整 quad 网格。

    做法：顶点体素化（voxel）-> 每体素一个点 -> 在体素网格上按 X/Y/Z 方向邻接生成面。
    """
    # 顶点体素化
    key = np.round(V / voxel).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    # 每体素平均点
    acc = np.zeros((len(uniq), 3)); cnt = np.zeros(len(uniq))
    np.add.at(acc, inv, V); np.add.at(cnt, inv, 1)
    P = acc / cnt[:, None]
    kk = {tuple(k): i for i, k in enumerate(uniq)}
    n = len(uniq)
    # 对每个体素，检查 +X/+Y/+Z 邻接 -> 生成面（六面体表面近似）
    faces = []
    for i, k in enumerate(uniq):
        kx, ky, kz = int(k[0]), int(k[1]), int(k[2])
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nk = (kx + dx, ky + dy, kz + dz)
            j = kk.get(nk)
            if j is None:
                continue
            # 生成一个四边形（简化为两个三角）：两端点 + 偏移点
            # 用垂直于方向的偏移构造面（保守：只连相邻两个顶点 = 线段，不做面）
    # 简化：只返回体素点云（作为"织布"骨架预览）-> 用点云渲染
    return P, np.zeros((0, 3), dtype=np.int64)


def main() -> int:
    ap = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=151)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--decimate", type=int, default=1, help="1=不做简化")
    args = ap.parse_args()
    pairs, K = load_frames(args.frames)
    print(f"[weave3] {len(pairs)} 帧", flush=True)
    out_dir = ROOT / "tree" / "mesh织布拼接" / ("weave3_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    V, F = tsdf_fuse(pairs, K, voxel=args.voxel)
    if len(F) == 0:
        print("[weave3] 无网格", flush=True)
        return 1

    # 单层网格直接导出（TSDF 融合已保证单层）
    from pointcloud_to_mesh import _write_stl
    # 注意：VBG 输出的是世界系（原始）；导出前做显示变换 D（Y 上）
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    Vd = V @ D[:3, :3].T + D[:3, 3]
    _write_stl(out_dir / "weave_tsdf_single.stl", Vd, F)
    print(f"[weave3] STL: {out_dir / 'weave_tsdf_single.stl'}（{len(F)} 三角，单层）", flush=True)

    # 织布化：体素网格点（骨架）+ 渲染
    P, _ = weave_regularize(V, F, voxel=0.03)
    print(f"[weave3] 织布体素骨架: {len(P)} 点", flush=True)
    (out_dir / "stats.json").write_text(json.dumps(dict(
        frames=len(pairs), tsdf_verts=int(len(V)), tsdf_tris=int(len(F)),
        voxel=args.voxel, weave_points=int(len(P))), indent=2), encoding="utf-8")
    print(f"[weave3] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
