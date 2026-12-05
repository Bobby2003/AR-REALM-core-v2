"""用帧间 ICP 位姿（而非 bench_traj2）重建数据集 -> 验证正确性。

关键发现：bench_traj2 轨迹与深度数据不匹配（叠帧错位），帧间 ICP 才对。
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
from rt3d_ext import load_rt3d_ext


def so3_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    Kk = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kk + (1 - np.cos(th)) * (Kk @ Kk)


def main() -> int:
    ap = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=366)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.02)
    args = ap.parse_args()

    import cv2
    import torch
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    K = [fx, fy, cx, cy]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("icp_recon_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_ext = load_rt3d_ext("rt3d_pose2")
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    # 网格
    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    tsdf = torch.zeros(nx * ny * nz, device="cuda")
    weight = torch.zeros(nx * ny * nz, device="cuda")
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device="cuda")
    Hb = torch.zeros(42, device="cuda")

    pts_stride = 4
    n_frames = 0
    prev_d = None
    T_c2w = np.eye(4)
    t0 = time.perf_counter()
    for k in range(0, min(args.frames, len(frames)), args.step):
        idx = int(frames[k]["index"])
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        H, W = d.shape
        # ICP 用点
        stride = pts_stride
        dd = d[::stride, ::stride]
        yy, xx = np.mgrid[0:H:stride, 0:W:stride]
        m = (dd > 0.2) & (dd < 4.0)
        if m.sum() < 100:
            continue
        z = dd[m]
        pts = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1).astype(np.float32)
        if prev_d is not None:
            cur_pts = torch.from_numpy(pts).cuda()
            T_rel = np.eye(4, dtype=np.float32)
            for _ in range(4):
                Hb.zero_()
                pose_ext.icp_v2(cur_pts, prev_d, torch.from_numpy(T_rel).cuda(), fx, fy, cx, cy, Hb)
                hb = Hb.cpu().numpy()
                Hm = hb[:36].reshape(6, 6); b = hb[36:42]
                try:
                    dx = np.linalg.solve(Hm + np.eye(6) * 1e-4, -b)
                except Exception:
                    dx = np.zeros(6)
                dT = np.eye(4); dT[:3, :3] = so3_exp(dx[:3]); dT[:3, 3] = dx[3:]
                T_rel = (dT @ T_rel).astype(np.float32)
            T_c2w = T_c2w @ np.linalg.inv(T_rel.astype(np.float64))
        # 融合
        d_gpu = torch.from_numpy(d).cuda()
        T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
        tsdf_ext.integrate(d_gpu, K, torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                           [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
        prev_d = d_gpu
        n_frames += 1
        if n_frames % 60 == 0:
            print(f"  {n_frames} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    print(f"[icp] {n_frames} 帧融合完成 ({time.perf_counter()-t0:.1f}s)", flush=True)
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso, blocks, bxb, byb, bzb, bs, 12_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    print(f"[icp] MC: {tris} 三角", flush=True)
    V = out[0][:tris * 3].cpu().numpy()
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vo = uniq / 10000.0; Fo = inv.reshape(-1, 3)
    print(f"[icp] 去重: {len(Vo)} verts {len(Fo)} tris", flush=True)
    # 保存轨迹 + mesh
    traj_out = [dict(index=i, T_wc=p.tolist()) for i, p in enumerate([np.eye(4)])]
    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "mesh_icp.stl", Vo, Fo)
    # 渲染（Open3D offscreen，ASCII 路径）
    import tempfile, shutil
    tmp = Path(tempfile.gettempdir()) / "icp_recon_render"; tmp.mkdir(exist_ok=True)
    shutil.copy2(out_dir / "mesh_icp.stl", tmp / "m.stl")
    import open3d as o3d
    mm = o3d.io.read_triangle_mesh(str(tmp / "m.stl"))
    mm.compute_vertex_normals(); mm.paint_uniform_color([0.82, 0.84, 0.88])
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    mm.transform(D)
    bbox = mm.get_axis_aligned_bounding_box(); c = np.asarray(bbox.get_center())
    extent = float(bbox.get_extent().max())
    r = o3d.visualization.rendering.OffscreenRenderer(1200, 1200)
    mat = o3d.visualization.rendering.MaterialRecord(); mat.shader = "defaultLit"; mat.base_color = [0.82, 0.84, 0.88, 1.0]
    r.scene.add_geometry("m", mm, mat); r.scene.set_background([0.05, 0.05, 0.08, 1.0])
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 80000); r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    # 用第一帧相机位置渲染正面视角（看房间）
    r.scene.camera.look_at(c + np.array([0.0, 0.3, 1.0]) * extent, c, [0.0, 1.0, 0.0])
    o3d.io.write_image(str(out_dir / "render_icp.png"), r.render_to_image())
    print(f"[icp] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
