"""RT3D 渲染流：数据集 → 位姿(基准) → CUDA TSDF → 增量MC → Open3D 实时渲染（测端到端 fps）。

用法: python rt3d_render.py [--frames 150] [--step 1] [--no-window]
输出: tree/RealTime3D/output/pipeline_<ts>/
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSRC = ROOT / "tree" / "RealTime3D" / "csrc"
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    import cv2
    import torch
    import open3d as o3d
    from torch.utils.cpp_extension import load

    t0 = time.time()
    tsdf_ext = load(name="rt3d_tsdf", sources=[str(CSRC / "tsdf_kernels.cu")],
                    extra_cuda_cflags=["-O3", "--use_fast_math"])
    mc_ext = load(name="rt3d_mc", sources=[str(CSRC / "mc_kernel.cu")],
                  extra_cuda_cflags=["-O3", "--use_fast_math"])
    print(f"[rt] 扩展编译 {time.time()-t0:.1f}s", flush=True)

    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}  # c2w

    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("pipeline_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    voxel, trunc, iso = 0.02, 0.06, 0.0
    nx, ny, nz = int(8 / voxel), int(4 / voxel), int(4 / voxel)
    ox, oy, oz = -4.0, -2.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = (nx + bs - 1) // bs, (ny + bs - 1) // bs, (nz + bs - 1) // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    K = [fx, fy, cx, cy]
    Kt = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)

    vis = None
    if not args.no_window:
        vis = o3d.visualization.Visualizer()
        vis.create_window("RT3D pipeline | TSDF + incremental MC", width=1280, height=800)
        ro = vis.get_render_option()
        ro.background_color = np.array([0.08, 0.08, 0.10])
        ro.point_size = 1.0
    disp = o3d.geometry.PointCloud()
    disp_added = False
    disp_pts = np.zeros((0, 3))

    # 输出缓冲（增量 MC 结果累积到 python 侧大 mesh；简化：每 N 帧全量重建显示 mesh）
    all_verts = np.zeros((0, 3))
    all_tris = np.zeros((0, 3), dtype=np.int32)
    # 全局去重状态（GPU int64 key 表）
    g_vkeys = torch.zeros(0, dtype=torch.int64, device=dev)      # 排序顶点 key
    g_vidx = torch.zeros((0, 3), dtype=torch.float32, device=dev)  # 对应顶点坐标
    g_tkeys = torch.zeros(0, dtype=torch.int64, device=dev)      # 排序三角形 key
    g_tidx = torch.zeros((0, 3), dtype=torch.int64, device=dev)  # 三角形全局顶点索引
    C1 = 1048576
    B1 = 4398046511104
    B2 = 4194304
    n_used = 0
    integ_t, mc_t = [], []
    max_tris = 3_000_000
    display_every = 5
    t_frame = []
    RENDER_EVERY = 1
    for k in range(min(args.frames, len(frames))):
        if k % args.step != 0:
            continue
        idx = int(frames[k]["index"])
        if idx not in poses:
            continue
        tf = time.perf_counter()
        # 深度（数据集 PNG -> GPU）
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20.0:
            d /= 1000.0
        dep_gpu = torch.from_numpy(d).cuda()
        T_w2c = np.linalg.inv(poses[idx]).astype(np.float32)
        t_integ = time.perf_counter()
        tsdf_ext.integrate(dep_gpu, K, torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                           [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
        torch.cuda.synchronize()
        integ_t.append((time.perf_counter() - t_integ) * 1000)
        n_used += 1
        # 每 display_every 帧增量 MC（脏块）
        if n_used % display_every == 0:
            dirty_idx = torch.nonzero(dirty > 0).flatten().to(torch.int32)
            nd = int(dirty_idx.numel())
            if nd > 0:
                t_mc = time.perf_counter()
                out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                            dirty_idx, bxb, byb, bzb, bs, max_tris)
                torch.cuda.synchronize()
                mc_t.append((time.perf_counter() - t_mc) * 1000)
                tris = int(out[3].item())
                if tris > 0:
                    # 全局去重：顶点 key -> 全局索引；三角形 key -> 全局唯一
                    v_gpu = out[0][:tris * 3]  # (3T,3)
                    vq = torch.round(v_gpu * 10000.0).to(torch.int64)
                    vkey = (vq[:,0] + C1) * B1 + (vq[:,1] + C1) * B2 + (vq[:,2] + C1)
                    # 与已有全局 key 合并去重（sorted unique）
                    n_old = g_vkeys.numel()
                    all_vk = torch.cat([g_vkeys, vkey])
                    uniq_vk, v_inv = torch.unique(all_vk, return_inverse=True, sorted=True)
                    # 全局顶点数组重建（唯一 key 的首现坐标）
                    first = torch.full((uniq_vk.numel(),), all_vk.numel(), dtype=torch.long, device=dev)
                    pos = torch.arange(all_vk.numel(), device=dev, dtype=torch.long)
                    first.scatter_reduce_(0, v_inv, pos, reduce="amin")
                    coords = torch.cat([g_vidx, v_gpu], dim=0)[first]
                    g_vkeys = uniq_vk
                    g_vidx = coords
                    # 三角形全局顶点索引（去重后）
                    tri_glob = v_inv[(n_old + torch.arange(tris * 3, device=dev))].reshape(-1, 3)
                    tk_sorted, _ = torch.sort(tri_glob, dim=1)
                    tkey = (tk_sorted[:,0] * B1 + tk_sorted[:,1]) * B2 + tk_sorted[:,2]
                    n_old_t = g_tkeys.numel()
                    if n_old_t == 0:
                        uniq_tk, t_inv = torch.unique(tkey, return_inverse=True, sorted=True)
                        g_tkeys = uniq_tk
                        g_tidx = tri_glob[t_inv.reshape(-1)]
                    else:
                        all_tk = torch.cat([g_tkeys, tkey])
                        uniq_tk, t_inv = torch.unique(all_tk, return_inverse=True, sorted=True)
                        t_first = torch.full((uniq_tk.numel(),), all_tk.numel(), dtype=torch.long, device=dev)
                        tpos = torch.arange(all_tk.numel(), device=dev, dtype=torch.long)
                        t_first.scatter_reduce_(0, t_inv, tpos, reduce="amin")
                        # 重建三角形（首次出现的那一行）
                        # 新三角形的全局 idx：v_inv 映射
                        all_tri_glob = torch.cat([g_tidx, tri_glob], dim=0)
                        g_tidx = all_tri_glob[t_first]
                        g_tkeys = uniq_tk
                    all_verts = g_vidx.cpu().numpy()
                    all_tris = g_tidx.cpu().numpy()
                    dirty.zero_()
            # 渲染更新（累积 mesh；每 N 帧全量重建显示）
            if vis is not None and len(all_verts) > 0:
                m = o3d.geometry.TriangleMesh(
                    o3d.utility.Vector3dVector(all_verts),
                    o3d.utility.Vector3iVector(all_tris))
                m.compute_vertex_normals()
                # 累积显示点云（只追加新顶点；点云渲染比 mesh 重建快）
                new_pts = all_verts[-len(vs):] if len(vs) else np.zeros((0,3))
                D = np.array([[1,0,0],[0,-1,0],[0,0,-1]], dtype=np.float64)
                new_disp = new_pts @ D.T
                disp_pts = np.vstack([disp_pts, new_disp])
                if len(disp_pts) > 2_000_000:
                    disp_pts = disp_pts[::2]
                disp.points = o3d.utility.Vector3dVector(disp_pts)
                try:
                    disp.paint_uniform_color([0.75, 0.78, 0.85])
                except Exception:
                    pass
                if not disp_added:
                    vis.add_geometry(disp, reset_bounding_box=True)
                    disp_added = True
                    try:
                        vc = vis.get_view_control()
                        vc.set_front([0.0, 0.3, -1.0])
                        vc.set_up([0.0, 1.0, 0.0])
                        vc.set_zoom(0.6)
                    except Exception:
                        pass
                else:
                    vis.update_geometry(disp)
                vis.poll_events()
                vis.update_renderer()
        t_frame.append((time.perf_counter() - tf) * 1000)
        if n_used % 30 == 0:
            fps = 1000.0 / max(t_frame[-1], 1e-6)
            print(f"  frame={n_used} | 总 {t_frame[-1]:.1f}ms (integrate {integ_t[-1]:.2f} MC {mc_t[-1] if mc_t else 0:.2f}) "
                  f"| tris={len(all_tris)} | ~{fps:.0f}fps(含渲染)", flush=True)
    try:
        if vis is not None:
            vis.destroy_window()
    except Exception:
        pass
    # 跨帧重复率：唯一三角形数（量化顶点坐标 -> 三角形 key -> unique）
    try:
        if len(all_tris) > 0:
            import torch as _t
            q = _t.round(_t.from_numpy(all_verts).cuda() * 10000.0).to(_t.int64)
            key = (q[:, 0] + 1048576) * 4398046511104 + (q[:, 1] + 1048576) * 4194304 + (q[:, 2] + 1048576)
            tk = key[_t.from_numpy(all_tris.astype('int64')).cuda()]  # (T,3)
            tk_sorted, _ = _t.sort(tk, dim=1)
            tri_key = (tk_sorted[:, 0] * 4398046511104 + tk_sorted[:, 1]) * 4194304 + tk_sorted[:, 2]
            uniq_tri = int(_t.unique(tri_key).numel())
            print(f"[rt] 唯一三角形: {uniq_tri} / 累计 {len(all_tris)} (重复率 {1-uniq_tri/max(len(all_tris),1):.1%})", flush=True)
    except Exception as _e:
        print(f"[rt] 重复率统计失败: {_e!r}", flush=True)
    stats = dict(frames=n_used, tris=int(len(all_tris)), verts=int(len(all_verts)),
                 integ_p50=round(float(np.percentile(integ_t, 50)), 3) if integ_t else 0,
                 mc_p50=round(float(np.percentile(mc_t, 50)), 2) if mc_t else 0,
                 frame_p50=round(float(np.percentile(t_frame, 50)), 2) if t_frame else 0,
                 frame_p90=round(float(np.percentile(t_frame, 90)), 2) if t_frame else 0)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[rt] final:", json.dumps(stats), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
