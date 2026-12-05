"""RT3D 实时扫描 + 回环 + BA + 重融合（一键启动用）。

流程：
1) 实时扫描（相机 -> 位姿/TSDF/增量MC），每 N 帧保存关键帧（深度+位姿）
2) 结束：FPFH 回环检测 -> BA 位姿图优化 -> 用优化位姿重融合 -> 导出 STL/PLY + 渲染
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "RealTime3D"),
           str(ROOT / "tree" / "RoomScan"), str(ROOT / "tree" / "Oasis" / "csrc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rt3d_ext import load_rt3d_ext
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def so3_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--kf-every", type=int, default=15)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--skip-loop", action="store_true")
    args = ap.parse_args()

    import cv2
    import torch
    import open3d as o3d
    from torch.utils.cpp_extension import load
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from Pointcloud2mesh.common.types import RGBDFrame
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_tracker

    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    pose_ext = load_rt3d_ext("rt3d_pose2")

    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[scan] 相机初始化失败", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("scan_loopba_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    kf_dir = out_dir / "keyframes"
    kf_dir.mkdir(exist_ok=True)
    kf_depth_dir = out_dir / "keyframes_depth"
    kf_depth_dir.mkdir(exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(dict(fx=fx, fy=fy, cx=cx, cy=cy,
                                                       width=W, height=H)), encoding="utf-8")

    # tracker（完整位姿）
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.tracking_camera = CameraIntrinsics(W // 4, H // 4, fx / 4, fy / 4, cx / 4, cy / 4)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = True
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    tracker = build_tracker(cfg)
    tracker.loop_closure = None
    tracker.preprocessor.depth_edge_filter_enable = False

    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    Hb = torch.zeros(42, device=dev)
    prev_d = None
    T_c2w = np.eye(4)
    lost = 0
    n = 0
    kf_poses = []      # 关键帧位姿（c2w）
    kf_depths = []     # 关键帧深度（H,W float 米）
    kf_idx = []
    vis = None
    if not args.no_window:
        vis = o3d.visualization.Visualizer()
        vis.create_window("RT3D scan (loop+BA pipeline)", width=1100, height=750)
        vis.get_render_option().background_color = np.array([0.08, 0.08, 0.10])
    disp = o3d.geometry.TriangleMesh()
    disp_added = False
    disp_pts = np.zeros((0, 3))
    t0 = time.perf_counter()
    print("[scan] 开始扫描（慢速覆盖房间；ESC/Ctrl+C 结束）...", flush=True)
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = np.asarray(pkt["depth"], dtype=np.float32)
            if depth.max() > 20.0:
                depth /= 1000.0
            if float((depth > 0.15).mean()) < 0.05:
                continue
            d_gpu = torch.from_numpy(depth).cuda()
            # 位姿：tracker（失败 -> CUDA ICP 兜底）
            ok = False
            try:
                frame = RGBDFrame(frame_id=int(pkt["frame_id"]), device_timestamp=float(pkt["timestamp"]) / 1e6,
                                  host_timestamp=None, color=np.asarray(pkt.get("color_rgb")),
                                  depth=np.asarray(pkt["depth"]).astype(np.uint16),
                                  mask=(np.asarray(pkt["depth"]) > 0).astype(np.uint8),
                                  extras={"imu_samples": pkt.get("imu_samples") or []})
                tr = tracker.track(frame)
                if getattr(tr, "mode", "ok") != "lost":
                    T_c2w = np.linalg.inv(np.asarray(tr.T_wc, dtype=np.float64))
                    ok = True
                    lost = 0
                else:
                    lost += 1
            except Exception:
                lost += 1
            if not ok and prev_d is not None:
                valid = np.argwhere((depth > 0.2) & (depth < 4.0))
                if len(valid) >= 100:
                    sel = valid[:: max(1, len(valid) // 3000)][:3000]
                    vv, uu = sel[:, 0], sel[:, 1]
                    zz = depth[vv, uu]
                    pts = np.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz], axis=1).astype(np.float32)
                    cur_pts = torch.from_numpy(pts).cuda()
                    T_rel = np.eye(4, dtype=np.float32)
                    for _ in range(3):
                        Hb.zero_()
                        pose_ext.icp_v2(cur_pts, prev_d, torch.from_numpy(T_rel).cuda(), fx, fy, cx, cy, Hb)
                        hb = Hb.cpu().numpy()
                        Hm = hb[:36].reshape(6, 6)
                        b = hb[36:42]
                        try:
                            dx = np.linalg.solve(Hm + np.eye(6) * 1e-4, -b)
                        except Exception:
                            dx = np.zeros(6)
                        dT = np.eye(4)
                        dT[:3, :3] = so3_exp(dx[:3])
                        dT[:3, 3] = dx[3:]
                        T_rel = (dT @ T_rel).astype(np.float32)
                    T_c2w = T_c2w @ np.linalg.inv(T_rel.astype(np.float64))
            prev_d = d_gpu
            T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
            tsdf_ext.integrate(d_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                               [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
            torch.cuda.synchronize()
            n += 1
            # 关键帧
            if n % args.kf_every == 0:
                kf_poses.append(T_c2w.copy())
                kf_depths.append(depth.copy())
                kf_idx.append(n)
                kfi = len(kf_poses) - 1
                cv2.imencode(".jpg", cv2.cvtColor(np.asarray(pkt.get("color_rgb")), cv2.COLOR_RGB2BGR))[1].tofile(
                    str(kf_dir / f"{kfi:05d}.jpg"))
                cv2.imencode(".png", (depth * 1000).astype(np.uint16))[1].tofile(
                    str(kf_depth_dir / f"{kfi:05d}.png"))
            # 显示（每 20 帧）：三角形白模网格（去重 + 法线）
            if vis is not None and n % 20 == 0:
                try:
                    dirty_idx = torch.nonzero(dirty > 0).flatten().to(torch.int32)
                    if dirty_idx.numel() > 0:
                        out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                                    dirty_idx[:800], bxb, byb, bzb, bs, 800000)
                        tris = int(out[3].item())
                        if tris > 0:
                            v_gpu = out[0][:tris * 3]
                            q = torch.round(v_gpu * 10000.0).to(torch.int64)
                            key = (q[:, 0] + 1048576) * 4398046511104 + (q[:, 1] + 1048576) * 4194304 + (q[:, 2] + 1048576)
                            uniq_key, inv = torch.unique(key, return_inverse=True, sorted=True)
                            first = torch.full((uniq_key.numel(),), inv.numel(), dtype=torch.long, device=inv.device)
                            first.scatter_reduce_(0, inv, torch.arange(inv.numel(), device=inv.device), reduce="amin")
                            vs = v_gpu[first].cpu().numpy()
                            fs = inv.cpu().numpy().reshape(-1, 3)
                            D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
                            vs = vs @ D.T
                            disp.vertices = o3d.utility.Vector3dVector(vs)
                            disp.triangles = o3d.utility.Vector3iVector(fs)
                            try:
                                disp.compute_vertex_normals()
                            except Exception:
                                pass
                            try:
                                # 实时语义着色（占用语义）：地=灰 顶=白 墙=蓝 家具=橙
                                tri = vs[fs]
                                fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                                fl = np.linalg.norm(fn, axis=1, keepdims=True)
                                fn = fn / np.maximum(fl, 1e-12)
                                # 显示系 Y 上（mesh 已乘 D），地面法线 = +Y
                                vny = fn[:, 1]
                                vcol = np.zeros((len(vs), 3))
                                vcol[:] = [0.85, 0.86, 0.92]
                                # 逐面着色 -> 顶点（按面标签投票）
                                lab = np.full(len(fs), 3, dtype=np.int8)
                                lab[vny > 0.6] = 0      # 地面
                                lab[vny < -0.6] = 1     # 顶
                                lab[np.abs(vny) < 0.35] = 2  # 墙
                                colors = np.array([[0.72, 0.72, 0.72],   # 地
                                                   [0.95, 0.95, 0.98],   # 顶
                                                   [0.55, 0.70, 0.95],   # 墙
                                                   [0.95, 0.65, 0.35]])  # 家具
                                vcol[:] = colors[lab].mean(axis=0) if len(fs) else vcol
                                for i in range(len(fs)):
                                    vcol[fs[i]] = colors[lab[i]]
                                disp.vertex_colors = o3d.utility.Vector3dVector(vcol)
                            except Exception:
                                try:
                                    disp.paint_uniform_color([0.85, 0.86, 0.92])
                                except Exception:
                                    pass
                            if not disp_added:
                                vis.add_geometry(disp, reset_bounding_box=True)
                                disp_added = True
                                try:
                                    vc = vis.get_view_control()
                                    vc.set_front([0.0, 0.3, -1.0])
                                    vc.set_up([0.0, 1.0, 0.0])
                                    vc.set_zoom(0.5)
                                except Exception:
                                    pass
                            else:
                                vis.update_geometry(disp)
                        dirty.zero_()
                    vis.poll_events()
                    vis.update_renderer()
                except Exception:
                    pass
            if n % 60 == 0:
                print(f"  n={n} 关键帧={len(kf_poses)} lost={lost} | {n / max(time.perf_counter() - t0, 1e-9):.0f}fps", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if vis is not None:
                vis.destroy_window()
        except Exception:
            pass
        try:
            sc.close()
        except Exception:
            pass
    print(f"[scan] 结束: {n} 帧, {len(kf_poses)} 关键帧", flush=True)

    # ===== 回环 + BA =====
    traj = [dict(index=i, T_wc=p.tolist()) for i, p in enumerate(kf_poses)]
    (out_dir / "traj_raw.json").write_text(json.dumps(traj), encoding="utf-8")
    if (not args.skip_loop) and len(kf_poses) >= 8:
        try:
            from cv_loop_closure import keyframe_cloud
            loops = []
            t0 = time.perf_counter()
            nk = len(kf_poses)
            clouds = [keyframe_cloud(kf_depths[i], fx, fy, cx, cy) for i in range(nk)]
            from scipy.spatial import cKDTree
            pos = np.stack([p[:3, 3] for p in kf_poses])
            tree = cKDTree(pos)
            for i in range(nk):
                cand = tree.query_ball_point(pos[i], 2.0)
                best = None
                for j in cand:
                    if j <= i + 5:
                        continue
                    try:
                        A = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clouds[i]))
                        B = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clouds[j]))
                        T_init = np.linalg.inv(kf_poses[i]) @ kf_poses[j]
                        reg = o3d.pipelines.registration.registration_icp(
                            B, A, 0.12, T_init,
                            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15))
                        if reg.fitness > 0.35 and reg.inlier_rmse < 0.08:
                            score = reg.fitness / max(reg.inlier_rmse, 1e-3)
                            if best is None or score > best[0]:
                                best = (score, j, np.asarray(reg.transformation))
                    except Exception:
                        continue
                if best is not None:
                    loops.append(dict(a=i, b=best[1], T_rel=best[2].tolist(), weight=2.0))
            print(f"[loop] 回环 {len(loops)} 个 ({time.perf_counter()-t0:.1f}s)", flush=True)
            from cv_ba import optimize_pose_graph, inv_se3
            edges = [(k, k + 1, inv_se3(kf_poses[k]) @ kf_poses[k + 1], 1.0) for k in range(nk - 1)]
            for lp in loops:
                edges.append((lp["a"], lp["b"], np.asarray(lp["T_rel"], dtype=np.float64), 2.0))
            poses_opt, r0, r1 = optimize_pose_graph(kf_poses, edges)
            print(f"[ba] 残差 {r0:.3f} -> {r1:.3f}", flush=True)
            (out_dir / "traj_ba.json").write_text(
                json.dumps([dict(index=i, T_wc=p.tolist()) for i, p in enumerate(poses_opt)]), encoding="utf-8")
            # 重融合（优化位姿 + 关键帧深度）
            tsdf.zero_()
            weight.zero_()
            for i, dep in enumerate(kf_depths):
                d_gpu = torch.from_numpy(dep).cuda()
                T_w2c = np.linalg.inv(poses_opt[i]).astype(np.float32)
                tsdf_ext.integrate(d_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                                   [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
            torch.cuda.synchronize()
            w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
            all_blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
            out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                        all_blocks, bxb, byb, bzb, bs, 6_000_000)
            tris = int(out[3].item())
            V = out[0][:tris * 3].cpu().numpy()
            F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
            q = np.round(V * 10000.0).astype(np.int64)
            uniq, inv = np.unique(q, axis=0, return_inverse=True)
            Vd = uniq.astype(np.float64) / 10000.0
            Fd = inv.reshape(-1, 3).astype(np.int64)
            from pointcloud_to_mesh import _write_stl, _write_ply
            _write_stl(out_dir / "mesh_ba.stl", Vd, Fd)
            _write_ply(out_dir / "mesh_ba.ply", Vd, np.zeros_like(Vd), Fd)
            from rt3d_verify import render_mesh
            D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
            render_mesh(Vd @ D.T, Fd[::12], out_dir / "render_ba.png", 1200, 30, 25)
            print(f"[ba] 重融合导出: verts={len(Vd)} tris={len(Fd)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback
            print(f"[ba] 回环/BA 失败: {exc!r}", flush=True)
            traceback.print_exc()
    print(f"[scan] 输出: {out_dir}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
