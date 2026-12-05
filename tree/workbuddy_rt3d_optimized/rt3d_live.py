"""RT3D 端到端实时管线：相机 → CUDA ICP 位姿 → CUDA TSDF → 增量 MC → 显示/导出。

用法: python rt3d_live.py [--seconds 15] [--no-window] [--voxel 0.02]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "RealTime3D"),
           str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rt3d_ext import load_rt3d_ext
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def so3exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--pts", type=int, default=3000)
    ap.add_argument("--max-blocks", type=int, default=400, help="每帧 MC 最多处理的脏块数")
    ap.add_argument("--shm", action="store_true", help="写共享内存给 Unity/UE VR 渲染")
    args = ap.parse_args()

    import cv2
    import torch
    import open3d as o3d
    from torch.utils.cpp_extension import load
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    pose_ext = load_rt3d_ext("rt3d_pose2")

    # 工作区 tracker（完整位姿：f2m + IMU + 丢失恢复；数据集/bench 已验证）
    from Pointcloud2mesh.common.types import RGBDFrame
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_tracker
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(640, 400, fx_cal := 304.95, 305.06, 323.66, 200.79)
    cfg.tracking_camera = CameraIntrinsics(160, 100, fx_cal / 4, 305.06 / 4, 323.66 / 4, 200.79 / 4)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = True
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    tracker = build_tracker(cfg)
    tracker.loop_closure = None
    tracker.preprocessor.depth_edge_filter_enable = False
    try:
        import oasis_fast
        import numpy as _np
        from Pointcloud2mesh.tracking.tracker import Tracker as _TC

        def _fast_make_depth_pcd(self, rgbd, frame_id=None):
            depth = _np.asarray(rgbd.depth)
            K = _np.asarray(self.preprocessor.get_intrinsic().intrinsic_matrix)
            dmax = float(_np.max(depth)) if depth.size else 0.0
            scale = 1000.0 if dmax > 20.0 else 1.0
            pts, nrm = oasis_fast.depth_to_points(
                _np.ascontiguousarray(depth, dtype=_np.float32), float(K[0, 0]), float(K[1, 1]),
                float(K[0, 2]), float(K[1, 2]), scale,
                float(self.preprocessor.depth_trunc), 2, False)
            if len(pts) == 0:
                return None, {"reason": "cpp_empty"}
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(_np.float64))
            return pcd, {"reason": "ok_cpp"}

        _TC._make_depth_pcd = _fast_make_depth_pcd
        print("[rt-live] tracker C++ 加速已启用", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[rt-live] tracker C++ 不可用: {exc!r}", flush=True)
    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[rt-live] 相机初始化失败", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]

    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(8 / voxel), int(4 / voxel), int(4 / voxel)
    ox, oy, oz = -4.0, -2.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = (nx + bs - 1) // bs, (ny + bs - 1) // bs, (nz + bs - 1) // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    Hb = torch.zeros(42, device=dev)
    prev_d = None

    vis = None
    if not args.no_window:
        vis = o3d.visualization.Visualizer()
        vis.create_window("RT3D live (ms pipeline)", width=1100, height=750)
        ro = vis.get_render_option()
        ro.background_color = np.array([0.08, 0.08, 0.10])
        ro.point_size = 2.0
    disp = o3d.geometry.PointCloud()
    disp_added = False
    disp_pts = np.zeros((0, 3))
    # [workbuddy-fix] SHM 专用累积 mesh：顶点(世界坐标)与三角索引同一空间，避免索引错位
    shm_verts = np.zeros((0, 3), dtype=np.float32)
    shm_faces = np.zeros((0, 3), dtype=np.int32)

    shm_writer = None
    if args.shm:
        from rt3d_shm import SharedMeshWriter
        shm_writer = SharedMeshWriter()
        print("[rt-live] 共享内存写端已启动", flush=True)
    # 位姿链（相机系 c2w）+ IMU 旋转先验 + 丢失检测
    T_c2w = np.eye(4)
    R_imu = np.eye(3)          # IMU 旋转积分（相机系）
    lost_frames = 0            # 连续丢失帧数
    skip_integrate = 0         # 丢失恢复后跳过融合帧数
    prev_t_imu = time.perf_counter()
    gyro_last = np.zeros(3)
    t0 = time.perf_counter()
    n = 0
    integ, mcs, frames = [], [], []
    last_v = []
    f_prev = None
    try:
        while time.perf_counter() - t0 < args.seconds:
            tf = time.perf_counter()
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = np.asarray(pkt["depth"], dtype=np.float32)
            if depth.max() > 20.0:
                depth /= 1000.0
            # 深度有效性检查（避免无效深度导致丢失/碎片）
            valid_ratio = float((depth > 0.15).mean())
            if valid_ratio < 0.05:
                if n % 30 == 0:
                    print(f"[rt-live] 深度有效仅 {valid_ratio*100:.1f}%（相机可能对着白墙/遮挡/超距）"
                          f" -> 请对着有纹理的房间表面（0.3-3m）", flush=True)
                continue
            d_gpu = torch.from_numpy(np.ascontiguousarray(depth)).cuda()
            # IMU 陀螺积分（旋转先验）
            now_imu = time.perf_counter()
            dt_imu = max(1e-3, min(now_imu - prev_t_imu, 0.2))
            prev_t_imu = now_imu
            try:
                imu = pkt.get("imu_samples") or []
                gs = [x for x in imu if str(x.get("kind", "")) == "gyro"]
                if gs:
                    gyro_last = np.array([float(v) for v in gs[-1]["xyz"]], dtype=np.float64)
            except Exception:
                pass
            if np.linalg.norm(gyro_last) > 1e-6:
                R_imu = R_imu @ so3exp(gyro_last * dt_imu)
            # 位姿：工作区 tracker（完整 SLAM）
            _tracker_ok = False
            try:
                _frame = RGBDFrame(frame_id=int(pkt["frame_id"]),
                                   device_timestamp=float(pkt["timestamp"]) / 1e6,
                                   host_timestamp=None, color=np.asarray(pkt.get("color_rgb")),
                                   depth=np.asarray(pkt["depth"]).astype(np.uint16),
                                   mask=(np.asarray(pkt["depth"]) > 0).astype(np.uint8),
                                   extras={"imu_samples": pkt.get("imu_samples") or []})
                _tr = tracker.track(_frame)
                if getattr(_tr, "mode", "ok") == "lost":
                    lost_frames += 1
                    if lost_frames >= 10:
                        try:
                            tracker.reset()
                        except Exception:
                            pass
                        lost_frames = 0
                else:
                    lost_frames = 0
                    T_c2w = np.linalg.inv(np.asarray(_tr.T_wc, dtype=np.float64))
                    _tracker_ok = True
                    if n < 3:
                        print(f"[rt-live] track ok mode={getattr(_tr,'mode','?')}", flush=True)
            except Exception as _exc:
                lost_frames += 1
                if n < 5:
                    print(f"[rt-live] tracker 异常: {_exc!r}", flush=True)
            # tracker 失败 -> CUDA 帧间 ICP 兜底
            if not _tracker_ok and prev_d is not None:
                valid = np.argwhere((depth > 0.2) & (depth < 4.0))
                if len(valid) >= 100:
                    sel = valid[:: max(1, len(valid) // args.pts)][: args.pts]
                    vv, uu = sel[:, 0], sel[:, 1]
                    zz = depth[vv, uu]
                    pts = np.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz], axis=1).astype(np.float32)
                    cur_pts = torch.from_numpy(pts).cuda()
                    # ICP 初值：IMU 陀螺积分旋转（快速运动时更稳）
                    T_rel = np.eye(4, dtype=np.float32)
                    T_rel[:3, :3] = R_imu.astype(np.float32)  # 当前帧 -> 上一帧（近似）
                    for _ in range(3):
                        Hb.zero_()
                        pose_ext.icp_v2(cur_pts, prev_d, torch.from_numpy(T_rel).cuda(), fx, fy, cx, cy, Hb)
                        hb = Hb.cpu().numpy()
                        Hm = hb[:36].reshape(6, 6)
                        b = hb[36:42]
                        # [workbuddy-note] 实测：对称化 Hm 会使 ICP 帧间误差 0.34cm→0.69cm（退化），故保留原样
                        try:
                            dx = np.linalg.solve(Hm + np.eye(6) * 1e-4, -b)
                        except Exception:
                            dx = np.zeros(6)
                        dT = np.eye(4)
                        dT[:3, :3] = so3exp(dx[:3])
                        dT[:3, 3] = dx[3:]
                        T_rel = (dT @ T_rel).astype(np.float32)
                    # 丢失检测：若 ICP 增量为零/异常大 -> 放弃本帧位姿更新，跳过融合
                    tvec = T_rel[:3, 3]
                    if np.linalg.norm(tvec) > 0.3:
                        lost_frames += 1
                        T_rel = np.eye(4, dtype=np.float32)
                        R_imu = T_c2w[:3, :3].copy()  # 重置 IMU 旋转到当前位姿
                    else:
                        lost_frames = 0
                    T_c2w = T_c2w @ np.linalg.inv(T_rel.astype(np.float64))
                    R_imu = T_c2w[:3, :3].copy()  # 与位姿同步（避免 IMU 漂移累积）
            if lost_frames >= 3:
                skip_integrate = 5
                lost_frames = 0
            if skip_integrate > 0:
                skip_integrate -= 1
                frames.append((time.perf_counter() - tf) * 1000)
                continue
            T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
            ti = time.perf_counter()
            tsdf_ext.integrate(d_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(),
                               tsdf, weight, [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
            torch.cuda.synchronize()
            integ.append((time.perf_counter() - ti) * 1000)
            prev_d = d_gpu
            n += 1
            # 增量 MC（每 5 帧）
            if n % 5 == 0:
                tm = time.perf_counter()
                dirty_idx = torch.nonzero(dirty > 0).flatten().to(torch.int32)
                if dirty_idx.numel() > 0:
                    # 限制每帧处理块数（其余保留脏标记到下帧）
                    n_take = min(int(dirty_idx.numel()), args.max_blocks)
                    dirty_batch = dirty_idx[:n_take]
                    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                                dirty_batch, bxb, byb, bzb, bs, 3_000_000)
                    torch.cuda.synchronize()
                    mcs.append((time.perf_counter() - tm) * 1000)
                    tris = int(out[3].item())
                    if tris > 0:
                        v_gpu = out[0][:tris * 3]
                        q = torch.round(v_gpu * 10000.0).to(torch.int64)
                        key = (q[:, 0] + 1048576) * 4398046511104 + (q[:, 1] + 1048576) * 4194304 + (q[:, 2] + 1048576)
                        uniq_key, inv = torch.unique(key, return_inverse=True, sorted=True)
                        first = torch.full((uniq_key.numel(),), inv.numel(), dtype=torch.long, device=dev)
                        first.scatter_reduce_(0, inv, torch.arange(inv.numel(), device=dev), reduce="amin")
                        vs = v_gpu[first].cpu().numpy().astype(np.float32)
                        fs = inv.cpu().numpy().reshape(-1, 3).astype(np.int32)
                        # [workbuddy-fix] 追加到 SHM mesh：顶点去重后 + 三角加顶点偏移（同一坐标系）
                        if shm_writer is not None:
                            base = len(shm_verts)
                            shm_verts = np.concatenate([shm_verts, vs], axis=0)
                            shm_faces = np.concatenate([shm_faces, fs + base], axis=0)
                            if len(shm_verts) > 500_000:
                                # 超限保护：清空重来（保持顶点/三角空间一致）
                                shm_verts = np.zeros((0, 3), dtype=np.float32)
                                shm_faces = np.zeros((0, 3), dtype=np.int32)
                        # 显示：只保留最近添加块的顶点（简化：新顶点直接显示）
                        D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
                        new_disp = vs @ D.T
                        disp_pts = np.vstack([disp_pts, new_disp])
                        if len(disp_pts) > 600_000:
                            disp_pts = disp_pts[::2]
                        if vis is not None and (n // 5) % 2 == 0:
                            disp.points = o3d.utility.Vector3dVector(disp_pts)
                            try:
                                disp.paint_uniform_color([0.72, 0.76, 0.85])
                            except Exception:
                                pass
                            if not disp_added:
                                vis.add_geometry(disp, reset_bounding_box=True)
                                disp_added = True
                            else:
                                vis.update_geometry(disp)
                            vis.poll_events()
                            vis.update_renderer()
                    dirty[dirty_batch] = 0  # 只清已处理的块
                    if shm_writer is not None:
                        try:
                            # [workbuddy-fix] 写累积 mesh：顶点与三角来自同一去重空间 + 位姿
                            shm_writer.write(shm_verts.reshape(-1, 3), shm_faces.reshape(-1, 3), T_c2w)
                        except Exception as exc:
                            print(f"[rt-live] SHM 写入失败: {exc!r}", flush=True)
            frames.append((time.perf_counter() - tf) * 1000)
            if n % 20 == 0:
                print(f"  n={n} | integrate={np.median(integ[-20:]):.2f}ms mc={np.median(mcs[-10:]) if mcs else 0:.2f}ms "
                      f"| frame p50={np.median(frames[-20:]):.1f}ms | pts={len(disp_pts)}", flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[rt-live] 异常: {exc!r}", flush=True)
        traceback.print_exc()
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
        # 导出最终 mesh（全量 MC）
        try:
            w3 = weight.reshape(nx, ny, nz)
            wb = w3.reshape(bxb, bs, byb, bs, bzb, bs)
            block_any = wb.any(dim=1).any(dim=2).any(dim=3).flatten()
            all_blocks = torch.nonzero(block_any).flatten().to(torch.int32)
            print(f"[rt-live] 导出: {int(all_blocks.numel())} 块", flush=True)
            out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                        all_blocks, bxb, byb, bzb, bs, 4_000_000)
            tris = int(out[3].item())
            if tris > 0:
                v = out[0][:tris * 3].cpu().numpy()
                f = out[2][:tris * 3].cpu().numpy().reshape(-1, 3)
                out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("live_" + time.strftime("%Y%m%d_%H%M%S"))
                out_dir.mkdir(parents=True, exist_ok=True)
                # 快速二进制 STL/PLY
                from pointcloud_to_mesh import _write_stl, _write_ply
                _write_stl(out_dir / "mesh.stl", v.astype(np.float64), f.astype(np.int64))
                Vn = np.zeros_like(v)
                _write_ply(out_dir / "mesh.ply", v.astype(np.float64), Vn.astype(np.float64), f.astype(np.int64))
                stats = dict(frames=n, tris=tris,
                             integ_p50=round(float(np.median(integ)), 2) if integ else 0,
                             mc_p50=round(float(np.median(mcs)), 2) if mcs else 0,
                             frame_p50=round(float(np.median(frames)), 2) if frames else 0)
                (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
                print(f"[rt-live] 导出 {out_dir} | {json.dumps(stats)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[rt-live] 导出失败: {exc!r}", flush=True)
        print(f"[rt-live] 结束 {n} 帧", flush=True)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
