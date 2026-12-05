"""RoomScan：实时房间扫描 -> 白模 mesh -> 导出 STL/OBJ/PLY。

流程（实时）：
  相机 30fps -> tracker 位姿（w2c，C++ 加速）-> Open3D VBG（CUDA）TSDF 融合
  -> 每 N 帧提取 mesh 实时显示 -> ESC 结束导出干净白模（STL/OBJ/PLY）

重点：几何/白模，不做材质。位姿用工作区 VO（之前验证：相邻帧重投影对齐 98.5%）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "Oasis" / "csrc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0, help="扫描秒数（0=ESC 退出）")
    ap.add_argument("--voxel", type=float, default=0.01, help="体素尺寸（0.01=1cm 精细；0.02=2cm 快速）")
    ap.add_argument("--block-count", type=int, default=60000, help="TSDF 块数（1cm 体素显存有限）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--icp-every", type=int, default=10, help="每 N 帧做一次帧-地图 ICP 精修")
    ap.add_argument("--display-every", type=int, default=120, help="每 N 帧更新一次显示 mesh")
    ap.add_argument("--no-window", action="store_true", help="无窗口模式（后台测试）")
    args = ap.parse_args()

    import open3d as o3d
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from Pointcloud2mesh.common.types import RGBDFrame
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_tracker

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out) if args.out else (ROOT / "tree" / "RoomScan" / "output" / stamp)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 相机
    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[scan] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]

    # tracker（VO 位姿，C++ 点云加速）
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.tracking_camera = CameraIntrinsics(W // 4, H // 4, fx / 4, fy / 4, cx / 4, cy / 4)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = False
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    tracker = build_tracker(cfg)
    # 在线回环闭合（长距离移动时防漂移；稍慢但必要）
    try:
        from Pointcloud2mesh.tracking.loop_closure import CpuLoopClosure
        tracker.loop_closure = CpuLoopClosure()
        print("[scan] 在线回环闭合已启用", flush=True)
    except Exception:
        tracker.loop_closure = None
    tracker.preprocessor.depth_edge_filter_enable = False
    try:
        import oasis_fast
        import numpy as _np
        from Pointcloud2mesh.tracking.tracker import Tracker as _TrackerCls

        def _fast_make_depth_pcd(self, rgbd, frame_id=None):
            depth = _np.asarray(rgbd.depth)
            K = self.preprocessor.get_intrinsic()
            k = _np.asarray(K.intrinsic_matrix)
            fxx, fyy = float(k[0][0]), float(k[1][1])
            cxx, cyy = float(k[0][2]), float(k[1][2])
            dmax = float(_np.max(depth)) if depth.size else 0.0
            scale = 1000.0 if dmax > 20.0 else 1.0
            trunc = float(self.preprocessor.depth_trunc)
            pts, nrm = oasis_fast.depth_to_points(
                _np.ascontiguousarray(depth, dtype=_np.float32), fxx, fyy, cxx, cyy,
                scale, trunc, 2, True)
            if len(pts) == 0:
                return None, {"reason": "cpp_empty"}
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(_np.float64))
            pcd.normals = o3d.utility.Vector3dVector(nrm.astype(_np.float64))
            return pcd, {"reason": "ok_cpp"}

        _TrackerCls._make_depth_pcd = _fast_make_depth_pcd
        print("[scan] C++ 加速已启用", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[scan] C++ 加速不可用: {exc!r}", flush=True)

    # VBG（CUDA TSDF）
    dev = o3d.core.Device("CUDA:0")
    # 白模只要几何 -> 只存 tsdf/weight（颜色不占显存，可支持更大空间）
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=args.voxel, block_resolution=16, block_count=args.block_count, device=dev)
    K = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)

    # 实时显示窗口（累积白模）
    vis = None
    if not args.no_window:
        vis = o3d.visualization.Visualizer()
        vis.create_window("Oasis RoomScan (accumulated white mesh)", width=1280, height=800)
    if vis is not None:
        try:
            ro = vis.get_render_option()
            ro.background_color = np.array([0.09, 0.09, 0.11])
            ro.mesh_show_back_face = True
            ro.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
        except Exception:
            pass
    disp = o3d.geometry.TriangleMesh()
    disp_added = False
    # 累积点云（世界系，用于帧-地图 ICP 精修 = frame-to-model 简化）
    map_pcd = o3d.geometry.PointCloud()
    _map_pts = []
    n = 0
    vo_fail = 0
    t0 = time.perf_counter()
    last_print = 0.0
    integ_ms = []
    print(f"[scan] 开始扫描（ESC 结束），输出: {out_dir}", flush=True)
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            frame = RGBDFrame(frame_id=int(pkt["frame_id"]),
                              device_timestamp=float(pkt["timestamp"]) / 1e6,
                              host_timestamp=None, color=pkt.get("color_rgb"),
                              depth=np.asarray(pkt["depth"]).astype(np.uint16),
                              mask=(np.asarray(pkt["depth"]) > 0).astype(np.uint8), extras={"imu_samples": pkt.get("imu_samples") or []})
            try:
                tracking = tracker.track(frame)
            except Exception:
                vo_fail += 1
                if vo_fail >= 10:
                    try:
                        tracker.reset()
                        print("[scan] VO 丢失 -> tracker.reset() 重新初始化", flush=True)
                    except Exception:
                        pass
                    vo_fail = 0
                continue
            if getattr(tracking, "mode", "ok") == "lost":
                vo_fail += 1
                if vo_fail >= 10:
                    try:
                        tracker.reset()
                        print("[scan] VO 丢失 -> tracker.reset() 重新初始化", flush=True)
                    except Exception:
                        pass
                    vo_fail = 0
                continue
            vo_fail = 0
            T_w2c = np.asarray(tracking.T_wc, dtype=np.float64)  # w2c（VBG 需要）
            # 帧-地图 ICP 精修（可移动时把当前帧对到已建地图 -> 减少累积漂移）
            if args.icp_every > 0 and n > 0 and n % args.icp_every == 0 and len(_map_pts) > 3:
                try:
                    T_c2w = np.linalg.inv(T_w2c)
                    depth_m0 = np.asarray(pkt["depth"], dtype=np.float32) / 1000.0
                    stride0 = 4
                    d0 = depth_m0[::stride0, ::stride0]
                    yy0, xx0 = np.mgrid[0:H:stride0, 0:W:stride0]
                    m0 = (d0 > 0.15) & (d0 <= 4.0)
                    if m0.sum() > 200:
                        z0 = d0[m0]
                        X0 = (xx0[m0] - cx) * z0 / fx
                        Y0 = (yy0[m0] - cy) * z0 / fy
                        pc0 = np.stack([X0, Y0, z0], axis=1).astype(np.float64)
                        pw0 = pc0 @ T_c2w[:3, :3].T + T_c2w[:3, 3]
                        src = o3d.geometry.PointCloud()
                        src.points = o3d.utility.Vector3dVector(pw0)
                        tgt = o3d.geometry.PointCloud()
                        tgt.points = o3d.utility.Vector3dVector(np.vstack(_map_pts[-20:]))
                        tgt = tgt.voxel_down_sample(0.06)
                        if len(tgt.points) > 500:
                            reg = o3d.pipelines.registration.registration_icp(
                                src, tgt, 0.25, np.eye(4),
                                o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15))
                            if reg.fitness > 0.5 and reg.inlier_rmse < 0.06:
                                # 修正：新 c2w = T_corr @ c2w
                                T_c2w_new = np.asarray(reg.transformation) @ T_c2w
                                T_w2c = np.linalg.inv(T_c2w_new)
                                icp_fix = 1
                except Exception:
                    pass
            depth_m = np.asarray(pkt["depth"], dtype=np.float32) / 1000.0
            color = np.asarray(pkt.get("color_rgb"), dtype=np.float32) / 255.0
            if color.shape[:2] != (H, W):
                continue
            # 累积点云（帧-地图 ICP 用）
            try:
                depth_ms = depth_m
                stride_m = 8 if n % 2 else 10**9  # 偶数帧才累积
                dm = depth_ms[::stride_m, ::stride_m]
                yym, xxm = np.mgrid[0:H:stride_m, 0:W:stride_m]
                mm = (dm > 0.15) & (dm <= 4.0)
                if mm.sum() > 100:
                    zm = dm[mm]
                    Xm = (xxm[mm] - cx) * zm / fx
                    Ym = (yym[mm] - cy) * zm / fy
                    pcm = np.stack([Xm, Ym, zm], axis=1).astype(np.float64)
                    T_c2w_m = np.linalg.inv(T_w2c)
                    pwm = pcm @ T_c2w_m[:3, :3].T + T_c2w_m[:3, 3]
                    _map_pts.append(pwm)
                    if len(_map_pts) > 100:
                        _map_pts.pop(0)
            except Exception:
                pass
            depth_t = o3d.t.geometry.Image(o3d.core.Tensor(depth_m, device=dev))
            extr = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
            t1 = time.perf_counter()
            try:
                blocks = vbg.compute_unique_block_coordinates(
                    depth_t, K, extr, depth_scale=1.0, depth_max=4.0, trunc_voxel_multiplier=2.5)
                vbg.integrate(blocks, depth_t, K, extr,
                              depth_scale=1.0, depth_max=4.0, trunc_voxel_multiplier=2.5)
            except Exception as exc:  # noqa: BLE001
                if n % 100 == 0:
                    print(f"[scan] integrate failed: {exc!r}", flush=True)
            integ_ms.append((time.perf_counter() - t1) * 1000)
            n += 1
            # 每 30 帧更新显示 mesh
            if n % max(10, args.display_every) == 0:
                try:
                    m = vbg.extract_triangle_mesh().to_legacy()
                    m.compute_vertex_normals()
                    # 世界系 -> 显示 Y-up（与世界一致：直接用，Open3D 默认 Y-up 显示）
                    m.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                         dtype=np.float64))
                    disp.vertices = m.vertices
                    disp.triangles = m.triangles
                    try:
                        disp.paint_uniform_color([0.75, 0.78, 0.82])
                    except Exception:
                        pass
                    if not disp_added:
                        vis.add_geometry(disp, reset_bounding_box=True)
                        disp_added = True
                        try:
                            vc = vis.get_view_control()
                            vc.set_front([0.0, 0.0, -1.0])
                            vc.set_up([0.0, 1.0, 0.0])
                            vc.set_zoom(0.7)
                        except Exception:
                            pass
                    else:
                        vis.update_geometry(disp)
                except Exception:
                    pass
            if vis is not None:
                try:
                    if not vis.poll_events():
                        break
                    vis.update_renderer()
                except Exception:
                    pass
            now = time.perf_counter()
            if now - last_print >= 2.0:
                last_print = now
                fps = n / max(now - t0, 1e-9)
                med = float(np.median(integ_ms[-50:])) if integ_ms else 0.0
                title = f"RoomScan | {n} frames | {fps:.1f} fps | integrate {med:.1f} ms"
                try:
                    import ctypes
                    hwnd = ctypes.windll.user32.FindWindowW(None, "Oasis RoomScan (accumulated white mesh)")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"  {title}", flush=True)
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
        # 导出白模
        try:
            mesh = vbg.extract_triangle_mesh().to_legacy()
            print(f"[scan] 提取 mesh: verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
            # 去碎片（连通域 <200 面移除）
            try:
                labels, counts, _ = mesh.cluster_connected_triangles()
                keep = np.asarray(counts) >= 200
                tri_keep = keep[np.asarray(labels)]
                mesh.remove_triangles_by_mask(~tri_keep)
                mesh.remove_unreferenced_vertices()
                print(f"[scan] 去碎片: verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
            except Exception:
                pass
            # 平滑（可选，Taubin 轻量）
            try:
                mesh = mesh.filter_smooth_taubin(number_of_iterations=3, lambda_filter=0.4, mu=-0.5)
            except Exception:
                pass
            mesh.compute_vertex_normals()
            # Y-up 输出（世界系 diag(1,-1,-1)）
            mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                    dtype=np.float64))
            obj_p = out_dir / "room.obj"
            stl_p = out_dir / "room.stl"
            ply_p = out_dir / "room.ply"
            o3d.io.write_triangle_mesh(str(obj_p), mesh, write_vertex_normals=True)
            o3d.io.write_triangle_mesh(str(stl_p), mesh)
            o3d.io.write_triangle_mesh(str(ply_p), mesh, write_vertex_normals=True)
            print(f"[scan] 导出: {obj_p.name}, {stl_p.name}, {ply_p.name}", flush=True)
            (out_dir / "stats.txt").write_text(
                f"frames={n}\nverts={len(mesh.vertices)}\ntris={len(mesh.triangles)}\n"
                f"fps={n / max(time.perf_counter() - t0, 1e-9):.1f}\n"
                f"voxel={args.voxel}\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            print(f"[scan] 导出失败: {exc!r}", flush=True)
        print(f"[scan] 结束：{n} 帧 -> {out_dir}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
