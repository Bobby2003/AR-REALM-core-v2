"""Oasis 一键启动主程序：
  1) 实时建图（相机，工作区 VBG 管线，~30fps，保存模型+纹理+轨迹）
  2) 漫游查看（加载最近一次扫描模型，鼠标旋转/缩放/平移）
  3) 精修（去碎片 + MeshFix 平面化 + Taubin 平滑 + 颜色重投影 -> 干净模型）
  4) 质量渲染（Filament PBR 离屏渲染出图）
  5) 退出

用法：  python oasis_app.py            # 交互菜单
        python oasis_app.py scan       # 直接实时建图（默认 600 秒，Ctrl+C 结束并保存）
        python oasis_app.py view       # 直接漫游
        python oasis_app.py refine     # 直接精修最近扫描
        python oasis_app.py render     # 直接质量渲染
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "ALL" / "MeshFix"),
           str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "Oasis"),
           str(ROOT / "tree" / "Oasis" / "hq"), str(ROOT / "tree" / "Oasis" / "csrc"),
           str(ROOT / "tree" / "Oasis" / "poses")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCAN_DIR = ROOT / "tree" / "Oasis" / "scan"
SCAN_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 实时建图
SCAN_CFG = dict(
    width=640, height=400, align="hw", preset="High Accuracy",
    voxel=0.015, mesh_interval=128, tracking_div=4,
    icp_stages="0.5,5;0.2,5", tex_px=64, tex_every=8,
)


def cmd_scan(seconds: float = 600.0) -> int:
    """相机实时建图（工作区 tracker/mapper + 异步三线程），Ctrl+C 结束并保存。"""
    import numpy as np

    import open3d as o3d
    from Pointcloud2mesh.common.types import RGBDFrame, MapPacket
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_mapper, build_tracker
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = SCAN_DIR / stamp
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 60, flush=True)
    print(" Oasis 实时建图（相机 640x400，工作区 VBG 管线）", flush=True)
    print(f" 扫描 {seconds:.0f} 秒或按 Ctrl+C 结束", flush=True)
    print(f" 输出目录: {out}", flush=True)
    print("=" * 60, flush=True)

    sc = Gemini336LScanner(width=SCAN_CFG["width"], height=SCAN_CFG["height"],
                           align=SCAN_CFG["align"], depth_preset=SCAN_CFG["preset"])
    if not sc.init():
        print("[scan] 相机初始化失败（被占用？关掉 OrbbecViewer 后重试）", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = SCAN_CFG["width"], SCAN_CFG["height"]
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    td = max(1, int(SCAN_CFG["tracking_div"]))
    cfg.tracking_camera = CameraIntrinsics(W // td, H // td, fx / td, fy / td, cx / td, cy / td)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = False
    cfg.mapping.mesh_update_interval = max(1, int(SCAN_CFG["mesh_interval"]))
    cfg.mapping.voxel_length = float(SCAN_CFG["voxel"])
    cfg.mapping.texture_tile_px = int(SCAN_CFG["tex_px"])
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    cfg.logging.save_log = False
    tracker = build_tracker(cfg)
    st = []
    for part in str(SCAN_CFG["icp_stages"]).split(";"):
        if part.strip():
            cd, it = part.split(",")
            st.append((float(cd), int(it)))
    tracker.icp_stages = tuple(st)
    tracker.loop_closure = None
    tracker.preprocessor.depth_edge_filter_enable = False
    # ---- C++ 加速：深度 -> 点云+法线（track 18.8ms -> 3.3ms）----
    try:
        import numpy as _np
        import oasis_fast  # csrc 编译产物（tree/Oasis/csrc）
        from Pointcloud2mesh.tracking.tracker import Tracker as _TrackerCls

        _orig_make = getattr(_TrackerCls, "_make_depth_pcd", None)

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
                _np.ascontiguousarray(depth, dtype=_np.float32),
                fxx, fyy, cxx, cyy, scale, trunc, 2, True)
            if len(pts) == 0:
                return None, {"reason": "cpp_empty"}
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(_np.float64))
            pcd.normals = o3d.utility.Vector3dVector(nrm.astype(_np.float64))
            return pcd, {"reason": "ok_cpp"}

        _TrackerCls._make_depth_pcd = _fast_make_depth_pcd
        print("[scan] C++ 加速已启用（depth->points 1.8ms）", flush=True)
    except Exception as _exc:  # noqa: BLE001
        print(f"[scan] C++ 加速不可用（用原版）: {_exc!r}", flush=True)
    mapper = build_mapper(cfg)
    if SCAN_CFG["tex_every"] > 1 and getattr(mapper, "texture", None) is not None:
        _tex = mapper.texture
        _orig = _tex.integrate
        _cnt = {"n": 0}

        def _wrapped(*a, **k):
            _cnt["n"] += 1
            if _cnt["n"] % int(SCAN_CFG["tex_every"]) == 0:
                return _orig(*a, **k)
            return None

        _tex.integrate = _wrapped

    kf_dir = out / "keyframes"
    kf_dir.mkdir(exist_ok=True)
    KF_STEP = 10

    q_frames: queue.Queue = queue.Queue(maxsize=8)
    q_tracked: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    tr_ms, mp_ms, io_ms, traj = [], [], [], []
    n = 0

    # ---- 实时累积地图显示（Open3D 窗口：已建空间逐渐长出）+ OpenCV 相机画面 ----
    import cv2
    live_win = "Oasis Camera (color | depth)  [ESC to stop]"
    hwnd = None
    win_alive = True
    vis = None
    map_mesh = o3d.geometry.TriangleMesh()
    map_added = False
    map_visible = True
    last_map_ms = 0
    MAP_UPDATE_INTERVAL = 32
    # 世界系 -> 显示系（mapper 输出 Y-up：diag(1,-1,-1) 翻回世界系）

    def io_worker():
        while not stop.is_set():
            t = time.perf_counter()
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            io_ms.append((time.perf_counter() - t) * 1000)
            q_frames.put(pkt)

    def track_worker():
        while not stop.is_set():
            try:
                pkt = q_frames.get(timeout=0.5)
            except queue.Empty:
                continue
            frame = RGBDFrame(frame_id=int(pkt["frame_id"]),
                              device_timestamp=float(pkt["timestamp"]) / 1e6,
                              host_timestamp=None, color=pkt.get("color_rgb"),
                              depth=np.asarray(pkt["depth"]).astype(np.uint16),
                              mask=(np.asarray(pkt["depth"]) > 0).astype(np.uint8),
                              extras={"imu_samples": pkt.get("imu_samples") or []})
            t = time.perf_counter()
            try:
                tracking = tracker.track(frame)
            except Exception:
                continue
            tr_ms.append((time.perf_counter() - t) * 1000)
            q_tracked.put((frame, tracking))

    th_io = threading.Thread(target=io_worker, daemon=True)
    th_tr = threading.Thread(target=track_worker, daemon=True)
    t0 = time.perf_counter()
    th_io.start(); th_tr.start()
    last_print = 0.0
    try:
        while time.perf_counter() - t0 < seconds:
            try:
                frame, tracking = q_tracked.get(timeout=1.0)
            except queue.Empty:
                continue
            t = time.perf_counter()
            try:
                mapper.update(MapPacket(frame, tracking))
                traj.append({"index": n,
                             "T_wc": np.linalg.inv(np.asarray(tracking.T_wc, dtype=np.float64)).tolist()})
            except Exception:
                continue
            mp_ms.append((time.perf_counter() - t) * 1000)
            # 保存关键帧（深度 + 彩色）供位姿图优化
            if n % KF_STEP == 0:
                try:
                    import cv2 as _cv2
                    d_np = np.asarray(frame.depth).astype(np.uint16)
                    c_np = np.asarray(frame.color)
                    _cv2.imencode(".png", d_np)[1].tofile(str(kf_dir / f"{n:05d}.png"))
                    _cv2.imencode(".jpg", _cv2.cvtColor(c_np, _cv2.COLOR_RGB2BGR))[1].tofile(
                        str(kf_dir / f"{n:05d}.jpg"))
                except Exception:
                    pass
            n += 1
            # 1) 累积地图（每 16 帧把已建 mesh 更新到 3D 窗口 -> 空间逐渐长出）
            if n % MAP_UPDATE_INTERVAL == 0:
                try:
                    if vis is None:
                        vis = o3d.visualization.Visualizer()
                        vis.create_window("Oasis Realtime Map (accumulated)", width=1280, height=800)
                        ro = vis.get_render_option()
                        ro.background_color = np.array([0.08, 0.08, 0.10])
                        ro.mesh_show_back_face = True
                        try:
                            ro.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
                        except Exception:
                            pass
                    t_map = time.perf_counter()
                    m = mapper.get_latest_mesh()
                    if m is not None and len(m.vertices) > 0:
                        try:
                            m = mapper._apply_output_axis_transform(m)
                        except Exception:
                            pass
                        if len(m.triangles) > 50000:
                            m = m.simplify_quadric_decimation(50000)
                        m.compute_vertex_normals()
                        map_mesh.vertices = m.vertices
                        map_mesh.triangles = m.triangles
                        try:
                            map_mesh.paint_uniform_color([0.75, 0.78, 0.82])
                        except Exception:
                            pass
                        if not map_added:
                            vis.add_geometry(map_mesh, reset_bounding_box=(not map_added))
                            map_added = True
                            try:
                                vc0 = vis.get_view_control()
                                vc0.set_front([0.0, 0.0, -1.0])
                                vc0.set_up([0.0, 1.0, 0.0])
                                vc0.set_zoom(0.6)
                            except Exception:
                                pass
                        else:
                            vis.update_geometry(map_mesh)
                    last_map_ms = (time.perf_counter() - t_map) * 1000
                except Exception:
                    pass
            # 2) 3D 地图窗口事件（每 3 帧刷新，降低渲染开销）
            if vis is not None and n % 3 == 0:
                try:
                    if not vis.poll_events():
                        map_visible = False
                        break
                    vis.update_renderer()
                except Exception:
                    map_visible = False
                    break
            # 3) 相机小窗（彩色|深度，每 3 帧）
            if n % 3 == 0:
                try:
                    cimg = np.asarray(frame.color)
                    if cimg.ndim == 3 and cimg.shape[2] == 3:
                        cbgr = cv2.cvtColor(cimg, cv2.COLOR_RGB2BGR)
                    else:
                        cbgr = cimg
                    dimg = np.asarray(frame.depth, dtype=np.float32)
                    dvis = np.clip(dimg / 4.0, 0, 255).astype(np.uint8)
                    dvis = cv2.applyColorMap(dvis, cv2.COLORMAP_JET)
                    if cbgr.shape[:2] != dvis.shape[:2]:
                        dvis = cv2.resize(dvis, (cbgr.shape[1], cbgr.shape[0]))
                    fps_now = n / max(time.perf_counter() - t0, 1e-9)
                    canvas = np.hstack([cbgr, dvis])
                    cv2.putText(canvas, f"frames={n} fps={fps_now:.1f}", (10, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow(live_win, canvas)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        break
                except Exception:
                    pass
            now = time.perf_counter()
            if now - last_print >= 2.0:
                last_print = now
                fps = n / max(now - t0, 1e-9)
                pass
                print(f"  已采集 {n} 帧 | {fps:.1f} fps | 时间 {now - t0:.0f}s", flush=True)
    except KeyboardInterrupt:
        print("\n[scan] 用户中断，正在保存...", flush=True)
    finally:
        stop.set()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            if vis is not None:
                vis.destroy_window()
        except Exception:
            pass
        wall = time.perf_counter() - t0
        ms = lambda v: (round(float(np.percentile(v, 50)), 1), round(float(np.percentile(v, 90)), 1)) if v else (0, 0)
        try:
            mesh = mapper.get_latest_mesh()
            if mesh is None:
                mesh = mapper._extract_legacy_mesh()
            try:
                mesh = mapper._apply_output_axis_transform(mesh)
            except Exception:
                pass
            mesh.compute_vertex_normals()
            try:
                mesh.triangle_uvs = o3d.utility.Vector2dVector()
            except Exception:
                pass
            if mesh.has_vertex_colors():
                mesh.vertex_colors = o3d.utility.Vector3dVector(
                    np.clip(np.asarray(mesh.vertex_colors), 0.0, 1.0))
            o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh, write_vertex_normals=True)
            tex_ok = False
            try:
                tex = getattr(mapper, "texture", None)
                if tex is not None:
                    tm = tex.apply_to_mesh(mesh)
                    try:
                        tm.triangle_normals = o3d.utility.Vector3dVector()
                    except Exception:
                        pass
                    tex_ok = o3d.io.write_triangle_mesh(str(out / "mesh_textured.obj"), tm,
                                                        write_vertex_normals=True, write_vertex_colors=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[scan] 纹理导出失败: {exc!r}", flush=True)
            (out / "traj.json").write_text(json.dumps(traj), encoding="utf-8")
            stats = dict(frames=n, wall_s=round(wall, 1), fps=round(n / max(wall, 1e-9), 2),
                         intrinsics=dict(width=W, height=H, fx=fx, fy=fy, cx=cx, cy=cy),
                         verts=int(len(mesh.vertices)), tris=int(len(mesh.triangles)),
                         textured=bool(tex_ok),
                         io_ms=ms(io_ms), track_ms=ms(tr_ms), map_ms=ms(mp_ms))
            (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
            (SCAN_DIR / "latest.txt").write_text(str(out), encoding="utf-8")
            print(f"[scan] 完成: {n} 帧 / {wall:.0f}s / {n/max(wall,1e-9):.1f} fps", flush=True)
            print(f"[scan] 模型: verts={len(mesh.vertices)} tris={len(mesh.triangles)} -> {out}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[scan] 保存失败: {exc!r}", flush=True)
        try:
            sc.close()
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


# ------------------------------------------------------------------ 漫游
def _latest_scan() -> Path | None:
    marker = SCAN_DIR / "latest.txt"
    if marker.exists():
        p = Path(marker.read_text(encoding="utf-8").strip())
        if p.exists():
            return p
    dirs = sorted([d for d in SCAN_DIR.iterdir() if d.is_dir()], key=lambda d: d.name)
    return dirs[-1] if dirs else None


def cmd_view(model: str | None = None) -> int:
    import numpy as np
    import open3d as o3d

    if model:
        path = Path(model)
    else:
        d = _latest_scan()
        if d is None:
            print("[view] 还没有扫描模型，请先做实时建图（选项 1）", flush=True)
            return 1
        cand = [d / "mesh_textured.obj", d / "mesh.ply"]
        path = next((c for c in cand if c.exists()), None)
        if path is None:
            print(f"[view] 目录里没有模型: {d}", flush=True)
            return 1
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) == 0:
        print(f"[view] 模型为空: {path}", flush=True)
        return 1
    try:
        mesh.orient_triangles()
    except Exception:
        pass
    mesh.compute_vertex_normals()
    print(f"[view] 加载: {path}  verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    print("[view] 鼠标左键旋转 / 滚轮缩放 / Shift+左键平移；关窗口退出", flush=True)
    vis = o3d.visualization.Visualizer()
    vis.create_window("Oasis Viewer", width=1600, height=1000)
    opt = vis.get_render_option()
    try:
        opt.background_color = np.array([0.12, 0.12, 0.14])
        opt.mesh_show_back_face = True
        opt.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
    except Exception:
        pass
    vis.add_geometry(mesh, reset_bounding_box=True)
    try:
        aabb = mesh.get_axis_aligned_bounding_box()
        center = aabb.get_center()
        vc = vis.get_view_control()
        vc.set_lookat(center)
        vc.set_front([0.0, 0.0, -1.0])
        vc.set_up([0.0, 1.0, 0.0])
        vc.set_zoom(0.6)
    except Exception:
        pass
    while True:
        if not vis.poll_events():
            break
        vis.update_renderer()
    vis.destroy_window()
    return 0


# ------------------------------------------------------------------ 精修
def cmd_refine(model: str | None = None) -> int:
    import numpy as np
    import open3d as o3d

    d = _latest_scan()
    src = Path(model) if model else (d / "mesh.ply" if d else None)
    if src is None or not src.exists():
        print("[refine] 没有可精修的模型（先建图）", flush=True)
        return 1
    out_dir = src.parent
    mesh = o3d.io.read_triangle_mesh(str(src))
    print(f"[refine] 输入: {src}  verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    # 1) 去碎片
    labels, counts, _areas = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    keep = counts >= 200
    tri_keep = keep[labels]
    mesh.remove_triangles_by_mask(~tri_keep)
    mesh.remove_unreferenced_vertices()
    print(f"[refine] 去碎片后: verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    # 2) MeshFix 精修（balanced）
    refined = mesh
    try:
        from mesh_refine_adapter_slim import refine_mesh_in_memory
        if len(mesh.triangles) > 200000:
            mesh = mesh.simplify_quadric_decimation(200000)
        refined, _ = refine_mesh_in_memory(mesh, output_dir=str(out_dir / "refine_tmp"),
                                           prefix="refine", save_files=False, save_raw=False,
                                           verbose=False, preset="balanced", num_workers=4,
                                           disable_early_hole_fill=False)
        print(f"[refine] MeshFix 精修后: verts={len(refined.vertices)} tris={len(refined.triangles)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[refine] MeshFix 失败（跳过错精修）: {exc!r}", flush=True)
    refined.compute_vertex_normals()
    # 3) Taubin 平滑
    try:
        refined = refined.filter_smooth_taubin(number_of_iterations=10, lambda_filter=0.5, mu=-0.53)
        refined.compute_vertex_normals()
        print("[refine] Taubin 平滑完成", flush=True)
    except Exception:
        pass
    # 4) 颜色（若有纹理：从纹理采样；否则灰色）
    try:
        if (out_dir / "mesh_textured.obj").exists():
            import trimesh
            tm = trimesh.load(str(out_dir / "mesh_textured.obj"), process=False, force="mesh")
            tm.merge_vertices()
            vc = tm.visual.to_color().vertex_colors[:, :3].astype(np.float64) / 255.0
            if len(vc) == len(np.asarray(refined.vertices)):
                refined.vertex_colors = o3d.utility.Vector3dVector(np.clip(vc, 0.0, 1.0))
            else:
                print("[refine] 颜色顶点数不匹配，跳过颜色", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[refine] 颜色失败: {exc!r}", flush=True)
    # 5) 法线朝向 + 保存
    try:
        refined.orient_triangles()
        refined.compute_vertex_normals()
    except Exception:
        pass
    out_ply = out_dir / "mesh_clean.ply"
    o3d.io.write_triangle_mesh(str(out_ply), refined, write_vertex_normals=True)
    print(f"[refine] 输出: {out_ply}  verts={len(refined.vertices)} tris={len(refined.triangles)}", flush=True)
    return 0


# ------------------------------------------------------------------ 质量渲染
def cmd_render(model: str | None = None) -> int:
    """离屏渲染出图（legacy Visualizer，已验证可见）。"""
    import numpy as np
    import open3d as o3d

    d = _latest_scan()
    if model:
        path = Path(model)
    elif d is not None and (d / "mesh_clean.ply").exists():
        path = d / "mesh_clean.ply"
    elif d is not None and (d / "mesh.ply").exists():
        path = d / "mesh.ply"
    else:
        path = None
    if path is None or not path.exists():
        print("[render] 没有模型（先建图/精修）", flush=True)
        return 1
    mesh = o3d.io.read_triangle_mesh(str(path))
    try:
        mesh.orient_triangles()
    except Exception:
        pass
    mesh.compute_vertex_normals()
    out_dir = path.parent / "render"
    out_dir.mkdir(exist_ok=True)
    import cv2
    aabb = mesh.get_axis_aligned_bounding_box()
    center = aabb.get_center()
    views = {"a": [0.0, 0.0, -1.0], "b": [1.0, 0.0, -0.3], "c": [-1.0, 0.1, -0.3]}
    for name, front in views.items():
        try:
            vis = o3d.visualization.Visualizer()
            vis.create_window(visible=False, width=1600, height=1000)
            vis.add_geometry(mesh, reset_bounding_box=True)
            opt = vis.get_render_option()
            opt.background_color = np.array([0.12, 0.12, 0.14])
            opt.mesh_show_back_face = True
            try:
                opt.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
            except Exception:
                pass
            vc = vis.get_view_control()
            vc.set_lookat(center)
            vc.set_front(np.asarray(front, dtype=float) / np.linalg.norm(front))
            vc.set_up([0.0, 1.0, 0.0])
            vc.set_zoom(0.5)
            for _ in range(5):
                vis.poll_events(); vis.update_renderer()
            img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
            cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(out_dir / f"view_{name}.png"))
            vis.destroy_window()
            print(f"[render] {out_dir / ('view_' + name + '.png')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[render] {name} 失败: {exc!r}", flush=True)
    return 0


# ------------------------------------------------------------------ 位姿图优化
def _read_scan_keyframe(d: Path, idx: int, kind: str):
    import cv2
    import numpy as np
    ext = "png" if kind == "depth" else "jpg"
    p = d / "keyframes" / f"{idx:05d}.{ext}"
    if not p.exists():
        return None
    arr = np.fromfile(str(p), dtype=np.uint8)
    if kind == "depth":
        return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    return cv2.cvtColor(cv2.imdecode(arr, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def cmd_pose_opt() -> int:
    """位姿图优化 + 重融合（最近一次扫描，回环 ICP + SE3 优化）。"""
    import json
    import numpy as np
    import open3d as o3d
    from scipy.optimize import least_squares
    from pose_graph_opt import se3_log, se3_exp, inv_se3

    d = _latest_scan()
    if d is None:
        print("[pose] 没有扫描记录（先做实时建图）", flush=True)
        return 1
    traj_p = d / "traj.json"
    stats_p = d / "stats.json"
    kf_dir = d / "keyframes"
    if not (traj_p.exists() and stats_p.exists() and kf_dir.exists()):
        print(f"[pose] 缺少数据（traj/stats/keyframes）: {d}", flush=True)
        return 1
    traj = json.loads(traj_p.read_text(encoding="utf-8"))
    stats = json.loads(stats_p.read_text(encoding="utf-8"))
    itr = stats.get("intrinsics") or {}
    fx, fy = float(itr.get("fx")), float(itr.get("fy"))
    cx, cy = float(itr.get("cx")), float(itr.get("cy"))
    W, H = int(itr.get("width", 640)), int(itr.get("height", 400))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    kf_files = sorted(kf_dir.glob("*.png"))
    kf_idx = [int(f.stem) for f in kf_files if int(f.stem) in poses]
    if len(kf_idx) < 5:
        print(f"[pose] 关键帧太少（{len(kf_idx)}），跳过", flush=True)
        return 1
    print(f"[pose] 关键帧 {len(kf_idx)} 个（{d.name}）", flush=True)

    # 关键帧点云（世界系，voxel 0.02）
    clouds = []
    for i in kf_idx:
        dep = _read_scan_keyframe(d, i, "depth")
        if dep is None:
            clouds.append(None)
            continue
        stride = 3
        dd = dep[::stride, ::stride]
        yy, xx = np.mgrid[0:H:stride, 0:W:stride]
        mask = (dd > 0.15) & (dd <= 4.0)
        if not mask.any():
            clouds.append(None)
            continue
        z = dd[mask]
        X = (xx[mask].astype(np.float32) - cx) * z / fx
        Y = (yy[mask].astype(np.float32) - cy) * z / fy
        pc = np.stack([X, Y, z], axis=1).astype(np.float64)
        T_wc = poses[i]
        pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pw)
        pcd = pcd.voxel_down_sample(0.02)
        clouds.append(pcd)
    valid = [k for k, c in enumerate(clouds) if c is not None and len(c.points) > 100]
    if len(valid) < 5:
        print("[pose] 有效关键帧太少", flush=True)
        return 1

    # 相邻边
    edges = []
    for a, b in zip(valid[:-1], valid[1:]):
        ia, ib = kf_idx[a], kf_idx[b]
        edges.append((a, b, inv_se3(poses[ia]) @ poses[ib], 1.0))
    # 回环（位置+朝向筛选 + 双级 ICP）
    pos = [poses[i][:3, 3] for i in kf_idx]
    n_loops = 0
    for ii in range(len(valid)):
        a = valid[ii]
        fa = poses[kf_idx[a]][:3, 2]
        fa = fa / max(np.linalg.norm(fa), 1e-9)
        for jj in range(ii + 15, len(valid)):
            b = valid[jj]
            if np.linalg.norm(pos[a] - pos[b]) > 2.5:
                continue
            fb = poses[kf_idx[b]][:3, 2]
            fb = fb / max(np.linalg.norm(fb), 1e-9)
            if float(np.dot(fa, fb)) < 0.5:
                continue
            try:
                init = inv_se3(poses[kf_idx[a]]) @ poses[kf_idx[b]]
                reg = o3d.pipelines.registration.registration_icp(
                    clouds[b], clouds[a], 0.4, init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15))
                reg = o3d.pipelines.registration.registration_icp(
                    clouds[b], clouds[a], 0.15, reg.transformation,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
            except Exception:
                continue
            if reg.fitness < 0.35 or reg.inlier_rmse > 0.06:
                continue
            edges.append((a, b, np.asarray(reg.transformation), 2.0))
            n_loops += 1
    print(f"[pose] 回环 {n_loops}（共 {len(edges)} 边）", flush=True)

    # SE3 位姿图优化（固定首帧）
    nvar = len(valid)
    init_xi = np.stack([se3_log(poses[kf_idx[v]]) for v in valid])
    fixed0 = init_xi[0]
    idx_map = {v: i for i, v in enumerate(valid)}

    def residual_from(xf):
        xi = np.vstack([fixed0[None, :], xf.reshape(nvar - 1, 6)])
        Ts = [se3_exp(x) for x in xi]
        res = []
        for (a, b, T_rel, w) in edges:
            ia, ib = idx_map.get(a), idx_map.get(b)
            if ia is None or ib is None:
                continue
            pred = inv_se3(Ts[ia]) @ Ts[ib]
            res.append(np.sqrt(w) * se3_log(inv_se3(T_rel) @ pred))
        return np.concatenate(res) if res else np.zeros(6)

    x0 = init_xi[1:].reshape(-1)
    try:
        sol = least_squares(residual_from, x0, method="trf", max_nfev=300, xtol=1e-8, ftol=1e-8)
        r0 = np.linalg.norm(residual_from(x0))
        r1 = np.linalg.norm(residual_from(sol.x))
        print(f"[pose] 优化残差 {r0:.3f} -> {r1:.3f}", flush=True)
        xi_opt = np.vstack([fixed0[None, :], sol.x.reshape(nvar - 1, 6)])
    except Exception as exc:  # noqa: BLE001
        print(f"[pose] 优化失败（保持原轨迹）: {exc!r}", flush=True)
        xi_opt = init_xi
    Ts_kf = {kf_idx[valid[i]]: se3_exp(xi_opt[i]) for i in range(nvar)}

    # 插值所有帧 → traj_opt.json
    kf_list = [kf_idx[v] for v in valid]
    kf_set = set(kf_list)
    out_poses = []
    for k in sorted(poses.keys()):
        if k in kf_set:
            out_poses.append({"index": k, "T_wc": Ts_kf[k].tolist()})
            continue
        lo = max([v for v in kf_list if v <= k], default=None)
        hi = min([v for v in kf_list if v >= k], default=None)
        if lo is None or hi is None or lo == hi:
            T = Ts_kf[lo if lo is not None else hi]
        else:
            Ta, Tb = Ts_kf[lo], Ts_kf[hi]
            t = (k - lo) / max(hi - lo, 1)
            try:
                import scipy.spatial.transform as sst
                sl = sst.Slerp([0.0, 1.0], sst.Rotation.from_matrix(np.stack([Ta[:3, :3], Tb[:3, :3]])))
                R = sl(t).as_matrix()
            except Exception:
                R = Ta[:3, :3]
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = Ta[:3, 3] * (1 - t) + Tb[:3, 3] * t
        out_poses.append({"index": k, "T_wc": T.tolist()})
    opt_traj_p = d / "traj_opt.json"
    opt_traj_p.write_text(json.dumps(out_poses), encoding="utf-8")
    print(f"[pose] 优化轨迹 -> {opt_traj_p}", flush=True)

    # 重融合（VBG，CUDA；K/extr 在 CPU）
    dev = o3d.core.Device("CUDA:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=0.02, block_resolution=16, block_count=20000, device=dev)
    K = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    T_map = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in out_poses}
    n_int = 0
    for k in kf_list:
        dep = _read_scan_keyframe(d, k, "depth")
        col = _read_scan_keyframe(d, k, "color")
        if dep is None or col is None:
            continue
        T_cw = np.linalg.inv(T_map.get(k, poses[k]))
        dep_t = o3d.t.geometry.Image(o3d.core.Tensor(dep.astype(np.float32), device=dev))
        col_t = o3d.t.geometry.Image(o3d.core.Tensor(col.astype(np.float32) / 255.0, device=dev))
        extr = o3d.core.Tensor(T_cw, dtype=o3d.core.float64)
        try:
            blocks = vbg.compute_unique_block_coordinates(dep_t, K, extr, depth_scale=1.0,
                                                          depth_max=3.0, trunc_voxel_multiplier=2.5)
            vbg.integrate(blocks, dep_t, col_t, K, extr, depth_scale=1.0,
                          depth_max=3.0, trunc_voxel_multiplier=2.5)
            n_int += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[pose] integrate failed: {exc!r}", flush=True)
    print(f"[pose] 融合 {n_int} 关键帧", flush=True)
    try:
        mesh = vbg.extract_triangle_mesh().to_legacy()
        mesh.compute_vertex_normals()
        mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                dtype=np.float64))
        out_ply = d / "mesh_opt.ply"
        o3d.io.write_triangle_mesh(str(out_ply), mesh, write_vertex_normals=True)
        labels, counts, _ = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        print(f"[pose] 模型: verts={len(mesh.vertices)} tris={len(mesh.triangles)} "
              f"clusters={len(counts)} -> {out_ply}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[pose] mesh 提取失败: {exc!r}", flush=True)
    return 0


# ------------------------------------------------------------------ 数据集回放
def cmd_dataset(dataset: str | None = None, out: str | None = None) -> int:
    """数据集回放（1280x800，C++ 加速 + 快速配置，~26fps / 60 万顶点）。"""
    import subprocess

    ds_root = ROOT / "temp" / "research_data"
    if dataset:
        ds = Path(dataset)
    else:
        cands = sorted([d for d in ds_root.glob("dataset_*") if (d / "frames.json").exists()],
                       key=lambda d: d.name)
        ds = cands[-1] if cands else None
    if ds is None or not ds.exists():
        print("[dataset] 没找到数据集（temp/research_data/dataset_*）", flush=True)
        return 1
    out_dir = Path(out) if out else (SCAN_DIR / (time.strftime("%Y%m%d_%H%M%S") + "_dataset"))
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = ROOT / "tree" / "Oasis" / "hq" / "bench_async.py"
    py = sys.executable
    cmd = [py, str(bench), "--dataset", str(ds),
           "--no-f2m", "--mesh-interval", "128", "--tracking-div", "4",
           "--icp-stages", "0.5,5;0.2,5", "--tex-px", "64", "--tex-every", "8",
           "--no-loop", "--no-edge", "--io-parallel", "--fast-cpp",
           "--out", str(out_dir)]
    print(f"[dataset] 回放: {ds.name}", flush=True)
    print(f"[dataset] 输出: {out_dir}", flush=True)
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    (SCAN_DIR / "latest.txt").write_text(str(out_dir), encoding="utf-8")
    print(f"[dataset] 完成（{rc}）：{out_dir}", flush=True)
    return 0


# ------------------------------------------------------------------ 菜单
def interactive() -> int:
    while True:
        print()
        print("=" * 60)
        print("  Oasis 大空间重建 —— 一键操作")
        print("=" * 60)
        print("  1) 实时建图（相机 -> 模型+纹理，~30fps）")
        print("  2) 漫游查看（加载最近扫描模型）")
        print("  3) 精修（去碎片+平面化+平滑+颜色 -> 干净模型）")
        print("  4) 质量渲染（离屏出图）")
        print("  6) 数据集回放（1280x800 测试数据，C++ 加速 ~26fps）")
        print("  7) 位姿图优化 + 重融合（修正 ICP 漂移，减少多层/碎片）")
        print("  5) 退出")
        print("=" * 60)
        try:
            choice = input("请选择 [1-5]: ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        try:
            if choice == "1":
                try:
                    sec = input("扫描时长（秒，直接回车=600）: ").strip()
                    cmd_scan(float(sec) if sec else 600.0)
                except (EOFError, KeyboardInterrupt):
                    return 0
            elif choice == "2":
                cmd_view()
            elif choice == "3":
                cmd_refine()
            elif choice == "4":
                cmd_render()
            elif choice == "7":
                cmd_pose_opt()
            elif choice == "6":
                cmd_dataset()
            elif choice == "5":
                return 0
        except Exception as exc:  # noqa: BLE001
            print(f"[oasis] 操作失败: {exc!r}", flush=True)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args:
        cmd = args[0].lower()
        if cmd == "scan":
            sec = float(args[1]) if len(args) > 1 else 600.0
            return cmd_scan(sec)
        if cmd == "view":
            return cmd_view(args[1] if len(args) > 1 else None)
        if cmd == "refine":
            return cmd_refine(args[1] if len(args) > 1 else None)
        if cmd == "render":
            return cmd_render(args[1] if len(args) > 1 else None)
        if cmd == "dataset":
            return cmd_dataset(args[1] if len(args) > 1 else None)
        if cmd == "poseopt":
            return cmd_pose_opt()
    return interactive()


if __name__ == "__main__":
    raise SystemExit(main())
