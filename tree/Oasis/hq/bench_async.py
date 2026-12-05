"""异步流水线基准：IO 线程 + track 线程 + map 线程 并行，测真实帧率。

流水线：
  [IO线程] 读帧/解码 -> q_frames
  [track线程] get q_frames -> tracker.track -> q_tracked
  [map线程] get q_tracked -> mapper.update（主线程消费）

用法：
  python bench_async.py --dataset <path> [--max-frames 200] [--cpu] [--voxel 0.02]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "Oasis" / "csrc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _read_depth(path: Path) -> np.ndarray:
    import cv2
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def _read_color(path: Path) -> np.ndarray:
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--no-f2m", action="store_true", help="关闭 frame-to-model")
    ap.add_argument("--mesh-interval", type=int, default=32, help="mesh 提取间隔（帧）")
    ap.add_argument("--icp-iters", type=int, default=None, help="ICP 迭代上限覆盖")
    ap.add_argument("--tracking-div", type=int, default=2, help="跟踪分辨率除数（2=半分辨率）")
    ap.add_argument("--icp-stages", default=None,
                    help="ICP 阶段 例如 0.5,6;0.2,8（默认三级）")
    ap.add_argument("--tex-px", type=int, default=None, help="纹理 tile 像素（默认 64）")
    ap.add_argument("--tex-res", type=int, default=None, help="纹理 tile res（默认 4）")
    ap.add_argument("--no-loop", action="store_true", help="关闭回环检测")
    ap.add_argument("--no-edge", action="store_true", help="关闭深度边缘过滤")
    ap.add_argument("--tex-every", type=int, default=1, help="纹理集成每 N 帧")
    ap.add_argument("--io-parallel", action="store_true", help="深度/彩色并行解码")
    ap.add_argument("--io-workers", type=int, default=2, help="并行解码线程数")
    ap.add_argument("--fast-texture", action="store_true", help="numba 加速纹理集成")
    ap.add_argument("--fast-cpp", action="store_true", help="C++ 加速点云生成（oasis_fast）")
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "bench_async"))
    args = ap.parse_args()

    import os
    if args.no_texture:
        os.environ["CENTER_TEXTURE_ENABLE"] = "0"
    import open3d as o3d
    if args.cpu:
        from Pointcloud2mesh.mapping import mapper as _m
        _m._RESOLVED_VOLUME_DEVICE = o3d.core.Device("CPU:0")
        print("[async] forced CPU VBG", flush=True)
    from Pointcloud2mesh.common.types import RGBDFrame, MapPacket
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_mapper, build_tracker

    ds = Path(args.dataset)
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta.get("intrinsics", {})
    W, H = int(itr["width"]), int(itr["height"])
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    td = max(1, int(args.tracking_div))
    cfg.tracking_camera = CameraIntrinsics(W // td, H // td, fx / td, fy / td, cx / td, cy / td)
    cfg.mapping.mesh_update_interval = max(1, int(args.mesh_interval))
    if args.tex_px:
        cfg.mapping.texture_tile_px = int(args.tex_px)
    if args.tex_res:
        cfg.mapping.texture_tile_res = int(args.tex_res)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    if args.no_f2m:
        cfg.tracking.frame_to_model_enable = False
    if args.voxel:
        cfg.mapping.voxel_length = float(args.voxel)
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    cfg.logging.save_log = False
    print(f"[async] cam={W}x{H} frames={len(frames)} voxel={cfg.mapping.voxel_length}", flush=True)
    tracker = build_tracker(cfg)
    if args.fast_cpp:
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
                    _np.ascontiguousarray(depth, dtype=_np.float32),
                    fxx, fyy, cxx, cyy, scale, trunc, 2, True)
                if len(pts) == 0:
                    return None, {"reason": "cpp_empty"}
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts.astype(_np.float64))
                pcd.normals = o3d.utility.Vector3dVector(nrm.astype(_np.float64))
                return pcd, {"reason": "ok_cpp"}

            _TrackerCls._make_depth_pcd = _fast_make_depth_pcd
            print("[async] C++ fast_cpp enabled", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[async] fast_cpp failed: {exc!r}", flush=True)
    if args.icp_iters and hasattr(tracker, "icp_max_iteration"):
        tracker.icp_max_iteration = int(args.icp_iters)
    if args.icp_stages:
        st = []
        for part in str(args.icp_stages).split(";"):
            if part.strip():
                cd, it = part.split(",")
                st.append((float(cd), int(it)))
        tracker.icp_stages = tuple(st)
    if args.no_loop and hasattr(tracker, "loop_closure"):
        tracker.loop_closure = None
        print("[async] loop closure disabled", flush=True)
    if args.no_edge and hasattr(tracker, "preprocessor"):
        tracker.preprocessor.depth_edge_filter_enable = False
        print("[async] depth edge filter disabled", flush=True)
    if args.fast_texture:
        try:
            from fast_texture import patch_texture_grid
            patch_texture_grid()
        except Exception as exc:  # noqa: BLE001
            print(f"[async] fast texture patch failed: {exc!r}", flush=True)
    mapper = build_mapper(cfg)
    if args.tex_every and int(args.tex_every) > 1 and getattr(mapper, "texture", None) is not None:
        _tex = mapper.texture
        _orig = _tex.integrate
        _cnt = {"n": 0}
        def _wrapped(*a, **k):
            _cnt["n"] += 1
            if _cnt["n"] % int(args.tex_every) == 0:
                return _orig(*a, **k)
            return None
        _tex.integrate = _wrapped
        print(f"[async] texture every {args.tex_every} frames", flush=True)

    if args.max_frames:
        frames = frames[: args.max_frames]
    n_total = len(frames)
    traj = []
    q_frames: queue.Queue = queue.Queue(maxsize=8)
    q_tracked: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    io_ms, tr_ms = [], []

    _pool = None
    if args.io_parallel:
        from concurrent.futures import ThreadPoolExecutor
        _pool = ThreadPoolExecutor(max_workers=max(1, int(args.io_workers)))

    def io_worker():
        for fr in frames:
            if stop.is_set():
                break
            t = time.perf_counter()
            idx = int(fr.get("index", 0))
            if _pool is not None:
                fd = _pool.submit(_read_depth, ds / "depth" / f"{idx:05d}.png")
                fc = _pool.submit(_read_color, ds / "color" / f"{idx:05d}.jpg")
                depth, color = fd.result(), fc.result()
            else:
                depth = _read_depth(ds / "depth" / f"{idx:05d}.png")
                color = _read_color(ds / "color" / f"{idx:05d}.jpg")
            io_ms.append((time.perf_counter() - t) * 1000)
            q_frames.put((fr, depth, color))

    def track_worker():
        while not stop.is_set():
            try:
                fr, depth, color = q_frames.get(timeout=0.5)
            except queue.Empty:
                break
            frame = RGBDFrame(frame_id=int(fr["frame_id"]),
                              device_timestamp=float(fr.get("timestamp_us", 0)) / 1e6,
                              host_timestamp=None, color=color,
                              depth=depth.astype(np.uint16),
                              mask=(depth > 0).astype(np.uint8), extras={})
            t = time.perf_counter()
            try:
                tracking = tracker.track(frame)
            except Exception as exc:  # noqa: BLE001
                print(f"[async] track failed: {exc!r}", flush=True)
                continue
            tr_ms.append((time.perf_counter() - t) * 1000)
            q_tracked.put((frame, tracking))

    th_io = threading.Thread(target=io_worker, daemon=True)
    th_tr = threading.Thread(target=track_worker, daemon=True)
    t0 = time.perf_counter()
    th_io.start()
    th_tr.start()
    n = 0
    mp_ms = []
    try:
        while n < n_total:
            try:
                frame, tracking = q_tracked.get(timeout=2.0)
            except queue.Empty:
                if not th_io.is_alive() and not th_tr.is_alive():
                    break
                continue
            t = time.perf_counter()
            try:
                mapper.update(MapPacket(frame, tracking))
            except Exception as exc:  # noqa: BLE001
                print(f"[async] map failed: {exc!r}", flush=True)
            mp_ms.append((time.perf_counter() - t) * 1000)
            try:
                traj.append({"frame_id": int(frame.frame_id),
                             "index": n,
                             "T_wc": np.linalg.inv(np.asarray(tracking.T_wc, dtype=np.float64)).tolist()})
            except Exception:
                pass
            n += 1
    finally:
        stop.set()
        wall = time.perf_counter() - t0
    ms = lambda v: (round(float(np.percentile(v, 50)), 1), round(float(np.percentile(v, 90)), 1)) if v else (0, 0)
    print(f"[async] frames={n} wall={wall:.1f}s fps={n/max(wall,1e-9):.2f}", flush=True)
    print(f"[async] io p50/p90={ms(io_ms)}ms track p50/p90={ms(tr_ms)}ms map p50/p90={ms(mp_ms)}ms", flush=True)
    try:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "traj.json").write_text(json.dumps(traj), encoding="utf-8")
        print(f"[async] traj saved: {len(traj)} poses", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[async] traj save failed: {exc!r}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        mesh = mapper.get_latest_mesh()
        if mesh is None:
            mesh = mapper._extract_legacy_mesh()
            mesh = mapper._apply_output_axis_transform(mesh)
        mesh.compute_vertex_normals()
        try:
            mesh.triangle_uvs = o3d.utility.Vector2dVector()
        except Exception:
            pass
        if mesh.has_vertex_colors():
            import numpy as _np
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                _np.clip(_np.asarray(mesh.vertex_colors), 0.0, 1.0))
        o3d.io.write_triangle_mesh(str(out / "async_mesh.ply"), mesh, write_vertex_normals=True)
        print(f"[async] mesh verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
        # 纹理化导出（工作区 TextureTileGrid -> UV + 纹理图集）
        try:
            tex = getattr(mapper, "texture", None)
            if tex is not None:
                tex_mesh = tex.apply_to_mesh(mesh)
                try:
                    tex_mesh.triangle_normals = o3d.utility.Vector3dVector()
                except Exception:
                    pass
                ok = o3d.io.write_triangle_mesh(str(out / "async_mesh_textured.obj"), tex_mesh,
                                                write_vertex_normals=True, write_vertex_colors=True)
                print(f"[async] textured mesh exported: {out / 'async_mesh_textured.obj'} ok={ok}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[async] textured export failed: {exc!r}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[async] mesh export failed: {exc!r}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
