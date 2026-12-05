"""相机实时建图基准：工作区 tracker/mapper + 异步三线程，测真实 fps（无 PNG 解码开销）。

参数与 bench_async 相同（div4/ICP/纹理/优化开关），但帧源为相机。
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--mesh-interval", type=int, default=128)
    ap.add_argument("--tracking-div", type=int, default=4)
    ap.add_argument("--icp-stages", default="0.5,5;0.2,5")
    ap.add_argument("--no-f2m", action="store_true", default=True)
    ap.add_argument("--tex-px", type=int, default=64)
    ap.add_argument("--tex-every", type=int, default=8)
    ap.add_argument("--no-loop", action="store_true", default=True)
    ap.add_argument("--no-edge", action="store_true", default=True)
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "bench_camera"))
    args = ap.parse_args()

    if args.no_texture:
        os.environ["CENTER_TEXTURE_ENABLE"] = "0"
    import open3d as o3d
    from Pointcloud2mesh.common.types import RGBDFrame, MapPacket
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_mapper, build_tracker
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("camera init failed")
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    td = max(1, int(args.tracking_div))
    cfg.tracking_camera = CameraIntrinsics(W // td, H // td, fx / td, fy / td, cx / td, cy / td)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = False
    cfg.mapping.mesh_update_interval = max(1, int(args.mesh_interval))
    if args.voxel:
        cfg.mapping.voxel_length = float(args.voxel)
    if args.tex_px:
        cfg.mapping.texture_tile_px = int(args.tex_px)
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    cfg.logging.save_log = False
    tracker = build_tracker(cfg)
    if args.icp_stages:
        st = []
        for part in str(args.icp_stages).split(";"):
            if part.strip():
                cd, it = part.split(",")
                st.append((float(cd), int(it)))
        tracker.icp_stages = tuple(st)
    if args.no_loop:
        tracker.loop_closure = None
    if args.no_edge:
        tracker.preprocessor.depth_edge_filter_enable = False
    mapper = build_mapper(cfg)
    if args.tex_every > 1 and getattr(mapper, "texture", None) is not None:
        _tex = mapper.texture
        _orig = _tex.integrate
        _cnt = {"n": 0}

        def _wrapped(*a, **k):
            _cnt["n"] += 1
            if _cnt["n"] % int(args.tex_every) == 0:
                return _orig(*a, **k)
            return None

        _tex.integrate = _wrapped

    q_frames: queue.Queue = queue.Queue(maxsize=8)
    q_tracked: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    tr_ms, mp_ms, io_ms = [], [], []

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
            except Exception as exc:  # noqa: BLE001
                print(f"[cam] track failed: {exc!r}", flush=True)
                continue
            tr_ms.append((time.perf_counter() - t) * 1000)
            q_tracked.put((frame, tracking))

    th_io = threading.Thread(target=io_worker, daemon=True)
    th_tr = threading.Thread(target=track_worker, daemon=True)
    t0 = time.perf_counter()
    th_io.start(); th_tr.start()
    n = 0
    try:
        while time.perf_counter() - t0 < args.seconds:
            try:
                frame, tracking = q_tracked.get(timeout=1.0)
            except queue.Empty:
                continue
            t = time.perf_counter()
            try:
                mapper.update(MapPacket(frame, tracking))
            except Exception as exc:  # noqa: BLE001
                print(f"[cam] map failed: {exc!r}", flush=True)
            mp_ms.append((time.perf_counter() - t) * 1000)
            n += 1
    finally:
        stop.set()
    wall = time.perf_counter() - t0
    ms = lambda v: (round(float(np.percentile(v, 50)), 1), round(float(np.percentile(v, 90)), 1)) if v else (0, 0)
    print(f"[cam] frames={n} wall={wall:.1f}s fps={n/max(wall,1e-9):.2f}", flush=True)
    print(f"[cam] io p50/p90={ms(io_ms)}ms track p50/p90={ms(tr_ms)}ms map p50/p90={ms(mp_ms)}ms", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    try:
        mesh = mapper.get_latest_mesh()
        if mesh is None:
            mesh = mapper._extract_legacy_mesh(); mesh = mapper._apply_output_axis_transform(mesh)
        mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out / "cam_mesh.ply"), mesh, write_vertex_normals=True)
        print(f"[cam] mesh verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
        try:
            tex = getattr(mapper, "texture", None)
            if tex is not None:
                tm = tex.apply_to_mesh(mesh)
                ok = o3d.io.write_triangle_mesh(str(out / "cam_mesh_textured.obj"), tm,
                                                write_vertex_normals=True, write_vertex_colors=True)
                print(f"[cam] textured exported ok={ok}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[cam] textured export failed: {exc!r}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[cam] mesh export failed: {exc!r}", flush=True)
    try:
        sc.close()
    except Exception:
        pass
    sys.stdout.flush()
    os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
