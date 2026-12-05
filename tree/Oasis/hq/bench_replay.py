"""精简回放基准：只测 track + map（工作区 VBG 管线），不渲染/不中途导出。

用法：
  python bench_replay.py --dataset <path> [--max-frames 200] [--voxel 0.02]
输出：每帧 track/map 耗时、处理 fps、最终 mesh 顶点数、导出 PLY。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_frames(ds: Path):
    meta = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    if isinstance(meta, dict):
        meta = meta.get("frames", [])
    return meta


def _read_depth(path: Path) -> np.ndarray:
    import cv2
    arr = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)


def _read_color(path: Path) -> np.ndarray:
    import cv2
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "bench_hq"))
    ap.add_argument("--no-texture", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="强制 CPU VBG（稳定）")
    args = ap.parse_args()

    import os
    if args.no_texture:
        os.environ["CENTER_TEXTURE_ENABLE"] = "0"
    import open3d as o3d
    if args.cpu:
        from Pointcloud2mesh.mapping import mapper as _m
        _m._RESOLVED_VOLUME_DEVICE = o3d.core.Device("CPU:0")
        print("[bench] forced CPU VBG", flush=True)
    from Pointcloud2mesh.common.types import RGBDFrame, MapPacket
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_mapper, build_tracker

    ds = Path(args.dataset)
    frames = _load_frames(ds)
    print(f"[bench] dataset={ds.name} frames={len(frames)}", flush=True)
    # 数据集内参（meta.json intrinsics 优先，fallback camera_primesense）
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta.get("intrinsics", {})
    if itr.get("fx"):
        W, H = int(itr["width"]), int(itr["height"])
        fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    else:
        cam = json.loads((ds / "camera_primesense.json").read_text(encoding="utf-8"))
        W, H = int(cam["width"]), int(cam["height"])
        K = cam["intrinsic_matrix"]
        fx, cx, fy, cy = float(K[0]), float(K[2]), float(K[4]), float(K[5])

    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.tracking_camera = CameraIntrinsics(W // 2, H // 2, fx / 2, fy / 2, cx / 2, cy / 2)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    if args.voxel:
        cfg.mapping.voxel_length = float(args.voxel)
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    cfg.logging.save_log = False
    print(f"[bench] cam={W}x{H} fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f} "
          f"voxel={cfg.mapping.voxel_length} texture={not args.no_texture}", flush=True)

    tracker = build_tracker(cfg)
    mapper = build_mapper(cfg)
    tr_ms, mp_ms = [], []
    t0 = time.perf_counter()
    n = 0
    for fr in frames:
        if args.max_frames and n >= args.max_frames:
            break
        idx = int(fr.get("index", 0))
        df = ds / "depth" / f"{idx:05d}.png"
        cf = ds / "color" / f"{idx:05d}.jpg"
        depth = _read_depth(df)
        color = _read_color(cf)
        if depth is None or color is None:
            continue
        frame = RGBDFrame(frame_id=int(fr["frame_id"]), device_timestamp=float(fr.get("timestamp_us", fr.get("timestamp", 0))) / 1e6,
                          host_timestamp=None, color=color,
                          depth=depth.astype(np.uint16),
                          mask=(depth > 0).astype(np.uint8), extras={})
        try:
            t = time.perf_counter()
            tracking = tracker.track(frame)
            tr_ms.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            mapper.update(MapPacket(frame, tracking))
            mp_ms.append((time.perf_counter() - t) * 1000)
        except Exception as exc:  # noqa: BLE001
            print(f"[bench] frame {n} failed: {exc!r}", flush=True)
            continue
        n += 1
    wall = time.perf_counter() - t0
    ms = lambda v: (round(float(np.percentile(v, 50)), 1), round(float(np.percentile(v, 90)), 1)) if v else (0, 0)
    print(f"[bench] frames={n} wall={wall:.1f}s fps={n/max(wall,1e-9):.2f}", flush=True)
    print(f"[bench] track p50/p90={ms(tr_ms)}ms  map p50/p90={ms(mp_ms)}ms", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        mesh = mapper.get_latest_mesh()
        if mesh is None:
            mesh = mapper._extract_legacy_mesh()
            mesh = mapper._apply_output_axis_transform(mesh)
        mesh.compute_vertex_normals()
        ply = out / "hq_mesh.ply"
        o3d.io.write_triangle_mesh(str(ply), mesh, write_vertex_normals=True)
        print(f"[bench] mesh verts={len(mesh.vertices)} tris={len(mesh.triangles)} -> {ply}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[bench] mesh export failed: {exc!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
