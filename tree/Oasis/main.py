"""Oasis 双轨入口：快速轨（织布预览）+ 持久轨（分块 TSDF + 增量 MC + 分块存储）。

用法：
  # 实时双轨窗口（织布预览实时显示，持久轨后台融合）
  python tree\\Oasis\\main.py --mode vis

  # 无窗口跑 15 秒：导出 fast/persist mesh + 分块存储
  python tree\\Oasis\\main.py --mode headless --seconds 15 --out output --save-chunks output/chunks
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "Oasis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _run(args) -> dict:
    import open3d as o3d

    from core import FastTrack, FrameSource, PersistentTrack, PoseEstimator
    from oasis_config import DEFAULT_CHUNK_DIR, DEFAULT_OUT_DIR

    src = FrameSource()
    pose = PoseEstimator()
    fast = FastTrack()
    heavy = PersistentTrack()
    out_dir = Path(args.out) if args.out else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 加载已有分块（续扫）
    load_msg = None
    if args.load_chunks:
        try:
            load_msg = heavy.load_chunks(args.load_chunks)
            print(f"[oasis] loaded chunks: {load_msg}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[oasis] load chunks failed: {exc!r}", flush=True)

    vis = None
    fast_mesh = heavy_mesh = None
    added = False
    hwnd = None
    if args.mode == "vis":
        vis = o3d.visualization.Visualizer()
        vis.create_window("Oasis dual-track (fast=weave / persistent=TSDF)",
                          width=1280, height=720)
        opt = vis.get_render_option()
        try:
            opt.background_color = np.array([0.10, 0.10, 0.12])
            opt.mesh_show_back_face = True
        except Exception:
            pass
        fast_mesh = o3d.geometry.TriangleMesh()
        heavy_mesh = o3d.geometry.TriangleMesh()

    n = 0
    t0 = time.perf_counter()
    last_print = 0.0
    try:
        while True:
            if args.seconds is not None and time.perf_counter() - t0 >= args.seconds:
                break
            if args.max_frames is not None and n >= args.max_frames:
                break
            fr = src.get()
            if fr is None:
                continue
            fx, fy, cx, cy = src.fx, src.fy, src.cx, src.cy
            tr = pose.track(fr["depth"], fx, fy, cx, cy, fr["frame_id"], fr["ts"])
            n += 1
            if not getattr(tr, "success", True):
                continue
            T_wc = tr.T_wc
            # 快速轨
            fast.add(fr["depth"], T_wc, fx, fy, cx, cy, color=fr["color"])
            # 持久轨（融合 + 增量 MC）
            heavy.add(fr["depth"], T_wc, fx, fy, cx, cy, fr["frame_id"], fr["ts"],
                      color=fr["color"])
            heavy.extract()
            if vis is not None:
                if n <= 20 or n % 10 == 0:
                    fm = fast.mesh()
                    if fm is not None and len(fm.triangles) > 0:
                        fm.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0],
                                               [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64))
                        fast_mesh.vertices = fm.vertices
                        fast_mesh.triangles = fm.triangles
                        try:
                            fast_mesh.compute_vertex_normals()
                        except Exception:
                            pass
                        if not added:
                            vis.add_geometry(fast_mesh, reset_bounding_box=True)
                            try:
                                vc = vis.get_view_control()
                                vc.set_lookat([0.0, 0.0, 2.0])
                                vc.set_front([0.0, 0.0, -1.0])
                                vc.set_up([0.0, -1.0, 0.0])
                                vc.set_zoom(0.35)
                            except Exception:
                                pass
                            added = True
                        else:
                            vis.update_geometry(fast_mesh)
                if n % 30 == 0:
                    hm = heavy.mesh()
                    if hm is not None and len(hm.triangles) > 0:
                        hm.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0],
                                               [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64))
                        heavy_mesh.vertices = hm.vertices
                        heavy_mesh.triangles = hm.triangles
                        try:
                            heavy_mesh.paint_uniform_color([0.2, 0.7, 1.0])
                        except Exception:
                            pass
                        try:
                            heavy_mesh.compute_vertex_normals()
                        except Exception:
                            pass
                        if not added:
                            vis.add_geometry(heavy_mesh)
                        else:
                            vis.update_geometry(heavy_mesh)
                now = time.perf_counter()
                if now - last_print >= 0.5:
                    last_print = now
                    fps = n / max(now - t0, 1e-9)
                    hs = heavy.stats()
                    title = (f"Oasis | frames={n} fps={fps:.1f} | fast_verts={len(fast_mesh.vertices)} "
                             f"| tsdf_blocks={hs.get('blocks', 0)} verts={hs.get('mesh_vertices', 0)}")
                    try:
                        if hwnd is None:
                            hwnd = ctypes.windll.user32.FindWindowW(
                                None, "Oasis dual-track (fast=weave / persistent=TSDF)")
                        if hwnd:
                            ctypes.windll.user32.SetWindowTextW(hwnd, title)
                    except Exception:
                        pass
                    print(f"[oasis] {title}", flush=True)
                if not vis.poll_events():
                    break
                vis.update_renderer()
            else:
                now = time.perf_counter()
                if now - last_print >= 2.0:
                    last_print = now
                    print(f"[oasis] frames={n} fps={n/max(now-t0,1e-9):.1f} "
                          f"tsdf_blocks={heavy.stats().get('blocks', 0)}", flush=True)
    finally:
        try:
            src.close()
        except Exception:
            pass
        stats = dict(frames=n, fast_verts=fast.acc._n, fast_quads=len(fast.acc.quads),
                     tsdf=heavy.stats())
        # 导出
        try:
            fm = fast.mesh()
            if fm is not None:
                o3d.io.write_triangle_mesh(str(out_dir / "fast.ply"), fm, write_vertex_normals=True)
            hm = heavy.mesh()
            if hm is not None:
                try:
                    hm = heavy.texture_mesh(hm, src.fx, src.fy, src.cx, src.cy)
                except Exception as exc:  # noqa: BLE001
                    print(f"[oasis] texture failed: {exc!r}", flush=True)
                o3d.io.write_triangle_mesh(str(out_dir / "persist.ply"), hm, write_vertex_normals=True)
        except Exception as exc:  # noqa: BLE001
            stats["export_error"] = repr(exc)
        # 分块存储
        try:
            cdir = Path(args.save_chunks) if args.save_chunks else (out_dir / "chunks")
            stats["chunks"] = heavy.save_chunks(cdir)
        except Exception as exc:  # noqa: BLE001
            stats["chunks_error"] = repr(exc)
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
        print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
        if vis is not None:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    return {}


import ctypes  # noqa: E402  (win32 标题用)


def main() -> int:
    ap = argparse.ArgumentParser(description="Oasis dual-track (weave preview + TSDF persistent)")
    ap.add_argument("--mode", choices=["vis", "headless"], default="vis")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-chunks", default=None)
    ap.add_argument("--load-chunks", default=None)
    ap.add_argument("--no-press", dest="press", action="store_false", default=True)
    args = ap.parse_args()
    if args.mode == "headless" and args.seconds is None and args.max_frames is None:
        args.seconds = 15.0
    if not args.press:
        from oasis_config import PRESS, SHARPEN
        PRESS["ball_mm"] = 0.0
        SHARPEN["strength"] = 0.0
    _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
