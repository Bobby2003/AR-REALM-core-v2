""""织布"网格原型入口：深度图行/列连边 + 多帧增量拼接。

用法：
  python tree\\Pointcloud2Mesh\\depthmesh_main.py --mode vis
  python tree\\Pointcloud2Mesh\\depthmesh_main.py --mode headless --seconds 20 --out out/depthmesh.ply
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from config import model_dir  # noqa: E402
from depthmesh_pipeline import DepthMeshBuilder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Depth-map meshing + incremental stitching (CPU)")
    ap.add_argument("--mode", choices=["vis", "headless"], default="vis")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stride", type=int, default=4, help="深度图采样步长（4=每 4 像素）")
    ap.add_argument("--depth-diff-mm", type=float, default=35.0, help="连边深度差阈值")
    ap.add_argument("--voxel", type=float, default=0.015, help="顶点去重体素")
    ap.add_argument("--vis-interval", type=int, default=10)
    ap.add_argument("--no-fuse", dest="fuse", action="store_false", default=True,
                    help="导出时不做 Poisson 单层化（默认做）")
    ap.add_argument("--no-planar", dest="planar", action="store_false", default=True,
                    help="关闭平面区域合并（默认做：平面合并成大多边形）")
    args = ap.parse_args()

    builder = DepthMeshBuilder(stride=args.stride, depth_diff_mm=args.depth_diff_mm,
                               voxel=args.voxel)
    try:
        if args.mode == "headless":
            stats = builder.run(seconds=args.seconds or 20.0, max_frames=args.max_frames)
            out = Path(args.out) if args.out else (model_dir() / "depthmesh_quads.obj")
            meta = builder.export_mesh(out, fuse=args.fuse, planar=args.planar)
            stats["mesh"] = meta
            (model_dir() / "depthmesh_stats.json").write_text(
                json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
            sys.stdout.flush()
            os._exit(0 if meta.get("ok") else 1)

        # ---------------- 可视化：实时累积网格 ----------------
        import open3d as o3d

        vis = o3d.visualization.Visualizer()
        vis.create_window("Depth-mesh (weaving) CPU", width=1280, height=720)
        opt = vis.get_render_option()
        try:
            opt.background_color = np.array([0.10, 0.10, 0.12])
        except Exception:
            pass
        live = o3d.geometry.TriangleMesh()
        added = False
        n = 0
        t0 = time.perf_counter()
        last_print = 0.0
        try:
            while True:
                if args.seconds is not None and time.perf_counter() - t0 >= args.seconds:
                    break
                if args.max_frames is not None and builder.processed >= args.max_frames:
                    break
                if not builder.step():
                    break
                n += 1
                if n % max(1, args.vis_interval) == 0:
                    mesh = builder.acc.merged_mesh()
                    if mesh is not None and len(mesh.triangles) > 0:
                        live.vertices = mesh.vertices
                        live.triangles = mesh.triangles
                        if mesh.has_vertex_normals():
                            live.vertex_normals = mesh.vertex_normals
                        else:
                            live.compute_vertex_normals()
                        if not added:
                            vis.add_geometry(live, reset_bounding_box=True)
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
                            vis.update_geometry(live)
                now = time.perf_counter()
                if now - last_print >= 2.0:
                    last_print = now
                    fps = n / max(now - t0, 1e-9)
                    st = builder.acc.stats()
                    print(f"[depthmesh] frames={n} fps={fps:.1f} verts={st.get('verts', 0)} "
                          f"quads={st.get('quads', 0)} add={st.get('add_frame_ms_last', 0)}ms", flush=True)
                if not vis.poll_events():
                    break
                vis.update_renderer()
        finally:
            _exc = sys.exc_info()
            if _exc[0] is not None:
                print(f"[depthmesh] 运行中断: {_exc[0].__name__}: {_exc[1]}", flush=True)
                import traceback as _tb
                _tb.print_exception(_exc[0], _exc[1], _exc[2])
            try:
                if added or builder.processed > 0:
                    out = model_dir() / "depthmesh.ply"
                    mesh = builder.acc.merged_mesh()
                    if mesh is not None:
                        o3d.io.write_triangle_mesh(str(out), mesh, write_vertex_normals=True)
                        print(f"[depthmesh] mesh exported: {out} verts={len(mesh.vertices)}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[depthmesh] export failed: {exc!r}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0 if _exc[0] is None else 1)
        return 0
    finally:
        builder.close()


if __name__ == "__main__":
    raise SystemExit(main())
