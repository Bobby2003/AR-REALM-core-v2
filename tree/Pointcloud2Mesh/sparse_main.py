"""稀疏块级 TSDF + 增量 MC 主入口（CPU）。

用法：
  python tree\\Pointcloud2Mesh\\sparse_main.py --mode vis
  python tree\\Pointcloud2Mesh\\sparse_main.py --mode headless --seconds 20 --out out/sparse.ply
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
from sparse_tsdf_pipeline import SparseTSDFBuilder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Sparse TSDF + incremental MC (CPU)")
    ap.add_argument("--mode", choices=["vis", "headless"], default="vis")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--sdf-trunc", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--mc-interval", type=int, default=8)
    ap.add_argument("--mc-max-blocks", type=int, default=128)
    ap.add_argument("--vis-interval", type=int, default=8)
    args = ap.parse_args()

    builder = SparseTSDFBuilder(
        voxel_size=args.voxel, sdf_trunc=args.sdf_trunc, stride=args.stride,
        mc_interval=args.mc_interval, mc_max_blocks=args.mc_max_blocks,
    )
    try:
        if args.mode == "headless":
            stats = builder.run(seconds=args.seconds or 20.0, max_frames=args.max_frames)
            out = Path(args.out) if args.out else (model_dir() / "sparse_mesh.ply")
            meta = builder.export_mesh(out)
            stats["mesh"] = meta
            (model_dir() / "sparse_stats.json").write_text(
                json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
            sys.stdout.flush()
            os._exit(0 if meta.get("ok") else 1)

        # ---------------- 可视化：增量网格实时显示 ----------------
        import open3d as o3d

        vis = o3d.visualization.Visualizer()
        vis.create_window("Sparse TSDF + incremental MC (CPU)", width=1280, height=720)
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
                    mesh = builder.tsdf.merged_mesh()
                    if mesh is not None and len(mesh.triangles) > 0:
                        live.vertices = mesh.vertices
                        live.triangles = mesh.triangles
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
                    st = builder.tsdf.stats()
                    print(f"[sparse] frames={n} fps={fps:.1f} blocks={st['blocks']} "
                          f"verts={st['mesh_vertices']} fuse={st['integrate_ms_last']}ms "
                          f"mc={st['extract_ms_last']}ms", flush=True)
                if not vis.poll_events():
                    break
                vis.update_renderer()
        finally:
            try:
                if added:
                    out = model_dir() / "sparse_mesh.ply"
                    mesh = builder.tsdf.merged_mesh()
                    if mesh is not None:
                        o3d.io.write_triangle_mesh(str(out), mesh, write_vertex_normals=True)
                        print(f"[sparse] mesh exported: {out} verts={len(mesh.vertices)}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[sparse] mesh export failed: {exc!r}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        return 0
    finally:
        builder.close()


if __name__ == "__main__":
    raise SystemExit(main())
