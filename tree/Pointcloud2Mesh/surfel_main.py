"""Surfel Fusion 主入口（CPU 实时）。

用法：
  python tree\\Pointcloud2Mesh\\surfel_main.py --mode vis      # 实时看 surfel 点云
  python tree\\Pointcloud2Mesh\\surfel_main.py --mode headless --seconds 20 --out out/surfel.ply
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
from surfel_pipeline import SurfelBuilder  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Surfel Fusion (CPU)")
    ap.add_argument("--mode", choices=["vis", "headless"], default="vis")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--voxel", type=float, default=0.01, help="surfel 体素大小（m）")
    ap.add_argument("--poisson-depth", type=int, default=9)
    ap.add_argument("--stride", type=int, default=3, help="像素采样步长（越大越快、越稀疏）")
    ap.add_argument("--tracker", choices=["pcd", "orig"], default="pcd",
                    help="pcd=直接用第一步点云做ICP；orig=工作区RGBD tracker")
    ap.add_argument("--vis-interval", type=int, default=8, help="每 N 帧刷新一次 surfel 显示")
    args = ap.parse_args()

    builder = SurfelBuilder(voxel_size=args.voxel, stride=args.stride, tracker_mode=args.tracker)
    try:
        if args.mode == "headless":
            stats = builder.run(seconds=args.seconds or 20.0, max_frames=args.max_frames)
            out = Path(args.out) if args.out else (model_dir() / "surfel_mesh.ply")
            mesh = builder.surfel.to_mesh(poisson_depth=args.poisson_depth)
            meta = {"ok": False}
            if mesh is not None and len(mesh.triangles) > 0:
                import open3d as o3d
                out.parent.mkdir(parents=True, exist_ok=True)
                ok = o3d.io.write_triangle_mesh(str(out), mesh, write_vertex_normals=True)
                meta = {"ok": bool(ok), "path": str(out),
                        "vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}
            stats["mesh"] = meta
            (model_dir() / "surfel_stats.json").write_text(
                json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
            sys.stdout.flush()
            os._exit(0 if meta.get("ok") else 1)

        # ---------------- 可视化：实时显示 surfel 点云 ----------------
        import open3d as o3d

        vis = o3d.visualization.Visualizer()
        vis.create_window("Surfel Fusion (CPU live)", width=1280, height=720)
        opt = vis.get_render_option()
        try:
            opt.background_color = np.array([0.10, 0.10, 0.12])
            opt.point_size = 2.0
        except Exception:
            pass
        live = o3d.geometry.PointCloud()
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
                    pts, _nrm, col, _w = builder.surfel.get_arrays()
                    if len(pts) > 0:
                        live.points = o3d.utility.Vector3dVector(pts)
                        live.colors = o3d.utility.Vector3dVector(np.clip(col, 0, 1))
                        if not added:
                            vis.add_geometry(live, reset_bounding_box=True)
                            added = True
                        else:
                            vis.update_geometry(live)
                now = time.perf_counter()
                if now - last_print >= 2.0:
                    last_print = now
                    fps = n / max(now - t0, 1e-9)
                    st = builder.surfel.stats()
                    print(f"[surfel] frames={n} fps={fps:.1f} surfels={st['surfels']} "
                          f"integ={st['integrate_ms_last']}ms", flush=True)
                if not vis.poll_events():
                    break
                vis.update_renderer()
        finally:
            try:
                if added:
                    out = model_dir() / "surfel_mesh.ply"
                    mesh = builder.surfel.to_mesh(poisson_depth=args.poisson_depth)
                    if mesh is not None:
                        o3d.io.write_triangle_mesh(str(out), mesh, write_vertex_normals=True)
                        print(f"[surfel] mesh exported: {out} verts={len(mesh.vertices)}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[surfel] mesh export failed: {exc!r}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        return 0
    finally:
        builder.close()


if __name__ == "__main__":
    raise SystemExit(main())


