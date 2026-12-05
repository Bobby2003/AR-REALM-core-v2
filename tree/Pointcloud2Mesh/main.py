"""第二步点云转模型入口。

用法：
  # 实时可视化（相机，边扫边看白模生成；关窗口退出）
  python tree\\Pointcloud2Mesh\\main.py --mode vis

  # 无窗口跑 20 秒并导出白模
  python tree\\Pointcloud2Mesh\\main.py --mode headless --seconds 20 --out out/white.ply

参数：
  --no-clean        不做第一步深度清洗（用原始深度）
  --no-template     清洗时不加载空间驻波模板
  --lowpass-sigma   清洗低通 sigma（0=关）
  --free-view       可视化时不自动重置视角（可自由旋转；可能出画面）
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

from config import make_config, model_dir  # noqa: E402
from pipeline import ModelBuilder  # noqa: E402


def _frame_mesh(vis, live, mesh, added: bool, free_view: bool) -> tuple[bool, str]:
    """把最新 mesh 贴到 live 对象并刷新窗口（不触发全量提取）。"""
    import open3d as o3d

    if mesh is None or len(mesh.triangles) < 20:
        return added, ""
    live.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices))
    live.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles))
    live.compute_vertex_normals()
    if not added:
        vis.add_geometry(live, reset_bounding_box=True)
        added = True
    else:
        vis.update_geometry(live)
    if not free_view:
        # 自动对准：看向 mesh 中心，保证始终可见
        bbox = live.get_axis_aligned_bounding_box()
        center = np.asarray(bbox.get_center(), dtype=np.float64)
        extent = float(np.linalg.norm(np.asarray(bbox.get_extent())))
        try:
            vc = vis.get_view_control()
            vc.set_lookat(center)
            vc.set_front([0.0, 0.0, -1.0])
            vc.set_up([0.0, -1.0, 0.0])
            # zoom 按 mesh 大小估算（越大约远）
            vc.set_zoom(max(0.10, min(0.60, 0.25 * 3.0 / max(extent, 0.5))))
        except Exception:
            pass
    return added, f"verts={len(mesh.vertices)}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Pointcloud2Mesh: 点云转模型（第二步）")
    ap.add_argument("--mode", choices=["vis", "headless"], default="vis")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None, help="白模输出路径（headless）")
    ap.add_argument("--no-clean", dest="clean", action="store_false", default=True)
    ap.add_argument("--no-template", dest="template", action="store_false", default=True)
    ap.add_argument("--lowpass-sigma", type=float, default=10.0)
    ap.add_argument("--mesh-vis-interval", type=int, default=8,
                    help="可视化时每 N 帧刷新一次网格（读 mapper 缓存，不重新提取）")
    ap.add_argument("--free-view", action="store_true", help="不自动重置视角")
    ap.add_argument("--gpu-tsdf", action="store_true",
                    help="TSDF 用 CUDA（更快但与相机 SDK 同进程可能偶发崩溃）")
    args = ap.parse_args()
    if args.mode == "headless" and args.seconds is None and args.max_frames is None:
        args.seconds = 20.0

    builder = ModelBuilder(
        cfg=make_config(), clean_depth=args.clean, use_template=args.template,
        lowpass_sigma=args.lowpass_sigma,
    )

    try:
        if args.mode == "headless":
            stats = builder.run(seconds=args.seconds, max_frames=args.max_frames)
            out = Path(args.out) if args.out else (model_dir() / "white_latest.ply")
            meta = builder.export_mesh(out)
            stats["export"] = meta
            (model_dir() / "stats.json").write_text(
                json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
            # 直接退出：避免 Open3D/CUDA 在进程退出时崩溃（0xC0000409）
            os._exit(0 if meta.get("ok") else 1)

        # ---------------- 可视化：实时显示白模（只读 mapper 缓存，不重复提取） ----------------
        import open3d as o3d

        vis = o3d.visualization.Visualizer()
        vis.create_window("Pointcloud2Mesh (live)", width=1280, height=720)
        opt = vis.get_render_option()
        try:
            opt.background_color = np.array([0.10, 0.10, 0.12])
            opt.mesh_show_wireframe = False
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
                if n % max(1, args.mesh_vis_interval) == 0:
                    mesh = builder.mapper.get_latest_mesh()  # 只读缓存
                    added, info = _frame_mesh(vis, live, mesh, added, args.free_view)
                now = time.perf_counter()
                if now - last_print >= 2.0:
                    last_print = now
                    fps = n / max(now - t0, 1e-9)
                    mesh = builder.mapper.get_latest_mesh()
                    nv = 0 if mesh is None else len(mesh.vertices)
                    print(f"[p2m] frames={n} fps={fps:.1f} mesh_verts={nv}", flush=True)
                if not vis.poll_events():
                    break
                vis.update_renderer()
        finally:
            try:
                if added:
                    out = model_dir() / "white_latest.ply"
                    meta = builder.export_mesh(out)
                    print(f"[p2m] exported: {meta}", flush=True)
            except Exception:
                pass
            # 不调用 destroy_window：Open3D 窗口 + CUDA 同进程退出会崩溃，
            # 直接 os._exit 让系统回收（白模已导出）。
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        return 0
    finally:
        builder.close()


if __name__ == "__main__":
    raise SystemExit(main())



