"""第一人称实时渲染视频：沿数据集相机轨迹渲染（模拟 VR 第一人称视角）。

用法: python rt3d_walkthrough.py --mesh <refined.stl> [--frames 240] [--fps 30]
输出: output/walkthrough_<ts>/walkthrough.mp4 + 关键帧 PNG
"""
from __future__ import annotations
import argparse, json, sys, tempfile, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()
    import cv2
    import open3d as o3d
    import time

    # mesh（默认最新 refine 输出）
    if args.mesh:
        mesh_path = Path(args.mesh)
    else:
        cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("refine_*"))
        if not cands:
            print("[walk] 没有精化 mesh（先跑 rt3d_refine_export.py）", flush=True)
            return 1
        mesh_path = cands[-1] / "refined.stl"
    # ASCII 临时路径（中文路径问题）
    tmp = Path(tempfile.gettempdir()) / "walk_render"
    tmp.mkdir(exist_ok=True)
    shutil.copy2(mesh_path, tmp / "mesh.stl")
    m = o3d.io.read_triangle_mesh(str(tmp / "mesh.stl"))
    m.compute_vertex_normals()
    m.paint_uniform_color([0.82, 0.84, 0.88])
    # 世界 Y-down -> 显示 Y-up
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    m.transform(D)
    print(f"[walk] mesh: {len(m.vertices)} verts {len(m.triangles)} tris", flush=True)

    # 轨迹（数据集 bench_traj2，c2w）
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = [np.asarray(p["T_wc"], dtype=np.float64) for p in traj]
    stride = max(1, len(poses) // args.frames)
    picks = list(range(0, len(poses), stride))[: args.frames]
    print(f"[walk] {len(picks)} 帧（轨迹 {len(poses)} 个位姿）", flush=True)

    # 渲染
    renderer = o3d.visualization.rendering.OffscreenRenderer(args.width, args.height)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [0.82, 0.84, 0.88, 1.0]
    renderer.scene.add_geometry("room", m, mat)
    renderer.scene.set_background([0.05, 0.05, 0.08, 1.0])
    # 光照
    try:
        renderer.scene.scene.set_sun_light([0.2, -0.5, -0.8], [1, 1, 1], 60000)
        renderer.scene.scene.enable_sun_light(True)
    except Exception:
        pass

    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("walkthrough_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    video_p = str(out_dir / "walkthrough.mp4")
    writer = cv2.VideoWriter(video_p, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    # 房间中心（显示系）
    bbox = m.get_axis_aligned_bounding_box()
    room_center = np.asarray(bbox.get_center())
    t0 = time.perf_counter()
    for k, i in enumerate(picks):
        T = D @ poses[i]          # 变换到显示系（Y-up）
        eye = T[:3, 3]
        # 第一人称：看向房间中心（环视）
        target = room_center.copy()
        if np.linalg.norm(target - eye) < 0.2:
            target = eye + np.array([0.0, 0.0, 1.0])
        up = np.array([0.0, 1.0, 0.0])
        try:
            renderer.scene.camera.look_at(eye, target, up)
        except Exception:
            continue
        img = renderer.render_to_image()
        arr = np.asarray(img)
        frame = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        writer.write(frame)
        if k % 40 == 0:
            tmp_png = Path(tempfile.gettempdir()) / f"walk_frame_{k:04d}.png"
            cv2.imwrite(str(tmp_png), frame)
            if tmp_png.exists():
                shutil.copy2(tmp_png, out_dir / f"frame_{k:04d}.png")
            print(f"  {k}/{len(picks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    writer.release()
    print(f"[walk] 完成: {video_p}（{len(picks)} 帧, {len(picks)/args.fps:.1f}s @ {args.fps}fps）", flush=True)
    # 抽最后一张关键帧做预览
    img = renderer.render_to_image()
    o3d.io.write_image(str(out_dir / "preview.png"), img)
    print(f"[walk] 输出: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
