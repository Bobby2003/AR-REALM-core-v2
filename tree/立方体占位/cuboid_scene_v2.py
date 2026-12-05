"""立方体占位勾勒 v2：房间用"线框细杆"（12 条边，不遮挡），物体用实心 box。

问题修复：v1 的房间是实心大 box -> 打开 STL 只看到外壳，内部物体全被挡住。
本版：房间 = 12 条细边框杆（2cm×2cm），物体 = 实心 AABB box -> 打开能看到"房间边界 + 内部物体"。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))


def load_points():
    import open3d as o3d
    import tempfile, shutil
    cands = [
        ROOT / "temp" / "research_data" / "bench_async" / "async_mesh.ply",
        ROOT / "temp" / "research_data" / "hq_quality" / "async_mesh.ply",
    ]
    src = next((c for c in cands if c.exists()), None)
    if src is None:
        raise SystemExit("找不到输入 mesh")
    tmp = Path(tempfile.gettempdir()) / "cuboid_scene2"
    tmp.mkdir(exist_ok=True)
    dst = tmp / "src.ply"
    shutil.copy2(src, dst)
    m = o3d.io.read_triangle_mesh(str(dst))
    m.compute_vertex_normals()
    pcd = m.sample_points_uniformly(number_of_points=min(300000, max(80000, len(m.triangles) // 4)))
    return np.asarray(pcd.points)


def cluster_boxes(P, eps=0.08, min_pts=50, min_size=0.06):
    vox = np.floor(P / eps).astype(np.int64)
    keys, inv = np.unique(vox, axis=0, return_inverse=True)
    parent = list(range(len(keys)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    vox_index = {tuple(k): i for i, k in enumerate(keys)}
    for k, i in vox_index.items():
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nk = (k[0] + dx, k[1] + dy, k[2] + dz)
            if nk in vox_index:
                union(i, vox_index[nk])
    roots = np.array([find(i) for i in range(len(keys))])
    pt_roots = roots[inv]
    boxes = []
    for r in np.unique(pt_roots):
        m = pt_roots == r
        if m.sum() < min_pts:
            continue
        pts = P[m]
        lo = np.percentile(pts, 1, axis=0)
        hi = np.percentile(pts, 99, axis=0)
        size = hi - lo
        if size.max() < min_size or size.max() > 4.5:
            continue
        boxes.append(dict(lo=lo, hi=hi, size=size, n=int(m.sum())))
    boxes.sort(key=lambda b: -b["n"])
    return boxes


def label_box(b):
    sx, sy, sz = b["size"]
    h = sy
    if h < 0.25 and max(sx, sz) < 1.2:
        return "低矮物件"
    if h < 0.9 and max(sx, sz) > 1.0:
        return "桌面/平台"
    if h > 0.9 and max(sx, sz) < 0.6:
        return "柱状物/柜"
    if h > 0.9 and max(sx, sz) > 0.8:
        return "大型家具"
    if max(sx, sy, sz) < 0.4:
        return "小物件"
    return "物体"


def box_mesh(lo, hi):
    """实心 box mesh（numpy V/F）。"""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    V = np.array([
        [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
    ])
    F = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
        [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ], dtype=np.int64)
    return V, F


def room_frame(lo, hi, t=0.02):
    """房间 12 条边细杆（不遮挡视线）。"""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    vs, fs = [], []
    off = 0
    # 12 条边：沿 x / y / z 的杆
    edges = []
    # x 方向（4 条）：从 (x0..x1)，y/z 在角上
    for y in (lo[1], hi[1]):
        for z in (lo[2], hi[2]):
            edges.append(([lo[0], y, z], [hi[0], y + t, z + t]))
    # y 方向（4 条）
    for x in (lo[0], hi[0]):
        for z in (lo[2], hi[2]):
            edges.append(([x, lo[1], z], [x + t, hi[1], z + t]))
    # z 方向（4 条）
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            edges.append(([x, y, lo[2]], [x + t, y + t, hi[2]]))
    for a, b in edges:
        v, f = box_mesh(a, b)
        vs.append(v); fs.append(f + off); off += len(v)
    return np.vstack(vs), np.vstack(fs)


def render_preview(room_lo, room_hi, boxes, png):
    """Open3D 渲染：房间线框 + 物体实心（从外看，验证物体可见）。"""
    import open3d as o3d
    import cv2
    r = o3d.visualization.rendering.OffscreenRenderer(1200, 1200)
    r.scene.set_background([0.06, 0.06, 0.08, 1.0])
    palette = np.array([
        [0.95, 0.55, 0.25], [0.35, 0.85, 0.45], [0.90, 0.90, 0.55],
        [0.85, 0.45, 0.85], [0.55, 0.85, 0.85], [0.95, 0.80, 0.95],
        [0.60, 0.75, 0.95], [0.95, 0.70, 0.60],
    ])
    # 房间线框
    lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
        o3d.geometry.AxisAlignedBoundingBox(room_lo, room_hi))
    lines.colors = o3d.utility.Vector3dVector(np.tile([0.35, 0.65, 1.0], (len(lines.lines), 1)))
    mat_line = o3d.visualization.rendering.MaterialRecord()
    mat_line.shader = "unlitLine"
    mat_line.line_width = 2.5
    r.scene.add_geometry("room", lines, mat_line)
    # 物体实心
    for i, b in enumerate(boxes):
        V, F = box_mesh(b["lo"], b["hi"])
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        mesh.compute_vertex_normals()
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"
        mat.base_color = [float(c) for c in palette[i % len(palette)]] + [1.0]
        r.scene.add_geometry(f"b{i}", mesh, mat)
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 30000)
        r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    lo = np.asarray(room_lo, dtype=np.float64)
    hi = np.asarray(room_hi, dtype=np.float64)
    center = (lo + hi) / 2
    extent = float(np.max(hi - lo))
    tiles = []
    for dd in (np.array([0.85, 0.45, 0.85]), np.array([-0.5, 0.8, 0.6])):
        eye = center + dd / np.linalg.norm(dd) * extent * 1.35
        r.scene.camera.look_at(eye, center, [0.0, -1.0, 0.0])
        tiles.append(cv2.cvtColor(np.asarray(r.render_to_image()), cv2.COLOR_RGB2BGR))
    cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(png))


def main() -> int:
    P = load_points()
    out_dir = ROOT / "tree" / "立方体占位" / ("cuboids_v2_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    lo = np.percentile(P, 1, axis=0)
    hi = np.percentile(P, 99, axis=0)
    room = dict(lo=lo.tolist(), hi=hi.tolist(), size=(hi - lo).tolist())
    print(f"[cuboid2] 房间 box: {np.round(hi-lo,2)}", flush=True)
    boxes = cluster_boxes(P)
    for b in boxes:
        b["label"] = label_box(b)
    print(f"[cuboid2] 物体 {len(boxes)} 个", flush=True)

    # ===== 导出：房间线框杆 + 物体实心 box =====
    from pointcloud_to_mesh import _write_stl
    rv, rf = room_frame(lo, hi, t=0.02)
    Vs, Fs = [rv], [rf]
    off = len(rv)
    for b in boxes:
        v, f = box_mesh(b["lo"], b["hi"])
        Vs.append(v); Fs.append(f + off); off += len(v)
    _write_stl(out_dir / "cuboid_scene_v2.stl", np.vstack(Vs), np.vstack(Fs))
    print(f"[cuboid2] STL: room frame({len(rv)}v) + {len(boxes)} object boxes", flush=True)

    # JSON
    objs = [dict(label=b["label"], lo=[round(v, 3) for v in b["lo"]],
                 hi=[round(v, 3) for v in b["hi"]],
                 size=[round(v, 3) for v in b["size"]], n_points=b["n"]) for b in boxes]
    (out_dir / "scene_cuboids_v2.json").write_text(json.dumps(dict(
        room=dict(lo=[round(v, 3) for v in room["lo"]], hi=[round(v, 3) for v in room["hi"]],
                  size=[round(v, 3) for v in room["size"]]),
        n_objects=len(boxes), objects=objs), indent=2, ensure_ascii=False), encoding="utf-8")

    # 渲染
    render_preview(lo, hi, boxes, out_dir / "cuboid_scene_v2.jpg")
    print(f"[cuboid2] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
