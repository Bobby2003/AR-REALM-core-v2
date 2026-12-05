"""立方体占位勾勒：整个房间用房间立方体占位，每个识别出的物体用 AABB 立方体占位。

输入：工作区正确位姿重建的 mesh（bench_async）-> 采样点云
输出：
  scene_cuboids.json —— 房间 box + 每个物体 box（位置/尺寸/标签）
  cuboid_scene.stl  —— 所有立方体合并的 STL
  cuboid_scene.png  —— 全景 3D 视图（房间线框 + 物体彩色实心）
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
    tmp = Path(tempfile.gettempdir()) / "cuboid_scene"
    tmp.mkdir(exist_ok=True)
    dst = tmp / "src.ply"
    shutil.copy2(src, dst)
    m = o3d.io.read_triangle_mesh(str(dst))
    m.compute_vertex_normals()
    pcd = m.sample_points_uniformly(number_of_points=min(300000, max(80000, len(m.triangles) // 4)))
    P = np.asarray(pcd.points)
    print(f"[cuboid] 点云 {len(P)} 点（来自 {src.name}）", flush=True)
    return P


def cluster_boxes(P, eps=0.08, min_pts=50, min_size=0.06):
    """体素 union-find 聚类 -> 每簇 AABB。"""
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
        boxes.append(dict(lo=lo, hi=hi, size=size, n=int(m.sum()),
                          center=(lo + hi) / 2))
    boxes.sort(key=lambda b: -b["n"])
    return boxes


def label_box(b):
    """按尺寸/位置/形状给标签。"""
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


def render_cuboids(room, boxes, png):
    """实心 cuboid 渲染：房间半透明 + 物体实心彩色。"""
    import open3d as o3d
    import cv2
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    lo, hi = np.array(room["lo"]), np.array(room["hi"])
    palette = np.array([
        [0.95, 0.55, 0.25], [0.35, 0.85, 0.45], [0.90, 0.90, 0.55],
        [0.85, 0.45, 0.85], [0.55, 0.85, 0.85], [0.95, 0.80, 0.95],
        [0.60, 0.75, 0.95], [0.95, 0.70, 0.60],
    ])
    r = o3d.visualization.rendering.OffscreenRenderer(1200, 1200)
    r.scene.set_background([0.06, 0.06, 0.08, 1.0])
    # 房间 box（半透明蓝）
    rb = o3d.geometry.TriangleMesh.create_box(*(hi - lo))
    rb.translate(lo)
    rb.compute_vertex_normals()
    # 房间：半透明面 + 粗线框
    mat_room = o3d.visualization.rendering.MaterialRecord()
    mat_room.shader = "defaultLitTransparency"
    mat_room.base_color = [0.25, 0.55, 0.95, 0.10]
    r.scene.add_geometry("room", rb, mat_room)
    room_lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
        o3d.geometry.AxisAlignedBoundingBox(lo, hi))
    room_lines.colors = o3d.utility.Vector3dVector(np.tile([0.35, 0.65, 1.0], (len(room_lines.lines), 1)))
    mat_line = o3d.visualization.rendering.MaterialRecord()
    mat_line.shader = "unlitLine"
    mat_line.line_width = 3.0
    r.scene.add_geometry("roomlines", room_lines, mat_line)
    # 物体 box（实心彩色）
    for i, b in enumerate(boxes):
        mesh = o3d.geometry.TriangleMesh.create_box(*b["size"])
        mesh.translate(b["lo"])
        mesh.compute_vertex_normals()
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"
        mat.base_color = [float(c) for c in palette[i % len(palette)]] + [1.0]
        mat.base_roughness = 0.75
        r.scene.add_geometry(f"b{i}", mesh, mat)
        bl = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
            o3d.geometry.AxisAlignedBoundingBox(b["lo"], b["hi"]))
        bl.colors = o3d.utility.Vector3dVector(np.tile(palette[i % len(palette)], (len(bl.lines), 1)))
        r.scene.add_geometry(f"bl{i}", bl, mat_line)
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 30000)
        r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    center = (lo + hi) / 2
    extent = float(np.max(hi - lo))
    tiles = []
    for name, dd in {"iso": np.array([0.85, 0.45, 0.85]), "top": np.array([0.01, 1.0, 0.01])}.items():
        eye = center + dd / np.linalg.norm(dd) * extent * 1.45
        r.scene.camera.look_at(eye, center, [0.0, -1.0, 0.0])
        arr = np.asarray(r.render_to_image())
        tiles.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(png))
    print(f"[cuboid] 渲染: {png}", flush=True)


def main() -> int:
    P = load_points()
    out_dir = ROOT / "tree" / "立方体占位" / ("cuboids_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) 房间整体 box（立方体的"一部分" = 房间空间）
    lo = np.percentile(P, 1, axis=0)
    hi = np.percentile(P, 99, axis=0)
    room = dict(lo=lo.tolist(), hi=hi.tolist(), size=(hi - lo).tolist())
    print(f"[cuboid] 房间 box: {np.round(hi-lo,2)}", flush=True)
    # 2) 物体 boxes
    boxes = cluster_boxes(P)
    for b in boxes:
        b["label"] = label_box(b)
    print(f"[cuboid] 物体 {len(boxes)} 个", flush=True)
    for b in boxes[:25]:
        print(f"  {b['label']:<6s} size={np.round(b['size'],2)} n={b['n']}", flush=True)
    # 3) 导出
    boxes_json = []
    for b in boxes:
        boxes_json.append(dict(label=b["label"], lo=[round(v, 3) for v in b["lo"]],
                               hi=[round(v, 3) for v in b["hi"]],
                               size=[round(v, 3) for v in b["size"]], n_points=b["n"]))
    (out_dir / "scene_cuboids.json").write_text(json.dumps(dict(
        room=dict(lo=[round(v, 3) for v in room["lo"]], hi=[round(v, 3) for v in room["hi"]],
                  size=[round(v, 3) for v in room["size"]]),
        n_objects=len(boxes), objects=boxes_json), indent=2, ensure_ascii=False), encoding="utf-8")
    # 4) cuboid STL（所有 box 合并）
    import open3d as o3d
    from pointcloud_to_mesh import _write_stl
    meshes = []
    rb = o3d.geometry.TriangleMesh.create_box(*(np.array(hi) - np.array(lo)))
    rb.translate(lo)
    meshes.append(rb)
    for b in boxes:
        mb = o3d.geometry.TriangleMesh.create_box(*b["size"])
        mb.translate(b["lo"])
        meshes.append(mb)
    V_all, F_all = [], []
    off = 0
    for m in meshes:
        v = np.asarray(m.vertices); f = np.asarray(m.triangles)
        V_all.append(v); F_all.append(f + off); off += len(v)
    _write_stl(out_dir / "cuboid_scene.stl", np.vstack(V_all), np.vstack(F_all))
    # 5) 渲染
    render_cuboids(room, boxes, out_dir / "cuboid_scene.jpg")
    print(f"[cuboid] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
