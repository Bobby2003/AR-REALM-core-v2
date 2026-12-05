"""语义分区（结构化场景理解）：把场景分成"墙/地/顶 + 每个物体区域"，并分析大小/形状。

输入：工作区正确位姿重建的 mesh（bench_async 输出）或点云
输出：
  semantic_zones.json —— 每个区域：type / label / bbox / 尺寸 / 形状分析（PCA）/ 点数
  zones_vis.png —— 按区域着色的渲染图
  zones.ply —— 按区域着色的点云
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_points(args):
    import open3d as o3d
    src = None
    if args.input:
        src = Path(args.input)
    else:
        cands = [
            ROOT / "temp" / "research_data" / "bench_async" / "async_mesh.ply",
            ROOT / "temp" / "research_data" / "hq_quality" / "async_mesh.ply",
        ]
        for c in cands:
            if c.exists():
                src = c
                break
    if src is None:
        print("[sem] 找不到输入 mesh", flush=True)
        return None
    print(f"[sem] 输入: {src}", flush=True)
    # 中文路径 -> 临时
    import tempfile, shutil
    tmp = Path(tempfile.gettempdir()) / "sem_partition"
    tmp.mkdir(exist_ok=True)
    ext = src.suffix if src.suffix else ".ply"
    dst = tmp / f"src{ext}"
    shutil.copy2(src, dst)
    m = o3d.io.read_triangle_mesh(str(dst))
    if len(m.triangles) > 0:
        m.compute_vertex_normals()
        pcd = m.sample_points_uniformly(number_of_points=min(400000, max(100000, len(m.triangles) // 3)))
    else:
        pcd = o3d.io.read_point_cloud(str(dst))
    print(f"[sem] 点云: {len(pcd.points)} 点", flush=True)
    return pcd


def ransac_planes(points, n_planes=8, thresh=0.02, min_inliers=1500):
    """迭代 RANSAC 提取主平面（Open3D segment_plane）。返回 [(inlier_idx, normal, d)]。"""
    import open3d as o3d
    remain = np.arange(len(points))
    planes = []
    pcd_all = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cur = pcd_all
    for it in range(n_planes):
        if len(cur.points) < min_inliers:
            break
        model, inliers = cur.segment_plane(distance_threshold=thresh, ransac_n=3,
                                           num_iterations=2000)
        a, b, c, d = model
        n = np.array([a, b, c], dtype=np.float64)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            break
        n /= ln
        d /= ln
        if len(inliers) < min_inliers:
            break
        inl = np.asarray(inliers)
        planes.append(dict(idx=remain[inl], normal=n, d=float(d), count=len(inl)))
        keep = np.setdiff1d(np.arange(len(cur.points)), inl)
        remain = remain[keep]
        cur = cur.select_by_index(keep)
    return planes


def classify_plane(normal, d, points, floor_up=None):
    """平面分类：地面/顶/墙/其他（用自适应 up 方向）。"""
    if floor_up is None:
        # 自适应：取所有点云低处 15% 法线均值
        h = points[:, 1]
        low = points[h >= np.percentile(h, 85)]
        cand = normal  # 单平面无法自适应，用世界 Y 下
        floor_up = np.array([0.0, -1.0, 0.0])
    c = normal @ floor_up
    if c > 0.75:
        return "floor"
    if c < -0.75:
        return "ceiling"
    if abs(c) < 0.35:
        return "wall"
    return "plane"


def cluster_objects(points, eps=0.08, min_pts=80):
    """欧式聚类（体素 union-find），返回簇列表（点数组）。"""
    vox = np.floor(points / eps).astype(np.int64)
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
    clusters = []
    for r in np.unique(pt_roots):
        m = pt_roots == r
        if m.sum() >= min_pts:
            clusters.append(points[m])
    clusters.sort(key=lambda c: -len(c))
    return clusters


def shape_analysis(cluster):
    """PCA 形状分析：返回 (axes_sorted, ratios, shape_type)。"""
    c = cluster - cluster.mean(axis=0)
    cov = c.T @ c / max(len(c), 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    s = np.sqrt(np.maximum(vals, 1e-12))
    r = s / max(s[0], 1e-9)   # s1 >= s2 >= s3 -> r1=1
    # 形状判断
    if r[1] > 0.65 and r[2] > 0.65:
        shape = "blob"          # 球/立方体
    elif r[1] < 0.25 and r[2] < 0.25:
        shape = "rod"           # 细长杆
    elif r[1] > 0.65 and r[2] < 0.25:
        shape = "plate"         # 扁平片
    elif r[1] < 0.25:
        shape = "line"
    else:
        shape = "irregular"
    return s, r, shape


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2
    pcd = load_points(args)
    if pcd is None:
        return 1
    P = np.asarray(pcd.points)
    out_dir = Path(args.out) if args.out else (ROOT / "tree" / "RealTime3D" / "output" / ("semantic_zones_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # 1) 平面分割（墙/地/顶）
    planes = ransac_planes(P)
    print(f"[sem] 平面 {len(planes)} 个 ({time.perf_counter()-t0:.1f}s)", flush=True)
    plane_pts = np.zeros((0, 3))
    zones = []
    floor_up = None
    # 自适应 up：用最低处平面法线（假设有地板）
    if planes:
        # 先按数量排序，取"低处"最大平面作为地板候选
        best = max(planes, key=lambda p: p["count"])
        floor_up = best["normal"] if best["normal"] @ np.array([0, -1, 0]) > 0 else -best["normal"]
    # 全局 y 范围（世界 Y 下：y 大 = 低）
    y_lo, y_hi = np.percentile(P[:, 1], 2), np.percentile(P[:, 1], 98)
    for k, pl in enumerate(planes):
        pts = P[pl["idx"]]
        plane_pts = np.vstack([plane_pts, pts])
        # 平面法线方向（朝上 = -Y）
        up = np.array([0.0, -1.0, 0.0])
        c = pl["normal"] @ up
        # 平面位置：点的 y 均值归一化（0=最高/天花板, 1=最低/地板）
        ypos = (np.percentile(pts[:, 1], 50) - y_lo) / max(y_hi - y_lo, 1e-6)
        if abs(c) > 0.75:
            if ypos > 0.6:
                label = "floor"
            elif ypos < 0.4:
                label = "ceiling"
            else:
                label = "floor" if c > 0 else "ceiling"
        elif abs(c) < 0.35:
            label = "wall"
        else:
            label = "plane"
        lo = np.percentile(pts, 2, axis=0)
        hi = np.percentile(pts, 98, axis=0)
        zones.append(dict(type="plane", label=label, n=int(len(pts)),
                          bbox=dict(lo=lo.tolist(), hi=hi.tolist()),
                          size=(hi - lo).tolist(), normal=pl["normal"].tolist()))
        print(f"  平面 {k}: {label} n={len(pts)} size={np.round(hi-lo,2)}", flush=True)
    # 2) 剩余点 -> 物体聚类
    # 去除平面点（用平面 inlier idx 整体标记）
    plane_idx = np.zeros(len(P), dtype=bool)
    for pl in planes:
        plane_idx[pl["idx"]] = True
    rest = P[~plane_idx]
    print(f"[sem] 剩余点 {len(rest)}，开始聚类", flush=True)
    clusters = cluster_objects(rest)
    print(f"[sem] 物体簇 {len(clusters)} 个 ({time.perf_counter()-t0:.1f}s)", flush=True)
    for cl in clusters[:30]:
        s, r, shape = shape_analysis(cl)
        lo = np.percentile(cl, 2, axis=0)
        hi = np.percentile(cl, 98, axis=0)
        size = hi - lo
        # 简单尺寸语义
        h = size[1]
        if shape == "plate" and max(size[0], size[2]) < 1.2:
            label = "table_top"
        elif shape == "rod" or (h > 1.2 and max(size[0], size[2]) < 0.5):
            label = "pole/cabinet"
        elif h < 0.5 and max(size[0], size[2]) < 0.8:
            label = "small_object"
        elif h > 0.8 and max(size[0], size[2]) > 1.0:
            label = "furniture"
        else:
            label = "object"
        zones.append(dict(type="object", label=label, shape=shape, n=int(len(cl)),
                          bbox=dict(lo=lo.tolist(), hi=hi.tolist()), size=size.tolist(),
                          pca=r.tolist()))
    # 3) 输出
    (out_dir / "semantic_zones.json").write_text(json.dumps(dict(
        n_points=int(len(P)), n_planes=len(planes), n_clusters=len(clusters),
        zones=zones), indent=2), encoding="utf-8")
    # 可视化：按区域着色点云
    import open3d as o3d
    colors = np.zeros((len(P), 3))
    palette = np.array([
        [0.30, 0.65, 0.95],  # 蓝
        [0.95, 0.55, 0.25],  # 橙
        [0.35, 0.85, 0.45],  # 绿
        [0.90, 0.90, 0.55],  # 黄
        [0.85, 0.45, 0.85],  # 紫
        [0.55, 0.85, 0.85],  # 青
        [0.95, 0.80, 0.95],  # 粉
        [0.85, 0.85, 0.85],  # 灰
    ])
    ci = 0
    for pl in planes:
        colors[pl["idx"]] = palette[ci % len(palette)]
        ci += 1
    # 物体簇按点最近邻分配颜色（简化：按簇点集重投影——用 KDTree 查找）
    from scipy.spatial import cKDTree
    rest_idx = np.where(~plane_idx)[0]
    if len(rest) > 0 and len(clusters) > 0:
        trees = [(cKDTree(cl), cl) for cl in clusters[:30]]
        for i, p in zip(rest_idx, rest):
            for ki, (tree, cl) in enumerate(trees):
                if tree.query(p)[0] < 0.12:
                    colors[i] = palette[(len(planes) + ki) % len(palette)]
                    break
    pout = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pout.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(str(out_dir / "zones.ply"), pout)
    # 渲染多视角（Open3D offscreen，点云大点+亮色）
    import tempfile, shutil
    tmp = Path(tempfile.gettempdir()) / "sem_zones_render"
    tmp.mkdir(exist_ok=True)
    shutil.copy2(out_dir / "zones.ply", tmp / "z.ply")
    pp = o3d.io.read_point_cloud(str(tmp / "z.ply"))
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    pp.transform(D)
    bbox = pp.get_axis_aligned_bounding_box(); c = np.asarray(bbox.get_center())
    extent = float(bbox.get_extent().max())
    r = o3d.visualization.rendering.OffscreenRenderer(1400, 1400)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = 4.0
    r.scene.add_geometry("p", pp, mat)
    r.scene.set_background([0.12, 0.12, 0.14, 1.0])
    for name, dd in {"iso": np.array([0.8, 0.5, 0.8]), "top": np.array([0.01, 1.0, 0.01])}.items():
        eye = c + dd / np.linalg.norm(dd) * extent * 1.5
        r.scene.camera.look_at(eye, c, [0.0, 1.0, 0.0])
        img = r.render_to_image()
        arr = np.asarray(img)
        cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))[1].tofile(str(out_dir / f"zones_{name}.png"))
        print(f"[sem] rendered {name}", flush=True)
    print(f"[sem] 完成: {out_dir}", flush=True)
    # 打印摘要
    labels = {}
    for z in zones:
        labels[z["label"]] = labels.get(z["label"], 0) + 1
    print(f"[sem] 区域统计: {labels}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
