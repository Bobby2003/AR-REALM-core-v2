"""用 SAM mask + 深度 + 位姿 -> 每个物体的 3D AABB 立方体（第一人称视角渲染，用户能认出场景）。

流程：
1. 读取 SAM mask（18 个物体）+ 对应帧深度 + 位姿（bench_async traj）
2. mask 内像素 -> 深度反投影 -> 相机系点云 -> 世界系
3. 每个物体 -> AABB 立方体（世界系）
4. 渲染：第一人称视角（相机位置看过去）看 cuboid 场景 + 输出 STL/JSON
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))

# 18 个物体（与 sam_segment.py 一致，mask 文件名匹配）
OBJECTS = [
    ("天花板", (0, 0, 1280, 120), (120, 120, 130)),
    ("左墙", (0, 90, 200, 700), (140, 140, 150)),
    ("正面墙", (200, 90, 1100, 700), (150, 150, 160)),
    ("地面", (0, 700, 1280, 800), (110, 110, 105)),
    ("顶灯", (520, 10, 780, 70), (255, 250, 200)),
    ("木柜", (340, 300, 760, 640), (60, 40, 25)),
    ("柜顶纸箱堆", (280, 130, 760, 310), (200, 170, 100)),
    ("纸箱(左侧地上)", (240, 380, 340, 620), (190, 160, 95)),
    ("木门", (880, 280, 1010, 660), (90, 60, 30)),
    ("门上小窗", (890, 120, 1000, 280), (40, 40, 50)),
    ("管道", (1050, 250, 1090, 700), (160, 160, 160)),
    ("蓝色周转箱", (720, 560, 800, 720), (40, 70, 160)),
    ("办公椅", (40, 480, 300, 800), (30, 30, 32)),
    ("小风扇", (480, 500, 580, 640), (230, 230, 228)),
    ("水瓶", (560, 560, 700, 720), (170, 210, 230)),
    ("绿色切割垫", (640, 640, 900, 740), (50, 140, 80)),
    ("橙色小物", (740, 620, 820, 700), (220, 130, 40)),
    ("玻璃桌面", (300, 700, 1280, 800), (160, 210, 205)),
]


def load_frame_data():
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_async" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p.get("index", p.get("frame_id", -1))): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    idx = int(frames[0]["index"])
    d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
    if d.max() > 20:
        d /= 1000.0
    K = (itr["fx"], itr["fy"], itr["cx"], itr["cy"])
    # 相机帧位姿（c2w）
    T = poses.get(0, np.eye(4))
    return d, K, T, idx


def box_from_points(pts):
    lo = np.percentile(pts, 1, axis=0)
    hi = np.percentile(pts, 99, axis=0)
    return lo, hi


def room_frame_stl(lo, hi, t=0.03):
    """房间 12 条边细杆。"""
    lo = np.asarray(lo, dtype=np.float64); hi = np.asarray(hi, dtype=np.float64)
    vs, fs, off = [], [], 0
    edges = []
    for y in (lo[1], hi[1]):
        for z in (lo[2], hi[2]):
            edges.append(([lo[0], y, z], [hi[0], y + t, z + t]))
    for x in (lo[0], hi[0]):
        for z in (lo[2], hi[2]):
            edges.append(([x, lo[1], z], [x + t, hi[1], z + t]))
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            edges.append(([x, y, lo[2]], [x + t, y + t, hi[2]]))
    def box_mesh(a, b):
        V = np.array([[a[0],a[1],a[2]],[b[0],a[1],a[2]],[b[0],b[1],a[2]],[a[0],b[1],a[2]],
                      [a[0],a[1],b[2]],[b[0],a[1],b[2]],[b[0],b[1],b[2]],[a[0],b[1],b[2]]])
        F = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],
                      [2,6,7],[2,7,3],[3,7,4],[3,4,0]], dtype=np.int64)
        return V, F
    for a, b in edges:
        v, f = box_mesh(a, b)
        vs.append(v); fs.append(f + off); off += len(v)
    return np.vstack(vs), np.vstack(fs)


def main() -> int:
    import cv2
    d, K, T, idx = load_frame_data()
    fx, fy, cx, cy = K
    H, W = d.shape
    print(f"[sam-cuboid] 帧 {idx} 深度 {W}x{H} 有效 {np.mean(d>0.05)*100:.1f}%", flush=True)

    mask_dir = ROOT / "tree" / "全景照片拼接" / "sam_masks" / "masks"
    if not mask_dir.exists():
        print(f"[sam-cuboid] 缺 SAM masks: {mask_dir}", flush=True)
        return 1
    out_dir = ROOT / "tree" / "立方体占位" / ("cuboid_sam_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 反投影：mask -> 世界系点
    yy, xx = np.mgrid[0:H, 0:W]
    xs = (xx - cx) / fx
    ys = (yy - cy) / fy
    valid_d = d > 0.15
    boxes = []
    for i, (name, _, color) in enumerate(OBJECTS):
        mp = mask_dir / f"{i+1:02d}_{name}.png"
        if not mp.exists():
            # 尝试模糊匹配
            cands = list(mask_dir.glob(f"{i+1:02d}_*.png"))
            if not cands:
                print(f"[sam-cuboid] 缺 mask: {mp}", flush=True)
                continue
            mp = cands[0]
        m = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
        m = m & valid_d
        if m.sum() < 50:
            print(f"[sam-cuboid] {name} mask 有效像素少 ({m.sum()})，跳过", flush=True)
            continue
        z = d[m]
        pc = np.stack([xs[m] * z, ys[m] * z, z], axis=1)  # 相机系
        pw = pc @ T[:3, :3].T + T[:3, 3]                   # 世界系
        lo, hi = box_from_points(pw)
        size = hi - lo
        if size.max() > 8.0 or size.max() < 0.02:
            continue
        boxes.append(dict(name=name, lo=lo, hi=hi, size=size, n=int(m.sum()), color=color))
        print(f"  {name:<10s} n={m.sum():>6d} size={np.round(size,2)}", flush=True)
    print(f"[sam-cuboid] 物体 box {len(boxes)} 个", flush=True)

    # 导出 STL：房间线框 + 物体 box（第一人称场景）
    from pointcloud_to_mesh import _write_stl
    allP = np.vstack([np.array([b["lo"], b["hi"]]) for b in boxes])
    room_lo = np.percentile(allP, 0, axis=0) - 0.2
    room_hi = np.percentile(allP, 100, axis=0) + 0.2
    rv, rf = room_frame_stl(room_lo, room_hi, t=0.03)
    Vs, Fs, off = [rv], [rf], len(rv)
    for b in boxes:
        v, f = room_frame_stl(b["lo"], b["hi"], t=0.01)  # 用细杆当 box 轮廓？不，用实心 box
        # 实心 box
        lo, hi = b["lo"], b["hi"]
        V = np.array([[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],
                      [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]])
        F = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],
                      [2,6,7],[2,7,3],[3,7,4],[3,4,0]], dtype=np.int64)
        Vs.append(V); Fs.append(F + off); off += len(V)
    _write_stl(out_dir / "cuboid_sam_scene.stl", np.vstack(Vs), np.vstack(Fs))
    # JSON
    objs = [dict(name=b["name"], lo=[round(v,3) for v in b["lo"]], hi=[round(v,3) for v in b["hi"]],
                 size=[round(v,3) for v in b["size"]], n_points=b["n"]) for b in boxes]
    (out_dir / "cuboid_sam_scene.json").write_text(json.dumps(dict(
        frame=idx, room=dict(lo=[round(v,3) for v in room_lo], hi=[round(v,3) for v in room_hi]),
        n_objects=len(boxes), objects=objs), indent=2, ensure_ascii=False), encoding="utf-8")
    # 渲染：第一人称视角（相机位姿 T 看过去）+ 俯视
    render_first_person(boxes, T, K, out_dir / "cuboid_sam_scene.jpg")
    print(f"[sam-cuboid] 完成: {out_dir}", flush=True)
    return 0


def render_first_person(boxes, T_c2w, K, png):
    """第一人称视角：用数据集相机位姿渲染 cuboid 场景（用户认得出场景）。"""
    import open3d as o3d
    import cv2
    fx, fy, cx, cy = K
    # 用 Open3D 相机参数
    W, H = 1280, 800
    r = o3d.visualization.rendering.OffscreenRenderer(W, H)
    r.scene.set_background([0.06, 0.06, 0.08, 1.0])
    palette = np.array([[0.95,0.55,0.25],[0.35,0.85,0.45],[0.90,0.90,0.55],[0.85,0.45,0.85],
                        [0.55,0.85,0.85],[0.95,0.80,0.95],[0.60,0.75,0.95],[0.95,0.70,0.60]])
    mat_line = o3d.visualization.rendering.MaterialRecord()
    mat_line.shader = "unlitLine"
    mat_line.line_width = 2.0
    # 房间线框
    allP = np.vstack([np.array([b["lo"], b["hi"]]) for b in boxes])
    room_lo = np.percentile(allP, 0, axis=0) - 0.2
    room_hi = np.percentile(allP, 100, axis=0) + 0.2
    room_lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
        o3d.geometry.AxisAlignedBoundingBox(room_lo, room_hi))
    room_lines.colors = o3d.utility.Vector3dVector(np.tile([0.35, 0.65, 1.0], (len(room_lines.lines), 1)))
    r.scene.add_geometry("room", room_lines, mat_line)
    for i, b in enumerate(boxes):
        lo, hi = b["lo"], b["hi"]
        V = np.array([[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],
                      [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]])
        F = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],
                      [2,6,7],[2,7,3],[3,7,4],[3,4,0]], dtype=np.int64)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        mesh.compute_vertex_normals()
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLit"
        col = np.array(b["color"], dtype=float) / 255.0
        mat.base_color = [float(c) for c in col] + [0.45]
        r.scene.add_geometry(f"b{i}", mesh, mat)
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 30000)
        r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    # 相机：c2w 的平移 + 朝向（世界 Y 下 -> 用 up=(0,-1,0)）
    eye = np.asarray(T_c2w[:3, 3])
    # 相机朝向 = c2w 的 -Z 方向（camera looks along +Z in its frame; world = R @ (0,0,1)）
    fwd = np.asarray(T_c2w[:3, :3]) @ np.array([0.0, 0.0, 1.0])
    target = eye + fwd
    up = np.asarray(T_c2w[:3, :3]) @ np.array([0.0, -1.0, 0.0])
    r.scene.camera.look_at(eye, target, up)
    # 设置内参（Open3D 相机默认 60°；这里近似）
    img = np.asarray(r.render_to_image())
    cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(png))
    print(f"[sam-cuboid] 渲染: {png}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
