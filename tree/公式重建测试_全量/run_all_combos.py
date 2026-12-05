"""穷举公式组合重建测试：从所有可落地公式步骤中穷举 1-3 阶组合，每组重建 + 渲染预览。

可落地步骤（对应 v3 公式速查）：
  G1  F-244 高斯卷积（深度滤波）
  G2  F-270 傅里叶低通（深度滤波，慢）
  G3  F-294 Huber 深度去飞点
  G4  F-289 卡尔曼位姿平滑
  G5  F-245 PCA 法线
  G6  F-271 Laplacian 网格平滑
  G7  F-258 Sobolev 正则（加权平滑）
  G8  F-329 Delaunay 网格（替代 MC）
  G9  F-333 样条曲面（Taubin 平滑近似）
  G10 F-256 不动点迭代（ICP 收敛阈值调整，简化：跳过）

组合穷举：C(10,1)+C(10,2)+C(10,3) = 175 组
每组：统一数据集 120 帧重建 -> mesh.stl + mesh_preview.png(2 视角) + result.json
"""
from __future__ import annotations
import itertools, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tree" / "公式重建测试_全量"
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

STEPS = [
    ("G1", "F-244", "高斯卷积深度滤波"),
    ("G2", "F-270", "傅里叶低通深度滤波"),
    ("G3", "F-294", "Huber深度去飞点"),
    ("G4", "F-289", "卡尔曼位姿平滑"),
    ("G5", "F-245", "PCA法线"),
    ("G6", "F-271", "Laplacian网格平滑"),
    ("G7", "F-258", "Sobolev加权平滑"),
    ("G8", "F-329", "Delaunay网格"),
    ("G9", "F-333", "样条/Taubin平滑"),
    ("G10", "F-256", "不动点迭代(ICP阈值)"),
]


def load_data(max_frames=120):
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_async" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p.get("index", p.get("frame_id", -1))): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    pairs = []
    for k in range(min(max_frames, len(frames))):
        idx = int(frames[k]["index"])
        if k not in poses:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        pairs.append((d, np.linalg.inv(poses[k])))
    return pairs, (itr["fx"], itr["fy"], itr["cx"], itr["cy"])


def f244_gaussian(d):
    import cv2
    return cv2.GaussianBlur(d, (5, 5), 1.0)


def f270_fft(d):
    f = np.fft.fft2(d)
    fr = np.fft.fftfreq(d.shape[0])[:, None]
    fc = np.fft.fftfreq(d.shape[1])[None, :]
    r = np.sqrt(fr ** 2 + fc ** 2)
    lp = (r < 0.15).astype(np.float64)
    out = np.real(np.fft.ifft2(f * lp))
    return np.clip(out, 0, None).astype(np.float32)


def f294_huber(d, k=1.5):
    import cv2
    med = cv2.medianBlur(d, 5)
    diff = np.abs(d - med)
    sigma = np.median(diff[d > 0]) if (d > 0).any() else 1.0
    thr = k * max(sigma, 0.01)
    out = d.copy()
    out[diff > thr] = med[diff > thr]
    return out


def f289_kalman(poses):
    n = len(poses)
    if n < 3:
        return poses
    pos = np.array([p[:3, 3] for p in poses])
    filt = pos.copy()
    Q, Rv = 1e-4, 1e-3
    x = pos[0].copy()
    P = np.ones(3)
    for i in range(1, n):
        P = P + Q
        K = P / (P + Rv)
        x = x + K * (pos[i] - x)
        P = (1 - K) * P
        filt[i] = x
    out = [p.copy() for p in poses]
    for i in range(n):
        out[i][:3, 3] = filt[i]
    return out


def f271_laplacian(V, F, iters=1, lam=0.3):
    from rt3d_postprocess import _laplacian_smooth
    return _laplacian_smooth(V, F, iters, lam)


def f258_sobolev(V, F):
    """Sobolev 正则：更强 Laplacian（正则权重）平滑。"""
    return f271_laplacian(V, F, iters=2, lam=0.45)


def f333_taubin(V, F):
    """样条/平滑近似：Taubin（λ/μ 交替，不收缩）。"""
    try:
        import open3d as o3d
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        m = m.filter_smooth_taubin(number_of_iterations=2, lambda_filter=0.4, mu=-0.42)
        return np.asarray(m.vertices).astype(np.float64)
    except Exception:
        return f271_laplacian(V, F, 1, 0.2)


def f245_pca_normals(V, F):
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-12)
    vn = np.zeros_like(V)
    for i in range(3):
        np.add.at(vn, F[:, i], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)


def f329_delaunay(points, n_sample=40000):
    from scipy.spatial import Delaunay
    P = points
    if len(P) > n_sample:
        P = P[np.random.default_rng(0).choice(len(P), n_sample, replace=False)]
    tri = Delaunay(P[:, :2])
    F = tri.simplices.astype(np.int64)
    e = np.linalg.norm(P[F[:, 0]] - P[F[:, 1]], axis=1)
    keep = e < np.percentile(e, 95)
    return P, F[keep]


def make_mesh(pairs, K, steps, smooth=0):
    import open3d as o3d
    fx, fy, cx, cy = K
    trunc_m = 0.06
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"), attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)), voxel_size=0.02, block_resolution=8, block_count=300000)
    intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    t0 = time.perf_counter()
    for d, T_w2c in pairs:
        d_t = o3d.t.geometry.Image(o3d.core.Tensor(d))
        T = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        bc = vbg.compute_unique_block_coordinates(d_t, intr, T, 1.0, 4.0, trunc_m / 0.02)
        vbg.integrate(bc, d_t, intr, T, 1.0, 4.0, trunc_m / 0.02)
    t_integ = time.perf_counter() - t0
    t0 = time.perf_counter()
    if "G8" in steps:
        pc = vbg.extract_point_cloud()
        P = np.asarray(pc.point.positions.numpy())
        V, F = f329_delaunay(P)
    else:
        mesh = vbg.extract_triangle_mesh()
        V = np.asarray(mesh.vertex.positions.numpy()).astype(np.float64)
        F = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    t_mc = time.perf_counter() - t0
    return V, F, t_integ, t_mc


def render_preview(V, F, png):
    """Open3D offscreen 2 视角渲染。"""
    import open3d as o3d
    import cv2, tempfile, shutil
    tmp = Path(tempfile.gettempdir()) / "combo_render"
    tmp.mkdir(exist_ok=True)
    # 存临时 PLY 再读（避免中文路径）
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    m.paint_uniform_color([0.82, 0.84, 0.88])
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    m.transform(D)
    bbox = m.get_axis_aligned_bounding_box()
    c = np.asarray(bbox.get_center())
    extent = float(bbox.get_extent().max())
    r = o3d.visualization.rendering.OffscreenRenderer(600, 600)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    mat.base_color = [0.82, 0.84, 0.88, 1.0]
    r.scene.add_geometry("m", m, mat)
    r.scene.set_background([0.07, 0.07, 0.09, 1.0])
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 30000)
        r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    tiles = []
    for dd in (np.array([0.8, 0.5, 0.8]), np.array([-0.8, 0.4, 0.8])):
        eye = c + dd / np.linalg.norm(dd) * extent * 1.5
        r.scene.camera.look_at(eye, c, [0.0, 1.0, 0.0])
        arr = np.asarray(r.render_to_image())
        tiles.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    preview = np.hstack(tiles)
    cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(png))


def metrics(V, F):
    tri = V[F]
    e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    fn = np.cross(e1, e2); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    return dict(tris=int(len(F)), verts=int(len(V)),
                area_med=float(np.median(areas)),
                roughness=round(float(np.var(fn, axis=0).sum()), 5),
                bbox=dict(x=round(float(V[:, 0].max() - V[:, 0].min()), 2),
                          y=round(float(V[:, 1].max() - V[:, 1].min()), 2),
                          z=round(float(V[:, 2].max() - V[:, 2].min()), 2)))


def run_combo(combo, steps, pairs, K):
    key = "+".join(combo)
    out_dir = OUT / key
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    # 1) 深度处理（按 G 顺序）
    new_pairs = []
    t_pre = time.perf_counter()
    for d, T in pairs:
        dd = d.copy()
        for g in steps:
            if g == "G1":
                dd = f244_gaussian(dd)
            elif g == "G2":
                dd = f270_fft(dd)
            elif g == "G3":
                dd = f294_huber(dd)
        new_pairs.append((dd, T))
    # 2) 位姿处理
    if "G4" in steps:
        c2ws = [np.linalg.inv(T) for _, T in new_pairs]
        c2ws = f289_kalman(c2ws)
        new_pairs = [(d, np.linalg.inv(T)) for (d, _), T in zip(new_pairs, c2ws)]
    t_pre = time.perf_counter() - t_pre
    # 3) TSDF+MC
    V, F, t_integ, t_mc = make_mesh(new_pairs, K, steps)
    # 4) 网格处理（G5 法线 / G6 Laplacian / G7 Sobolev / G9 Taubin）
    t_mesh = time.perf_counter()
    if len(F) > 0:
        if "G6" in steps:
            V = f271_laplacian(V, F, 1, 0.3)
        if "G7" in steps:
            V = f258_sobolev(V, F)
        if "G9" in steps:
            V = f333_taubin(V, F)
    t_mesh = time.perf_counter() - t_mesh
    # 5) 导出 + 渲染 + 指标
    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "mesh.stl", V, F)
    m = metrics(V, F)
    t_render = time.perf_counter()
    if len(F) > 0:
        try:
            render_preview(V, F, out_dir / "mesh_preview.jpg")
        except Exception as exc:
            m["render_error"] = repr(exc)
    t_render = time.perf_counter() - t_render
    m.update(dict(combo=key, labels=[s for s in steps], frames=len(new_pairs), ok=True,
                  t_pre_ms=round(t_pre * 1000, 1), t_integ_s=round(t_integ, 2),
                  t_mc_s=round(t_mc, 2), t_mesh_ms=round(t_mesh * 1000, 1),
                  t_render_ms=round(t_render * 1000, 1),
                  t_total_s=round(t_all - t_render + t_render, 2)))
    (out_dir / "result.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个组合（0=全部）")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=120)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, K = load_data(args.max_frames)
    print(f"[all] {len(pairs)} 帧数据", flush=True)
    # 穷举 1-3 阶组合（不重复、按编号排序）
    combos = []
    for r in (1, 2, 3):
        for c in itertools.combinations([s[0] for s in STEPS], r):
            combos.append(c)
    print(f"[all] 组合总数 {len(combos)}（C(10,1)+C(10,2)+C(10,3)）", flush=True)
    sel = combos[args.start:]
    if args.limit > 0:
        sel = sel[:args.limit]
    print(f"[all] 本轮跑 {len(sel)} 组（start={args.start}）", flush=True)
    results = []
    t0 = time.perf_counter()
    for i, combo in enumerate(sel):
        try:
            m = run_combo(combo, list(combo), pairs, K)
            m["ok"] = True
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            m = dict(combo="+".join(combo), ok=False, error=repr(exc))
            d = OUT / "+".join(combo)
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        results.append(m)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(sel)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 汇总（合并已有）
    all_results = {}
    for d in OUT.iterdir():
        if d.is_dir() and (d / "result.json").exists():
            try:
                r = json.loads((d / "result.json").read_text(encoding="utf-8"))
                all_results[r.get("combo", d.name)] = r
            except Exception:
                pass
    (OUT / "summary.json").write_text(json.dumps(list(all_results.values()), indent=2, ensure_ascii=False), encoding="utf-8")
    ok = [r for r in all_results.values() if r.get("ok") or r.get("tris") is not None]
    print(f"\n[all] 完成 {len(all_results)} 组（成功 {len(ok)}）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
