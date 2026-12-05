"""基于用户标注好模型的优化：超参搜索 + 4-5 阶新组合。

用户好模型规律（91 个）：
- 排除 G2（FFT，慢）、G8（Delaunay，三角少质量差）
- 青睐 G1（高斯）/G3（Huber）/G6（Laplacian）/G7（Sobolev）/G9（Taubin）/G10
- 最平滑：G6+G7+G9（0.84345）、G4+G6+G7（0.84404）、G5+G6+G7（0.8441）

优化实验：
A. 超参搜索（在种子上扫 G1 σ / G3 k / G6 λ / G7 λ / G9 迭代）
B. 4-5 阶新组合（G1/G3 叠加种子）
"""
from __future__ import annotations
import itertools, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tree" / "公式重建测试_优化"
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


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


def gaussian(d, sigma=1.0):
    import cv2
    return cv2.GaussianBlur(d, (5, 5), sigma)


def huber(d, k=1.5):
    import cv2
    med = cv2.medianBlur(d, 5)
    diff = np.abs(d - med)
    sigma = np.median(diff[d > 0]) if (d > 0).any() else 1.0
    thr = k * max(sigma, 0.01)
    out = d.copy()
    out[diff > thr] = med[diff > thr]
    return out


def kalman(poses):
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


def lap(V, F, iters=1, lam=0.3):
    from rt3d_postprocess import _laplacian_smooth
    return _laplacian_smooth(V, F, iters, lam)


def taubin(V, F, iters=2):
    try:
        import open3d as o3d
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        m = m.filter_smooth_taubin(number_of_iterations=iters, lambda_filter=0.4, mu=-0.42)
        return np.asarray(m.vertices).astype(np.float64)
    except Exception:
        return lap(V, F, 1, 0.2)


def make_mesh(pairs, K):
    import open3d as o3d
    fx, fy, cx, cy = K
    trunc = 0.06
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"), attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)), voxel_size=0.02, block_resolution=8, block_count=300000)
    intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    t0 = time.perf_counter()
    for d, T in pairs:
        dt = o3d.t.geometry.Image(o3d.core.Tensor(d))
        Tc = o3d.core.Tensor(T, dtype=o3d.core.float64)
        bc = vbg.compute_unique_block_coordinates(dt, intr, Tc, 1.0, 4.0, trunc / 0.02)
        vbg.integrate(bc, dt, intr, Tc, 1.0, 4.0, trunc / 0.02)
    t_i = time.perf_counter() - t0
    t0 = time.perf_counter()
    mesh = vbg.extract_triangle_mesh()
    V = np.asarray(mesh.vertex.positions.numpy()).astype(np.float64)
    F = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    t_m = time.perf_counter() - t0
    return V, F, t_i, t_m


def metrics(V, F):
    tri = V[F]
    e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    fn = np.cross(e1, e2); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    return dict(tris=int(len(F)), area_med=float(np.median(areas)),
                roughness=round(float(np.var(fn, axis=0).sum()), 5))


def render(V, F, png):
    import open3d as o3d
    import cv2
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    m.paint_uniform_color([0.82, 0.84, 0.88])
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    m.transform(D)
    bbox = m.get_axis_aligned_bounding_box()
    c = np.asarray(bbox.get_center()); ext = float(bbox.get_extent().max())
    r = o3d.visualization.rendering.OffscreenRenderer(560, 560)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"; mat.base_color = [0.82, 0.84, 0.88, 1.0]
    r.scene.add_geometry("m", m, mat)
    r.scene.set_background([0.07, 0.07, 0.09, 1.0])
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 30000)
        r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    tiles = []
    for dd in (np.array([0.8, 0.5, 0.8]), np.array([-0.8, 0.4, 0.8])):
        eye = c + dd / np.linalg.norm(dd) * ext * 1.5
        r.scene.camera.look_at(eye, c, [0.0, 1.0, 0.0])
        tiles.append(cv2.cvtColor(np.asarray(r.render_to_image()), cv2.COLOR_RGB2BGR))
    cv2.imencode(".jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(png))


# ===== 实验定义 =====
# 种子组合（用户标好 + 粗糙度最低）
SEEDS = [
    ("G6+G7+G9", dict(seed=True)),
    ("G4+G6+G7", dict(seed=True)),
    ("G5+G6+G7", dict(seed=True)),
    ("G3+G6+G7", dict(seed=True)),
]

# 超参变体（在种子参数上扫）
EXPERIMENTS = []
# A: 种子本身（对照）
for name, _ in SEEDS:
    EXPERIMENTS.append(dict(name=name, params={}))
# B: G1 高斯叠加到种子
for name, _ in SEEDS:
    for sigma in (0.5, 1.0, 1.5):
        EXPERIMENTS.append(dict(name=f"{name}+G1(s={sigma})",
                                params=dict(seed=name, g1_sigma=sigma)))
# C: G3 Huber 叠加到种子
for name, _ in SEEDS:
    for k in (1.0, 2.0):
        EXPERIMENTS.append(dict(name=f"{name}+G3(k={k})",
                                params=dict(seed=name, g3_k=k)))
# D: G6 迭代/λ 变体（在 G6+G7+G9 种子上）
for iters in (1, 3):
    for lam in (0.2, 0.5):
        EXPERIMENTS.append(dict(name=f"G6+G7+G9+lap(it{iters},l{lam})",
                                params=dict(seed="G6+G7+G9", lap_iters=iters, lap_lam=lam)))
# E: G7 λ 变体
for lam in (0.35, 0.55):
    EXPERIMENTS.append(dict(name=f"G6+G7+G9+sob(l{lam})",
                            params=dict(seed="G6+G7+G9", sob_lam=lam)))
# F: G9 Taubin 迭代变体
for it in (1, 3):
    EXPERIMENTS.append(dict(name=f"G6+G7+G9+taubin(it{it})",
                            params=dict(seed="G6+G7+G9", tau_iters=it)))
# G: 4 阶组合（G1+G3+种子）
for name, _ in SEEDS:
    EXPERIMENTS.append(dict(name=f"G1+G3+{name}",
                            params=dict(seed=name, g1_sigma=1.0, g3_k=1.5)))
# H: 全部步骤叠加（G1+G3+G4+G6+G7+G9）
EXPERIMENTS.append(dict(name="G1+G3+G4+G6+G7+G9", params=dict(seed="G4+G6+G7", g1_sigma=1.0, g3_k=1.5)))


def run_exp(exp, pairs, K):
    name = exp["name"]
    p = exp["params"]
    out_dir = OUT / name.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    # 深度处理
    new_pairs = []
    for d, T in pairs:
        dd = d.copy()
        if "g1_sigma" in p:
            dd = gaussian(dd, p["g1_sigma"])
        if "g3_k" in p:
            dd = huber(dd, p["g3_k"])
        new_pairs.append((dd, T))
    # 位姿
    if "G4" in name:
        c2ws = [np.linalg.inv(T) for _, T in new_pairs]
        c2ws = kalman(c2ws)
        new_pairs = [(d, np.linalg.inv(T)) for (d, _), T in zip(new_pairs, c2ws)]
    V, F, t_i, t_m = make_mesh(new_pairs, K)
    t_mesh = time.perf_counter()
    if len(F) > 0:
        if "G6" in name:
            iters = p.get("lap_iters", 1)
            lam = p.get("lap_lam", 0.3)
            V = lap(V, F, iters, lam)
        if "G7" in name:
            lam7 = p.get("sob_lam", 0.45)
            V = lap(V, F, 2, lam7)   # Sobolev = 加权 Laplacian
        if "G9" in name:
            V = taubin(V, F, p.get("tau_iters", 2))
    t_mesh = time.perf_counter() - t_mesh
    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "mesh.stl", V, F)
    m = metrics(V, F)
    try:
        render(V, F, out_dir / "mesh_preview.jpg")
    except Exception as exc:
        m["render_error"] = repr(exc)
    m.update(dict(combo=name, ok=True, frames=len(new_pairs),
                  t_pre_ms=0.0,
                  t_integ_s=round(t_i, 2), t_mc_s=round(t_m, 2),
                  t_mesh_ms=round(t_mesh * 1000, 1),
                  t_calc_s=round(time.perf_counter() - t_all, 2),
                  params=exp["params"]))
    (out_dir / "result.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[opt] {name:<28s} tris={m['tris']:>6d} rough={m['roughness']:.5f} t={m['t_calc_s']:>5.2f}s", flush=True)
    return m


def main() -> int:
    ap = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frames", type=int, default=120)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, K = load_data(args.max_frames)
    print(f"[opt] {len(pairs)} 帧, {len(EXPERIMENTS)} 组实验", flush=True)
    results = []
    for exp in EXPERIMENTS:
        try:
            results.append(run_exp(exp, pairs, K))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            results.append(dict(combo=exp["name"], ok=False, error=repr(exc)))
    (OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    ok = [r for r in results if r.get("tris") is not None]
    print("\n=== 优化结果（按粗糙度排序）===", flush=True)
    for r in sorted(ok, key=lambda x: x["roughness"])[:15]:
        print(f"{r['combo']:<32s} rough={r['roughness']:.5f} tris={r['tris']:>6d} t={r['t_calc_s']:>5.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
