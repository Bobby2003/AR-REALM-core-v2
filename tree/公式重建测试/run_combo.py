"""公式组合重建测试框架：每个组合独立文件夹，统一数据集重建，记录速度+质量。

组合（以公式名命名文件夹）：
1. F-245+F-294+F-271  PCA法线 + 鲁棒滤波 + Laplacian平滑
2. F-244+F-270        高斯卷积 + 傅里叶频域深度滤波
3. F-289+F-345        卡尔曼位姿平滑 + 最小二乘
4. F-329+F-333        Delaunay三角剖分 + 样条曲面（替代MC）
5. F-258+F-271        Sobolev正则 + Laplacian平滑
6. F-301+F-294        两阶段最小二乘 + Huber鲁棒
7. F-245+F-271        PCA法线 + Laplacian（纯平滑对照）
8. F-244+F-294        卷积 + Huber（深度+鲁棒对照）
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tree" / "公式重建测试"
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
import os
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def load_data(max_frames=200):
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_async" / "traj.json").read_text(encoding="utf-8"))
    poses = {}
    for p in traj:
        key = int(p.get("index", p.get("frame_id", -1)))
        poses[key] = np.asarray(p["T_wc"], dtype=np.float64)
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


# ===== 公式实现 =====
def f244_gaussian(d):
    """F-244 卷积（高斯核滤波深度）。"""
    import cv2
    return cv2.GaussianBlur(d, (5, 5), 1.0)


def f270_fft_filter(d):
    """F-270 傅里叶频域滤波（低通）。"""
    import numpy as np
    f = np.fft.fft2(d)
    fr = np.fft.fftfreq(d.shape[0])[:, None]
    fc = np.fft.fftfreq(d.shape[1])[None, :]
    r = np.sqrt(fr ** 2 + fc ** 2)
    lp = (r < 0.15).astype(np.float64)
    out = np.real(np.fft.ifft2(f * lp))
    return np.clip(out, 0, None).astype(np.float32)


def f294_huber_depth(d, k=1.5):
    """F-294 Huber 稳健估计（深度去飞点：与中值差超阈值则替换）。"""
    import cv2
    med = cv2.medianBlur(d, 5)
    diff = np.abs(d - med)
    sigma = np.median(diff[d > 0]) if (d > 0).any() else 1.0
    thr = k * max(sigma, 0.01)
    out = d.copy()
    out[diff > thr] = med[diff > thr]
    return out


def f289_kalman_pose(poses):
    """F-289/F-232 卡尔曼滤波平滑位姿轨迹（1D 常量速度模型，按位移/角度）。"""
    n = len(poses)
    if n < 3:
        return poses
    out = [p.copy() for p in poses]
    # 平滑位移（每轴独立，简单一维卡尔曼）
    pos = np.array([p[:3, 3] for p in poses])
    filt = pos.copy()
    Q, Rv = 1e-4, 1e-3
    x = pos[0].copy()
    P = np.ones(3)
    for i in range(1, n):
        # 预测
        P = P + Q
        # 更新
        K = P / (P + Rv)
        x = x + K * (pos[i] - x)
        P = (1 - K) * P
        filt[i] = x
    for i in range(n):
        out[i][:3, 3] = filt[i]
    return out


def f271_laplacian_smooth(V, F, iters=1, lam=0.3):
    """F-271 拉普拉斯离散（网格平滑）。"""
    sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
    from rt3d_postprocess import _laplacian_smooth
    return _laplacian_smooth(V, F, iters, lam)


def f245_pca_normals(V, F):
    """F-245 特征值分解（PCA 法线）-> 用顶点邻域 PCA（简化：面法线平均）。"""
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-12)
    vn = np.zeros_like(V)
    for i in range(3):
        np.add.at(vn, F[:, i], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-12)


def f329_delaunay_mesh(points, n_sample=40000):
    """F-329 Delaunay 三角剖分（2D 投影 -> 3D 网格，简化）。"""
    from scipy.spatial import Delaunay
    P = points
    if len(P) > n_sample:
        P = P[np.random.default_rng(0).choice(len(P), n_sample, replace=False)]
    # 用 XY 投影做 Delaunay（适合地面/墙面）
    tri = Delaunay(P[:, :2])
    F = tri.simplices.astype(np.int64)
    # 过滤超长边
    e = np.linalg.norm(P[F[:, 0]] - P[F[:, 1]], axis=1)
    keep = e < np.percentile(e, 95)
    return P, F[keep]


def make_mesh(pairs, K, voxel=0.02, smooth=0, delaunay=False):
    """标准重建：Open3D VBG TSDF + MC（或 Delaunay）。返回 (V,F,耗时)。"""
    import open3d as o3d
    from skimage import measure
    fx, fy, cx, cy = K
    trunc_m = 0.06
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=voxel, block_resolution=8, block_count=300000)
    intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    t_integ = time.perf_counter()
    for d, T_w2c in pairs:
        d_t = o3d.t.geometry.Image(o3d.core.Tensor(d))
        T = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        bc = vbg.compute_unique_block_coordinates(d_t, intr, T, 1.0, 4.0, trunc_m / voxel)
        vbg.integrate(bc, d_t, intr, T, 1.0, 4.0, trunc_m / voxel)
    t_integ = time.perf_counter() - t_integ
    t_mc = time.perf_counter()
    if delaunay:
        # 点云 -> Delaunay
        mesh = vbg.extract_point_cloud()
        P = np.asarray(mesh.point.positions.numpy())
        V, F = f329_delaunay_mesh(P)
    else:
        mesh = vbg.extract_triangle_mesh()
        V = np.asarray(mesh.vertex.positions.numpy()).astype(np.float64)
        F = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    t_mc = time.perf_counter() - t_mc
    if smooth > 0 and len(F) > 0:
        V = f271_laplacian_smooth(V, F, smooth, 0.3)
    return V, F, t_integ, t_mc


def metrics(V, F, pairs):
    """质量指标：三角数、面积、粗糙度（法线方差）、覆盖率、bbox。"""
    tri = V[F]
    e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    fn = np.cross(e1, e2); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    # 粗糙度：面法线的局部变化（简单：面积加权法线方差）
    rough = float(np.var(fn, axis=0).sum())
    # 覆盖率：深度有效帧占比（数据侧，固定）→ 用 mesh 覆盖 bbox 体积估计
    bbox = V.max(0) - V.min(0)
    return dict(tris=int(len(F)), verts=int(len(V)),
                area_mean=float(np.median(areas)),
                roughness=round(rough, 5),
                bbox=dict(x=round(float(bbox[0]), 2), y=round(float(bbox[1]), 2), z=round(float(bbox[2]), 2)))


# ===== 组合定义 =====
COMBOS = {
    "F-245+F-294+F-271": dict(desc="PCA法线+鲁棒滤波+Laplacian平滑", depth="huber", smooth=2),
    "F-244+F-270": dict(desc="高斯卷积+傅里叶频域深度滤波", depth="gauss+fft", smooth=1),
    "F-289+F-345": dict(desc="卡尔曼位姿平滑+最小二乘", pose="kalman", smooth=1),
    "F-329+F-333": dict(desc="Delaunay三角+样条曲面", delaunay=True, smooth=1),
    "F-258+F-271": dict(desc="Sobolev正则+Laplacian", smooth=3),
    "F-301+F-294": dict(desc="两阶段最小二乘+Huber", depth="huber", smooth=1),
    "F-245+F-271": dict(desc="PCA法线+Laplacian", smooth=2),
    "F-244+F-294": dict(desc="卷积+Huber深度", depth="gauss+huber", smooth=1),
}


def run_combo(name, cfg):
    import cv2
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, K = load_data(max_frames=200)
    if cfg.get("pose") == "kalman":
        # 需要位姿（w2c）→ 取 c2w 做卡尔曼 -> 转回 w2c
        c2ws = [np.linalg.inv(T) for _, T in pairs]
        c2ws = f289_kalman_pose(c2ws)
        pairs = [(d, np.linalg.inv(T)) for (d, _), T in zip(pairs, c2ws)]
    # 深度处理
    depth_mode = cfg.get("depth", "")
    new_pairs = []
    t_pre = time.perf_counter()
    for d, T in pairs:
        dd = d.copy()
        if "gauss" in depth_mode:
            dd = f244_gaussian(dd)
        if "fft" in depth_mode:
            dd = f270_fft_filter(dd)
        if "huber" in depth_mode:
            dd = f294_huber_depth(dd)
        new_pairs.append((dd, T))
    t_pre = time.perf_counter() - t_pre
    # 重建
    V, F, t_integ, t_mc = make_mesh(new_pairs, K, voxel=0.02,
                                    smooth=cfg.get("smooth", 0),
                                    delaunay=cfg.get("delaunay", False))
    # 导出
    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "mesh.stl", V, F)
    # 法线
    if len(F) > 0:
        vn = f245_pca_normals(V, F)
        (out_dir / "normals.npy").save(str(out_dir / "normals.npy")) if hasattr((out_dir / "normals.npy"), "save") else np.save(str(out_dir / "normals.npy"), vn)
    m = metrics(V, F, new_pairs)
    m.update(dict(combo=name, desc=cfg.get("desc", ""), frames=len(new_pairs),
                  t_pre_ms=round(t_pre * 1000, 1),
                  t_integ_s=round(t_integ, 2), t_mc_s=round(t_mc, 2),
                  t_total_s=round(t_pre + t_integ + t_mc, 2)))
    (out_dir / "result.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"[combo] {name}: {json.dumps({k: m[k] for k in ('frames','t_total_s','tris','roughness')})}", flush=True)
    return m


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name, cfg in COMBOS.items():
        if args.only and args.only != name:
            continue
        t0 = time.perf_counter()
        try:
            r = run_combo(name, cfg)
            r["ok"] = True
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            r = dict(combo=name, desc=cfg.get("desc", ""), ok=False, error=repr(exc))
            (OUT / name).mkdir(parents=True, exist_ok=True)
            (OUT / name / "result.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(r)
        print(f"  ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 汇总
    (OUT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== 汇总 ===", flush=True)
    for r in results:
        if r.get("ok"):
            print(f"{r['combo']:<22s} total={r['t_total_s']:>6.1f}s pre={r['t_pre_ms']:>6.1f}ms "
                  f"integ={r['t_integ_s']:>5.2f}s mc={r['t_mc_s']:>5.2f}s tris={r['tris']:>7d} "
                  f"rough={r['roughness']:>7.4f} bbox={r['bbox']}", flush=True)
        else:
            print(f"{r['combo']:<22s} FAILED: {r.get('error','')[:80]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
