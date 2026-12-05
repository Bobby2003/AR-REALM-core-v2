"""RT3D 白模后处理：去碎片 + Taubin 平滑 + 快速导出（STL/PLY/OBJ 二进制/文本）。

用法: python rt3d_postprocess.py [--input <mesh.ply>] [--min-cluster 300] [--smooth 3]
输出: 同目录 clean.stl / clean.ply / clean.obj + before/after 渲染
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RoomScan"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def write_stl(p, V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nl, 1e-12)
    data = np.zeros((len(F), 13), np.float32)  # [12 floats + 1 占位 = 50B: 48B + 2B attr]
    data[:, 0:3] = n
    data[:, 3:6] = V[F[:, 0]]
    data[:, 6:9] = V[F[:, 1]]
    data[:, 9:12] = V[F[:, 2]]
    raw = data.view(np.uint8).reshape(len(F), 52)[:, :50].copy()  # 48B + 2B 零填充
    with open(p, "wb") as f:
        f.write(b"binary STL".ljust(80, b" "))
        f.write(np.array([len(F)], np.uint32).tobytes())
        f.write(raw.tobytes())


def write_ply(p, V, Vn, F):
    with open(p, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(V))
        f.write(b"property float x\nproperty float y\nproperty float z\n"
                b"property float nx\nproperty float ny\nproperty float nz\n")
        f.write(b"element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(F))
        f.write(np.hstack([V, Vn]).astype(np.float32).tobytes())
        fd = np.hstack([np.full((len(F), 1), 3, np.uint8), F.astype(np.int32)])
        f.write(fd.tobytes())


def write_obj(p, V, F):
    lines = ["# rt3d clean obj"]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in V]
    lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in F]
    Path(p).write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--min-cluster", type=int, default=300)
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    import cv2
    # 找最新 live 输出
    if args.input:
        src = Path(args.input)
    else:
        cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("live_*"))
        if not cands:
            print("[post] 没有 live 输出", flush=True)
            return 1
        src = cands[-1] / "mesh.stl"
    out_dir = Path(args.out_dir) if args.out_dir else src.parent
    tmp = Path(os.environ.get("TEMP", ".")) / "rt3d_post"
    tmp.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(src, tmp / src.name)

    t_all = time.perf_counter()
    V, F = _read_stl_binary(str(tmp / src.name))
    print(f"[post] 输入: verts={len(V)} tris={len(F)}", flush=True)
    V0 = V.copy()
    t0 = time.perf_counter()
    V, F = _remove_small_components(V, F, args.min_cluster)
    t_frag = time.perf_counter() - t0
    print(f"[post] 去碎片: verts={len(V)} tris={len(F)} ({t_frag*1000:.0f}ms)", flush=True)
    t0 = time.perf_counter()
    V = _laplacian_smooth(V, F, args.smooth)
    t_smooth = time.perf_counter() - t0
    print(f"[post] 平滑: ({t_smooth*1000:.0f}ms)", flush=True)
    Vn = _vertex_normals(V, F)
    t0 = time.perf_counter()
    write_stl(out_dir / "clean.stl", V, F)
    write_ply(out_dir / "clean.ply", V, Vn, F)
    write_obj(out_dir / "clean.obj", V, F)
    t_exp = time.perf_counter() - t0
    print(f"[post] 快速导出: stl/ply/obj ({t_exp*1000:.0f}ms)", flush=True)
    # 简单投影渲染（正交俯视，点云），避免 Open3D 崩溃
    def render_pts(name, verts):
        try:
            img = np.zeros((800, 800, 3), np.uint8)
            c = verts.mean(axis=0)
            xy = verts[:, [0, 2]]
            span = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1e-6) * 1.1
            px = ((xy[:, 0] - xy[:, 0].min()) / span * 700 + 50).astype(int)
            py = (700 - (xy[:, 1] - xy[:, 1].min()) / span * 700 + 50).astype(int)
            ok = (px >= 0) & (px < 800) & (py >= 0) & (py < 800)
            img[py[ok], px[ok]] = (220, 220, 230)
            cv2.imencode(".png", img)[1].tofile(str(out_dir / f"{name}.png"))
        except Exception as exc:  # noqa: BLE001
            print(f"[post] 渲染跳过: {exc!r}", flush=True)
    render_pts("before", V0)
    render_pts("after", V)
    print(f"[post] 对比图: before.png / after.png", flush=True)
    print(f"[post] 总耗时 {time.perf_counter()-t_all:.2f}s -> {out_dir}", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _read_stl_binary(path):
    """读取二进制 STL：80B header + uint32 ntri + ntri*50B（normal(3f)+v0..v2(9f)+attr(2B)）。"""
    with open(path, "rb") as f:
        data = f.read()
    ntri = int(np.frombuffer(data[80:84], dtype=np.uint32)[0])
    body_len = len(data) - 84
    rec = 50 if body_len >= ntri * 50 else 48
    raw = data[84:84 + ntri * rec]
    if rec == 48:
        farr = np.frombuffer(raw, dtype=np.float32).reshape(ntri, 12)
    else:
        farr = np.frombuffer(raw, dtype=np.uint8).reshape(ntri, 50)[:, :48].copy().view(np.float32).reshape(ntri, 12)
    V3 = farr[:, 3:12].reshape(ntri * 3, 3).astype(np.float64)  # 顶点（3 个/三角，重复）
    # 顶点量化去重 + 面索引（1cm）
    q = np.round(V3 * 100.0).astype(np.int64)  # 1cm
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    V = uniq.astype(np.float64) / 100.0
    F = inv.reshape(-1, 3).astype(np.int64)
    return V, F


def _remove_small_components(V, F, min_tris=300):
    """按共享顶点连通性去碎片（union-find）。"""
    parent = np.arange(len(V), dtype=np.int64)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    for i in range(3):
        for j in range(i + 1, 3):
            aa = F[:, i]; bb = F[:, j]
            for k in range(len(aa)):
                union(int(aa[k]), int(bb[k]))
    roots = np.array([find(int(f[0])) for f in F])
    uniq, counts = np.unique(roots, return_counts=True)
    keep_roots = uniq[counts >= min_tris]
    keep = np.isin(roots, keep_roots)
    F = F[keep]
    used, inv = np.unique(F, return_inverse=True)
    V = V[used]
    F = inv.reshape(-1, 3)
    return V, F


def _laplacian_smooth(V, F, iters=3, lam=0.5):
    """邻接平均平滑（无 Taubin 反锐化，简单可接受）。"""
    n = len(V)
    if iters <= 0:
        return V
    # 邻接表（边集合）
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    deg = np.bincount(e.flatten(), minlength=n).astype(np.float64)
    deg[deg == 0] = 1
    acc = np.zeros_like(V)
    for _ in range(iters):
        np.add.at(acc, e[:, 0], V[e[:, 1]])
        np.add.at(acc, e[:, 1], V[e[:, 0]])
        V = (V * (1 - lam) + (acc / deg[:, None]) * lam)
        acc[:] = 0
    return V


def _vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for i in range(3):
        np.add.at(n, F[:, i], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, 1e-12)


if __name__ == "__main__":
    raise SystemExit(main())
