"""CG-04/12 + ROB-13：BVH 构建 + 光线追踪渲染（Möller-Trumbore + 简单光照）。

用法: python cg_raytrace.py [--input mesh.ply|stl] [--size 240] [--samples 1]
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))


class BVH:
    """简单 BVH：中位数分割 + 叶子 <= 8 三角；扁平化存储（节点数组）。"""

    def __init__(self, V, F, leaf=8):
        tris = V[F]                       # (n,3,3)
        cent = tris.mean(axis=1)
        self.tris = tris
        self.cent = cent
        self.nodes = []                   # dict: bmin,bmax,left,right,start,end
        self.order = np.arange(len(F))
        self._build(0, len(F))

    def _build(self, start, end):
        idx = self.order[start:end]
        t = self.tris[idx]
        bmin = t.reshape(-1, 3).min(axis=0)
        bmax = t.reshape(-1, 3).max(axis=0)
        node_id = len(self.nodes)
        self.nodes.append(dict(bmin=bmin, bmax=bmax, left=-1, right=-1, start=start, end=end))
        if end - start <= 8:
            return node_id
        c = self.cent[idx]
        axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        order = self.order[start:end]
        order = order[np.argsort(self.cent[order, axis])]
        self.order[start:end] = order
        mid = (start + end) // 2
        left = self._build(start, mid)
        right = self._build(mid, end)
        self.nodes[node_id]["left"] = left
        self.nodes[node_id]["right"] = right
        return node_id


def ray_triangle(origins, dirs, tri):
    """Möller-Trumbore：origins/dirs (R,3)，tri (3,3) -> (hit_t, hit) 数组。"""
    origins = np.atleast_2d(origins)
    dirs = np.atleast_2d(dirs)
    e1 = tri[1] - tri[0]
    e2 = tri[2] - tri[0]
    pvec = np.cross(dirs, e2)                      # (R,3)
    det = pvec @ e1                                 # (R,)
    ok = np.abs(det) > 1e-9
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    tvec = origins - tri[0]
    u = np.einsum("ij,ij->i", tvec, pvec) * inv
    qvec = np.cross(tvec, e1)                       # (R,3)
    v = np.einsum("ij,ij->i", dirs, qvec) * inv
    t = (qvec @ e2) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    return t, hit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--max-tris", type=int, default=60000)
    args = ap.parse_args()
    import cv2
    from rt3d_postprocess import _read_stl_binary
    if args.input:
        V, F = _read_stl_binary(args.input)
    else:
        cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("lod_*"))
        if not cands:
            cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("live_*"))
        if not cands:
            print("[rt] 无输入", flush=True)
            return 1
        src = cands[-1]
        V, F = _read_stl_binary(str(src / ("lod_mesh.stl" if (src / "lod_mesh.stl").exists() else "mesh.stl")))
    if len(F) > args.max_tris:
        sel = np.random.default_rng(1).choice(len(F), args.max_tris, replace=False)
        F = F[sel]
    print(f"[rt] 光线追踪: verts={len(V)} tris={len(F)}，分辨率 {args.size}x{args.size}", flush=True)
    t0 = time.perf_counter()
    bvh = BVH(V, F)
    print(f"[rt] BVH 构建: {len(bvh.nodes)} 节点 ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 相机（正交投影光线）
    c = V.mean(axis=0)
    span = float(np.ptp(V - c, axis=0).max()) * 0.6
    ya = np.radians(30); pa = np.radians(25)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    R = Ry @ Rx
    # 光线方向（视线 -z 旋转后）
    dirbase = R @ np.array([0.0, 0.0, -1.0])
    # 原点平面：相机前方（世界 + 旋转后的 -z）
    cam_origin = c - dirbase * span * 2
    # 图像平面：u,v 基
    u_axis = R @ np.array([1.0, 0.0, 0.0])
    v_axis = R @ np.array([0.0, 1.0, 0.0])
    S = args.size
    out = np.zeros((S, S, 3), np.float32)
    light = np.array([0.4, 0.6, 0.7]); light = light / np.linalg.norm(light)
    # 逐行光线（向量化：每行 S 条）
    for j in range(S):
        vv = (S / 2 - j) / (S / 2) * span
        origins = cam_origin + v_axis * vv + u_axis * ((np.arange(S) - S / 2) / (S / 2) * span)[:, None]
        dirs = np.tile(dirbase, (S, 1))
        # BVH 遍历（栈）
        best_t = np.full(S, 1e9)
        best_tri = np.full(S, -1)
        stack = [(0, np.arange(S))]
        while stack:
            nid, rays = stack.pop()
            if len(rays) == 0:
                continue
            node = bvh.nodes[nid]
            # AABB slab 测试
            o = origins[rays]
            d = dirs[rays]
            tmin = np.full(len(rays), -1e9)
            tmax = np.full(len(rays), 1e9)
            valid = np.ones(len(rays), bool)
            for k in range(3):
                invd = 1.0 / np.where(np.abs(d[:, k]) > 1e-12, d[:, k], 1e-12)
                t1 = (node["bmin"][k] - o[:, k]) * invd
                t2 = (node["bmax"][k] - o[:, k]) * invd
                tmin = np.maximum(tmin, np.minimum(t1, t2))
                tmax = np.minimum(tmax, np.maximum(t1, t2))
            valid = (tmin <= tmax) & (tmax > 0) & (tmin < best_t[rays])
            if not valid.any():
                continue
            sel = rays[valid]
            if node["left"] < 0:
                # 叶子：逐三角
                for ti in bvh.order[node["start"]:node["end"]]:
                    tri = bvh.tris[ti]
                    tt, hit = ray_triangle(origins[sel], dirs[sel], tri)
                    better = hit & (tt < best_t[sel])
                    if better.any():
                        ids = sel[better]
                        best_t[ids] = tt[better]
                        best_tri[ids] = ti
            else:
                stack.append((node["left"], sel))
                stack.append((node["right"], sel))
        # 着色
        hit = best_tri >= 0
        if hit.any():
            tris = bvh.tris[best_tri[hit]]
            n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            nl = np.linalg.norm(n, axis=1, keepdims=True)
            n = n / np.maximum(nl, 1e-12)
            shade = np.clip(np.abs(n @ light), 0.15, 1.0)
            cols = (shade * 230).astype(np.uint8)
            out[j, hit] = np.stack([cols, cols, cols], axis=1)
        if (j + 1) % 40 == 0:
            print(f"[rt] 行 {j+1}/{S}", flush=True)
    img = out.astype(np.uint8)
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("raytrace_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(out_dir / "raytrace.png"))
    print(f"[rt] 完成 {time.perf_counter()-t0:.1f}s -> {out_dir / 'raytrace.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
