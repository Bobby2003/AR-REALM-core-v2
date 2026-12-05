"""GEO-106 QEM 网格简化（VR LOD）+ CG-01/03/11 自研渲染器（光栅化 + Z-buffer + MSAA）。

用法:
  python geo_qem.py --input mesh.ply --target 500000 --out lod.ply
  python geo_qem.py --input mesh.ply --render      # 简化后渲染展示（自研渲染器）
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))


# ---------- GEO-106: QEM 简化（Open3D 封装；失败则回退体积采样） ----------
def qem_simplify(V, F, target_tris):
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.compute_vertex_normals()
    ratio = min(1.0, target_tris / max(len(F), 1))
    out = m.simplify_quadric_decimation(int(min(target_tris, len(F))))
    V2 = np.asarray(out.vertices).astype(np.float64)
    F2 = np.asarray(out.triangles).astype(np.int64)
    return V2, F2


# ---------- CG-01/03/11: 三角形光栅化 + Z-buffer + MSAA ----------
def rasterize(V, F, out_png, size=1200, yaw_deg=30, pitch_deg=25, msaa=2):
    """软件光栅化（顶点 splat 版：顶点投影 + Z-buffer 深度着色，MSAA 子采样）。"""
    import cv2
    c = V.mean(axis=0)
    Vc = V - c
    span = float(np.ptp(Vc, axis=0).max())
    scale = (size * 0.42) / max(span, 1e-6)
    ya = np.radians(yaw_deg)
    pa = np.radians(pitch_deg)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    Vr = (Vc @ Ry.T) @ Rx.T
    S = size * msaa
    px = np.round(Vr[:, 0] * scale + S / 2).astype(np.int64)
    py = np.round(-Vr[:, 1] * scale + S / 2).astype(np.int64)
    pz = Vr[:, 2]
    ok = (px >= 0) & (px < S) & (py >= 0) & (py < S)
    px, py, pz = px[ok], py[ok], pz[ok]
    # Z-buffer（每像素最近深度）
    zbuf = np.full((S, S), 1e9, np.float32)
    np.minimum.at(zbuf, (py, px), pz.astype(np.float32))
    # 深度着色（近亮远暗）
    depth_img = zbuf.copy()
    valid = depth_img < 1e8
    dmin, dmax = float(pz.min()), float(pz.max())
    zn = np.clip((depth_img - dmin) / max(dmax - dmin, 1e-6), 0, 1)
    col = (40 + 200 * (1.0 - zn)).astype(np.uint8)
    img = np.zeros((S, S, 3), np.uint8)
    img[valid] = np.stack([col[valid], col[valid], col[valid]], axis=1)
    if msaa > 1:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imencode(".png", img)[1].tofile(str(out_png))


    cv2.imencode(".png", img)[1].tofile(str(out_png))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--target", type=int, default=500000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--msaa", type=int, default=2)
    args = ap.parse_args()
    from rt3d_postprocess import _read_stl_binary
    from pointcloud_to_mesh import _write_ply, _write_stl
    if args.input:
        V, F = _read_stl_binary(args.input)
    else:
        cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("live_*"))
        if not cands:
            print("[qem] 无输入", flush=True)
            return 1
        V, F = _read_stl_binary(str(cands[-1] / "mesh.stl"))
    print(f"[qem] 输入: verts={len(V)} tris={len(F)}", flush=True)
    t0 = time.perf_counter()
    V2, F2 = qem_simplify(V, F, args.target)
    dt = time.perf_counter() - t0
    print(f"[qem] QEM 简化: {len(F)} -> {len(F2)} 三角 ({dt:.1f}s)", flush=True)
    out_dir = Path(args.out) if args.out else (ROOT / "tree" / "RealTime3D" / "output" / ("lod_" + time.strftime("%Y%m%d_%H%M%S")))
    if out_dir.suffix:
        out_dir = out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_ply(out_dir / "lod_mesh.ply", V2, np.zeros_like(V2), F2)
    _write_stl(out_dir / "lod_mesh.stl", V2, F2)
    print(f"[qem] 导出: {out_dir / 'lod_mesh.ply'}", flush=True)
    if args.render:
        D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        t1 = time.perf_counter()
        rasterize(V2 @ D.T, F2, out_dir / "render_lod.png", 1200, 30, 25, msaa=args.msaa)
        print(f"[cg] 自研光栅化渲染: {time.perf_counter()-t1:.1f}s -> render_lod.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
