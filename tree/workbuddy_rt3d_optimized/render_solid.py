"""黑底实体渲染（重现历史 render_fixed 风格）：真三角面 + 法线光照 + 深度雾。
之前 rt3d_verify.render_mesh 只投影顶点 -> 出来是点云；这里做真正的面渲染。

用法: python render_solid.py --npz <model.npz> --out <dir> [--bg 0] [--size 1200]
      python render_solid.py --ply <mesh.ply> --out <dir>
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_model import read_ply_binary   # noqa: E402


def render_solid(V, N, F, out_png, size=1200, yaw_deg=30, pitch_deg=25, bg=0,
                 stride=1, light=(0.35, 0.45, 0.82)):
    """V/N/F 世界系（Y 向下）。内部 Y-up 翻转 + 正交投影 + z-buffer 面渲染。"""
    Vd = V * np.array([1, -1, -1]); Nd = N * np.array([1, -1, -1])
    c = Vd.mean(axis=0)
    Vc = Vd - c
    span = float(np.ptp(Vc, axis=0).max())
    scale = (size * 0.40) / max(span, 1e-6)
    ya = np.radians(yaw_deg); pa = np.radians(pitch_deg)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    Ve = (Vc @ Ry.T) @ Rx.T
    px = Ve[:, 0] * scale + size / 2
    py = -Ve[:, 1] * scale + size / 2
    z = Ve[:, 2]
    # 顶点法线（按三角面法线聚合，朝外统一）
    Nv = np.zeros_like(Vd)
    v0, v1, v2 = Vd[F[:, 0]], Vd[F[:, 1]], Vd[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(fn, axis=1, keepdims=True); ln[ln < 1e-12] = 1
    fn = fn / ln
    flip = np.einsum("ij,ij->i", fn, (v0 + v1 + v2) / 3.0 - c) < 0
    fn[flip] *= -1
    for k in range(3):
        np.add.at(Nv, F[:, k], fn)
    nl = np.linalg.norm(Nv, axis=1, keepdims=True); nl[nl < 1e-9] = 1
    Nv = Nv / nl
    L = np.asarray(light, float); L /= np.linalg.norm(L)
    # 双面光照（|ndl|）：正交投影下法线可能朝向任意侧，单面光照会让背光面全黑。
    # 历史 render_fixed 的效果是整体均匀亮白，用双面 + 较高环境光逼近。
    ndl = np.abs(np.einsum("ij,j->i", Nv, L))
    shade = 0.55 + 0.45 * ndl
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    zb = np.full((size, size), np.inf, dtype=np.float32)
    Fs = F[::stride]
    z0 = z[Fs[:, 0]]; z1 = z[Fs[:, 1]]; z2 = z[Fs[:, 2]]
    p0 = px[Fs[:, 0]]; p1 = px[Fs[:, 1]]; p2 = px[Fs[:, 2]]
    q0 = py[Fs[:, 0]]; q1 = py[Fs[:, 1]]; q2 = py[Fs[:, 2]]
    s0 = shade[Fs[:, 0]]; s1 = shade[Fs[:, 1]]; s2 = shade[Fs[:, 2]]
    area = (q1 - q2) * (p0 - p2) + (p2 - p1) * (q0 - q2)
    valid = np.abs(area) > 1e-9
    for i in np.nonzero(valid)[0]:
        xmin = max(int(np.floor(min(p0[i], p1[i], p2[i]))), 0)
        xmax = min(int(np.ceil(max(p0[i], p1[i], p2[i]))), size - 1)
        ymin = max(int(np.floor(min(q0[i], q1[i], q2[i]))), 0)
        ymax = min(int(np.ceil(max(q0[i], q1[i], q2[i]))), size - 1)
        if xmin > xmax or ymin > ymax:
            continue
        gx, gy = np.meshgrid(np.arange(xmin, xmax + 1, dtype=np.float64),
                             np.arange(ymin, ymax + 1, dtype=np.float64))
        ar = ((q1[i] - q2[i]) * (gx - p2[i]) + (p2[i] - p1[i]) * (gy - q2[i])) / area[i]
        br = ((q2[i] - q0[i]) * (gx - p2[i]) + (p0[i] - p2[i]) * (gy - q2[i])) / area[i]
        cr = 1 - ar - br
        inside = (ar >= 0) & (br >= 0) & (cr >= 0)
        if not np.any(inside):
            continue
        zz = ar * z0[i] + br * z1[i] + cr * z2[i]
        sub = zb[ymin:ymax + 1, xmin:xmax + 1]
        upd = inside & (zz < sub)
        if not np.any(upd):
            continue
        sub[upd] = zz[upd]
        sh = s0[i] * ar + s1[i] * br + s2[i] * cr
        val = np.clip(sh * 250, 0, 255)
        img[ymin:ymax + 1, xmin:xmax + 1][upd] = val.astype(np.uint8)[upd][:, None]
    cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(out_png))
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None)
    ap.add_argument("--ply", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--bg", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--views", default="iso,front,top,side")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.npz:
        z = np.load(args.npz)
        V = z["verts"].astype(np.float64); N = z["normals"].astype(np.float64)
        F = z["faces"].astype(np.int64)
    else:
        V, N, F = read_ply_binary(Path(args.ply))
    print(f"[solid] {len(V)} verts / {len(F)} tris", flush=True)
    # [workbuddy-fix] 视角标定：低 pitch(5-15) + 中 yaw 才能看到竖直墙面（房间盒结构），
    # 高 pitch 只看到地面。之前一直用 pitch=25 俯视，所以看着像点云不像模型。
    angles = {
        "iso": (75, 5), "front": (0, 8), "top": (0, 89), "side": (90, 8),
        "rot": (160, 10), "iso2": (200, 15), "low": (30, 8),
    }
    for name in args.views.split(","):
        name = name.strip()
        if name not in angles:
            continue
        yaw, pitch = angles[name]
        t0 = time.perf_counter()
        p = out / f"solid_{name}.png"
        render_solid(V, N, F, p, args.size, yaw, pitch, args.bg, args.stride)
        print(f"[solid] {p} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
