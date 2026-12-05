"""纯软件光栅化渲染 mesh.ply（不依赖 Open3D 显示/GPU，稳定出图）。
带 z-buffer + 法线 Lambert 光照 + 深度明暗，输出多视角实体图。
用法: python render_model.py [--ply <path>] [--out <dir>] [--size 1280]
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent

def read_ply_binary(ply: Path):
    """读 binary_little_endian PLY：x/y/z/nx/ny/nz + face list。"""
    with open(ply, "rb") as f:
        header = bytearray()
        while True:
            line = f.readline()
            header += line
            if line.strip() == b"end_header":
                break
        text = header.decode("ascii", "ignore")
        n_v = n_f = 0
        for line in text.splitlines():
            if line.startswith("element vertex"):
                n_v = int(line.split()[2])
            elif line.startswith("element face"):
                n_f = int(line.split()[2])
        vtx = np.frombuffer(f.read(n_v * 24), dtype="<f4").reshape(n_v, 6)
        # _write_ply 用 np.hstack([uint8(3), int32×3]) -> 3 被提升成 int32，每行 16 字节
        fb = np.frombuffer(f.read(n_f * 16), dtype="<i4").reshape(n_f, 4)
        faces = fb[:, 1:4].astype(np.int64)
    return vtx[:, :3].astype(np.float64), vtx[:, 3:6].astype(np.float64), faces

def look_at(eye, center, up=(0, 1, 0)):
    eye = np.asarray(eye, float); center = np.asarray(center, float); up = np.asarray(up, float)
    f = (center - eye) / np.linalg.norm(center - eye)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    R = np.stack([s, u, -f])            # camera rotation (world->cam rows)
    t = -R @ eye
    return R, t

def rasterize(V, N, F, R, t, size, light_dir, eye, stride=1, bg=250, vcol=None, two_sided=False):
    H = W = size
    # 世界->相机->像素
    Vc = V @ R.T + t
    zc = -Vc[:, 2]
    f = size * 1.15
    px = (Vc[:, 0] * f / np.maximum(zc, 1e-6) + W / 2)
    py = (-Vc[:, 1] * f / np.maximum(zc, 1e-6) + H / 2)
    Nw = N @ R.T
    # 取子集三角（均匀步长），剔除退化/太远
    Fs = F[::stride]
    zf = zc[Fs].mean(axis=1)
    keep = zf > 0.05  # 只剔除相机背后的三角
    # 背面剔除：法线已统一朝外（面法线聚合 + 朝外校正），
    # 故可见表面满足 facing>0；用宽松阈值只剔明显背面的，避免 TSDF 噪声造成破面。
    if not two_sided:
        nv = N[Fs].mean(axis=1)
        to_cam = np.asarray(eye, float)[None, :] - V[Fs].mean(axis=1)
        facing = np.einsum("ij,ij->i", nv, to_cam)
        keep = keep & (facing > -0.25)
    Fs = Fs[keep]
    img = np.full((H, W, 3), bg, dtype=np.uint8)
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    # 漫反射 + 环境（双面着色，避免背光面死黑）
    L = np.asarray(light_dir, float); L /= np.linalg.norm(L)
    ndl = np.abs(Nw @ L)          # 取绝对值 = 双面漫反射
    shade = 0.62 + 0.38 * ndl     # 更高环境光，模型不显脏
    if vcol is None:
        # 无顶点色：浅灰蓝 + 法线明暗
        vcol = np.clip(shade[:, None] * np.array([205, 210, 218]) + 25, 0, 255)
    else:
        # 有顶点色：真实纹理色 × 光照
        base = np.clip(np.asarray(vcol, dtype=np.float64), 0, 1)[:, :3] * 255.0
        vcol = np.clip(base * shade[:, None], 0, 255)

    p0, p1, p2 = px[Fs[:, 0]], px[Fs[:, 1]], px[Fs[:, 2]]
    q0, q1, q2 = py[Fs[:, 0]], py[Fs[:, 1]], py[Fs[:, 2]]
    z0, z1, z2 = zc[Fs[:, 0]], zc[Fs[:, 1]], zc[Fs[:, 2]]
    c0, c1, c2 = vcol[Fs[:, 0]], vcol[Fs[:, 1]], vcol[Fs[:, 2]]
    area = (q1 - q2) * (p0 - p2) + (p2 - p1) * (q0 - q2)
    valid = np.abs(area) > 1e-9
    p0, p1, p2 = p0[valid], p1[valid], p2[valid]
    q0, q1, q2 = q0[valid], q1[valid], q2[valid]
    z0, z1, z2 = z0[valid], z1[valid], z2[valid]
    c0, c1, c2 = c0[valid], c1[valid], c2[valid]
    area = area[valid]

    for i in range(len(p0)):
        xmin = max(int(np.floor(min(p0[i], p1[i], p2[i]))), 0)
        xmax = min(int(np.ceil(max(p0[i], p1[i], p2[i]))), W - 1)
        ymin = max(int(np.floor(min(q0[i], q1[i], q2[i]))), 0)
        ymax = min(int(np.ceil(max(q0[i], q1[i], q2[i]))), H - 1)
        if xmin > xmax or ymin > ymax:
            continue
        xs = np.arange(xmin, xmax + 1, dtype=np.float64)
        ys = np.arange(ymin, ymax + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        # [workbuddy-fix] 重心坐标必须按有向面积归一化，否则绕向相反的三角
        # 内部判定全部反转 -> 半数三角被剔除 -> 表面出现大量白色噪点
        inv_area = 1.0 / area[i]
        a = ((q1[i] - q2[i]) * (gx - p2[i]) + (p2[i] - p1[i]) * (gy - q2[i])) * inv_area
        b = ((q2[i] - q0[i]) * (gx - p2[i]) + (p0[i] - p2[i]) * (gy - q2[i])) * inv_area
        c = 1.0 - a - b
        inside = (a >= 0) & (b >= 0) & (c >= 0)
        if not np.any(inside):
            continue
        zz = a * z0[i] + b * z1[i] + c * z2[i]
        sub = zbuf[ymin:ymax + 1, xmin:xmax + 1]
        upd = inside & (zz < sub)
        if not np.any(upd):
            continue
        sub[upd] = zz[upd]
        col = (a[..., None] * c0[i] + b[..., None] * c1[i] + c[..., None] * c2[i])
        img[ymin:ymax + 1, xmin:xmax + 1][upd] = np.clip(col, 0, 255).astype(np.uint8)[upd]
    # 深度淡化远处（增强立体感）
    return img

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", default=None)
    ap.add_argument("--npz", default=None, help="colors.npz（含顶点色，顶点/索引/法线/颜色）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=1100)
    ap.add_argument("--stride", type=int, default=2, help="三角采样步长，越大越快")
    ap.add_argument("--cam-pose", default=None,
                    help="相机位姿 json（含 T_wc），按真实相机位置渲染（房间内视角）")
    args = ap.parse_args()
    vcol = None
    if args.npz:
        z = np.load(args.npz)
        V = z["verts"].astype(np.float64); N = z["normals"].astype(np.float64)
        F = z["faces"].astype(np.int64); vcol = z["colors"].astype(np.float64)
        ply = Path(args.ply).resolve() if args.ply else Path(args.npz).resolve()
        print(f"[render] 载入 npz: {len(V)} verts / {len(F)} tris / 有顶点色={vcol.shape}", flush=True)
    else:
        ply = Path(args.ply).resolve() if args.ply else max(
            (HERE / "output").glob("verify_*/mesh.ply"), key=lambda p: p.stat().st_mtime)
        if not ply.exists():
            print("[render] 找不到 mesh.ply", flush=True); sys.exit(1)
        t0 = time.perf_counter()
        V, N, F = read_ply_binary(ply)
        print(f"[render] {len(V)} verts / {len(F)} tris / {time.perf_counter()-t0:.1f}s", flush=True)
    out = Path(args.out).resolve() if args.out else ply.parent
    out.mkdir(parents=True, exist_ok=True)
    print(f"[render] 输入: {ply}", flush=True)
    # 世界 Y 向下 -> 显示 Y 向上
    V = V * np.array([1, -1, -1]); N = N * np.array([1, -1, -1])
    center = (V.min(0) + V.max(0)) / 2
    r = float(np.ptp(V, axis=0).max())
    views = {
        "iso":   center + r * np.array([0.9, 0.7, 1.3]),
        "front": center + r * np.array([0.0, 0.10, 1.9]),
        "top":   center + r * np.array([0.0, 1.9, 0.02]),
        "side":  center + r * np.array([1.9, 0.10, 0.0]),
    }
    # [workbuddy-fix] 真实相机视角：重建的是房间"内壁"，从外部看会穿透。
    # 用采集时的相机位姿（房间内）渲染，才是用户实际扫出来的视角。
    if args.cam_pose:
        import json as _json
        tr = _json.loads(Path(args.cam_pose).read_text(encoding="utf-8"))
        T0 = np.asarray(tr[0]["T_wc"] if isinstance(tr, list) else tr["T_wc"], dtype=np.float64)
        # 相机在世界系的位置与朝向（Y 翻转后）
        eye_w = T0[:3, 3] * np.array([1, -1, -1])
        fwd_w = T0[:3, 2] * np.array([1, -1, -1])   # 相机 +Z 为前
        up_w = -T0[:3, 1] * np.array([1, -1, -1])   # 相机 -Y 为上
        target = eye_w + fwd_w * (r * 0.6)
        views["cam"] = eye_w
        R_cam, t_cam = look_at(eye_w, target, up=up_w)
        t1 = time.perf_counter()
        img = rasterize(V, N, F, R_cam, t_cam, args.size, np.array([0.5, 0.8, 0.6]),
                        eye_w, args.stride, vcol=vcol)
        p = out / "solid_cam.png"
        cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(p))
        print(f"[render] {p} ({time.perf_counter()-t1:.1f}s)", flush=True)
    for name, eye in views.items():
        t1 = time.perf_counter()
        R, t = look_at(eye, center)
        img = rasterize(V, N, F, R, t, args.size, np.array([0.5, 0.8, 0.6]), eye, args.stride, vcol=vcol)
        p = out / f"solid_{name}.png"
        # cv2.imwrite 对中文路径会失败，用 imencode + tofile（项目内通用做法）
        cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(p))
        print(f"[render] {p} ({time.perf_counter()-t1:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
