"""GEO-113 LSCM（UV 展开，简化：主轴平面投影 + 边界归一化）+ 纹理烘焙（彩色帧投影）。

用法: python geo_uv_texture.py [--input mesh.stl] [--dataset ...]
输出: out_dir/textured.obj + textured.mtl + texture.png + uv_preview.png
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))


def uv_from_planes(V, F):
    """简化 LSCM：按面法线主轴分块，平面投影 UV（墙面/地面），再归一化到 [0,1]。"""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-12)
    # 每面选主轴（法线最大分量）-> 投影平面
    axis = np.argmax(np.abs(fn), axis=1)  # 0=x,1=y,2=z
    UV = np.zeros((len(V), 2), dtype=np.float64)
    # 对每个面写入其顶点的投影 UV（按面主轴；顶点平均）
    cnt = np.zeros(len(V))
    for a, (i0, i1) in enumerate(((1, 2), (0, 2), (0, 1))):
        sel = np.where(axis == a)[0]
        if len(sel) == 0:
            continue
        tri = V[F[sel]]
        u = tri[:, :, i0].mean(axis=1)
        v = tri[:, :, i1].mean(axis=1)
        for k, f in enumerate(F[sel]):
            UV[f] += [u[k], v[k]]
            cnt[f] += 1
    cnt[cnt == 0] = 1
    UV /= cnt[:, None]
    # 归一化
    umin, umax = UV[:, 0].min(), UV[:, 0].max()
    vmin, vmax = UV[:, 1].min(), UV[:, 1].max()
    UV[:, 0] = (UV[:, 0] - umin) / max(umax - umin, 1e-9)
    UV[:, 1] = (UV[:, 1] - vmin) / max(vmax - vmin, 1e-9)
    return UV


def bake_texture(V, F, UV, ds, frames, poses, tex_size=1024):
    """纹理烘焙：对每顶点用彩色帧投影采样颜色（取可见帧平均）。返回纹理 PNG（纹理空间投影）。"""
    import cv2
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    tex = np.zeros((tex_size, tex_size, 3), np.float64)
    tcnt = np.zeros((tex_size, tex_size, 1), np.float64)
    # 每 20 帧取一帧彩色
    for k in range(0, len(frames), 20):
        idx = int(frames[k]["index"])
        if idx not in poses:
            continue
        T_c2w = poses[idx]
        T_w2c = np.linalg.inv(T_c2w)
        colp = ds / "color" / f"{idx:05d}.jpg"
        if not colp.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(colp), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H))
        # 顶点 -> 相机系 -> 投影
        Vc = V @ T_w2c[:3, :3].T + T_w2c[:3, 3]
        z = Vc[:, 2]
        ok = z > 0.2
        u = fx * Vc[:, 0] / np.maximum(z, 1e-6) + cx
        v = fy * Vc[:, 1] / np.maximum(z, 1e-6) + cy
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not ok.any():
            continue
        ui = u[ok].astype(np.int32)
        vi = v[ok].astype(np.int32)
        c = img[vi, ui].astype(np.float64)
        # 纹理坐标
        tu = (UV[ok][:, 0] * (tex_size - 1)).astype(np.int32)
        tv = ((1 - UV[ok][:, 1]) * (tex_size - 1)).astype(np.int32)
        np.add.at(tex, (tv, tu), c)
        np.add.at(tcnt, (tv, tu), 1)
    mask = tcnt[:, :, 0] > 0
    tex[mask] /= tcnt[mask]
    # 空洞填充（简单：中值膨胀）
    tex_png = np.clip(tex, 0, 255).astype(np.uint8)
    holes = (~mask).astype(np.uint8)
    if holes.any():
        # 用近邻颜色填洞（迭代膨胀）
        for _ in range(4):
            dil = cv2.dilate(tex_png, np.ones((3, 3, 1), np.uint8))
            dm = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fill = (~mask) & dm
            tex_png[fill] = dil[fill]
            mask = mask | fill
    return tex_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--dataset", default=str(ROOT / "temp" / "research_data" / "dataset_20261116_195550"))
    ap.add_argument("--traj", default=str(ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2
    from rt3d_postprocess import _read_stl_binary
    if args.input:
        V, F = _read_stl_binary(args.input)
    else:
        cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("lod_*"))
        if not cands:
            print("[uv] 无输入", flush=True)
            return 1
        V, F = _read_stl_binary(str(cands[-1] / "lod_mesh.stl"))
    print(f"[uv] 输入: verts={len(V)} tris={len(F)}", flush=True)
    t0 = time.perf_counter()
    UV = uv_from_planes(V, F)
    print(f"[uv] UV（平面投影 LSCM 简化）: {time.perf_counter()-t0:.1f}s", flush=True)
    ds = Path(args.dataset)
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    t0 = time.perf_counter()
    tex = bake_texture(V, F, UV, ds, frames, poses)
    print(f"[uv] 纹理烘焙: {time.perf_counter()-t0:.1f}s", flush=True)
    out_dir = Path(args.out) if args.out else (ROOT / "tree" / "RealTime3D" / "output" / ("uv_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))[1].tofile(str(out_dir / "texture.png"))
    # 导出 OBJ + MTL
    with open(out_dir / "textured.obj", "w", encoding="utf-8") as f:
        f.write("# textured mesh\nmtllib textured.mtl\n")
        for v in V:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for uv in UV:
            f.write(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
        f.write("usemtl material0\n")
        for tri in F + 1:
            f.write(f"f {tri[0]}/{tri[0]} {tri[1]}/{tri[1]} {tri[2]}/{tri[2]}\n")
    (out_dir / "textured.mtl").write_text(
        "newmtl material0\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nmap_Kd texture.png\n", encoding="utf-8")
    # UV 预览
    prev = np.zeros((512, 512, 3), np.uint8)
    px = (UV[:, 0] * 511).astype(int)
    py = ((1 - UV[:, 1]) * 511).astype(int)
    prev[py, px] = (200, 200, 200)
    cv2.imencode(".png", cv2.cvtColor(prev, cv2.COLOR_RGB2BGR))[1].tofile(str(out_dir / "uv_preview.png"))
    print(f"[uv] 导出: {out_dir / 'textured.obj'} + texture.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
