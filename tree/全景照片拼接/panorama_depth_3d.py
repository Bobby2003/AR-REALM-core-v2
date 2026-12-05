"""深度图 3D 拼接 -> 球面全景深度图（用位姿，适合大视差/整圈）。

流程：每帧深度 -> 点云（相机系）-> 位姿变换到世界（第一帧相机系）-> 球面全景投影
      （经纬度 equirectangular）-> 深度值 = 点到球心距离 -> 深度全景（16bit）+ 伪彩。

用法: python panorama_depth_3d.py --step 36 --n 20 --traj <traj.json> [--out <dir>]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=36)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--w", type=int, default=3600)
    ap.add_argument("--h", type=int, default=1800)
    ap.add_argument("--traj", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2

    ROOT = HERE.parents[1]
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    # 轨迹（工作区正确位姿，c2w）
    traj_p = Path(args.traj) if args.traj else (ROOT / "temp" / "research_data" / "bench_async" / "traj.json")
    if not traj_p.exists():
        print(f"[d3d] 缺轨迹: {traj_p}", flush=True)
        return 1
    traj = json.loads(traj_p.read_text(encoding="utf-8"))
    poses = {}
    for p in traj:
        key = int(p.get("index", p.get("frame_id", -1)))
        poses[key] = np.asarray(p["T_wc"], dtype=np.float64)
    print(f"[d3d] 位姿 {len(poses)} 个, 轨迹 {traj_p.name}", flush=True)

    colors = sorted([p for p in (ds / "color").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    depths = sorted([p for p in (ds / "depth").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    n_all = min(len(frames), len(colors), len(depths))
    idxs = sorted(set(min(i * args.step, n_all - 1) for i in range(args.n)))
    print(f"[d3d] 抽 {len(idxs)} 帧（step={args.step}）", flush=True)

    W, H = args.w, args.h
    depth_pano = np.full((H, W), np.inf, np.float64)   # 最近距离
    rgb_pano = np.zeros((H, W, 3), np.uint8)
    # 球心 = 第一帧相机位置（世界系）→ 全景的"原点"
    center = np.zeros(3)
    n_used = 0
    t0 = time.perf_counter()
    for k in idxs:
        if k not in poses:
            print(f"[d3d] 帧 {k} 无位姿，跳过", flush=True)
            continue
        d = cv2.imdecode(np.fromfile(str(depths[k]), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        hh, ww = d.shape
        yy, xx = np.mgrid[0:hh, 0:ww]
        m = (d > 0.15) & (d < 6.0)
        if m.sum() < 100:
            continue
        z = d[m]
        # 相机系点云
        pc = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1)
        # 世界系（c2w）
        T = poses[k]
        pw = pc @ T[:3, :3].T + T[:3, 3]
        # 相对球心
        rel = pw - center
        r = np.linalg.norm(rel, axis=1)
        # 球面坐标（世界系：X右 Y下 Z前；equirect: lon=atan2(x,z), lat=atan2(y, sqrt(x^2+z^2))）
        lon = np.arctan2(rel[:, 0], rel[:, 2])       # -pi..pi
        lat = np.arctan2(rel[:, 1], np.sqrt(rel[:, 0] ** 2 + rel[:, 2] ** 2))  # -pi/2..pi/2
        u = ((lon + np.pi) / (2 * np.pi) * (W - 1)).astype(np.int64)
        v = ((lat + np.pi / 2) / np.pi * (H - 1)).astype(np.int64)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (r > 0.05)
        if not ok.any():
            continue
        u, v, r = u[ok], v[ok], r[ok]
        # 最近深度（每像素取最近）
        order = np.argsort(-r)   # 远的先写，近的后覆盖
        depth_pano[v[order], u[order]] = r[order]
        # RGB 球面全景（同一投影）
        cimg = cv2.imdecode(np.fromfile(str(colors[k]), np.uint8), cv2.IMREAD_COLOR)
        if cimg is not None:
            if cimg.shape[:2] != (hh, ww):
                cimg = cv2.resize(cimg, (ww, hh))
            cc = cimg[m][ok]
            rgb_pano[v, u] = cc
        n_used += 1
        print(f"  {k}: {int(ok.sum())} 点 ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"[d3d] {n_used} 帧 -> 球面全景 {W}x{H} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if n_used == 0:
        print("[d3d] 无有效帧", flush=True)
        return 2

    out_dir = Path(args.out) if args.out else (HERE / "output" / ("depth_3d_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(depth_pano)
    dp = np.where(valid, depth_pano, 0).astype(np.float32)
    d16 = np.clip(dp * 1000.0, 0, 65535).astype(np.uint16)
    cv2.imencode(".png", d16)[1].tofile(str(out_dir / "depth_sphere.png"))
    dmax = float(dp[valid].max()) if valid.any() else 1.0
    dz = np.clip(dp / max(dmax, 1e-6) * 255, 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(dz, cv2.COLORMAP_JET)
    vis[~valid] = 0
    cv2.imencode(".png", vis)[1].tofile(str(out_dir / "depth_sphere_vis.png"))
    cv2.imencode(".jpg", rgb_pano, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out_dir / "rgb_sphere.jpg"))
    # 缩小预览
    sc = min(1.0, 1900 / W, 950 / H)
    small = cv2.resize(vis, None, fx=sc, fy=sc)
    cv2.imencode(".jpg", small)[1].tofile(str(out_dir / "depth_preview.jpg"))
    stats = dict(frames=n_used, w=W, h=H, valid_ratio=float(valid.mean()),
                 depth_min=float(dp[valid].min()) if valid.any() else 0,
                 depth_max=dmax)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[d3d] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
