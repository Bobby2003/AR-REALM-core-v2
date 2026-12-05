"""语义 -> TripoSR 家具替换闭环（你的架构核心闭环）。

流程：
1. 读扫描包（关键帧彩色+深度+轨迹）
2. 读语义（家具 AABB + 类别）
3. 对每个家具：找最佳关键帧 -> 投影 AABB 抠图（深度 mask 去背景）
4. TripoSR 生成精细家具 mesh
5. 按 AABB 尺度/位置缩放放置 -> 与真实房间 mesh 合并 -> 混合场景 OBJ + 渲染
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def project_points(P, K, T_w2c, W, H):
    """世界点 -> 像素 (u,v,z)；返回 u,v,z, 有效 mask。"""
    fx, fy, cx, cy = K
    Pc = P @ T_w2c[:3, :3].T + T_w2c[:3, 3]
    z = Pc[:, 2]
    ok = z > 0.2
    u = fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx
    v = fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, ok


def aabb_corners(lo, hi):
    lo = np.asarray(lo); hi = np.asarray(hi)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def find_best_frame(pack, prim, K, W, H, poses):
    """找看到该家具最多的关键帧。"""
    import cv2
    dep_dir = pack / "keyframes_depth"
    deps = sorted(dep_dir.glob("*.png"))
    col_dir = pack / "keyframes"
    best = None
    corners = aabb_corners(prim["lo"], prim["hi"])
    for i in range(min(len(deps), len(poses))):
        T_w2c = np.linalg.inv(poses[i])
        u, v, z, ok = project_points(corners, K, T_w2c, W, H)
        if ok.sum() < 6:
            continue
        # 矩形区域（投影后的 bbox）
        umin, umax = max(0, int(u[ok].min()) - 20), min(W, int(u[ok].max()) + 20)
        vmin, vmax = max(0, int(v[ok].min()) - 20), min(H, int(v[ok].max()) + 20)
        if umax - umin < 30 or vmax - vmin < 30:
            continue
        # 深度有效比例（区域中心）
        d = cv2.imdecode(np.fromfile(str(deps[i]), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        frac = float(((d[vmin:vmax, umin:umax] > 0) & (d[vmin:vmax, umin:umax] < 6000)).mean())
        score = ok.sum() / 8.0 * 0.6 + frac * 0.4
        if best is None or score > best[0]:
            best = (score, i, (umin, vmin, umax, vmax))
    return best


def crop_object(pack, prim, K, W, H, poses, frame_info):
    """抠图：取关键帧彩色 + 深度 mask（AABB 投影区域）。"""
    import cv2
    score, i, (umin, vmin, umax, vmax) = frame_info
    col = cv2.imdecode(np.fromfile(str(pack / "keyframes" / f"{i:05d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    dep = cv2.imdecode(np.fromfile(str(pack / "keyframes_depth" / f"{i:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    if col is None or dep is None:
        return None
    # 深度有效 mask（区域内）
    m = ((dep > 0) & (dep < 6000)).astype(np.uint8) * 255
    # AABB 投影区域外置黑
    mask = np.zeros_like(m)
    mask[vmin:vmax, umin:umax] = m[vmin:vmax, umin:umax]
    # 裁剪
    crop = col[vmin:vmax, umin:umax].copy()
    crop_mask = mask[vmin:vmax, umin:umax]
    # 去背景（用 mask 之外变白）
    bg = np.full_like(crop, 255)
    crop = np.where(crop_mask[..., None] > 0, crop, bg)
    # 边缘留白（TripoSR 喜欢方形留白）
    h, w = crop.shape[:2]
    side = max(h, w) * 1.15
    canvas = np.full((int(side), int(side), 3), 255, np.uint8)
    oy = int((side - h) / 2); ox = int((side - w) / 2)
    canvas[oy:oy + h, ox:ox + w] = crop
    return canvas


def run_triposr(img_path: Path, out_obj: Path, triposr_dir: Path):
    """调用 TripoSR 生成单物体 mesh。"""
    import os
    py = sys.executable
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env.setdefault("HF_HOME", str(triposr_dir / "weights" / "hf_cache"))
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    cmd = [py, str(triposr_dir / "triposr_service.py"),
           "--image", str(img_path), "--out", str(out_obj), "--mc-resolution", "128"]
    r = subprocess.run(cmd, cwd=str(triposr_dir), capture_output=True, env=env)
    out = (r.stdout or b"").decode("utf-8", errors="replace")
    err = (r.stderr or b"").decode("utf-8", errors="replace")
    tail = (out + "\n" + err).strip()[-400:]
    print(f"[replace] TripoSR exit={r.returncode} {tail}", flush=True)
    return r.returncode == 0 and out_obj.exists()


def normalize_place(V, lo, hi):
    """把 TripoSR 输出归一化到 AABB 尺度并放置到 AABB 中心。"""
    lo = np.asarray(lo); hi = np.asarray(hi)
    vmin = V.min(axis=0); vmax = V.max(axis=0)
    size = hi - lo
    v_size = np.maximum(vmax - vmin, 1e-9)
    scale = size / v_size
    Vc = (V - (vmin + vmax) / 2.0) * scale + (lo + hi) / 2.0
    return Vc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--semantic", required=True)
    ap.add_argument("--triposr", default=str(ROOT / "tree" / "TripoSR"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-objects", type=int, default=3)
    args = ap.parse_args()
    import cv2

    pack = Path(args.pack).resolve()
    meta = json.loads((pack / "meta.json").read_text(encoding="utf-8"))
    K = [meta["fx"], meta["fy"], meta["cx"], meta["cy"]]
    W, H = int(meta.get("width", 640)), int(meta.get("height", 400))
    traj_p = pack / "traj_ba.json"
    if not traj_p.exists():
        traj_p = pack / "traj_raw.json"
    traj = json.loads(traj_p.read_text(encoding="utf-8"))
    poses = [np.asarray(p["T_wc"], dtype=np.float64) for p in traj]
    sem = json.loads(Path(args.semantic).read_text(encoding="utf-8"))
    prims = sem.get("furniture", [])[: args.max_objects]
    print(f"[replace] 包={pack.name} 关键帧={len(poses)} 家具={len(prims)}", flush=True)
    out_dir = (Path(args.out) if args.out else (pack / "semantic_replace")).resolve()
    out_dir.mkdir(exist_ok=True)
    triposr_dir = Path(args.triposr)

    # 房间真实 mesh
    room_mesh = pack / "mesh_ba.stl"
    if not room_mesh.exists():
        room_mesh = None
    from pointcloud_to_mesh import _write_stl
    all_verts, all_faces = [], []
    if room_mesh:
        from rt3d_postprocess import _read_stl_binary
        Vr, Fr = _read_stl_binary(str(room_mesh))
        if len(Vr) > 200000:
            # 房间 mesh 抽稀（保留结构）
            keep = np.random.default_rng(0).choice(len(Fr), 150000, replace=False)
            Fr = Fr[keep]
            used, inv = np.unique(Fr, return_inverse=True)
            Vr = Vr[used]
            Fr = inv.reshape(-1, 3)
        off = 0
        all_verts.append(Vr); all_faces.append(Fr + off)
        print(f"[replace] 房间 mesh: {len(Vr)} verts {len(Fr)} tris", flush=True)

    for k, prim in enumerate(prims):
        label = prim.get("label", "object")
        print(f"\n[replace] ({k+1}/{len(prims)}) {label} AABB size={np.round(prim['size'],2)}", flush=True)
        frame_info = find_best_frame(pack, prim, K, W, H, poses)
        if frame_info is None:
            print(f"  [skip] 没有可见帧", flush=True)
            continue
        print(f"  最佳帧: #{frame_info[1]} score={frame_info[0]:.2f}", flush=True)
        crop = crop_object(pack, prim, K, W, H, poses, frame_info)
        if crop is None:
            continue
        crop_path = (out_dir / f"crop_{k}_{label}.png").resolve()
        cv2.imencode(".png", crop)[1].tofile(str(crop_path))
        obj_path = (out_dir / f"gen_{k}_{label}.obj").resolve()
        ok = run_triposr(crop_path, obj_path, triposr_dir)
        if not ok:
            continue
        # 加载生成的 mesh
        import trimesh
        try:
            m = trimesh.load(str(obj_path), force="mesh")
            Vg = np.asarray(m.vertices).astype(np.float64)
            Fg = np.asarray(m.faces).astype(np.int64)
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] mesh 加载失败: {exc!r}", flush=True)
            continue
        Vg = normalize_place(Vg, prim["lo"], prim["hi"])
        off = sum(len(v) for v in all_verts)
        all_verts.append(Vg); all_faces.append(Fg + off)
        print(f"  生成: {len(Vg)} verts {len(Fg)} tris -> 放置到 AABB", flush=True)

    if not all_verts:
        print("[replace] 没有结果", flush=True)
        return 1
    V = np.vstack(all_verts)
    F = np.vstack(all_faces).astype(np.int64)
    _write_stl(out_dir / "mixed_scene.stl", V, F)
    print(f"\n[replace] 混合场景: {len(V)} verts {len(F)} tris -> {out_dir / 'mixed_scene.stl'}", flush=True)
    # 渲染
    from geom_fit import render_coarse_tris
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    render_coarse_tris(V @ D.T, F[::5], out_dir / "render_mixed.png", 1200, 30, 25)
    print(f"[replace] 渲染: {out_dir / 'render_mixed.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
