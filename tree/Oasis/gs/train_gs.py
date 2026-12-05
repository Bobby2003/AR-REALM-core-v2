"""gsplat 3D Gaussian Splatting 训练（固定高斯数量，优化外观；位姿来自 COLMAP 转换）。

输入：temp/research_data/gs_train/（images/ + sparse/0/）
输出：gs_train/out/gaussians.ply（3DGS PLY）+ renders/*.png（验证渲染）

用法：
  python train_gs.py --data temp/research_data/gs_train --iters 3000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _quat_to_R(q):
    """(N,4) wxyz -> (N,3,3) 旋转矩阵。"""
    import torch
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.zeros((q.shape[0], 3, 3), device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _load_colmap(d: Path):
    sp = d / "sparse" / "0"
    cam = None
    for line in (sp / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        cam = dict(w=int(parts[2]), h=int(parts[3]), fx=float(parts[4]),
                   fy=float(parts[5]), cx=float(parts[6]), cy=float(parts[7]))
        break
    poses = {}
    lines = [l for l in (sp / "images.txt").read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        img_id = int(parts[0])
        q = np.array([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
        t = np.array([float(parts[5]), float(parts[6]), float(parts[7])])
        name = parts[9]
        # quat (w,x,y,z) -> R
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        poses[img_id] = dict(name=name, R=R, t=t)
        i += 1
    return cam, poses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "temp" / "research_data" / "gs_train"))
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.0025)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--depth", type=float, default=0.0, help="深度损失权重（0 关闭；建议 0.03）")
    ap.add_argument("--normal", type=float, default=0.0, help="法线约束权重（0 关闭）")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    import gsplat
    from gsplat import rasterization

    dev = "cuda"
    data = Path(args.data)
    out = Path(args.out) if args.out else (data / "out")
    out.mkdir(parents=True, exist_ok=True)
    cam, poses = _load_colmap(data)
    print(f"[gs] cam={cam} frames={len(poses)}", flush=True)

    import cv2
    import open3d as o3d

    # 初始化高斯
    sp = data / "sparse" / "0"
    if (sp / "points3D.ply").exists():
        pcd = o3d.io.read_point_cloud(str(sp / "points3D.ply"))
        pts = np.asarray(pcd.points, dtype=np.float32)
        cols = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else np.full((len(pts), 3), 0.5)
    elif (sp / "points3D.txt").exists():
        pts_l, cols_l = [], []
        for line in (sp / "points3D.txt").read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            q = line.split()
            pts_l.append([float(q[1]), float(q[2]), float(q[3])])
            cols_l.append([int(q[4]) / 255.0, int(q[5]) / 255.0, int(q[6]) / 255.0])
        pts = np.asarray(pts_l, dtype=np.float32)
        cols = np.asarray(cols_l, dtype=np.float32)
    else:
        raise FileNotFoundError("no points3D.ply / points3D.txt")
    if len(pts) == 0:
        raise RuntimeError("empty init points")
    # 法线（从点云估计；法线约束用）
    normals_np = np.zeros((len(pts), 3), dtype=np.float32)
    try:
        tmp = o3d.geometry.PointCloud()
        tmp.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
        tmp.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=16))
        normals_np = np.asarray(tmp.normals, dtype=np.float32)
        if np.isnan(normals_np).any():
            normals_np = np.nan_to_num(normals_np)
    except Exception:
        pass
    N = len(pts)
    print(f"[gs] init points: {N}", flush=True)
    if N > 1500000:
        idx = np.random.choice(N, 1500000, replace=False)
        pts, cols = pts[idx], cols[idx]
        normals_np = normals_np[idx]
        N = len(pts)
        print(f"[gs] subsampled -> {N}", flush=True)
    means = torch.tensor(pts, device=dev, requires_grad=True)
    quats = torch.tensor(np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (N, 1)),
                         device=dev, requires_grad=True)
    # 尺度：按点数密度给初始 0.01m
    scales = torch.full((N, 3), 0.02, device=dev, requires_grad=True)
    opac = torch.full((N,), 2.0, device=dev, requires_grad=True)  # sigmoid(2)≈0.88
    # SH 系数（degree 0 RGB）
    K = (args.sh_degree + 1) ** 2
    sh = torch.zeros((N, K, 3), device=dev)
    C0 = 0.28209479177387814
    sh[:, 0, :] = torch.tensor((cols - 0.5) / C0, device=dev)
    sh = sh.detach().requires_grad_(True)

    W, H = cam["w"], cam["h"]
    Ks = torch.tensor([[cam["fx"], 0, cam["cx"]],
                       [0, cam["fy"], cam["cy"]],
                       [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    names = sorted(poses.keys())
    imgs = []
    viewmats = []
    for i in names:
        p = poses[i]
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = p["R"]
        T[:3, 3] = p["t"]
        viewmats.append(torch.tensor(T, device=dev))
        img = cv2.imdecode(np.fromfile(str(data / "images" / p["name"]), dtype=np.uint8),
                           cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgs.append(torch.tensor(img.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous().to(dev))
    viewmats = torch.stack(viewmats)
    # 深度 targets（深度监督）与法线（法线约束）
    deps = []
    for _img_id in names:
        nm = poses[_img_id]["name"]
        dp = data / "depth" / nm.replace(".jpg", ".png")
        if args.depth > 0 and dp.exists():
            dd = cv2.imdecode(np.fromfile(str(dp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            dd = dd.astype(np.float32) / 1000.0
            deps.append(torch.tensor(dd, device=dev))
        else:
            deps.append(None)
    normals_t = torch.tensor(np.ascontiguousarray(normals_np), device=dev)
    pose_opt = use_pose_opt = True
    viewmats_param = torch.nn.Parameter(viewmats.clone()) if pose_opt else viewmats
    params = [means, quats, scales, opac, sh]
    optim = torch.optim.Adam([
        {"params": [means], "lr": 0.001},
        {"params": [quats], "lr": 0.001},
        {"params": [scales], "lr": 0.005},
        {"params": [opac], "lr": 0.1},
        {"params": [sh], "lr": args.lr},
    ])
    print(f"[gs] loaded {len(imgs)} images ({W}x{H})", flush=True)

    def render_one(idx):
        mode = "RGB+ED" if args.depth > 0 else "RGB"
        out = rasterization(
            means, quats, scales, torch.sigmoid(opac), sh,
            viewmats_param[idx:idx + 1], Ks, W, H, sh_degree=args.sh_degree,
            near_plane=0.05, far_plane=50.0, render_mode=mode)[0][0]
        if mode == "RGB+ED":
            rgb = out[..., :3].permute(2, 0, 1)
            dep = out[..., 3]
            return rgb, dep
        return (out.permute(2, 0, 1) if out.ndim == 3 and out.shape[-1] == 3 else out), None

    # 训练（固定高斯数量）
    t0 = __import__("time").time()
    for it in range(1, args.iters + 1):
        idx = int(torch.randint(0, len(imgs), (1,)).item())
        rgb, dep_pred = render_one(idx)
        gt = imgs[idx]
        # 数值防护：RGB/深度渲染可能出现 NaN/Inf（ED 通道后期异常）
        rgb = torch.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
        if dep_pred is not None:
            dep_pred = torch.nan_to_num(dep_pred, nan=0.0, posinf=10.0, neginf=0.0)
        loss = F.l1_loss(rgb, gt)
        # 深度监督（白墙/低纹理区域几何约束）
        if args.depth > 0 and deps[idx] is not None and dep_pred is not None:
            d_gt = deps[idx].clamp(0.1, 5.0)
            # 深度边缘掩码（跳过深度梯度大的像素，避免"拉丝"）
            dx = torch.abs(d_gt[:, 1:] - d_gt[:, :-1])
            dy = torch.abs(d_gt[1:, :] - d_gt[:-1, :])
            edge = torch.zeros_like(d_gt, dtype=torch.bool)
            edge[:, 1:] |= dx > 0.05
            edge[1:, :] |= dy > 0.05
            edge[:, :-1] |= dx > 0.05
            edge[:-1, :] |= dy > 0.05
            valid = (d_gt > 0.1) & (~edge)
            pred = torch.clamp(dep_pred, 0.0, 10.0)
            if not torch.isfinite(pred).all():
                pred = torch.nan_to_num(pred, nan=0.0)
            if valid.any() and pred.sum() > 0:
                # 截断 L1（Huber，限制大误差梯度，进一步抑制拉丝）
                diff = torch.clamp(torch.abs(pred[valid] - d_gt[valid]), max=0.2)
                loss = loss + args.depth * diff.mean()
        # 法线约束（高斯扁平化：局部 z 轴对齐法线）
        if args.normal > 0 and len(normals_t) == len(means):
            qn = quats / torch.clamp(quats.norm(dim=1, keepdim=True), min=1e-8)
            R = _quat_to_R(qn)
            n = normals_t / torch.clamp(normals_t.norm(dim=1, keepdim=True), min=1e-6)
            rz = R[:, :, 2]
            cos = torch.abs((n * rz).sum(dim=1))
            loss = loss + args.normal * (1.0 - cos).mean()
        if not torch.isfinite(loss):
            if it <= 20 or it % 1000 == 0:
                print(f"[gs] it={it} loss 非有限，跳过该迭代", flush=True)
            continue
        optim.zero_grad()
        loss.backward()
        # 学习率指数衰减（后期稳定）
        if it > int(args.iters * 0.7):
            for g in optim.param_groups:
                g["lr"] *= (0.999 ** 1.0)
        optim.step()
        with torch.no_grad():
            means.data.clamp_(-50.0, 50.0)
            scales.data.clamp_(1e-4, 0.1)
            opac.data.clamp_(-10.0, 10.0)
            sh.data.clamp_(-2.0, 2.0)
            if it <= 5 or it % 2000 == 0:
                dp = float("nan") if dep_pred is None else dep_pred.mean().item()
                print(f"[diag] it={it} rgb=[{rgb.min().item():.3f},{rgb.max().item():.3f}] "
                      f"dep_mean={dp:.3f} loss={loss.item():.4f}", flush=True)
            if it % 200 == 0 or it == 1:
                print(f"[gs] iter {it}/{args.iters} loss={loss.item():.4f} "
                      f"({(__import__('time').time()-t0):.0f}s)", flush=True)
        if it % args.save_every == 0:
            _save_ply_and_render(out, means, quats, scales, opac, sh, viewmats_param, Ks, W, H, imgs,
                                 args.sh_degree, tag=f"it{it}")
    _save_ply_and_render(out, means, quats, scales, opac, sh, viewmats_param, Ks, W, H, imgs,
                         args.sh_degree, tag="final")
    print(f"[gs] done -> {out}", flush=True)
    return 0


def _save_ply_and_render(out, means, quats, scales, opac, sh, viewmats, Ks, W, H, imgs,
                         sh_degree, tag):
    import torch
    import open3d as o3d
    from gsplat import rasterization

    rdir = out / "renders"
    rdir.mkdir(exist_ok=True)
    try:
        from gsplat.exporter import export_splats
        export_splats(means=means.detach(), scales=scales.detach(),
                      quats=quats.detach(), opacities=torch.sigmoid(opac.detach()),
                      sh0=sh.detach()[:, 0, :][:, None, :],
                      shN=sh.detach()[:, 1:, :] if sh.shape[1] > 1 else None,
                      format="ply", save_to=str(out / "gaussians.ply"))
        print(f"[gs] saved {out / 'gaussians.ply'}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[gs] export failed: {exc!r}", flush=True)
    with torch.no_grad():
        vms = viewmats[::max(1, len(viewmats) // 4)]
        KsN = Ks.repeat(vms.shape[0], 1, 1)
        rgb = rasterization(means, quats, scales, torch.sigmoid(opac), sh,
                            vms, KsN, W, H,
                            sh_degree=sh_degree, near_plane=0.05, far_plane=50.0)[0]
    import cv2
    for k in range(min(4, len(rgb))):
        img = (rgb[k].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        img = img[..., :3]
        cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(rdir / f"{tag}_{k}.jpg"))
    print(f"[gs] rendered {min(4, len(rgb))} views -> {rdir}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
