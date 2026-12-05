"""阶段二：云端精细重建（输入上传包：关键帧目录 + 轨迹 JSON -> 1cm 高分辨率 TSDF -> 精细 mesh）。

上传包结构（scan_loopba 输出可直接用）：
  keyframes/00000.jpg... + traj_raw.json（或 traj_ba.json）
用法: python cloud_refine.py --pack output/scan_loopba_xxx [--voxel 0.01]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import cv2
    import torch
    from torch.utils.cpp_extension import load

    pack = Path(args.pack)
    kf_dir = pack / "keyframes"
    traj_file = pack / "traj_ba.json"
    if not traj_file.exists():
        traj_file = pack / "traj_raw.json"
    if not kf_dir.exists() or not traj_file.exists():
        print(f"[cloud] 上传包不完整（需要 keyframes/ + traj_*.json）: {pack}", flush=True)
        return 1
    traj = json.loads(traj_file.read_text(encoding="utf-8"))
    poses = [np.asarray(p["T_wc"], dtype=np.float64) for p in traj]
    print(f"[cloud] 上传包: {len(poses)} 关键帧, voxel={args.voxel}", flush=True)

    # 关键帧深度：从彩色帧无法恢复深度 -> 需要 depth 目录（上传包应包含 depth/*.png）
    # 兼容：若 pack 有 depth/ 则用 depth，否则用 kf 图像不可行 -> 提示
    dep_dir = pack / "keyframes_depth"
    if not dep_dir.exists():
        print("[cloud] 需要 keyframes_depth/ 目录（深度帧）—— 请用 rt3d_scan_loopa 输出（含深度）", flush=True)
        return 1
    deps = sorted(dep_dir.glob("*.png"))
    print(f"[cloud] 深度帧: {len(deps)}", flush=True)

    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    ext = load(name="rt3d_tsdf", sources=[str(csrc / "tsdf_kernels.cu")], extra_cuda_cflags=["-O3", "--use_fast_math"])
    mc_ext = load(name="rt3d_mc", sources=[str(csrc / "mc_kernel.cu")], extra_cuda_cflags=["-O3", "--use_fast_math"])
    # 内参：从 pack 的 meta.json 读（扫描时保存）或默认 640x400
    meta_p = pack / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        fx, fy, cx, cy = meta["fx"], meta["fy"], meta["cx"], meta["cy"]
        W, H = int(meta.get("width", 640)), int(meta.get("height", 400))
    else:
        fx, fy, cx, cy = 304.95, 305.06, 323.66, 200.79
        W, H = 640, 400
    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    n_use = min(len(deps), len(poses))
    t0 = time.perf_counter()
    for i in range(n_use):
        d = cv2.imdecode(np.fromfile(str(deps[i]), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20.0:
            d /= 1000.0
        dep_gpu = torch.from_numpy(d).cuda()
        T_w2c = np.linalg.inv(poses[i]).astype(np.float32)
        ext.integrate(dep_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                      [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
    torch.cuda.synchronize()
    print(f"[cloud] 精融合 {n_use} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    all_blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                all_blocks, bxb, byb, bzb, bs, 8_000_000)
    tris = int(out[3].item())
    V = out[0][:tris * 3].cpu().numpy()
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vd = uniq.astype(np.float64) / 10000.0
    Fd = inv.reshape(-1, 3).astype(np.int64)
    out_dir = Path(args.out) if args.out else (pack / "cloud_fine")
    out_dir.mkdir(parents=True, exist_ok=True)
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / "fine.stl", Vd, Fd)
    _write_ply(out_dir / "fine.ply", Vd, np.zeros_like(Vd), Fd)
    from rt3d_verify import render_mesh
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    render_mesh(Vd @ D.T, Fd[::12], out_dir / "render_fine.png", 1200, 30, 25)
    print(f"[cloud] 精模: verts={len(Vd)} tris={len(Fd)} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
