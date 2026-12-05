"""给实时重建的 mesh 上真实纹理色（顶点色投影）+ 渲染实体模型。

用法:
  python colorize_model.py --mesh <dir>/mesh_icp.ply --traj <dir>/traj_icp.json --out <dir>
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "temp" / "research_data" / "dataset_20261116_195550"

def read_ply(ply: Path):
    with open(ply, "rb") as f:
        hdr = bytearray()
        while True:
            line = f.readline(); hdr += line
            if line.strip() == b"end_header": break
        text = hdr.decode("ascii", "ignore")
        n_v = n_f = 0
        for line in text.splitlines():
            if line.startswith("element vertex"): n_v = int(line.split()[2])
            elif line.startswith("element face"): n_f = int(line.split()[2])
        vtx = np.frombuffer(f.read(n_v * 24), dtype="<f4").reshape(n_v, 6)
        fb = np.frombuffer(f.read(n_f * 16), dtype="<i4").reshape(n_f, 4)
    return vtx[:, :3].astype(np.float64), vtx[:, 3:6].astype(np.float64), fb[:, 1:4].astype(np.int64)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kf-step", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DS / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    W, H = int(itr["width"]), int(itr["height"])
    V, N, F = read_ply(Path(args.mesh))
    traj = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    print(f"[color] mesh {len(V)} verts / {len(F)} tris, traj {len(traj)} 帧", flush=True)

    n = len(V)
    acc = np.zeros((n, 3), dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    t0 = time.perf_counter()
    used = 0
    for fi in range(0, len(traj), args.kf_step):
        fr = traj[fi]
        T_c2w = np.asarray(fr["T_wc"], dtype=np.float64)
        R, t = T_c2w[:3, :3], T_c2w[:3, 3]
        pc = V @ R.T + t
        z = pc[:, 2]
        ok = z > 0.2
        if not ok.any():
            continue
        u = pc[:, 0] * fx / z + cx
        v = -pc[:, 1] * fy / z + cy
        inb = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inb.any():
            continue
        ui = np.clip(u[inb].astype(np.int32), 0, W - 1)
        vi = np.clip(v[inb].astype(np.int32), 0, H - 1)
        idx = int(fr["index"])
        try:
            depth = cv2.imdecode(np.fromfile(str(DS / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
            color = cv2.imdecode(np.fromfile(str(DS / "color" / f"{idx:05d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            continue
        if depth is None or color is None:
            continue
        d = depth[vi, ui].astype(np.float32)
        if d.max() > 20:
            d = d / 1000.0
        ok2 = d > 0.2
        if not ok2.any():
            continue
        sel = np.nonzero(inb)[0][ok2]
        zz = z[sel]
        vis = np.abs(zz - d[ok2]) < 0.12   # 深度一致性可见性检查（米）
        sel = sel[vis]
        if len(sel) == 0:
            continue
        ui2 = np.clip(u[sel].astype(np.int32), 0, W - 1)
        vi2 = np.clip(v[sel].astype(np.int32), 0, H - 1)
        rgb = color[vi2, ui2][:, ::-1].astype(np.float64) / 255.0  # BGR->RGB
        w = np.clip(1.0 - np.abs(zz[vis] - d[ok2][vis]) / 0.12, 0.0, 1.0) + 0.2
        np.add.at(acc, sel, rgb * w[:, None])
        np.add.at(wsum, sel, w)
        used += 1
    cov = int((wsum > 0).sum())
    print(f"[color] 关键帧 {used} 个，覆盖顶点 {cov}/{n} ({cov/max(n,1)*100:.1f}%) "
          f"({time.perf_counter()-t0:.1f}s)", flush=True)
    col = np.zeros((n, 3), dtype=np.float64)
    okv = wsum > 0
    col[okv] = acc[okv] / wsum[okv, None]
    # 未覆盖顶点用浅灰
    col[~okv] = [0.72, 0.74, 0.78]
    # 导出带顶点色的 ply（r,g,b 追加在 nx,ny,nz 之后）
    outp = Path(args.out) / "mesh_icp_color.ply"
    with open(outp, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(b"element vertex %d\n" % n)
        f.write(b"property float x\nproperty float y\nproperty float z\n"
                b"property float nx\nproperty float ny\nproperty float nz\n"
                b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(b"element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(F))
        vd = np.hstack([V, N, np.clip(col, 0, 1) * 255.0]).astype(np.float32)
        # rgb 用 uchar 存：单独构造
        vbuf = np.hstack([V, N]).astype(np.float32)
        f.write(vbuf.tobytes())
        cb = np.clip(col * 255.0, 0, 255).astype(np.uint8)
        f.write(cb.tobytes())
        fd = np.hstack([np.full((len(F), 1), 3, np.uint8), F.astype(np.int32)])
        f.write(fd.tobytes())
    print(f"[color] 写出 {outp}", flush=True)
    # npz 备用（渲染脚本可直接读）
    np.savez_compressed(Path(args.out) / "colors.npz", colors=col.astype(np.float32),
                        verts=V.astype(np.float32), faces=F.astype(np.int32), normals=N.astype(np.float32))
    print("[color] 完成", flush=True)

if __name__ == "__main__":
    main()
