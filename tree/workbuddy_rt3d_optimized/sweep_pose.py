"""对比不同位姿平滑参数：位姿噪声 + 表面锐度（分层指标）+ 三角数。"""
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]          # 项目根（HERE=workbuddy_rt3d_optimized -> tree -> 项目根）
PY = r"C:/Users/Bobby2003/anaconda3/envs/graduation-cu124-o3d/python.exe"
DS = ROOT / "temp" / "research_data" / "dataset_20261116_195550"

CONFIGS = [
    ("A_无平滑",        ["--no-smooth"]),
    ("B_平0.35_转0.6",  ["--smooth-alpha", "0.35", "--rot-alpha", "0.6", "--max-rot-deg", "2.0",
                        "--stab-alpha", "0.25", "--stab-rot-alpha", "0.5"]),
    ("C_平0.5_转0.85",  ["--smooth-alpha", "0.5", "--rot-alpha", "0.85", "--max-rot-deg", "2.5",
                        "--stab-alpha", "0.4", "--stab-rot-alpha", "0.7"]),
    ("D_平0.6_转1.0",   ["--smooth-alpha", "0.6", "--rot-alpha", "1.0", "--max-rot-deg", "3.0",
                        "--stab-alpha", "0.5", "--stab-rot-alpha", "0.8"]),
]
# 校准目标：hq_quality 离线优化轨迹的真实运动量级（帧间位移 0.82cm / 旋转 0.86 度）
TARGET_TRANS_CM, TARGET_ROT_DEG = 0.82, 0.86


def pose_noise(traj_file):
    tr = json.loads(Path(traj_file).read_text(encoding="utf-8"))
    T = np.stack([np.asarray(p["T_wc"]) for p in tr])
    pos = T[:, :3, 3]
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    ang = []
    for i in range(len(T) - 1):
        R = T[i][:3, :3].T @ T[i + 1][:3, :3]
        ang.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    ang = np.array(ang)
    return float(np.median(d)) * 100, float(np.median(ang)), float(np.percentile(ang, 90))


def surface_sharpness(mesh_ply):
    """表面锐度：每个 4cm 竖柱内 y 分布的"厚度"。层数越多越厚。"""
    import sys as _s
    _s.path.insert(0, str(HERE))
    from render_model import read_ply_binary
    V, N, F = read_ply_binary(Path(mesh_ply))
    wall = V[V[:, 1] > 0.2]
    if len(wall) < 1000:
        return 0, 0, 0
    key = np.floor(wall[:, [0, 2]] / 0.04).astype(np.int64)
    order = np.lexsort((wall[:, 1], key[:, 1], key[:, 0]))
    ks = key[order]
    ys = wall[order, 1]
    # 同一 key 的分组边界
    bnd = np.ones(len(ks), bool)
    bnd[1:] = (ks[1:] != ks[:-1]).any(1)
    starts = np.nonzero(bnd)[0]
    ends = np.append(starts[1:], len(ks))
    widths = []
    for s, e in zip(starts, ends):
        if e - s < 50:
            continue
        widths.append(ys[e - 1] - ys[s])
    if not widths:
        return 0, 0, 0
    w = np.array(widths)
    return len(w), float(np.median(w)) * 100, float(np.percentile(w, 90)) * 100


def main():
    import cv2
    meta = json.loads((DS / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((DS / "frames.json").read_text(encoding="utf-8"))

    print(f"{'配置':<18}{'位移':>8}{'旋转':>8}{'旋转p90':>9}{'竖柱厚中位':>11}{'p90':>8}{'三角':>10}  偏差")
    for name, args in CONFIGS:
        cmd = [PY, "-u", "ds_icp_recon.py", "--frames", "731", "--step", "2"] + args
        env = {"PATH": "/c/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.43.34808/bin/Hostx64/x64:"
                          + __import__("os").environ.get("PATH", ""),
               "TORCH_EXTENSIONS_DIR": str(HERE / "output" / "jit_cache3"),
               "TORCH_CUDA_ARCH_LIST": "8.9", "RT3D_JIT": "1"}
        import os
        e = dict(os.environ); e.update(env); e.pop("CODEBUDDY_SESSION_ID", None); e.pop("CLAUDE_SESSION_ID", None)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=str(HERE), env=e, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"{name:<18} 运行失败: {r.stderr[-300:]}")
            continue
        dirs = sorted((HERE / "output").glob("icp_recon_*"), key=lambda p: p.stat().st_mtime)
        d = dirs[-1]
        dt, at, ap = pose_noise(d / "traj_icp.json")
        ncell, med, p90 = surface_sharpness(d / "mesh_icp.ply")
        st = json.loads((d / "stats.json").read_text(encoding="utf-8"))
        # 偏差：与真实运动量级的比
        dev_t = dt / TARGET_TRANS_CM
        dev_r = at / TARGET_ROT_DEG
        print(f"{name:<18}{dt:>7.2f}c{at:>7.3f}d{ap:>8.3f}d{med:>10.1f}c{p90:>7.1f}c{st['tris']:>10}"
              f"   位移x{dev_t:.2f} 旋转x{dev_r:.2f}")


if __name__ == "__main__":
    main()
