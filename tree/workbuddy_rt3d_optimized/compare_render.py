"""对比渲染：同一视角/参数下渲染两个模型，输出左右拼接对比图。
用法: python compare_render.py --a <npz1> --b <npz2> --out <png> [--view front] [--size 900]
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render_model import look_at, rasterize   # noqa: E402


def render(npz_path, view="front", size=900, two_sided=True):
    z = np.load(npz_path)
    V = z["verts"].astype(np.float64); N = z["normals"].astype(np.float64)
    F = z["faces"].astype(np.int64); C = z["colors"].astype(np.float64)
    Vd = V * np.array([1, -1, -1]); Nd = N * np.array([1, -1, -1])
    center = (Vd.min(0) + Vd.max(0)) / 2
    r = float(np.ptp(Vd, axis=0).max())
    views = {
        "iso":   center + r * np.array([0.9, 0.7, 1.3]),
        "front": center + r * np.array([0.0, 0.10, 1.9]),
        "top":   center + r * np.array([0.0, 1.9, 0.02]),
        "side":  center + r * np.array([1.9, 0.10, 0.0]),
    }
    eye = views[view]
    R, t = look_at(eye, center)
    img = rasterize(Vd, Nd, F, R, t, size, np.array([0.5, 0.8, 0.6]), eye, 1,
                    vcol=C, two_sided=two_sided)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="front")
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    args = ap.parse_args()
    ia = render(args.a, args.view, args.size)
    ib = render(args.b, args.view, args.size)
    gap = 12
    canvas = np.full((ia.shape[0], ia.shape[1] * 2 + gap, 3), 235, np.uint8)
    canvas[:, :ia.shape[1]] = ia
    canvas[:, ia.shape[1] + gap:] = ib
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(args.out)
    print(f"[compare] {args.out}", flush=True)


if __name__ == "__main__":
    main()
