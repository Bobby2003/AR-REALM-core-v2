"""RGB-D 对照输出：彩色全景 + 深度全景 -> 并排对比 / 半透明叠加 / 棋盘格对比。

用法: python panorama_rgbd_compare.py [--rgb x.jpg] [--depth y.png] [--out dir]
默认用最近一次 2D 与 3D 深度全景输出自动对比。
"""
from __future__ import annotations
import argparse, glob, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_bgr(p):
    import cv2
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def load_any(p):
    import cv2
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype == np.uint16:
        return img
    if len(img.shape) == 2:
        return img
    return img


def depth_to_vis(d, colormap=None):
    import cv2
    if d is None:
        return None
    if d.dtype == np.uint16:
        dm = d.astype(np.float32) / 1000.0
    else:
        dm = d.astype(np.float32)
    valid = dm > 0
    vis = np.zeros((*dm.shape, 3), np.uint8)
    if not valid.any():
        return vis
    dmax = float(dm[valid].max())
    dz = np.clip(dm / max(dmax, 1e-6) * 255, 0, 255).astype(np.uint8)
    cm = colormap if colormap is not None else cv2.COLORMAP_JET
    vis = cv2.applyColorMap(dz, cm)
    vis[~valid] = 0
    return vis


def make_compare(rgb, depth_vis, out_png, title=""):
    """并排 + 叠加 + 棋盘格。返回输出路径。"""
    import cv2
    h = min(rgb.shape[0], depth_vis.shape[0])
    w = min(rgb.shape[1], depth_vis.shape[1])
    rgb = cv2.resize(rgb, (w, h))
    depth_vis = cv2.resize(depth_vis, (w, h))
    # 1) 并排（左 RGB / 右深度）
    side = np.hstack([rgb, depth_vis])
    cv2.imencode(".png", side)[1].tofile(str(out_png.parent / (out_png.stem + "_sidebyside.png")))
    # 2) 半透明叠加
    blend = cv2.addWeighted(rgb, 0.55, depth_vis, 0.45, 0)
    cv2.imencode(".png", blend)[1].tofile(str(out_png.parent / (out_png.stem + "_blend.png")))
    # 3) 棋盘格（每 64px 交替 RGB/深度）
    tile = 64
    board = np.zeros_like(rgb)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if ((x // tile) + (y // tile)) % 2 == 0:
                board[y:y + tile, x:x + tile] = rgb[y:y + tile, x:x + tile]
            else:
                board[y:y + tile, x:x + tile] = depth_vis[y:y + tile, x:x + tile]
    cv2.imencode(".png", board)[1].tofile(str(out_png.parent / (out_png.stem + "_checker.png")))
    return dict(side=out_png.parent / (out_png.stem + "_sidebyside.png"),
                blend=out_png.parent / (out_png.stem + "_blend.png"),
                checker=out_png.parent / (out_png.stem + "_checker.png"))


def compare_dir(base_dir: Path, rgb_name: str, depth_name: str, tag: str):
    import cv2
    rgb = load_bgr(base_dir / rgb_name)
    d = load_any(base_dir / depth_name)
    if rgb is None or d is None:
        print(f"[cmp] {tag}: 缺文件 {base_dir}", flush=True)
        return None
    dvis = depth_to_vis(d)
    # 裁剪到共同有效区域（rgb 非黑 ∩ depth 非黑 的 bbox），避免边上空白
    rv = rgb.sum(axis=2) > 10
    dv = (bgr_check := (d > 0)).sum() if False else (d > 0)
    def bbox(mask):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return None
        return xs.min(), xs.max(), ys.min(), ys.max()
    br = bbox(rv); bd = bbox(dv)
    if br and bd:
        x0 = max(br[0], bd[0]); x1 = min(br[1], bd[1])
        y0 = max(br[2], bd[2]); y1 = min(br[3], bd[3])
        if x1 - x0 > 50 and y1 - y0 > 50:
            pad = 4
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1 = min(rgb.shape[1] - 1, x1 + pad); y1 = min(rgb.shape[0] - 1, y1 + pad)
            rgb = rgb[y0:y1 + 1, x0:x1 + 1].copy()
            dvis = dvis[y0:y1 + 1, x0:x1 + 1].copy()
            print(f"[cmp] {tag} 裁剪共同有效区: x {x0}..{x1} y {y0}..{y1} -> {rgb.shape[1]}x{rgb.shape[0]}", flush=True)
    out = base_dir / f"rgbd_compare_{tag}"
    res = make_compare(rgb, dvis, out)
    print(f"[cmp] {tag}: {rgb.shape[1]}x{rgb.shape[0]} -> {res['side'].name} / {res['blend'].name} / {res['checker'].name}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    outs = sorted(HERE.glob("output/depth_panorama_*"))
    outs3 = sorted(HERE.glob("output/depth_3d_*"))
    print(f"[cmp] 2D 深度全景目录 {len(outs)} 个, 3D {len(outs3)} 个", flush=True)
    if outs:
        compare_dir(outs[-1], "rgb_panorama.jpg", "depth_panorama.png", "2d")
    if outs3:
        compare_dir(outs3[-1], "rgb_sphere.jpg", "depth_sphere.png", "3d")
    print("[cmp] 完成", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
