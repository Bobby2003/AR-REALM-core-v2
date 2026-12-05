"""深度图拼接（RGB-D 全景）：用彩色帧的 SIFT/RANSAC 单应链，把对应深度图拼成深度全景。

用法:
  python panorama_depth.py --dir <彩色+深度目录>   # 目录含 color/ depth/
  python panorama_depth.py --color-dir <c> --depth-dir <d> --step 15 --n 20
输出: output/depth_panorama_<ts>/ depth_panorama.png（16bit）+ depth_vis.png（伪彩）+ rgb 全景
"""
from __future__ import annotations
import argparse, sys, time, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from panorama_stitch import detect_features, match_pair, IMG_EXTS


def load_color(p):
    import cv2
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def load_depth(p):
    import cv2
    d = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if d is None:
        return None
    d = d.astype(np.float32)
    if d.max() > 20:
        d /= 1000.0
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--color-dir", default=None)
    ap.add_argument("--depth-dir", default=None)
    ap.add_argument("--step", type=int, default=15, help="抽帧间隔")
    ap.add_argument("--n", type=int, default=20, help="图片数量")
    ap.add_argument("--method", default="sift", choices=("sift", "orb"))
    args = ap.parse_args()
    import cv2

    color_dir = Path(args.color_dir) if args.color_dir else None
    depth_dir = Path(args.depth_dir) if args.depth_dir else None
    # 默认数据集目录
    if color_dir is None:
        ds = HERE.parents[1] / "temp" / "research_data" / "dataset_20261116_195550"
        color_dir = ds / "color"
        depth_dir = ds / "depth"
    else:
        if depth_dir is None:
            depth_dir = color_dir.parent / "depth"
    colors = sorted([p for p in color_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    depths = sorted([p for p in depth_dir.iterdir() if p.suffix.lower() in IMG_EXTS]) if depth_dir.exists() else []
    if len(colors) < 2 or len(depths) < 2:
        print(f"[depth-pano] 需要彩色+深度目录（{color_dir} / {depth_dir}）", flush=True)
        return 1
    n_pairs = min(len(colors), len(depths), max(2, args.n))
    idxs = [min(i * args.step, len(colors) - 1) for i in range(n_pairs)]
    idxs = sorted(set(idxs))
    print(f"[depth-pano] {len(idxs)} 帧（step={args.step}）color={color_dir.name} depth={depth_dir.name}", flush=True)
    imgs = [load_color(colors[i]) for i in idxs]
    deps = [load_depth(depths[i]) for i in idxs]
    valid = [i for i in range(len(imgs)) if imgs[i] is not None and deps[i] is not None]
    imgs = [imgs[i] for i in valid]; deps = [deps[i] for i in valid]
    if len(imgs) < 2:
        print("[depth-pano] 有效帧不足", flush=True)
        return 1

    # 1) 彩色帧两两匹配 -> 累积 H（同 panorama_stitch）
    t0 = time.perf_counter()
    feats = [detect_features(im, args.method) for im in imgs]
    n = len(imgs)
    T = [None] * n
    T[n - 1] = np.eye(3)
    ok_pairs = 0
    for i in range(n - 1, 0, -1):
        m = match_pair(feats[i][0], feats[i][1], feats[i - 1][0], feats[i - 1][1])
        if m is None:
            print(f"[depth-pano] 图 {i}->{i-1} 匹配失败", flush=True)
            return 1
        T[i - 1] = m["H"] @ T[i]
        ok_pairs += 1
    print(f"[depth-pano] {ok_pairs} 对匹配完成 ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2) 全景画布
    corners = []
    for i in range(n):
        h, w = imgs[i].shape[:2]
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(pts, T[i]).reshape(-1, 2))
    allp = np.vstack(corners)
    xmin, ymin = np.floor(allp.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(allp.max(axis=0)).astype(int)
    W, H = xmax - xmin, ymax - ymin
    print(f"[depth-pano] 画布 {W}x{H}", flush=True)
    if W * H > 80_000_000:
        print("[depth-pano] 画布过大（大视差场景建议用位姿 3D 拼接）", flush=True)
        return 2
    offset = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)

    # 3) 彩色 + 深度 分别 warp 融合
    acc_c = np.zeros((H, W, 3), np.float64)
    w_c = np.zeros((H, W, 1), np.float64)
    depth_acc = np.zeros((H, W), np.float64)
    depth_w = np.zeros((H, W), np.float64)
    depth_min = np.full((H, W), np.inf, np.float64)
    for i in range(n):
        M = offset @ T[i]
        warped_c = cv2.warpPerspective(imgs[i], M, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones(imgs[i].shape[:2], np.uint8) * 255, M, (W, H),
                                   flags=cv2.INTER_NEAREST).astype(np.float64) / 255.0
        acc_c += warped_c.astype(np.float64) * mask[..., None]
        w_c += mask[..., None]
        warped_d = cv2.warpPerspective(deps[i], M, (W, H), flags=cv2.INTER_LINEAR)
        valid_d = (warped_d > 0.05).astype(np.float64) * mask
        depth_acc += warped_d.astype(np.float64) * valid_d
        depth_w += valid_d
        # 取最近深度（多帧重叠时避免远处穿透）
        take = (valid_d > 0) & (warped_d < depth_min)
        depth_min[take] = warped_d[take]
    pano_rgb = (acc_c / np.maximum(w_c, 1e-6)).clip(0, 255).astype(np.uint8)
    pano_depth_mean = np.where(depth_w > 0, depth_acc / np.maximum(depth_w, 1e-6), 0).astype(np.float32)
    pano_depth_near = np.where(np.isfinite(depth_min), depth_min, 0).astype(np.float32)

    out_dir = HERE / "output" / ("depth_panorama_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    # 深度 16bit（米 * 1000）
    d16 = np.clip(pano_depth_near * 1000.0, 0, 65535).astype(np.uint16)
    cv2.imencode(".png", d16)[1].tofile(str(out_dir / "depth_panorama.png"))
    # 伪彩
    dmax = float(np.nanmax(pano_depth_near)) if np.isfinite(pano_depth_near).any() else 1.0
    dz = np.clip(pano_depth_near / max(dmax, 1e-6) * 255, 0, 255).astype(np.uint8)
    vis = cv2.applyColorMap(dz, cv2.COLORMAP_JET)
    vis[pano_depth_near <= 0] = 0
    cv2.imencode(".png", vis)[1].tofile(str(out_dir / "depth_vis.png"))
    # RGB 全景 + 伪彩缩略
    cv2.imencode(".jpg", pano_rgb, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out_dir / "rgb_panorama.jpg"))
    small = cv2.resize(vis, None, fx=min(1.0, 2000 / max(vis.shape[:2])), fy=min(1.0, 2000 / max(vis.shape[:2])))
    cv2.imencode(".jpg", small)[1].tofile(str(out_dir / "depth_preview.jpg"))
    stats = dict(frames=len(imgs), width=int(W), height=int(H),
                 depth_min=float(pano_depth_near[pano_depth_near > 0].min()) if (pano_depth_near > 0).any() else 0,
                 depth_max=float(pano_depth_near.max()),
                 valid_ratio=float((pano_depth_near > 0).mean()))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[depth-pano] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
