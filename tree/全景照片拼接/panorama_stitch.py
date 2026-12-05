"""全景照片拼接（图片拼接）：SIFT/ORB 特征 + RANSAC 单应 + 多图全景拼接 + 融合。

用法:
  python panorama_stitch.py --dir <图片目录>          # 目录下全部图片（按文件名排序）
  python panorama_stitch.py --images a.jpg b.jpg c.jpg
  python panorama_stitch.py --dir <目录> --method opencv   # 用 OpenCV Stitcher（自动）
输出: output/panorama_<ts>/ panorama.jpg + 每步中间结果
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE / "output"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_images(paths):
    import cv2
    imgs = []
    names = []
    for p in paths:
        p = Path(p)
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[skip] 无法读取: {p}", flush=True)
            continue
        imgs.append(img)
        names.append(p.name)
    return imgs, names


def stitch_opencv(imgs):
    import cv2
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, pano = stitcher.stitch(imgs)
    ok = status == cv2.Stitcher_OK
    print(f"[stitch] OpenCV Stitcher status={status} ok={ok}", flush=True)
    if not ok:
        print("  status 1=需要更多图片 2=特征匹配失败 3=单应估计失败", flush=True)
    return pano if ok else None


def detect_features(img, method="sift"):
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=4000)
    else:
        det = cv2.ORB_create(nfeatures=4000)
    kp, des = det.detectAndCompute(gray, None)
    return kp, des


def match_pair(kp1, des1, kp2, des2, ratio=0.72):
    import cv2
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < ratio * n.distance]
    if len(good) < 20:
        return None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 4.0)
    if H is None:
        return None
    inl = int(mask.sum()) if mask is not None else 0
    return dict(H=H, inliers=inl, ratio=inl / max(len(good), 1), n_good=len(good))


def stitch_manual(imgs, method="sift"):
    """顺序对齐：img[i] -> img[i+1] 的 H，累乘得到每张图到最后一帧的变换，再统一投影。"""
    import cv2
    n = len(imgs)
    if n < 2:
        return None
    feats = [detect_features(im, method) for im in imgs]
    # 累积变换：T_i = H_{i,i+1} * ... * H_{n-2,n-1}
    T = [None] * n
    T[n - 1] = np.eye(3)
    for i in range(n - 1, 0, -1):
        m = match_pair(feats[i][0], feats[i][1], feats[i - 1][0], feats[i - 1][1])
        if m is None:
            print(f"[manual] 图 {i}->{i-1} 匹配失败", flush=True)
            return None
        # H: img[i] -> img[i-1]
        T[i - 1] = m["H"] @ T[i]
        print(f"[manual] 图 {i}->{i-1}: inliers={m['inliers']}/{m['n_good']}", flush=True)
    # 计算全景画布
    corners = []
    for i in range(n):
        h, w = imgs[i].shape[:2]
        pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        M = T[i]
        p = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
        corners.append(p)
    allp = np.vstack(corners)
    xmin, ymin = np.floor(allp.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(allp.max(axis=0)).astype(int)
    W, H = xmax - xmin, ymax - ymin
    print(f"[manual] 全景画布 {W}x{H}", flush=True)
    if W <= 0 or H <= 0 or W * H > 100_000_000:
        print("[manual] 画布过大", flush=True)
        return None
    offset = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    acc = np.zeros((H, W, 3), dtype=np.float64)
    wacc = np.zeros((H, W, 1), dtype=np.float64)
    for i in range(n):
        M = offset @ T[i]
        warped = cv2.warpPerspective(imgs[i], M, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones(imgs[i].shape[:2], np.uint8) * 255, M, (W, H), flags=cv2.INTER_NEAREST)
        m3 = (mask / 255.0)[..., None]
        acc += warped.astype(np.float64) * m3
        wacc += m3
    pano = (acc / np.maximum(wacc, 1e-6)).clip(0, 255).astype(np.uint8)
    return pano


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="图片目录")
    ap.add_argument("--images", nargs="*", default=None, help="图片列表")
    ap.add_argument("--method", default="sift", choices=("sift", "orb", "opencv"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2

    if args.images:
        paths = [Path(p) for p in args.images]
    elif args.dir:
        d = Path(args.dir)
        paths = sorted([p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS])
    else:
        # 默认 input/ 目录
        d = HERE / "input"
        paths = sorted([p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS]) if d.exists() else []
    if len(paths) < 2:
        print(f"[panorama] 需要至少 2 张图片（当前 {len(paths)}）。放图片到 {HERE / 'input'} 或用 --dir", flush=True)
        return 1
    print(f"[panorama] {len(paths)} 张图片, method={args.method}", flush=True)
    imgs, names = load_images(paths)
    if len(imgs) < 2:
        print("[panorama] 有效图片不足", flush=True)
        return 1
    out_dir = Path(args.out) if args.out else (OUT_ROOT / ("panorama_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.method == "opencv":
        pano = stitch_opencv(imgs)
    else:
        pano = stitch_manual(imgs, args.method)
        if pano is None:
            print("[panorama] 手动拼接失败，尝试 OpenCV Stitcher", flush=True)
            pano = stitch_opencv(imgs)
    dt = time.perf_counter() - t0
    if pano is None:
        print(f"[panorama] 拼接失败（{dt:.1f}s）", flush=True)
        return 2
    out_p = out_dir / "panorama.jpg"
    cv2.imencode(".jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out_p))
    print(f"[panorama] 完成: {pano.shape[1]}x{pano.shape[0]} -> {out_p}（{dt:.1f}s）", flush=True)
    # 保存缩略图供预览
    small = pano
    if max(pano.shape[:2]) > 2400:
        s = 2400 / max(pano.shape[:2])
        small = cv2.resize(pano, None, fx=s, fy=s)
    cv2.imencode(".jpg", small)[1].tofile(str(out_dir / "panorama_preview.jpg"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
