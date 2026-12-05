"""用 pycolmap 从图像重算精确位姿（COLMAP SfM），供 3DGS 训练。

输入：gs_train/images/*.jpg
输出：gs_colmap/（COLMAP 模型：cameras/images/points3D）
      gs_train_colmap/（3DGS 训练数据：images 软链/复制 + sparse/0/*）
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "temp" / "research_data" / "gs_train" / "images"))
    ap.add_argument("--work", default=str(ROOT / "temp" / "research_data" / "gs_colmap"))
    ap.add_argument("--out-data", default=str(ROOT / "temp" / "research_data" / "gs_train_colmap"))
    args = ap.parse_args()

    import pycolmap

    images = Path(args.images)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    if db.exists():
        db.unlink()
    print(f"[sfm] images: {len(list(images.glob('*.jpg')))}", flush=True)

    print("[sfm] 1) 特征提取 ...", flush=True)
    try:
        opts = pycolmap.FeatureExtractionOptions()
        try:
            opts.sift.max_num_features = 8192
        except Exception:
            pass
        pycolmap.extract_features(str(db), str(images),
                                  camera_mode=pycolmap.CameraMode.SINGLE,
                                  extraction_options=opts)
    except TypeError:
        pycolmap.extract_features(str(db), str(images),
                                  camera_mode=pycolmap.CameraMode.SINGLE)
    print("[sfm] 2) 顺序匹配 ...", flush=True)
    try:
        pycolmap.match_sequential(str(db))
    except TypeError:
        pycolmap.match_sequential(database_path=str(db))
    print("[sfm] 3) 增量重建 ...", flush=True)
    recs = pycolmap.incremental_mapping(str(db), str(images), str(work / "colmap"))
    if not recs:
        print("[sfm] 重建失败", flush=True)
        return 1
    rec = max(recs.values(), key=lambda r: len(r.images)) if isinstance(recs, dict) else recs[0]
    print(f"[sfm] 重建: images={len(rec.images)} points={len(rec.points3D)}", flush=True)
    # 导出模型（COLMAP 文本格式）
    model_dir = work / "colmap" / "0"
    model_dir.mkdir(parents=True, exist_ok=True)
    rec.write(str(model_dir))
    print(f"[sfm] 模型: {model_dir}", flush=True)

    # 组装 3DGS 训练目录：images + sparse/0/*（COLMAP 模型）
    out = Path(args.out_data)
    out.mkdir(parents=True, exist_ok=True)
    img_out = out / "images"
    img_out.mkdir(exist_ok=True)
    for f in images.glob("*.jpg"):
        dst = img_out / f.name
        if not dst.exists():
            try:
                dst.hardlink_to(f)
            except Exception:
                shutil.copy2(f, dst)
    sp = out / "sparse" / "0"
    sp.mkdir(parents=True, exist_ok=True)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        if (model_dir / name).exists():
            shutil.copy2(model_dir / name, sp / name)
    print(f"[sfm] 3DGS 数据: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
