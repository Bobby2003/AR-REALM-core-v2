"""降规模 SfM：只取子集帧 + GPU SIFT + 减少全局 BA，5-10 分钟出精确位姿。

输出：gs_colmap_fast/（COLMAP 模型）+ gs_train_fast/（3DGS 训练数据）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "temp" / "research_data" / "gs_train" / "images"))
    ap.add_argument("--work", default=str(ROOT / "temp" / "research_data" / "gs_colmap_fast"))
    ap.add_argument("--out-data", default=str(ROOT / "temp" / "research_data" / "gs_train_fast"))
    ap.add_argument("--every", type=int, default=3, help="每 N 帧取一帧（731/3≈244）")
    ap.add_argument("--max-features", type=int, default=4096)
    args = ap.parse_args()

    import pycolmap

    images = Path(args.images)
    all_imgs = sorted(images.glob("*.jpg"))
    sel = all_imgs[:: max(1, args.every)]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    # 子集图像目录（软链/复制）
    sub = work / "images"
    sub.mkdir(exist_ok=True)
    for f in sel:
        dst = sub / f.name
        if not dst.exists():
            try:
                dst.hardlink_to(f)
            except Exception:
                shutil.copy2(f, dst)
    names = [f.name for f in sel]
    print(f"[sfm-fast] {len(names)}/{len(all_imgs)} frames", flush=True)

    db = work / "database.db"
    if db.exists():
        db.unlink()

    print("[sfm-fast] 1) 特征提取（GPU）...", flush=True)
    try:
        opts = pycolmap.FeatureExtractionOptions()
        try:
            opts.sift.max_num_features = args.max_features
        except Exception:
            pass
        pycolmap.extract_features(str(db), str(sub), image_names=names,
                                  camera_mode=pycolmap.CameraMode.SINGLE,
                                  extraction_options=opts,
                                  device=pycolmap.Device.cuda)
    except Exception as exc:  # noqa: BLE001
        print(f"[sfm-fast] GPU 失败，用 CPU: {exc!r}", flush=True)
        pycolmap.extract_features(str(db), str(sub), image_names=names,
                                  camera_mode=pycolmap.CameraMode.SINGLE)

    print("[sfm-fast] 2) 顺序匹配 ...", flush=True)
    pycolmap.match_sequential(str(db))

    print("[sfm-fast] 3) 增量重建（限制全局 BA）...", flush=True)
    try:
        pipe = pycolmap.IncrementalPipelineOptions()
        for k, v in (("ba_global_max_refinements", 1), ("ba_global_images_ratio", 1.5),
                     ("ba_global_points_ratio", 1.5), ("ba_global_max_num_iterations", 20),
                     ("ba_local_max_refinements", 2)):
            try:
                setattr(pipe, k, v)
            except Exception:
                pass
        recs = pycolmap.incremental_mapping(
            database_path=str(db), image_path=str(sub),
            output_path=str(work / "colmap"), options=pipe)
    except TypeError:
        recs = pycolmap.incremental_mapping(str(db), str(sub), str(work / "colmap"))
    if not recs:
        print("[sfm-fast] 重建失败", flush=True)
        return 1
    rec = max(recs.values(), key=lambda r: len(r.images)) if isinstance(recs, dict) else recs[0]
    print(f"[sfm-fast] 重建: images={len(rec.images)} points={len(rec.points3D)}", flush=True)
    model_dir = work / "colmap" / "0"
    model_dir.mkdir(parents=True, exist_ok=True)
    rec.write(str(model_dir))
    print(f"[sfm-fast] 模型: {model_dir}", flush=True)

    # 3DGS 训练数据：全部 731 帧图像 + 位姿（SfM 子集内联；其余帧无位姿 => 只用子集）
    out = Path(args.out_data)
    out.mkdir(parents=True, exist_ok=True)
    img_out = out / "images"
    img_out.mkdir(exist_ok=True)
    for f in sel:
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
    print(f"[sfm-fast] 3DGS 数据: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
