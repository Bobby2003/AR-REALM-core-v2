"""Export an inclusive range of RGB-D frames with the original 3DGS split."""
import argparse
from pathlib import Path

import numpy as np


def frame_splits(root, poses, intrinsics):
    # prep.py excludes some blurry frames from both sets.
    split = np.full(len(poses), "unused")
    for name in ("train", "test"):
        with np.load(root / "splat" / f"{name}_cache.npz", allow_pickle=False) as cache:
            ids = cache["idx"]
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
                    or np.any(ids >= len(poses)) or len(np.unique(ids)) != len(ids)):
                raise ValueError(f"Invalid {name} frame indices")
            if np.any(split[ids] != "unused"):
                raise ValueError("Overlapping train and test indices")
            # Compare only the small calibration arrays. Never load cached RGB.
            views = cache["viewmats"]
            if (views.shape != (len(ids), 4, 4) or cache["K"].shape != (4,)
                    or not np.allclose(cache["K"], intrinsics)
                    or not np.allclose(views @ poses[ids], np.eye(4), atol=1e-5)):
                raise ValueError(f"{name} cache does not match scene cameras")
            split[ids] = name
    return split


def export_clip(root: Path, out: Path, start: int, end: int):
    if out.suffix.lower() != ".npz":
        raise ValueError("Output must be an .npz file")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    with np.load(root / "fr1_room_52full.npz", allow_pickle=False) as scene:
        poses, intrinsics = scene["poses"], scene["K"]
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
            raise ValueError("Expected finite camera-to-world poses [N,4,4]")
        if (intrinsics.shape != (4,) or not np.isfinite(intrinsics).all()
                or np.any(intrinsics[:2] <= 0)):
            raise ValueError("Expected K = [fx, fy, cx, cy] with positive focal lengths")
        n = len(poses)
        if not 0 <= start <= end < n:
            raise ValueError(f"Expected 0 <= start <= end < {n}")
        idx = np.arange(start, end + 1, dtype=np.int32)
        split = frame_splits(root, poses, intrinsics)
        # Advanced indexing copies the clip so the full RGB array can be freed before depth.
        images = scene["rgb"]
        if (images.ndim != 4 or images.shape[0] != n or images.shape[-1] != 3
                or images.dtype != np.uint8):
            raise ValueError("Expected uint8 RGB [N,H,W,3] aligned with poses")
        rgb = images[idx]
        del images
        depth = scene["depth"]
        if depth.shape != (n, *rgb.shape[1:3]) or depth.dtype != np.uint16:
            raise ValueError("Expected uint16 millimetre depth [N,H,W] aligned with RGB")
        depth = depth[idx]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(stream, idx=idx, poses=poses[idx], K=intrinsics,
                            rgb=rgb, depth=depth, split=split[idx])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "temp/tum")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1170)
    parser.add_argument("--end", type=int, default=1230)
    args = parser.parse_args()
    try:
        export_clip(args.root, args.out, args.start, args.end)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote frames {args.start} through {args.end} to {args.out}")
