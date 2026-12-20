"""Reproduce the fr1_room sash placement from two hand-marked training views."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from window_preview import frames

SAMPLE = Path(__file__).resolve().parents[1] / "temp/tum/samples/window_1200/window_1200_sample.npz"
# Outer sash, clockwise from top left, in the 640x480 training photographs.
CORNERS = {
    1191: [[163, 33], [437, 49], [418, 316], [156, 298]],
    1196: [[154, 59], [424, 71], [407, 328], [145, 318]],
}


def calibrate(clip):
    samples, views = [], []
    for name, _, depth, pose, intr in frames(clip):
        frame, split = name.split("-")
        if int(frame) not in CORNERS:
            continue
        if split != "train" or depth.shape != (480, 640):
            raise ValueError(f"Expected a 640x480 training frame, got {name}")
        # Sample the wooden rim, eroding both boundaries to avoid glass and wall.
        corners = np.asarray(CORNERS[int(frame)], dtype=np.int32)
        rim = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(rim, corners, 1)
        inner = corners * .87 + corners.mean(axis=0) * .13
        cv2.fillConvexPoly(rim, inner.astype(np.int32), 0)
        rim = cv2.erode(rim, np.ones((5, 5), np.uint8))
        y, x = np.nonzero((rim > 0) & (depth > 0))
        if len(x) < 100:
            raise ValueError(f"Not enough valid rim depths in {name}")
        fx, fy, cx, cy = intr
        rays = np.column_stack(((x - cx) / fx, (y - cy) / fy, np.ones(len(x))))
        samples.append((rays * (depth[y, x, None] / 1000.)) @ pose[:3, :3].T + pose[:3, 3])
        directions = np.column_stack(((corners - [cx, cy]) / [fx, fy], np.ones(4)))
        views.append((pose[:3, 3], directions @ pose[:3, :3].T))
    if len(views) != len(CORNERS):
        raise ValueError("Missing annotated training views")

    # This window faces the world's -Z direction. Fit z = ax + by + c,
    # dropping residuals over 6 cm to reject background and depth edges.
    x, y, z = np.concatenate(samples).T
    design = np.column_stack((x, y, np.ones(len(z))))
    keep = np.abs(z - np.median(z)) < .4
    for _ in range(5):
        coeff, _, rank, _ = np.linalg.lstsq(design[keep], z[keep], rcond=None)
        if rank < 3 or keep.sum() < len(z) // 2:
            raise ValueError("Insufficient support for the window plane")
        keep = np.abs(z - design @ coeff) < .06

    normal = np.array([coeff[0], coeff[1], -1.])
    points = []
    for origin, rays in views:
        t = -(origin @ normal + coeff[2]) / (rays @ normal)
        if not np.isfinite(t).all() or np.any(t <= 0):
            raise ValueError("Window is behind the camera")
        points.append(origin + t[:, None] * rays)
    quad = np.mean(points, axis=0)
    center = quad.mean(axis=0)
    right = quad[1] + quad[2] - quad[0] - quad[3]
    right /= np.linalg.norm(right)
    normal /= np.linalg.norm(normal)
    axes = np.column_stack((right, np.cross(right, normal), normal))
    half_size = np.abs((quad - center) @ axes[:, :2]).mean(axis=0)
    return center, axes, half_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=SAMPLE)
    center, axes, half_size = calibrate(parser.parse_args().clip)
    print("CENTER", center, "\nAXES\n", axes, "\nHALF_WIDTH, HALF_HEIGHT", half_size)
