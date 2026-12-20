"""Build a visual-localisation database from the 298 keyframes (for live camera tracking).

For every keyframe: ORB features + descriptors, and for each keypoint the world 3D point
(back-projected with that keyframe's depth and refined pose).  Also a tiny 64x40 gray
thumbnail for fast retrieval.

    python build_locdb.py    # -> out/locdb.npz (needs out/keyframe_poses.npy)
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_poses():
    s = np.load(str(ROOT / 'RoomStudio/room02/scene.npz'), allow_pickle=False)
    P0 = s['poses']; Q = np.load(str(HERE / 'out/keyframe_poses.npy'))
    T0 = P0[0] @ np.linalg.inv(Q[0])
    return np.stack([T0 @ q for q in Q]), s


def main():
    P, s = load_poses()
    K = s['K'].astype(float); depth = s['depth']
    fx, fy, cx, cy = K
    src = HERE / 'out/src'
    orb = cv2.ORB_create(nfeatures=1500, fastThreshold=12)
    kps_all, desc_all, w3_all, tiny_all, kf_ids = [], [], [], [], []
    for k in range(298):
        f = src / ('kf%03d.jpg' % k)
        if not f.is_file():
            continue
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, desc = orb.detectAndCompute(gray, None)
        if desc is None or len(kps) < 10:
            continue
        pts = np.array([kp.pt for kp in kps], np.float32)
        u = np.clip(np.round(pts[:, 0]).astype(int), 0, 639)
        v = np.clip(np.round(pts[:, 1]).astype(int), 0, 399)
        d = depth[k][v, u].astype(np.float32) * .001
        ok = (d > .2) & (d < 6.)
        Xc = np.stack([(pts[:, 0] - cx) / fx * d, (pts[:, 1] - cy) / fy * d, d], 1)
        Xw = (P[k][:3, :3] @ Xc.T).T + P[k][:3, 3]
        Xw[~ok] = 0.
        kps_all.append(pts); desc_all.append(desc); w3_all.append(Xw.astype(np.float32))
        tiny = cv2.resize(gray, (64, 40)).astype(np.float32)
        tiny = (tiny - tiny.mean()) / (tiny.std() + 1e-6)
        tiny_all.append(tiny.ravel())
        kf_ids.append(k)
    out = {}
    for i, k in enumerate(kf_ids):
        out['kp_%d' % i] = kps_all[i]
        out['desc_%d' % i] = desc_all[i]
        out['w3_%d' % i] = w3_all[i]
    out['tiny'] = np.stack(tiny_all)
    out['kf'] = np.array(kf_ids, np.int32)
    out['K'] = K.astype(np.float32)
    out['P'] = P.astype(np.float64)
    np.savez_compressed(str(HERE / 'out/locdb.npz'), **out)
    print('keyframes', len(kf_ids), 'avg keypoints', int(np.mean([len(a) for a in kps_all])),
          '-> out/locdb.npz', (HERE / 'out/locdb.npz').stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
