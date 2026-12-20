"""Estimate a per-keyframe exposure / white-balance gain so the fused vertex colours stop
showing warm patches (the camera's auto white balance drifts across the 59 s scan).

Chain: for each consecutive keyframe pair, warp i-1 into i with the refined poses, take the
median per-channel ratio rgb_i / rgb_{i-1} over the overlapping unclipped pixels, and
accumulate.  Output: out/color_gains.npy  (n, 3)  to multiply into each RGB frame.

    python color_normalize.py
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENE = ROOT / 'RoomStudio/room02/scene.npz'
POSES = HERE / 'out/keyframe_poses.npy'


def gains():
    s = np.load(str(SCENE), allow_pickle=False)
    K, rgb, depth, P0 = s['K'].astype(float), s['rgb'], s['depth'], s['poses']
    Q = np.load(str(POSES))
    T0 = P0[0] @ np.linalg.inv(Q[0])
    P = np.stack([T0 @ q for q in Q])
    fx, fy, cx, cy = K
    H, W = 400, 640
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    n = len(P)
    ratios = np.ones((n, 3), np.float32)     # ratios[i] = colour(i-1) / colour(i)
    for i in range(1, n):
        Di = depth[i].astype(np.float32) * .001
        v = (Di > .2) & (Di < 4.5)
        X = np.stack([(xx - cx) / fx * Di, (yy - cy) / fy * Di, Di], -1)[v]
        M = np.linalg.inv(P[i]) @ P[i - 1]           # i-1 frame -> i frame
        w = X @ M[:3, :3].T + M[:3, 3]
        z = w[:, 2]
        u = fx * w[:, 0] / z + cx
        vv = fy * w[:, 1] / z + cy
        ok = (z > .2) & (z < 4.5) & (u >= 1) & (u < W - 2) & (vv >= 1) & (vv < H - 2)
        if ok.sum() < 3000:
            ratios[i] = 1.
            continue
        ui = np.round(u[ok]).astype(int); vi = np.round(vv[ok]).astype(int)
        Dj = depth[i][vi, ui].astype(np.float32) * .001
        good = (Dj > .2) & (np.abs(Dj - z[ok]) < .04)
        if good.sum() < 1500:
            ratios[i] = 1.
            continue
        ui = ui[good]; vi = vi[good]
        xj = np.round(u[ok][good]).astype(int); yj = np.round(vv[ok][good]).astype(int)
        ci = rgb[i][vi, ui].astype(np.float32)
        cj = rgb[i - 1][yj, xj].astype(np.float32)
        sel = (ci.max(1) < 245) & (cj.max(1) > 25) & (cj.max(1) < 245)
        if sel.sum() < 500:
            ratios[i] = 1.
            continue
        # to make frame i match frame i-1 we propagate the factor (frame i-1 / frame i)
        r = np.median(cj[sel] / np.maximum(ci[sel], 1.), axis=0)
        ratios[i] = np.clip(r, .8, 1.25)
    # anchor the chain at a "normal" keyframe instead of frame 0 (the first frames are
    # over-exposed / orange before auto exposure settles)
    anchor = min(100, n - 1)
    logg = np.zeros((n, 3), np.float32)
    for i in range(anchor + 1, n):
        logg[i] = logg[i - 1] + np.log(ratios[i])
    for i in range(anchor, 0, -1):
        logg[i - 1] = logg[i] - np.log(ratios[i])
    gains = np.exp(logg)
    gains /= gains.mean(1, keepdims=True)
    gains = np.clip(gains, .45, 2.2)
    return gains, ratios, rgb, depth, P, K


if __name__ == '__main__':
    g, r, rgb, depth, P, K = gains()
    print('gains: first', np.round(g[0], 2), 'mid', np.round(g[150], 2), 'last', np.round(g[-1], 2))
    print('gain range', np.round(g.min(0), 2), np.round(g.max(0), 2))
    np.save(str(HERE / 'out/color_gains.npy'), g)
    # verify: colour difference on consecutive overlaps before/after
    fx, fy, cx, cy = K
    yy, xx = np.mgrid[0:400, 0:640].astype(np.float32)
    diffs_b = []; diffs_a = []
    rng = np.random.default_rng(0)
    for i in rng.choice(np.arange(1, len(P)), 24, replace=False):
        Di = depth[i].astype(np.float32) * .001
        v = (Di > .2) & (Di < 4.5)
        X = np.stack([(xx - cx) / fx * Di, (yy - cy) / fy * Di, Di], -1)[v]
        M = np.linalg.inv(P[i]) @ P[i - 1]
        w = X @ M[:3, :3].T + M[:3, 3]
        z = w[:, 2]; u = fx * w[:, 0] / z + cx; vv = fy * w[:, 1] / z + cy
        ok = (z > .2) & (z < 4.5) & (u >= 1) & (u < 638) & (vv >= 1) & (vv < 398)
        if ok.sum() < 3000:
            continue
        ui = np.round(u[ok]).astype(int); vi = np.round(vv[ok]).astype(int)
        Dj = depth[i][vi, ui].astype(np.float32) * .001
        good = (Dj > .2) & (np.abs(Dj - z[ok]) < .04)
        if good.sum() < 1500:
            continue
        ui = ui[good]; vi = vi[good]
        xj = np.round(u[ok][good]).astype(int); yj = np.round(vv[ok][good]).astype(int)
        ci = rgb[i][vi, ui].astype(np.float32); cj = rgb[i - 1][yj, xj].astype(np.float32)
        diffs_b.append(np.median(np.abs(ci - cj)))
        ci2 = np.clip(ci * g[i], 0, 255); cj2 = np.clip(cj * g[i - 1], 0, 255)
        diffs_a.append(np.median(np.abs(ci2 - cj2)))
    print('overlap median |diff|: before %.1f -> after %.1f' % (np.mean(diffs_b), np.mean(diffs_a)))
