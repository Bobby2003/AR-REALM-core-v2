"""Refine the drift poses of the room_02 keyframes with RGB-D odometry + pose graph.

Input : RoomStudio/room02/scene.npz  (298 keyframes: K, poses(c2w), rgb, depth)
Output: Relight/out/keyframe_poses.npy  (refined c2w, same order)

Convention (matches tree/分步整理/点云拼接/loop_closure.py):
  node pose  = camera-to-world
  edge (i,j) = inv(P_i) @ P_j  (maps j-frame coordinates into i-frame)
"""
from __future__ import annotations
import argparse, time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENE = ROOT / 'RoomStudio/room02/scene.npz'


def load_scene():
    a = np.load(str(SCENE), allow_pickle=False)
    return a['K'].astype(float), a['poses'].copy(), a['rgb'], a['depth']


def make_rgbd(rgb, depth, gray=True):
    c = rgb
    if gray:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        c = np.repeat(g[:, :, None], 3, axis=2)
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(c)), o3d.geometry.Image(np.ascontiguousarray(depth)),
        1000., 5., False)


def odom(i, j, intr, rgbd, opt, init=None):
    ok, T, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
        rgbd[i], rgbd[j], intr, np.eye(4) if init is None else init,
        o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(), opt)
    return (T if ok else None)


def depth_agreement(i, j, T_ij, K, depth):
    """Depth warp check: give the fraction of pixels that agree within 5 cm."""
    fx, fy, cx, cy = K
    H, W = depth[i].shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    D = depth[i].astype(np.float32) * .001
    v = (D > .18) & (D < 5)
    X = np.stack([(xx - cx) / fx * D, (yy - cy) / fy * D, D], -1)[v]
    # T_ij maps i-frame coordinates into j-frame: X_j = R X_i + t
    w = X @ T_ij[:3, :3].T + T_ij[:3, 3]
    z = w[:, 2]
    u = fx * w[:, 0] / z + cx
    vv = fy * w[:, 1] / z + cy
    ok = (z > .18) & (z < 5) & (u >= 0) & (u < W - 1) & (vv >= 0) & (vv < H - 1)
    if ok.sum() < 500:
        return 0., 0.
    ui = np.round(u[ok]).astype(int); vi = np.round(vv[ok]).astype(int)
    Dj = depth[j][vi, ui].astype(np.float32) * .001
    good = (Dj > .18) & (Dj < 5)
    if good.sum() < 500:
        return 0., 0.
    e = np.abs(Dj[good] - z[ok][good])
    return float(np.median(e)), float((e < .05).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='convention self-test with given poses')
    ap.add_argument('--out', type=Path, default=HERE / 'out/keyframe_poses.npy')
    ap.add_argument('--max-gap', type=int, default=30, help='loop candidates: temporal gap >=')
    ap.add_argument('--tries', type=int, default=400)
    a = ap.parse_args()
    K, poses, rgb, depth = load_scene()
    n = len(poses)
    fx, fy, cx, cy = K
    # downscale for odometry
    s = .4
    W, H = int(640 * s), int(400 * s)
    intr = o3d.camera.PinholeCameraIntrinsic(W, H, fx * s, fy * s, cx * s, cy * s)
    rgbd = [make_rgbd(cv2.resize(rgb[i], (W, H)).astype(np.uint8),
                      cv2.resize(depth[i], (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint16))
            for i in range(n)]
    opt = o3d.pipelines.odometry.OdometryOption()
    opt.depth_min, opt.depth_max = .3, 4.0
    print('keyframes', n, 'odometry size', W, H)

    # --- convention check: nodes = given poses, edges from them -> optimizer must not move them
    if a.check:
        pg = o3d.pipelines.registration.PoseGraph()
        for i in range(6):
            pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(poses[i]))
        for i in range(5):
            pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(
                i, i + 1, np.linalg.inv(poses[i]) @ poses[i + 1], np.eye(6), False))
        o3d.pipelines.registration.global_optimization(
            pg, o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            o3d.pipelines.registration.GlobalOptimizationOption())
        out = np.asarray([nd.pose for nd in pg.nodes])
        print('convention check: max |out-in| =', np.abs(out - poses[:6]).max())
        return

    t0 = time.time()
    edges = []       # (i, j, T_ij, uncertain)
    odo = {}
    for i in range(n - 1):
        T = odom(i, i + 1, intr, rgbd, opt, np.linalg.inv(poses[i + 1]) @ poses[i])
        if T is None:
            print('odometry fail at', i)
            continue
        odo[i] = T
    print('odometry done in %.1fs (%d/%d)' % (time.time() - t0, len(odo), n - 1))
    # Determine direction: compare with drift poses:  inv(Pj) Pi  vs  Pi^-1 Pj
    errs = {'inv(Pj)Pi': [], 'inv(Pi)Pj': []}
    for i, T in list(odo.items())[:40]:
        A = np.linalg.inv(poses[i + 1]) @ poses[i]
        B = np.linalg.inv(poses[i]) @ poses[i + 1]
        errs['inv(Pj)Pi'].append(np.abs(T - A).mean())
        errs['inv(Pi)Pj'].append(np.abs(T - B).mean())
    print('odometry direction check:', {k: round(float(np.mean(v)), 3) for k, v in errs.items()})
    flip = np.mean(errs['inv(Pi)Pj']) < np.mean(errs['inv(Pj)Pi'])
    print('odometry =', 'Pi^-1 Pj' if flip else 'Pj^-1 Pi')

    # write in the pose graph edge convention: edge(i,j) = inv(P_j) @ P_i
    kept = dropped = 0
    for i, T in odo.items():
        T_ij = np.linalg.inv(T) if flip else T
        # sanity vs the drift pose: reject odometry that jumped (feature-poor pair)
        A = np.linalg.inv(poses[i + 1]) @ poses[i]
        R = T_ij[:3, :3] @ A[:3, :3].T
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        dt = np.linalg.norm(T_ij[:3, 3] - A[:3, 3])
        if ang > 15 or dt > .25:
            dropped += 1
            T_ij = A
        else:
            kept += 1
        edges.append((i, i + 1, T_ij, False))
    print('odometry edges kept %d, fell back to drift-relative %d' % (kept, dropped))

    # --- loop candidates from the drift poses (every pair that looks close)
    cands = []
    for i in range(0, n - a.max_gap):
        for j in range(i + a.max_gap, n):
            R = np.linalg.inv(poses[i]) @ poses[j]
            ang = np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1) / 2, -1, 1)))
            if np.linalg.norm(R[:3, 3]) < .8 and ang < 35:
                cands.append((i, j))
    print('loop candidates', len(cands))
    if len(cands) > 160:
        rng2 = np.random.default_rng(1)
        keep = rng2.choice(len(cands), 160, replace=False)
        cands = [cands[k] for k in sorted(keep)]
        print('  -> subsampled to', len(cands))
    t0 = time.time()
    loops = []
    for i, j in cands:
        init = np.linalg.inv(poses[j]) @ poses[i]
        T = odom(i, j, intr, rgbd, opt, init)
        if T is None:
            continue
        T_ij = np.linalg.inv(T) if flip else T
        med, frac = depth_agreement(i, j, T_ij, K, depth)
        if frac > .6 and med < .06:
            loops.append((i, j, T_ij))
    print('loop edges', len(loops), 'in %.1fs' % (time.time() - t0))

    # --- pose graph
    pg = o3d.pipelines.registration.PoseGraph()
    od = [np.eye(4)]
    for i in range(n - 1):
        T_ij = next((e[2] for e in edges if e[0] == i), np.linalg.inv(poses[i + 1]) @ poses[i])
        od.append(od[-1] @ np.linalg.inv(T_ij))   # odometry chain: P_{i+1} = P_i @ inv(T_ij)
    for P in od:
        pg.nodes.append(o3d.pipelines.registration.PoseGraphNode(P))
    for i, j, T_ij, unc in edges:
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(i, j, T_ij, np.eye(6), unc))
    for i, j, T_ij in loops:
        pg.edges.append(o3d.pipelines.registration.PoseGraphEdge(i, j, T_ij, np.eye(6), True))
    t0 = time.time()
    o3d.pipelines.registration.global_optimization(
        pg, o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=.05, edge_prune_threshold=.25,
            reference_node=0, preference_loop_closure=1.))
    out = np.asarray([nd.pose for nd in pg.nodes])
    print('optimised in %.1fs' % (time.time() - t0))
    print('before/after drift: |P0^-1 Pn| = %.2f m -> %.2f m' %
          (np.linalg.norm((np.linalg.inv(poses[0]) @ poses[-1])[:3, 3]),
           np.linalg.norm((np.linalg.inv(out[0]) @ out[-1])[:3, 3])))
    # check consistency of consecutive pairs after optimization
    med = []
    for i in range(0, n - 1, 10):
        T_ij = np.linalg.inv(out[i + 1]) @ out[i]
        m, f = depth_agreement(i, i + 1, T_ij, K, depth)
        med.append((m, f))
    print('after opt consecutive depth agreement: median %.3f, frac<5cm %.2f' %
          (float(np.median([m for m, f in med])), float(np.mean([f for m, f in med]))))
    a.out.parent.mkdir(exist_ok=True)
    np.save(str(a.out), out)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
