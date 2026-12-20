"""Offline quality benchmark: room_02 (298 keyframes, known poses).

Simulates what the live scanner does:
  1. per-frame PointToPlane odometry (320x200, criteria [8,5,3], previous T_rel as init)
  2. keyframes every 2 frames, ORB+PnP loop detection (spatial candidates), pose-graph GN
Reports ATE (absolute trajectory error, translation RMSE after alignment on the first pose)
before (pure odometry chain) and after (odometry + loop-closure pose graph).
"""
import sys, time, numpy as np, cv2
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import open3d as o3d
import live_posegraph as pg

s = np.load(os.path.join(HERE, '..', 'RoomStudio', 'room02', 'scene.npz'), allow_pickle=False)
K = s['K'].astype(float); rgb = s['rgb']; depth = s['depth']; P = s['poses']
fx, fy, cx, cy = K
N = len(P)
M = o3d.t.pipelines.odometry.Method
OW, OH = 320, 200
Kt = o3d.core.Tensor(np.array([[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]], np.float64))
crit = [o3d.t.pipelines.odometry.OdometryConvergenceCriteria(n) for n in (8, 5, 3)]
def mk(i):
    r = cv2.resize(np.asarray(rgb[i]), (OW, OH)).astype(np.float32)
    d = cv2.resize(np.asarray(depth[i]).astype(np.float32), (OW, OH))
    return o3d.t.geometry.RGBDImage(o3d.t.geometry.Image(o3d.core.Tensor(r)), o3d.t.geometry.Image(o3d.core.Tensor(d)))

t0 = time.time()
Pest = [P[0].copy()]
Tprev = np.eye(4)
nbad = 0
for i in range(N - 1):
    cur, prev = mk(i + 1), mk(i)
    res = o3d.t.pipelines.odometry.rgbd_odometry_multi_scale(
        cur, prev, Kt, o3d.core.Tensor(Tprev.astype(np.float64)), 1000.0, 4.5, crit, method=M.PointToPlane)
    T = res.transformation.numpy()
    if not np.isfinite(T).all() or np.linalg.norm(T[:3, 3]) > 0.5:
        nbad += 1
        T = np.eye(4)
    Pest.append(Pest[-1] @ T)
    Tprev = T
print('odometry chain: %d frames in %.1f s (bad %d)' % (N, time.time() - t0, nbad))

def ate(est, ref):
    # align by first pose, then translation RMSE
    A = ref[0] @ np.linalg.inv(est[0])
    e = [np.linalg.norm((A @ est[k])[:3, 3] - ref[k][:3, 3]) for k in range(len(ref))]
    R = np.degrees([np.arccos(np.clip((np.trace((A @ est[k])[:3, :3].T @ ref[k][:3, :3]) - 1) / 2, -1, 1)) for k in range(len(ref))])
    return float(np.sqrt(np.mean(np.square(e)))), float(np.mean(R)), float(np.max(e))

rmse, rerr, maxe = ate(Pest, P)
print('pure odometry ATE: rmse %.3f m, rot %.2f deg, max %.3f m' % (rmse, rerr, maxe))

# ---- keyframes every 2 frames + loop closure ------------------------------------------------
KF = list(range(0, N, 2))
feats = []
for k in KF:
    rs = cv2.resize(np.asarray(rgb[k]), (OW, OH)); ds = cv2.resize(np.asarray(depth[k]), (OW, OH), interpolation=cv2.INTER_NEAREST)
    feats.append(pg.Features(rs, ds, (fx / 2, fy / 2, cx / 2, cy / 2)))
g = pg.PoseGraph()
for k in KF:
    g.add_node(Pest[k])
for j in range(1, len(KF)):
    g.add_edge(j - 1, j, np.linalg.inv(Pest[KF[j - 1]]) @ Pest[KF[j]], 1.0)
nloop = 0; accepted = 0; t1 = time.time()
for j in range(19, len(KF)):
    cpos = g.poses[j][:3, 3]
    cands = []
    for i in range(0, j - 18):
        d = float(np.linalg.norm(g.poses[i][:3, 3] - cpos))
        if d < 1.2:
            cands.append((d, i))
    cands.sort()
    for d, i in cands[:8]:
        r = feats[i].match_pose(feats[j])
        if r is None: continue
        T, ninl, nm = r
        if ninl < 30 or ninl < .25 * nm: continue
        M_pred = np.linalg.inv(g.poses[i]) @ g.poses[j]
        D = np.linalg.inv(M_pred) @ np.linalg.inv(T)
        if np.linalg.norm(D[:3, 3]) < 0.03 and np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))) < 1.5:
            continue
        g.add_edge(i, j, np.linalg.inv(T), 2.0)
        new, r0, r1 = g.optimize()
        nloop += 1
        if r1 < r0:
            g.poses = new; accepted += 1
        else:
            g.edges.pop()
print('loop detection: %d candidates tried -> %d loops (%d accepted), %.1f s' % (nloop, nloop, accepted, time.time() - t1))
Pest2 = [None] * N
for k in KF: Pest2[k] = g.poses[KF.index(k)] if False else g.poses[k // 2]
for k in range(N):
    if Pest2[k] is None:   # interpolate (simple: use nearest keyframe)
        Pest2[k] = Pest2[k - 1]
rmse2, rerr2, maxe2 = ate(Pest2, P)
print('odometry + loop pose graph ATE: rmse %.3f m, rot %.2f deg, max %.3f m' % (rmse2, rerr2, maxe2))
