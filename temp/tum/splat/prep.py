"""Prepare training cache + depth-unprojected init point cloud for 3DGS on TUM fr1_room.
Run: python temp/tum/splat/prep.py
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
TUM = os.path.join(ROOT, 'temp', 'tum')
OUT = os.path.join(ROOT, 'Relight', 'out', 'splat_test')
os.makedirs(OUT, exist_ok=True)

W, H = 640, 480
THR_PCT = 32.0            # keep frames with lap sharpness above this percentile
N_INIT_FRAMES = 180       # frames used to build the init point cloud
INIT_STRIDE = 3           # pixel stride when unprojecting depth
N_INIT_POINTS = 320000
KEY_FRAMES = [70, 300, 1020, 1300]

t0 = time.time()
diag = np.load(os.path.join(TUM, 'recon', 'assoc.npz'))
diag = np.load(os.path.join(TUM, 'recon', 'diag.npz'))
sharp = diag['sharp_lap'].astype(np.float32)
d = np.load(os.path.join(TUM, 'fr1_room_52full.npz'), allow_pickle=True)
K = d['K'].astype(np.float64)
poses = d['poses'].astype(np.float64)
N = poses.shape[0]
thr = float(np.percentile(sharp, THR_PCT))
idx_all = np.arange(N)
test_mask = (idx_all % 8 == 0) | np.isin(idx_all, KEY_FRAMES)
train_mask = (~test_mask) & (sharp >= thr)
train_idx = idx_all[train_mask]
test_idx = idx_all[test_mask]
print(f'thr={thr:.1f} train={len(train_idx)} test={len(test_idx)} spread={train_idx.min()}..{train_idx.max()}')
for k in KEY_FRAMES:
    print(f'  key f{k}: sharp={sharp[k]:.0f} in_train={k in set(train_idx.tolist())}')

# save train RGB + viewmats (world->cam OpenCV)
rgb = d['rgb']
train_rgb = np.ascontiguousarray(rgb[train_idx])
viewmats = np.linalg.inv(poses).astype(np.float32)   # [N,4,4]
np.savez(os.path.join(HERE, 'train_cache.npz'), rgb=train_rgb, viewmats=viewmats[train_idx],
         idx=train_idx.astype(np.int32), K=K.astype(np.float32))
np.savez(os.path.join(HERE, 'test_cache.npz'), rgb=np.ascontiguousarray(rgb[test_idx]),
         poses=poses[test_idx].astype(np.float32), viewmats=viewmats[test_idx],
         idx=test_idx.astype(np.int32), K=K.astype(np.float32), sharp=sharp[test_idx])
print('cache saved', time.time() - t0)

# ---- init point cloud from depth unprojection ----
sel = np.linspace(0, len(train_idx) - 1, N_INIT_FRAMES).round().astype(int)
init_idx = train_idx[sel]
depth = d['depth']
fx, fy, cx, cy = K
uu, vv = np.meshgrid(np.arange(0, W, INIT_STRIDE, dtype=np.float32),
                     np.arange(0, H, INIT_STRIDE, dtype=np.float32))
pts_list, col_list = [], []
rng = np.random.default_rng(0)
for fi in init_idx:
    dep = depth[fi].astype(np.float32) / 1000.0
    ds = dep[::INIT_STRIDE, ::INIT_STRIDE]
    cs = rgb[fi][::INIT_STRIDE, ::INIT_STRIDE]
    m = (ds > 0.35) & (ds < 5.5)
    z = ds[m]
    x = (uu[m] - cx) / fx * z
    y = (vv[m] - cy) / fy * z
    P = poses[fi]
    pw = (P[:3, :3] @ np.stack([x, y, z], 0)).T + P[:3, 3]
    pts_list.append(pw.astype(np.float32))
    col_list.append(cs[m])
pts = np.concatenate(pts_list, 0)
cols = np.concatenate(col_list, 0)
print('raw init points', pts.shape, 'bbox', pts.min(0), pts.max(0))
take = rng.choice(len(pts), size=min(N_INIT_POINTS, len(pts)), replace=False)
pts, cols = pts[take], cols[take]
# NN spacing estimate on a subsample
sub = pts[:3000]
dist = np.sqrt(((sub[:, None, :] - pts[None, ::7, :]) ** 2).sum(-1)).min(1)
print('init NN spacing median (m):', float(np.median(dist)), 'mean', float(dist.mean()))
np.savez(os.path.join(HERE, 'init_pc.npz'), xyz=pts, rgb=cols)
print('done', time.time() - t0)
