"""Bake structural support, ambient visibility and window visibility from the TUM TSDF."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'RealityEdit'))
from materials import _texture


def fit(points, expected, threshold):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    plane, inliers = cloud.segment_plane(threshold, 3, 500)
    if plane[:3] @ expected < 0:
        plane *= -1
    return np.asarray(plane), len(inliers)


def bake():
    o3d.utility.random.seed(27)
    data = np.load(HERE.parent / 'temp/tum/recon/room_fine.npz')
    v, f, normals = data['V'], data['F'], data['N']
    rgb = data['C'].astype(np.float32) / 255
    # The TUM export uses mean camera down. Refine gravity on the lowest horizontal patch.
    down = np.array([0, .965, .262])
    floor, _ = fit(v[(v @ down > 1.25) & (abs(normals @ down) > .78)], down, .045)
    down = floor[:3]
    front, _ = fit(v[(v[:, 2] > 2.8) & (abs(normals[:, 2]) > .75)], np.eye(3)[2], .055)
    right = np.cross(down, front[:3])
    right /= np.linalg.norm(right)
    axes = np.stack([right, down, np.cross(right, down)])
    points = v @ axes.T
    labels = np.zeros(len(v), np.uint8)
    planes = []
    # Bounds are search windows for this particular TUM room, in metres.
    for axis, low, high, kind in [(1,1.2,1.7,2), (1,-1.9,-1.1,3), (2,3.0,3.65,1),
                                   (0,-1.95,-1.15,1), (0,2.25,3.1,1), (2,-5.4,-4.4,1)]:
        aligned = abs(normals @ axes[axis]) > .78
        candidates = aligned & (points[:,axis] > low) & (points[:,axis] < high)
        if candidates.sum() < 800:
            continue
        plane, count = fit(v[candidates], axes[axis], .055)
        if count < 750 or plane[:3] @ axes[axis] < .94:
            continue
        support = aligned & (abs(v @ plane[:3] + plane[3]) < .085)
        bounds = np.percentile(points[support], [1,99], axis=0)
        # Only replace the observed wall below the window sill on the glazed side.
        if axis == 2 and low > 0:
            support &= points[:,1] > -.22
        if kind == 1:
            support &= (rgb.mean(1) > .24) & (rgb.mean(1) < .94)
        labels[support] = kind
        planes.append(dict(kind=kind, axis=axis, plane=plane.tolist(), bounds=bounds.tolist(),
                           inliers=count, painted=int(support.sum())))
    print(planes, flush=True)
    # Orient normals toward the occupied room for the diffuse and specular integrals.
    n = normals.copy()
    n[(n * v).sum(1) > 0] *= -1
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(v.astype('f'), f.astype('uint32'))
    origin = v + .035 * n
    rng = np.random.default_rng(31)
    sky = np.zeros(len(v), np.float32)
    window = np.zeros_like(sky)
    light = np.array([.6,-.84,3.02])
    for i in range(12):
        direction = rng.normal(size=v.shape).astype('f')
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        direction += n
        direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-6)
        sky += ~scene.test_occlusions(np.c_[origin,direction].astype('f'), tfar=.58).numpy()
        sample = (light + [(i%4-1.5)*.65,(i//4-1)*.34,0]) @ axes
        window += ~scene.test_occlusions(np.c_[origin,sample-origin].astype('f'), tfar=.99).numpy()
    # Trilinear world-space lookup avoids screen-space texture swimming.
    cell = .045
    start = v.min(0) - cell * 2
    ijk = np.round((v-start)/cell).astype(int)
    shape = tuple(ijk.max(0)+3)
    ids = np.ravel_multi_index(ijk.T, shape)
    def accumulate(values):
        grid = np.bincount(ids, weights=values, minlength=np.prod(shape)).reshape(shape).astype('f')
        return gaussian_filter(grid, .85, truncate=2.5)
    weight = accumulate(None)
    channels = [*n.T, sky/12, window/12, labels==1, labels==2, labels==3]
    grid = np.stack([accumulate(c)/weight.clip(.04) for c in channels]).astype(np.float16)
    # Low-frequency irradiance from the reconstructed room colours, six cardinal lobes.
    directions = v / np.linalg.norm(v,axis=1,keepdims=True).clip(.05)
    lobes = np.maximum(directions @ np.vstack([axes,-axes]).T,0)**4
    env = lobes.T @ (rgb**2.2) / lobes.sum(0)[:,None]
    env /= env.mean()
    for mode, name in [(4,'brick'), (2,'wood')]:
        tex = _texture(mode)[:1024,:1024].astype('uint8')
        cv2.imencode('.png',tex[:,:,::-1])[1].tofile(HERE / f'tex_{name}.png')
    np.savez(HERE/'out/room_lighting.npz', grid=grid, start=start, cell=cell,
             axes=axes, env=env, light=light @ axes)
    (HERE/'out/room_shell.json').write_text(json.dumps(planes,indent=2))


if __name__ == '__main__':
    bake()
