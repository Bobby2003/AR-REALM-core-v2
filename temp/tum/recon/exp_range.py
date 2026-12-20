"""Experiment: how does TSDF self-consistency degrade with frame range / settings? Fast eval at selected frames."""
import os, sys, time, json, argparse
import numpy as np, cv2
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
sys.path.insert(0, os.path.join(OUT))
import run_tsdf as R

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voxel', type=float, default=0.006)
    ap.add_argument('--trunc-vox', type=float, default=4.0)
    ap.add_argument('--depth-trunc', type=float, default=6.0)
    ap.add_argument('--filter', default='raw')
    ap.add_argument('--ranges', default='70:71,66:75,55:85,0:150,0:1362')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--eval-frames', default='70,300,760,1020')
    ap.add_argument('--min-ten', type=float, default=0.0)
    a = ap.parse_args()
    an = np.load(os.path.join(OUT, 'assoc.npz'))
    K = an['K'].astype(float); poses = an['poses']; rpaths = an['rpaths']; dpaths = an['dpaths']
    diag = np.load(os.path.join(OUT, 'diag.npz'))
    N = len(poses)
    W, H = 640, 480
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    dcam = np.stack([(xs - K[2]) / K[0], (ys - K[3]) / K[1], np.ones_like(xs)], -1)
    dcam /= np.linalg.norm(dcam, axis=-1, keepdims=True)
    cosang = 1.0 / np.sqrt(1.0 + ((xs - K[2]) / K[0]) ** 2 + ((ys - K[3]) / K[1]) ** 2)
    evalf = [int(x) for x in a.eval_frames.split(',')]
    orig = {}; deps = {}
    for fi in evalf:
        orig[fi] = imread_u(os.path.join(SEQ, str(rpaths[fi])), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)
        deps[fi] = imread_u(os.path.join(SEQ, str(dpaths[fi]))).astype(np.float32) / 5000.0
    Kintr = o3d.camera.PinholeCameraIntrinsic(640, 480, float(K[0]), float(K[1]), float(K[2]), float(K[3]))
    for rg in a.ranges.split(','):
        s, e = [int(x) for x in rg.split(':')]
        sel = [i for i in range(s, e, a.step) if diag['sharp_ten'][i] >= a.min_ten]
        t0 = time.time()
        vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel, sdf_trunc=a.voxel * a.trunc_vox,
                                                           color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                                                           volume_unit_resolution=16, depth_sampling_stride=4)
        for i in sel:
            rgb = R.load_rgb(i, rpaths); dmm = R.load_depth_mm(i, dpaths)
            if a.filter != 'raw':
                dmm = R.filter_depth_mm(dmm, a.filter)
            else:
                dmm[(dmm < 250) | (dmm > 8500)] = 0
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb), o3d.geometry.Image(np.ascontiguousarray(dmm)), depth_scale=1000.0, depth_trunc=a.depth_trunc, convert_rgb_to_intensity=False)
            vol.integrate(rgbd, Kintr, np.linalg.inv(poses[i]))
        tint = time.time() - t0
        mesh = vol.extract_triangle_mesh()
        V = np.asarray(mesh.vertices, np.float32); F = np.asarray(mesh.triangles, np.uint32); C = np.asarray(mesh.vertex_colors, np.float32) * 255.0
        a_ = V[F[:, 0]]; b_ = V[F[:, 1]]; c_ = V[F[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b_ - a_, c_ - a_), axis=1).sum()
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V), o3d.core.Tensor(F)))
        out = []
        for fi in evalf:
            T = poses[fi]
            dW = dcam @ T[:3, :3].T
            rays = np.concatenate([np.broadcast_to(T[:3, 3].astype(np.float32), dW.shape), dW.astype(np.float32)], -1).reshape(-1, 6).astype(np.float32)
            ans = scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays)))
            th = ans['t_hit'].numpy().reshape(H, W); pid = ans['primitive_ids'].numpy().reshape(H, W); uv = ans['primitive_uvs'].numpy().reshape(H, W, 2)
            hit = np.isfinite(th) & (pid < len(F))
            col = np.zeros((H, W, 3), np.float32)
            if hit.any():
                f = F[pid[hit]].astype(np.int64); u = uv[hit, 0:1]; v = uv[hit, 1:2]
                col[hit] = (1 - u - v) * C[f[:, 0]] + u * C[f[:, 1]] + v * C[f[:, 2]]
            col = np.clip(col + 0.5, 0, 255)
            d = deps[fi]; m = hit & (d > 0)
            thz = th * cosang
            if not m.any():
                out.append('f%d cov%.3f  (no overlap)' % (fi, hit.mean())); continue
            ad = np.abs(thz[m] - d[m])
            # fraction of depth-valid pixels hit within 2cm and within 5cm (coverage-inlier)
            in2 = (ad < 0.02).mean(); in5 = (ad < 0.05).mean()
            p = 10 * np.log10(255 ** 2 / max(np.mean((col[hit] - orig[fi][hit]) ** 2), 1e-9)) if hit.any() else float('nan')
            out.append('f%d cov%.3f PSNR%.1f dB depMed%.3f depP90%.3f inl2cm%.2f inl5cm%.2f' % (fi, hit.mean(), p, np.median(ad), np.percentile(ad, 90), in2, in5))
        print('[%s] vox %.3f trunc %.0fvox filter %s depth_trunc %.1f: %d frames, %d verts %d faces, area %.1f m2, t %.1fs' % (rg, a.voxel, a.trunc_vox, a.filter, a.depth_trunc, len(sel), len(V), len(F), area, tint))
        for o in out: print('    ' + o)
        sys.stdout.flush()

if __name__ == '__main__':
    main()
