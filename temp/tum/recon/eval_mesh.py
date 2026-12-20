"""Evaluate a reconstructed mesh npz at dataset frames: coverage, PSNR (vertex-colour render vs original RGB), depth agreement.
Usage: python eval_mesh.py --mesh meshes/xxx.npz [--frames 30,100,...] [--save-prefix pfx] [--save-frames 70,300]
"""
import os, sys, time, argparse, json
import numpy as np, cv2
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
TEST = os.path.join(ROOT, 'Relight', 'out', 'recon_test')
W, H = 640, 480

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def save(path, bgr):
    cv2.imencode(os.path.splitext(path)[1], bgr)[1].tofile(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--frames', default='30,100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1355')
    ap.add_argument('--save-prefix', default='')
    ap.add_argument('--save-frames', default='')
    ap.add_argument('--shade', action='store_true')
    ap.add_argument('--tag', default='eval')
    ap.add_argument('--c-key', default='C')
    a = ap.parse_args()
    mp = a.mesh if os.path.isabs(a.mesh) else os.path.join(OUT, a.mesh)
    z = np.load(mp)
    V = z['V'].astype(np.float32); F = z['F'].astype(np.uint32); C = z[a.c_key].astype(np.float32)
    an = np.load(os.path.join(OUT, 'assoc.npz'))
    K = an['K'].astype(float); poses = an['poses']; rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = K
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    dcam = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], -1)
    dcam /= np.linalg.norm(dcam, axis=-1, keepdims=True)
    cosang = 1.0 / np.sqrt(1.0 + ((xs - cx) / fx) ** 2 + ((ys - cy) / fy) ** 2)
    t0 = time.time()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(np.ascontiguousarray(V)), o3d.core.Tensor(np.ascontiguousarray(F))))
    frames = [int(x) for x in a.frames.split(',') if x.strip()]
    save_frames = [int(x) for x in a.save_frames.split(',') if x.strip()]
    rows = []
    for fi in frames:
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
        orig = imread_u(os.path.join(SEQ, str(rpaths[fi])), cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32)
        d = imread_u(os.path.join(SEQ, str(dpaths[fi]))).astype(np.float32) / 5000.0
        thz = th * cosang
        m = hit & (d > 0)
        ad = np.abs(thz[m] - d[m])
        bias = float(np.mean(thz[m] - d[m])) if m.any() else np.nan
        ps = 10 * np.log10(255 ** 2 / max(float(np.mean((col[hit] - orig[hit]) ** 2)), 1e-9)) if hit.any() else np.nan
        row = dict(frame=fi, coverage=float(hit.mean()), depth_valid=float((d > 0).mean()), cov_valid=float(m.sum() / max((d > 0).sum(), 1)),
                   psnr=float(ps), dz_med=float(np.median(ad)) if m.any() else np.nan, dz_p90=float(np.percentile(ad, 90)) if m.any() else np.nan,
                   dz_bias=bias, inl2=float((ad < 0.02).mean()) if m.any() else np.nan, inl5=float((ad < 0.05).mean()) if m.any() else np.nan)
        rows.append(row)
        if fi in save_frames or a.save_prefix:
            pass
        if fi in save_frames:
            # save colour and shaded
            pfx = a.save_prefix or 'eval'
            save(os.path.join(TEST, '%s_f%04d.png' % (pfx, fi)), col[:, :, ::-1].astype(np.uint8))
    for r in rows:
        print('f%4d cov %.3f (valid %.3f) cov|valid %.3f  PSNR %5.2f dB  dz med %.4f p90 %.4f bias %+.4f  inl2 %.3f inl5 %.3f' % (
            r['frame'], r['coverage'], r['depth_valid'], r['cov_valid'], r['psnr'], r['dz_med'], r['dz_p90'], r['dz_bias'], r['inl2'], r['inl5']))
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in ['coverage', 'cov_valid', 'psnr', 'dz_med', 'dz_p90', 'inl2', 'inl5']}
    agg['inl5_w'] = float(np.sum([r['inl5'] * r['depth_valid'] for r in rows]) / np.sum([r['depth_valid'] for r in rows]))
    agg['inl2_w'] = float(np.sum([r['inl2'] * r['depth_valid'] for r in rows]) / np.sum([r['depth_valid'] for r in rows]))
    print('AGG %s: %s  (%.1fs)' % (a.tag, json.dumps({k: round(v, 4) for k, v in agg.items()}), time.time() - t0))

if __name__ == '__main__':
    main()
