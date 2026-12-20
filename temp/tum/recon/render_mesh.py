"""Render a reconstructed mesh (npz V,F,C[,N]) at dataset or novel poses using Open3D RaycastingScene (Embree).
Writes PNGs to Relight/out/recon_test/ and prints PSNR vs original RGB for dataset frames.

Usage: python render_mesh.py --mesh meshes/base6_raw.npz --tag base6 --frames 70,300,760,1020 [--shade] [--novel]
"""
import os, sys, time, argparse
import numpy as np, cv2
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
TEST = os.path.join(ROOT, 'Relight', 'out', 'recon_test')
os.makedirs(TEST, exist_ok=True)
W, H = 640, 480

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def save(path, img_bgr):
    cv2.imencode(os.path.splitext(path)[1], img_bgr)[1].tofile(path)

def psnr(a, b, mask=None):
    d = (a.astype(np.float32) - b.astype(np.float32))
    if mask is not None:
        d = d[mask]
    mse = float(np.mean(d * d))
    return 99.0 if mse < 1e-9 else float(10.0 * np.log10(255.0 ** 2 / mse)), mse

def make_rays(pose_c2w, K):
    fx, fy, cx, cy = K
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32) + 0.0, np.arange(H, dtype=np.float32) + 0.0)
    # pixel centers at integer coords (OpenCV convention)
    d = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dW = d @ pose_c2w[:3, :3].T
    o = np.broadcast_to(pose_c2w[:3, 3].astype(np.float32), dW.shape)
    rays = np.concatenate([o, dW.astype(np.float32)], -1).reshape(-1, 6)
    return rays.astype(np.float32)

def render(scene, V, F, C, Nrm, pose, K, shade=False):
    rays = make_rays(pose, K)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    th = ans['t_hit'].numpy().reshape(H, W)
    pid = ans['primitive_ids'].numpy().reshape(H, W)
    uv = ans['primitive_uvs'].numpy().reshape(H, W, 2)
    hit = np.isfinite(th) & (pid < len(F))
    col = np.zeros((H, W, 3), np.float32)
    if hit.any():
        f = F[pid[hit]].astype(np.int64)
        u = uv[hit, 0:1]; v = uv[hit, 1:2]
        w0 = 1 - u - v; w1 = u; w2 = v
        c = w0 * C[f[:, 0]].astype(np.float32) + w1 * C[f[:, 1]].astype(np.float32) + w2 * C[f[:, 2]].astype(np.float32)
        if shade and Nrm is not None:
            n = w0 * Nrm[f[:, 0]] + w1 * Nrm[f[:, 1]] + w2 * Nrm[f[:, 2]]
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            rays_h = rays.reshape(H, W, 6)[hit]
            # two-sided headlight lambert
            lam = np.abs((n * rays_h[:, 3:6]).sum(1))
            c = c * (0.25 + 0.75 * lam[:, None])
        col[hit] = c
    return np.clip(col + 0.5, 0, 255).astype(np.uint8), th, hit

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True, help='npz path relative to temp/tum/recon or absolute')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--frames', default='70,300,760,1020')
    ap.add_argument('--shade', action='store_true')
    ap.add_argument('--novel', action='store_true')
    ap.add_argument('--save-depth', action='store_true')
    ap.add_argument('--tag-suffix', default='')
    a = ap.parse_args()
    mp = a.mesh if os.path.isabs(a.mesh) else os.path.join(OUT, a.mesh)
    z = np.load(mp)
    V = z['V'].astype(np.float32); F = z['F'].astype(np.uint32); C = z['C'].astype(np.float32)
    if 'N' in z.files:
        Nrm = z['N'].astype(np.float32)
    else:
        Nrm = None
    an = np.load(os.path.join(OUT, 'assoc.npz'))
    K = an['K'].astype(float); poses = an['poses']; rpaths = an['rpaths']
    t0 = time.time()
    scene = o3d.t.geometry.RaycastingScene()
    tmesh = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(np.ascontiguousarray(V), o3d.core.Dtype.Float32), o3d.core.Tensor(np.ascontiguousarray(F), o3d.core.Dtype.UInt32))
    scene.add_triangles(tmesh)
    print('scene built %d verts %d faces in %.1fs' % (len(V), len(F), time.time() - t0), flush=True)
    frames = [int(x) for x in a.frames.split(',') if x.strip()]
    for fi in frames:
        tr = time.time()
        img, th, hit = render(scene, V, F, C, Nrm, poses[fi], K, shade=a.shade)
        orig = imread_u(os.path.join(SEQ, str(rpaths[fi])), cv2.IMREAD_COLOR)[:, :, ::-1]
        # compare on hit pixels and on pixels where original depth valid
        dpath = os.path.join(SEQ, str(an['dpaths'][fi]))
        d = imread_u(dpath).astype(np.float32) / 5000.0
        p_all = psnr(orig, img, hit)[0]
        p_in = psnr(orig, img, hit & (d > 0))[0]
        # compare depth (z along optical axis = t_hit * cos(angle))
        xs_, ys_ = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        cosang = 1.0 / np.sqrt(1.0 + ((xs_ - K[2]) / K[0]) ** 2 + ((ys_ - K[3]) / K[1]) ** 2)
        thz = th * cosang
        m = hit & (d > 0)
        dep_err = np.nan; dep_p90 = np.nan; dep_bias = np.nan
        if m.any():
            ad = np.abs(thz[m] - d[m])
            dep_err = float(np.median(ad)); dep_p90 = float(np.percentile(ad, 90)); dep_bias = float(np.mean(thz[m] - d[m]))
        if a.save_depth:
            dv = thz.copy(); dv[~hit] = 0
            dvv = np.clip(dv / 6.0, 0, 1)
            dimg = cv2.applyColorMap((dvv * 255).astype(np.uint8), cv2.COLORMAP_TURBO); dimg[~hit] = 0
            save(os.path.join(TEST, '%s%s_depth_f%04d.png' % (a.tag, a.tag_suffix, fi)), dimg)
        print('frame %4d: coverage %.3f  hit&depthvalid %.3f  PSNR(hit) %.2f dB  PSNR(hit&d>0) %.2f dB  dep med|dz| %.4f p90 %.4f bias %+.4f m  (%.2fs)' % (
            fi, hit.mean(), (hit & (d > 0)).mean(), p_all, p_in, dep_err, dep_p90, dep_bias, time.time() - tr), flush=True)
        save(os.path.join(TEST, '%s%s_f%04d.png' % (a.tag, a.tag_suffix + ('_shade' if a.shade else ''), fi)), img[:, :, ::-1])
    if a.novel:
        # novel views: (1) interpolated pose between 300 and 301; (2) orbit around look-at target of frame 300; (3) orbit around frame 70 target
        def interp_pose(i, j, u):
            p = (1 - u) * poses[i] + u * poses[j]
            U, S, Vt = np.linalg.svd(p[:3, :3]); R = U @ Vt
            if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p[:3, 3]; return T
        novel = []
        novel.append(('interp_300_305', interp_pose(300, 305, 0.5)))
        for base in [70, 300, 1020]:
            Pi = poses[base]
            # target: 3D point at image centre at median depth of that frame
            dd = imread_u(os.path.join(SEQ, str(an['dpaths'][base]))).astype(np.float32) / 5000.0
            zc = float(np.median(dd[dd > 0]))
            tgt_cam = np.array([(320 - K[2]) / K[0] * zc, (240 - K[3]) / K[1] * zc, zc])
            tgt = Pi[:3, :3] @ tgt_cam + Pi[:3, 3]
            for nm, dx, dy, dz in [('orbitR', 0.35, 0.0, -0.20), ('orbitL', -0.35, 0.0, 0.25)]:
                # camera new position offset in camera right/down/forward; then rotate camera to look at target using original up vector
                R = Pi[:3, :3]
                newpos = Pi[:3, 3] + R[:, 0] * dx + R[:, 1] * dy + R[:, 2] * dz
                fwd = tgt - newpos; fwd /= np.linalg.norm(fwd)
                # camera z = fwd; keep camera x roughly aligned with original right
                right = R[:, 0] - fwd * np.dot(R[:, 0], fwd); right /= np.linalg.norm(right)
                down = np.cross(fwd, right)
                T = np.eye(4); T[:3, 0] = right; T[:3, 1] = down; T[:3, 2] = fwd; T[:3, 3] = newpos
                novel.append(('%s_f%d' % (nm, base), T))
        for nm, T in novel:
            img, th, hit = render(scene, V, F, C, Nrm, T, K, shade=a.shade)
            print('novel %-14s coverage %.3f' % (nm, hit.mean()), flush=True)
            save(os.path.join(TEST, '%s%s_novel_%s.png' % (a.tag, a.tag_suffix + ('_shade' if a.shade else ''), nm)), img[:, :, ::-1])

if __name__ == '__main__':
    main()
