"""Validate the exported UV atlas deliverable with a software render (Open3D RaycastingScene + UV bilinear atlas sampling).

Loads ONLY the exported files (room_uv.npz + room_atlas.jpg reloaded from disk) and renders at dataset poses and
novel poses. Compares against original RGB frames and against the vertex-colour baseline (room_fine C).

Outputs -> Relight/out/uvatlas_test/:
  texf_XXXX.png            textured render at dataset frame XXXX (640x480 RGB)
  basef_XXXX.png           vertex-colour baseline (same geometry, C2)
  cmpf_XXXX.jpg            montage [original | vertex-colour baseline | textured atlas]
  texf_novel_*.png         textured renders at 7 novel poses; cmp_novel_*.jpg [baseline | textured]
  results.json             per-frame coverage / PSNR / sharpness metrics + verification checks
"""
import os, sys, time, argparse, json
import numpy as np, cv2
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon')
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
TEST = os.path.join(ROOT, 'Relight', 'out', 'uvatlas_test')
os.makedirs(TEST, exist_ok=True)
W, H = 640, 480


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def save(path, bgr):
    cv2.imencode(os.path.splitext(path)[1], bgr)[1].tofile(path)


def psnr(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(d * d))
    return 99.0 if mse < 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse)), mse


def sample_atlas_bilinear(atlas, u, v):
    """atlas uint8 [AH,AW,3] RGB top-origin. u,v in [0,1] with three.js flipY=true convention. Returns float32 [n,3]."""
    AH, AW = atlas.shape[:2]
    x = u.astype(np.float32) * AW - 0.5
    y = (1.0 - v.astype(np.float32)) * AH - 0.5
    x0 = np.floor(x).astype(np.int32); y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[:, None].astype(np.float32); fy = (y - y0)[:, None].astype(np.float32)
    x0c = np.clip(x0, 0, AW - 1); x1c = np.clip(x0 + 1, 0, AW - 1)
    y0c = np.clip(y0, 0, AH - 1); y1c = np.clip(y0 + 1, 0, AH - 1)
    c00 = atlas[y0c, x0c].astype(np.float32); c10 = atlas[y0c, x1c].astype(np.float32)
    c01 = atlas[y1c, x0c].astype(np.float32); c11 = atlas[y1c, x1c].astype(np.float32)
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def make_rays(pose_c2w, K):
    fx, fy, cx, cy = K
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32) + 0.0, np.arange(H, dtype=np.float32) + 0.0)
    d = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dW = d @ pose_c2w[:3, :3].T
    o = np.broadcast_to(pose_c2w[:3, 3].astype(np.float32), dW.shape)
    return np.concatenate([o, dW.astype(np.float32)], -1).reshape(-1, 6).astype(np.float32)


def render(scene, V, F, UV, C, atlas, pose, K):
    rays = make_rays(pose, K)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    th = ans['t_hit'].numpy().reshape(H, W)
    pid = ans['primitive_ids'].numpy().reshape(H, W)
    buv = ans['primitive_uvs'].numpy().reshape(H, W, 2)
    hit = np.isfinite(th) & (pid < len(F))
    col_tex = np.zeros((H, W, 3), np.float32)
    col_base = np.zeros((H, W, 3), np.float32)
    if hit.any():
        f = F[pid[hit]].astype(np.int64)
        u = buv[hit, 0:1]; v = buv[hit, 1:2]
        w0 = 1 - u - v; w1 = u; w2 = v
        col_base[hit] = w0 * C[f[:, 0]].astype(np.float32) + w1 * C[f[:, 1]].astype(np.float32) + w2 * C[f[:, 2]].astype(np.float32)
        if UV is not None and atlas is not None:
            uv = w0 * UV[f[:, 0]] + w1 * UV[f[:, 1]] + w2 * UV[f[:, 2]]
            col_tex[hit] = sample_atlas_bilinear(atlas, uv[:, 0], uv[:, 1])
        else:
            col_tex = col_base
    tex = np.clip(col_tex + 0.5, 0, 255).astype(np.uint8)
    base = np.clip(col_base + 0.5, 0, 255).astype(np.uint8)
    return tex, base, th, hit


def sharpness_stats(img_rgb, mask):
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    m = mask
    return float(mag[m].mean()), float(lap[m].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='70,300,760,1020,1300')
    ap.add_argument('--all-frames', default='30,70,100,200,300,400,500,600,700,760,800,900,1000,1020,1100,1200,1300,1355')
    ap.add_argument('--atlas', default='room_atlas.jpg')
    ap.add_argument('--tag', default='texf')
    ap.add_argument('--no-novel', action='store_true')
    a = ap.parse_args()
    z = np.load(os.path.join(OUT, 'room_uv.npz'))
    V = np.ascontiguousarray(z['V'], np.float32); F = np.ascontiguousarray(z['F'], np.uint32); UV = np.ascontiguousarray(z['UV'], np.float32); C = np.ascontiguousarray(z['C'], np.uint8)
    AW, AH = int(z['atlas_w']), int(z['atlas_h'])
    atlas_path = os.path.join(OUT, a.atlas)
    atlas = imread_u(atlas_path, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    print('loaded room_uv.npz V %s F %s UV %s C %s ; atlas %s %s from %s' % (V.shape, F.shape, UV.shape, C.shape, atlas.shape, atlas.dtype, a.atlas), flush=True)
    # reloaded-atlas vs original check
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(float); poses = an['poses']; rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = [float(x) for x in K]
    scene = o3d.t.geometry.RaycastingScene()
    t0 = time.time()
    scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V), o3d.core.Tensor(F)))
    print('scene built %.1fs' % (time.time() - t0), flush=True)
    results = dict(atlas=a.atlas, atlas_w=AW, atlas_h=AH, nV=int(len(V)), nF=int(len(F)), frames=[])
    # ---------------- dataset frames (saved)
    frames = [int(x) for x in a.frames.split(',') if x.strip()]
    for fi in frames:
        t1 = time.time()
        tex, base, th, hit = render(scene, V, F, UV, C, atlas, poses[fi], K)
        orig = imread_u(os.path.join(SEQ, str(rpaths[fi])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        # depth-valid mask from raw depth
        d = imread_u(os.path.join(SEQ, str(dpaths[fi]))).astype(np.float32) / 5000.0
        mhit = hit
        p_tex, mse_tex = psnr(tex[mhit], orig[mhit]); p_base, mse_base = psnr(base[mhit], orig[mhit]); p_tb, mse_tb = psnr(tex[mhit], base[mhit])
        p_tex_v, _ = psnr(tex[mhit & (d > 0)], orig[mhit & (d > 0)])
        # sharpness on eroded hit region
        er = cv2.erode(mhit.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        ten_tex, lap_tex = sharpness_stats(tex, er); ten_base, lap_base = sharpness_stats(base, er); ten_orig, lap_orig = sharpness_stats(orig, er)
        row = dict(frame=fi, coverage=float(mhit.mean()), psnr_tex_vs_orig=float(p_tex), psnr_base_vs_orig=float(p_base), psnr_tex_vs_base=float(p_tb),
                   psnr_tex_vs_orig_valid=float(p_tex_v), ten_tex=ten_tex, ten_base=ten_base, ten_orig=ten_orig, lap_tex=lap_tex, lap_base=lap_base, lap_orig=lap_orig,
                   sharp_gain_tex_over_base=float(ten_tex / max(ten_base, 1e-6)), sharp_gain_tex_over_orig=float(ten_tex / max(ten_orig, 1e-6)))
        results['frames'].append(row)
        save(os.path.join(TEST, '%s_%04d.png' % (a.tag, fi)), tex[:, :, ::-1])
        save(os.path.join(TEST, 'basef_%04d.png' % fi), base[:, :, ::-1])
        # montage 3 panels with 4px separators
        sep = np.full((H, 4, 3), 255, np.uint8)
        m = np.concatenate([orig, sep, base, sep, tex], axis=1)
        save(os.path.join(TEST, 'cmpf_%04d.jpg' % fi), m[:, :, ::-1])
        print('frame %4d cov %.3f | PSNR vs orig: base %.2f dB, tex %.2f dB | tex vs base %.2f dB | sharpness(Sobel mean) orig %.1f base %.1f tex %.1f (x%.2f base) (%.1fs)' % (
            fi, mhit.mean(), p_base, p_tex, p_tb, ten_orig, ten_base, ten_tex, ten_tex / max(ten_base, 1e-6), time.time() - t1), flush=True)
    # ---------------- all frames aggregate (no saves)
    allf = [int(x) for x in a.all_frames.split(',') if x.strip()]
    agg = []
    for fi in allf:
        tex, base, th, hit = render(scene, V, F, UV, C, atlas, poses[fi], K)
        orig = imread_u(os.path.join(SEQ, str(rpaths[fi])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        p_tex, _ = psnr(tex[hit], orig[hit]); p_base, _ = psnr(base[hit], orig[hit])
        er = cv2.erode(hit.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        tt, _ = sharpness_stats(tex, er); tb, _ = sharpness_stats(base, er)
        agg.append(dict(frame=fi, coverage=float(hit.mean()), psnr_tex=float(p_tex), psnr_base=float(p_base), ten_tex=tt, ten_base=tb, sharp_gain=tt / max(tb, 1e-6)))
        print('  all f%4d cov %.3f PSNR base %.2f tex %.2f  ten base %.1f tex %.1f (x%.2f)' % (fi, hit.mean(), p_base, p_tex, tb, tt, tt / max(tb, 1e-6)), flush=True)
    results['all_frames'] = agg
    results['summary'] = dict(mean_cov=float(np.mean([r['coverage'] for r in agg])), mean_psnr_tex=float(np.mean([r['psnr_tex'] for r in agg])), mean_psnr_base=float(np.mean([r['psnr_base'] for r in agg])),
                              mean_sharp_gain=float(np.mean([r['sharp_gain'] for r in agg])), mean_ten_tex=float(np.mean([r['ten_tex'] for r in agg])), mean_ten_base=float(np.mean([r['ten_base'] for r in agg])))
    print('AGG(%d frames): mean cov %.3f | PSNR tex %.2f dB vs base %.2f dB | mean sharpness tex %.1f vs base %.1f (x%.2f)' % (
        len(agg), results['summary']['mean_cov'], results['summary']['mean_psnr_tex'], results['summary']['mean_psnr_base'], results['summary']['mean_ten_tex'], results['summary']['mean_ten_base'], results['summary']['mean_sharp_gain']), flush=True)
    # ---------------- novel views
    if not a.no_novel:
        def interp_pose(i, j, u):
            p = (1 - u) * poses[i] + u * poses[j]
            U_, S_, Vt_ = np.linalg.svd(p[:3, :3]); R = U_ @ Vt_
            if np.linalg.det(R) < 0: U_[:, -1] *= -1; R = U_ @ Vt_
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p[:3, 3]; return T
        novel = [('interp_300_305', interp_pose(300, 305, 0.5))]
        for base_i in [70, 300, 1020]:
            Pi = poses[base_i]
            dd = imread_u(os.path.join(SEQ, str(dpaths[base_i]))).astype(np.float32) / 5000.0
            zc = float(np.median(dd[dd > 0]))
            tgt_cam = np.array([(320 - K[2]) / K[0] * zc, (240 - K[3]) / K[1] * zc, zc])
            tgt = Pi[:3, :3] @ tgt_cam + Pi[:3, 3]
            for nm, dx, dy, dz in [('orbitR', 0.35, 0.0, -0.20), ('orbitL', -0.35, 0.0, 0.25)]:
                R = Pi[:3, :3]; newpos = Pi[:3, 3] + R[:, 0] * dx + R[:, 1] * dy + R[:, 2] * dz
                fwd = tgt - newpos; fwd /= np.linalg.norm(fwd)
                right = R[:, 0] - fwd * np.dot(R[:, 0], fwd); right /= np.linalg.norm(right)
                down = np.cross(fwd, right)
                T = np.eye(4); T[:3, 0] = right; T[:3, 1] = down; T[:3, 2] = fwd; T[:3, 3] = newpos
                novel.append(('%s_f%d' % (nm, base_i), T))
        nrows = []
        for nm, T in novel:
            tex, base, th, hit = render(scene, V, F, UV, C, atlas, T, K)
            save(os.path.join(TEST, '%s_novel_%s.png' % (a.tag, nm)), tex[:, :, ::-1])
            sep = np.full((H, 4, 3), 255, np.uint8)
            save(os.path.join(TEST, 'cmp_novel_%s.jpg' % nm), np.concatenate([base, sep, tex], axis=1)[:, :, ::-1])
            nrows.append(dict(name=nm, coverage=float(hit.mean())))
            print('novel %-16s coverage %.3f' % (nm, hit.mean()), flush=True)
        results['novel'] = nrows

    # ---------------- consistency check: exported UV+atlas(JPEG reloaded) vs source frame pixel at triangle centroids
    t0 = time.time()
    ch = np.load(os.path.join(OUT, 'chart_info.npz'))
    comp = ch['comp']; view = np.load(os.path.join(OUT, 'view_final.npy'))
    rng = np.random.default_rng(1)
    sel = rng.choice(len(F), size=40000, replace=False)
    sel = sel[(view[sel] >= 0) & ((UV[F[sel, 0]] - UV[F[sel, 1]]).__abs__().max(1) < 0.5)] if False else sel
    # atlas pixel coord predicted from exported UV (centroid barycentric)
    uv_c = UV[F[sel]].mean(1)  # [n,2]
    ax = uv_c[:, 0] * AW - 0.5; ay = (1.0 - uv_c[:, 1]) * AH - 0.5
    # source pixel predicted from world centroid projected with assoc poses
    Vc_ = V[F[sel]].mean(1).astype(np.float64)
    vv = view[sel]; src = np.zeros((len(sel), 3), np.float32)
    ui = np.zeros(len(sel), np.float32); vi = np.zeros(len(sel), np.float32)
    for v in np.unique(vv):
        m = vv == v
        T = poses[v]; pc = (Vc_[m] - T[:3, 3]) @ T[:3, :3]
        zz = np.maximum(pc[:, 2], 1e-4)
        ui[m] = fx * pc[:, 0] / zz + cx; vi[m] = fy * pc[:, 1] / zz + cy
        rgb = imread_u(os.path.join(SEQ, str(rpaths[int(v)])), cv2.IMREAD_COLOR)[:, :, ::-1]
        src[m] = rgb[np.clip(np.round(vi[m]).astype(int), 0, H - 1), np.clip(np.round(ui[m]).astype(int), 0, W - 1)]
    # sample atlas bilinear at predicted atlas coords using exported UV (inverse of convention)
    uv_pred = np.stack([(ax + 0.5) / AW, 1.0 - (ay + 0.5) / AH], -1).astype(np.float32)
    atl_col = sample_atlas_bilinear(atlas, uv_pred[:, 0], uv_pred[:, 1])
    diff = np.abs(atl_col - src)
    mad = float(diff.mean()); frac_ok = float((diff.max(1) <= 8).mean()); frac_ok16 = float((diff.max(1) <= 16).mean())
    # also check chart bbox consistency: source projection equals chart rect mapping
    sx0 = ch['src_x0'][comp[sel]].astype(np.float32); sy0 = ch['src_y0'][comp[sel]].astype(np.float32)
    px_ = ch['atlas_x'][comp[sel]].astype(np.float32); py_ = ch['atlas_y'][comp[sel]].astype(np.float32)
    exp_x = (ui - sx0) + px_ + ch['pad']; exp_y = (vi - sy0) + py_ + ch['pad']
    # continuous pixel coords: source pixel centre at integer; exported UV is continuous coord in texel-centre units
    map_err_x = np.abs((uv_pred[:, 0] * AW - 0.5) - exp_x); map_err_y = np.abs(((1 - uv_pred[:, 1]) * AH - 0.5) - exp_y)
    results['uv_atlas_check'] = dict(n_samples=int(len(sel)), mad_vs_source=float(mad), median_abs=float(np.median(diff)), p95_abs=float(np.percentile(diff, 95)),
                                     frac_maxdiff_le8=frac_ok, frac_maxdiff_le16=frac_ok16, uv_map_err_x_med=float(np.median(map_err_x)), uv_map_err_y_med=float(np.median(map_err_y)),
                                     uv_map_err_x_p99=float(np.percentile(map_err_x, 99)), uv_map_err_y_p99=float(np.percentile(map_err_y, 99)))
    print('UV/atlas check (%d face centroids): atlas(JPEG) vs source frame MAD %.2f/255, median %.1f, frac(maxdiff<=8) %.3f; UV->atlas mapping median err (%.3f, %.3f) px' % (
        len(sel), mad, np.median(diff), frac_ok, np.median(map_err_x), np.median(map_err_y)), flush=True)
    json.dump(results, open(os.path.join(OUT, 'results_%s.json' % a.tag), 'w'), indent=1)
    print('saved', os.path.join(OUT, 'results_%s.json' % a.tag), 'and renders in', TEST)


if __name__ == '__main__':
    main()
