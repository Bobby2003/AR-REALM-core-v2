"""Keyframe per-FACE unary scores for view selection (GPU torch), saved as [K, M] float16.

Keyframes are every `kstride`-th registered frame (default 5 -> 273 keyframes, 0.17 s apart).
Unary score for face f in keyframe i (0 if projection invalid / occluded):
    qf^2 * loc^1.3 * ((acos-c0)/(1-c0))^2 * parea^0.75 * wvis * clipw * border_w * small_area_penalty
  qf     : frame Tenengrad sharpness percentile-normalised [0,1], floor 0.03
  loc    : local Sobel sharpness map (7x7 blur / frame median, clipped 0.08..3) bilinear at centroid
  acos   : |face normal . direction to camera|, must exceed c0=0.12
  parea  : projected triangle area px^2 (>= 1.5, smaller penalised by (parea/1.5)^1.5)
  wvis   : (0.02 + 0.98*vis^2) * (1 if inner==4/4 else 0.35),  vis = supported samples / 7
           (3 vertices + centroid + 3 inner barycentric points, |z-depth| <= tau)
  clipw  : 0.05 if centroid colour saturated/black else 1
  border : all verts + centroid >= 2 px inside image; border_w = clamp((bmin-1)/6, 0.25, 1)

Outputs: temp/tum/uvatlas/scores_kf.npy  [K, M] float16
         temp/tum/uvatlas/kf_info.npz   kf_frames int32[K]
         temp/tum/uvatlas/frame_stats.npz
"""
import os, sys, time, argparse, json
import numpy as np, cv2
import torch
import torch.nn.functional as Fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon')
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
W, H = 640, 480


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def load_rgb(i, rpaths):
    return imread_u(os.path.join(SEQ, str(rpaths[i])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def load_depth_m(i, dpaths, zmin=0.25, zmax=5.5):
    d = imread_u(os.path.join(SEQ, str(dpaths[i])))
    if d.ndim == 3: d = d[:, :, 0]
    d = d.astype(np.float32) * (0.2 / 1000.0)
    d[(d < zmin) | (d > zmax)] = 0
    return d


def local_sharpness_map(rgb_u8):
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    loc = cv2.blur(mag, (7, 7))
    med = float(np.median(loc)) + 1e-3
    return np.clip(loc / med, 0.08, 3.0).astype(np.float32)


def sample_map(tmap, u, v, mode='nearest'):
    gx = 2.0 * (u + 0.5) / W - 1.0
    gy = 2.0 * (v + 0.5) / H - 1.0
    grid = torch.stack([gx, gy], -1).view(1, -1, 1, 2)
    r = Fn.grid_sample(tmap, grid, mode=mode, padding_mode='border', align_corners=False)
    return r.view(*r.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kstride', type=int, default=5)
    ap.add_argument('--tau', type=float, default=0.035)
    ap.add_argument('--min-cos', type=float, default=0.12)
    ap.add_argument('--min-area', type=float, default=1.5)
    ap.add_argument('--zmax', type=float, default=5.5)
    ap.add_argument('--tag', default='kf5')
    ap.add_argument('--end', type=int, default=-1)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda')
    z = np.load(os.path.join(RECON, 'room_fine.npz'))
    V = np.ascontiguousarray(z['V'], np.float32)
    F = np.ascontiguousarray(z['F'], np.int64)
    NV = len(V); M = len(F)
    print('mesh verts', NV, 'faces', M, flush=True)
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(np.float64); poses = an['poses'].astype(np.float32); rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = [float(x) for x in K]
    diag = np.load(os.path.join(RECON, 'diag.npz'))
    ten = diag['sharp_ten'].astype(np.float32)
    ten_lo = float(np.percentile(ten, 2)); ten_hi = float(np.percentile(ten, 98))
    q_all = np.clip((ten - ten_lo) / (ten_hi - ten_lo), 0.0, 1.0).astype(np.float32)

    Vt = torch.from_numpy(V).to(dev)
    F0 = torch.from_numpy(np.ascontiguousarray(F[:, 0])).to(dev)
    F1 = torch.from_numpy(np.ascontiguousarray(F[:, 1])).to(dev)
    F2 = torch.from_numpy(np.ascontiguousarray(F[:, 2])).to(dev)
    with torch.no_grad():
        v0 = Vt[F0]; v1 = Vt[F1]; v2 = Vt[F2]
        ng = torch.cross(v1 - v0, v2 - v0, dim=1)
        ar2 = torch.linalg.norm(ng, dim=1)
        fn = ng / ar2.clamp(min=1e-12)[:, None]
        fn = torch.where((ar2 > 1e-12)[:, None], fn, torch.tensor([0.0, 0.0, 1.0], device=dev))
        Pc = (v0 + v1 + v2) / 3.0
        Q1 = 0.6 * v0 + 0.2 * v1 + 0.2 * v2
        Q2 = 0.2 * v0 + 0.6 * v1 + 0.2 * v2
        Q3 = 0.2 * v0 + 0.2 * v1 + 0.6 * v2
    del v0, v1, v2, ng
    kf = list(range(0, len(poses) if a.end < 0 else a.end, a.kstride))
    NK = len(kf)
    scores = np.lib.format.open_memmap(os.path.join(OUT, 'scores_%s.npy' % a.tag), mode='w+', dtype=np.float16, shape=(NK, M))
    stats_rgb = np.zeros((len(poses), 3), np.float32); stats_luma = np.zeros((len(poses),), np.float32)
    stats_med = np.zeros((len(poses),), np.float32); stats_valid = np.zeros((len(poses),), np.float32)
    stats_loc = np.zeros((len(poses),), np.float32); stats_sat = np.zeros((len(poses),), np.float32)
    tau = a.tau
    t0 = time.time(); tload = 0.0
    for k, i in enumerate(kf):
        tl = time.time()
        rgb = load_rgb(i, rpaths)
        depth = load_depth_m(i, dpaths)
        locw = local_sharpness_map(rgb)
        dv = depth > 0
        stats_valid[i] = dv.mean(); stats_loc[i] = float(locw.mean())
        if dv.any():
            px = rgb[dv].astype(np.float32)
            stats_rgb[i] = px.mean(0); stats_luma[i] = float(px.mean()); stats_med[i] = float(np.median(px.mean(1)))
        clipmask = (rgb.max(2) > 248) | (rgb.min(2) < 4)
        sat_frac = float(clipmask[dv].mean()) if dv.any() else 1.0
        stats_sat[i] = sat_frac
        # heavily clipped/over-exposed frames produce flat blown-out patches -> strong penalty
        sat_w = float(np.clip(1.0 - 2.5 * sat_frac, 0.08, 1.0))
        luma_i = float(rgb[dv].mean()) if dv.any() else 1.0
        luma_w = float(np.clip(0.65 + 0.35 * min(1.0, luma_i / 130.0), 0.65, 1.0))
        tload += time.time() - tl
        T = torch.from_numpy(poses[i]).to(dev); R = T[:3, :3]; t = T[:3, 3]
        with torch.no_grad():
            dsurf = torch.from_numpy(depth).to(dev).view(1, 1, H, W)
            pc = (Vt - t) @ R
            x = pc[:, 0]; y = pc[:, 1]; zc = pc[:, 2]; zs = zc.clamp(min=1e-4)
            u = fx * x / zs + cx; v = fy * y / zs + cy
            inb = (zc > 0.25) & (zc < 6.0) & (u >= 1.0) & (u <= W - 2.0) & (v >= 1.0) & (v <= H - 2.0)
            ds = sample_map(dsurf, u, v, 'nearest').view(NV)
            sup_v = inb & (ds > 0.05) & ((zc - ds).abs() <= tau)
            vis_cnt = sup_v[F0].float() + sup_v[F1].float() + sup_v[F2].float()

            def proj_sup(P):
                pp = (P - t) @ R
                zz = pp[:, 2]; zs_ = zz.clamp(min=1e-4)
                uu = fx * pp[:, 0] / zs_ + cx; vv = fy * pp[:, 1] / zs_ + cy
                ok = (zz > 0.25) & (zz < 6.0) & (uu >= 1.0) & (uu <= W - 2.0) & (vv >= 1.0) & (vv <= H - 2.0)
                dd = sample_map(dsurf, uu, vv, 'nearest').view(M)
                sp = ok & (dd > 0.05) & ((zz - dd).abs() <= tau)
                return uu, vv, sp
            uc, vc, sup_c = proj_sup(Pc)
            _, _, sup_1 = proj_sup(Q1)
            _, _, sup_2 = proj_sup(Q2)
            _, _, sup_3 = proj_sup(Q3)
            inner_cnt = sup_c.float() + sup_1.float() + sup_2.float() + sup_3.float()
            vis_cnt = vis_cnt + inner_cnt
            vis = vis_cnt / 7.0
            inner = inner_cnt / 4.0
            u0 = u[F0]; v0 = v[F0]; u1 = u[F1]; v1 = v[F1]; u2 = u[F2]; v2 = v[F2]
            parea = 0.5 * ((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)).abs()
            bmin = torch.minimum(torch.minimum(torch.minimum(u0, v0), torch.minimum(W - 1 - u0, H - 1 - v0)),
                                 torch.minimum(torch.minimum(u1, v1), torch.minimum(W - 1 - u1, H - 1 - v1)))
            bmin = torch.minimum(bmin, torch.minimum(torch.minimum(u2, v2), torch.minimum(W - 1 - u2, H - 1 - v2)))
            bmin = torch.minimum(bmin, torch.minimum(torch.minimum(uc, vc), torch.minimum(W - 1 - uc, H - 1 - vc)))
            c0 = fn[:, 0] * (t[0] - Pc[:, 0]) + fn[:, 1] * (t[1] - Pc[:, 1]) + fn[:, 2] * (t[2] - Pc[:, 2])
            dist = torch.sqrt(((t - Pc) ** 2).sum(1)).clamp(min=1e-4)
            acos = (c0.abs() / dist)
            loc = sample_map(torch.from_numpy(locw).to(dev).view(1, 1, H, W), uc, vc, 'bilinear').view(M)
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float().view(1, 3, H, W)
            gx_ = 2.0 * (uc + 0.5) / W - 1.0; gy_ = 2.0 * (vc + 0.5) / H - 1.0
            gridc = torch.stack([gx_, gy_], -1).view(1, M, 1, 2)
            col = Fn.grid_sample(rgb_t, gridc, mode='bilinear', padding_mode='border', align_corners=False).view(3, M).t()
            mx = col.max(1).values; mn = col.min(1).values
            clipw = torch.where((mx > 248) | (mn < 4), torch.full_like(mx, 0.05), torch.ones_like(mx))
            qf = max(float(q_all[i]), 0.03)
            acos_w = ((acos - a.min_cos) / (1.0 - a.min_cos)).clamp(min=0.0)
            geom_ok = (zc[F0] > 0.25) & (zc[F1] > 0.25) & (zc[F2] > 0.25) & (zc[F0] < 6.0) & (zc[F1] < 6.0) & (zc[F2] < 6.0) \
                      & (bmin >= 2.0) & (acos > a.min_cos)
            border_w = ((bmin - 1.0) / 6.0).clamp(0.25, 1.0)
            wvis = (0.02 + 0.98 * vis * vis) * torch.where(inner >= 0.999, torch.ones_like(inner), torch.full_like(inner, 0.35))
            small_pen = torch.where(parea >= a.min_area, torch.ones_like(parea), (parea.clamp(min=0.02) / a.min_area) ** 1.5)
            score = (qf * qf) * (loc.clamp(min=0.08) ** 1.3) * (acos_w * acos_w) * (parea.clamp(min=0.02) ** 0.75) * wvis * clipw * border_w * small_pen
            score = torch.where(geom_ok, score * (sat_w * luma_w), torch.zeros_like(score))
            scores[k] = score.to(torch.float16).cpu().numpy()
        if (k + 1) % 50 == 0 or k + 1 == NK:
            el = time.time() - t0
            print('  kf %3d frame %4d (%d/%d)  %.1fs (%.3fs/frame, load %.1fs) gpu %.2f GB' % (k, i, k + 1, NK, el, el / (k + 1), tload, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    scores.flush(); del scores
    np.savez(os.path.join(OUT, 'kf_info_%s.npz' % a.tag), kf_frames=np.array(kf, np.int32), kstride=a.kstride, tau=tau, min_cos=a.min_cos, min_area=a.min_area)
    np.savez(os.path.join(OUT, 'frame_stats.npz'), rgb=stats_rgb, luma=stats_luma, med=stats_med, valid=stats_valid, loc=stats_loc, sat=stats_sat, q=q_all, ten=ten)
    print('saved scores_%s.npy [%d,%d]; total %.1fs' % (a.tag, NK, M, time.time() - t0))
    # quick stats
    S = np.load(os.path.join(OUT, 'scores_%s.npy' % a.tag), mmap_mode='r')
    anyv = np.zeros(M, bool); mx = np.zeros(M, np.float32)
    for k in range(NK):
        s = np.asarray(S[k]); anyv |= (s > 0); np.maximum(mx, s, out=mx)
    print('faces with any valid projection: %d (%.4f), unresolved %d' % (anyv.sum(), anyv.mean(), (~anyv).sum()))
    print('max unary percentiles:', np.round(np.percentile(mx[anyv], [1, 10, 50, 90, 99]), 4))


if __name__ == '__main__':
    main()
