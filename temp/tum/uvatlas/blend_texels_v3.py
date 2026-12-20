"""Atlas v3 step 1: texel-wise multi-view photometric blending for every covered atlas texel.

For each chart texel covered by a triangle (numba rasteriser gives face id + barycentrics) we compute the exact 3D
surface point P and face normal.  Then all 273 keyframes are scanned on GPU: a view contributes if P projects inside
[1,W-2]x[1,H-2], z in [0.25,6] m and |z - depth| <= tau (3.5 cm).  Weight = frame sharpness^2 * local Sobel sharpness *
facing^1.5 * distance * frame-quality * clip penalty.  Colours are exposure/white-balance-normalised per frame (gains as
v2).  Pass 1 = weighted mean / variance; pass 2 = Cauchy robust re-weighting of samples far from the pass-1 mean
(gate = max(26, 2 sigma)).  The colour of a texel depends only on its 3D point P (not on the chart's primary view), so
adjacent charts agree across boundaries.  Texels with no valid view remain invalid and are inpainted in step 2.

Output cache temp/tum/uvatlas/_v3_blend_cache.npz:
  aty, atx int32[T] atlas coords; rgb uint8[T,3]; valid uint8[T]; nviews uint8[T]; chart int32[T];
  sumw float16? not needed.  Also selected params in _v3_blend_stats.json.
"""
import os, sys, time, argparse, json, math
import numpy as np, cv2
import torch
import torch.nn.functional as Fn
from numba import njit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon'); SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room'); OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
W, H = 640, 480


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def pread_rgb(i, rpaths):
    return imread_u(os.path.join(SEQ, str(rpaths[i])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def load_depth_m(i, dpaths, zmin=0.25, zmax=5.5):
    d = imread_u(os.path.join(SEQ, str(dpaths[i])))
    if d.ndim == 3: d = d[:, :, 0]
    d = d.astype(np.float32) * (0.2 / 1000.0)
    d[(d < zmin) | (d > zmax)] = 0
    return d


def local_sharpness_map(rgb_u8):
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    loc = cv2.blur(cv2.magnitude(gx, gy), (7, 7))
    med = float(np.median(loc)) + 1e-3
    return np.clip(loc / med, 0.08, 3.0).astype(np.float32)


@njit(cache=True)
def raster_chart(px, py, fids, w, h, fid_out, b1_out, b2_out, eps):
    k = px.shape[0]
    for t in range(k):
        x0 = px[t, 0]; y0 = py[t, 0]; x1 = px[t, 1]; y1 = py[t, 1]; x2 = px[t, 2]; y2 = py[t, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        minx = min(x0, x1, x2); maxx = max(x0, x1, x2); miny = min(y0, y1, y2); maxy = max(y0, y1, y2)
        ix0 = int(math.floor(minx)); ix1 = int(math.ceil(maxx))
        iy0 = int(math.floor(miny)); iy1 = int(math.ceil(maxy))
        if ix0 < 0: ix0 = 0
        if iy0 < 0: iy0 = 0
        if ix1 > w - 1: ix1 = w - 1
        if iy1 > h - 1: iy1 = h - 1
        if ix0 > ix1 or iy0 > iy1:
            continue
        inv = 1.0 / den
        fid = fids[t]
        for iy in range(iy0, iy1 + 1):
            dy = iy - y2
            for ix in range(ix0, ix1 + 1):
                dx = ix - x2
                l0 = ((y1 - y2) * dx + (x2 - x1) * dy) * inv
                l1 = ((y2 - y0) * dx + (x0 - x2) * dy) * inv
                l2 = 1.0 - l0 - l1
                if l0 >= -eps and l1 >= -eps and l2 >= -eps:
                    fid_out[iy, ix] = fid
                    b1_out[iy, ix] = l1
                    b2_out[iy, ix] = l2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=float, default=0.035)
    ap.add_argument('--eps', type=float, default=0.02)
    ap.add_argument('--gate', type=float, default=26.0)
    ap.add_argument('--gate-k', type=float, default=2.0)
    ap.add_argument('--beta', type=float, default=1.0, help='weight sharpening exponent: w = (sharpness*local*cos*dist*frame)^beta * clipw')
    ap.add_argument('--max-views', type=int, default=-1, help='debug: only first N keyframes')
    ap.add_argument('--out', default='_v3_blend_cache.npz')
    a = ap.parse_args()
    dev = torch.device('cuda')
    t_all = time.time()
    z = np.load(os.path.join(RECON, 'room_fine.npz'))
    V = np.ascontiguousarray(z['V'], np.float32); F = np.ascontiguousarray(z['F'], np.int64); M = len(F)
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(np.float64); poses = an['poses'].astype(np.float32); rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = [float(x) for x in K]
    view = np.load(os.path.join(OUT, 'view_final.npy')).astype(np.int16)
    comp = np.load(os.path.join(OUT, 'comp_final.npy')).astype(np.int32)
    ch = np.load(os.path.join(OUT, 'chart_info.npz'))
    sx0 = ch['src_x0'].astype(np.int32); sy0 = ch['src_y0'].astype(np.int32); rw = (ch['src_x1'] - ch['src_x0'] + 1).astype(np.int32); rh = (ch['src_y1'] - ch['src_y0'] + 1).astype(np.int32)
    posx = ch['atlas_x'].astype(np.int32); posy = ch['atlas_y'].astype(np.int32); PAD = int(ch['pad']); AW = int(ch['atlas_w']); AH = int(ch['atlas_h'])
    nc = len(sx0)
    print('charts %d, atlas %dx%d pad %d' % (nc, AW, AH, PAD), flush=True)

    # face normals (for facing weights)
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    ng = np.cross(v1 - v0, v2 - v0); ar = np.linalg.norm(ng, axis=1); fn = ng / np.maximum(ar, 1e-12)[:, None]
    fn[ar < 1e-12] = np.array([0.0, 0.0, 1.0], np.float32)
    fn = fn.astype(np.float32)

    # per-face projection into assigned view (clipped to image bounds)
    U = np.zeros((M, 3), np.float32); Vp = np.zeros((M, 3), np.float32)
    for v in np.unique(view):
        if v < 0: continue
        idx = np.nonzero(view == v)[0]
        T = poses[v]; Rm = T[:3, :3]; t = T[:3, 3]
        p = V[F[idx]]
        pc = (p - t) @ Rm
        zc = pc[:, :, 2]; zs = np.maximum(zc, 1e-3)
        U[idx] = fx * pc[:, :, 0] / zs + cx
        Vp[idx] = fy * pc[:, :, 1] / zs + cy
    Uc = np.clip(U, 0, W - 1); Vc = np.clip(Vp, 0, H - 1)

    # ---------- 1. rasterise all charts with numba: face id + barycentrics -> 3D point & normal per texel
    order = np.argsort(comp, kind='stable'); starts = np.searchsorted(comp[order], np.arange(nc + 1))
    aty_l = []; atx_l = []; P_l = []; N_l = []; chart_l = []
    t0 = time.time(); ntri = 0
    for c in range(nc):
        fs_ = order[starts[c]:starts[c + 1]]
        w = int(rw[c]); h = int(rh[c])
        px = np.ascontiguousarray(Uc[fs_] - sx0[c], np.float32)
        py = np.ascontiguousarray(Vc[fs_] - sy0[c], np.float32)
        fid_out = np.full((h, w), -1, np.int32); b1o = np.zeros((h, w), np.float32); b2o = np.zeros((h, w), np.float32)
        raster_chart(px, py, fs_.astype(np.int32), w, h, fid_out, b1o, b2o, float(a.eps))
        ntri += len(fs_)
        dy, dx = np.nonzero(fid_out >= 0)
        if len(dy) == 0: continue
        fid = fid_out[dy, dx].astype(np.int64); b1 = b1o[dy, dx]; b2 = b2o[dy, dx]; b0 = 1.0 - b1 - b2
        ft = F[fid]
        P = b0[:, None] * V[ft[:, 0]] + b1[:, None] * V[ft[:, 1]] + b2[:, None] * V[ft[:, 2]]
        P_l.append(P.astype(np.float32)); N_l.append(fn[fid])
        aty_l.append(posy[c] + PAD + dy.astype(np.int32)); atx_l.append(posx[c] + PAD + dx.astype(np.int32))
        chart_l.append(np.full(len(dy), c, np.int32))
        if (c + 1) % 1000 == 0 or c + 1 == nc:
            print('  raster chart %4d/%d  %.1fs  texels %.2fM' % (c + 1, nc, time.time() - t0, sum(len(x) for x in aty_l) / 1e6), flush=True)
    aty = np.concatenate(aty_l); atx = np.concatenate(atx_l); P_tex = np.concatenate(P_l); N_tex = np.concatenate(N_l); chart_id = np.concatenate(chart_l)
    Tn = len(aty)
    print('rasterised %d triangles -> %d covered texels (%.2fs); atlas bbox rows %d..%d cols %d..%d' % (ntri, Tn, time.time() - t0, aty.min(), aty.max(), atx.min(), atx.max()), flush=True)
    del aty_l, atx_l, P_l, N_l, chart_l, U, Vp, Uc, Vc, v0, v1, v2, ng

    # ---------- 2. multi-view photometric blending on GPU
    fs = np.load(os.path.join(OUT, 'frame_stats.npz'))
    frame_rgb = fs['rgb']; frame_valid = fs['valid']; frame_sat = fs['sat']; frame_q = fs['q']
    kframes = list(range(0, len(poses), 5))
    if a.max_views > 0: kframes = kframes[:a.max_views]
    used_views = np.unique(view); used_views = used_views[used_views >= 0]
    target_rgb = np.median(frame_rgb[used_views], axis=0).astype(np.float32)
    gains = {}
    for i in kframes:
        g = target_rgb / np.maximum(frame_rgb[i], 1.0) if frame_valid[i] > 0 else np.ones(3, np.float32)
        gains[i] = np.clip(g, 0.55, 1.9).astype(np.float32)
    print('frames %d; exposure target mean RGB %s (per-frame gains %.2f..%.2f)' % (len(kframes), np.round(target_rgb, 1).tolist(), min(g.mean() for g in gains.values()), max(g.mean() for g in gains.values())), flush=True)

    Pg = torch.from_numpy(P_tex).to(dev); Ng = torch.from_numpy(N_tex).to(dev)
    sum_w = torch.zeros(Tn, device=dev); sum_wc = torch.zeros((Tn, 3), device=dev); sum_wc2 = torch.zeros((Tn, 3), device=dev)
    tau = a.tau

    def view_pass(i, mode, mean=None, gate2=None, acc=None):
        rgb = pread_rgb(i, rpaths); depth = load_depth_m(i, dpaths); locw = local_sharpness_map(rgb)
        with torch.no_grad():
            T = torch.from_numpy(poses[i]).to(dev); R = T[:3, :3]; t = T[:3, 3]
            rawg = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float().view(1, 3, H, W)
            dg = torch.from_numpy(depth).to(dev).view(1, 1, H, W)
            lg = torch.from_numpy(locw).to(dev).view(1, 1, H, W)
            pc = (Pg - t) @ R
            x = pc[:, 0]; y = pc[:, 1]; z = pc[:, 2]; zs = z.clamp(min=1e-4)
            u = fx * x / zs + cx; v = fy * y / zs + cy
            ok = (z > 0.25) & (z < 6.0) & (u >= 1.0) & (u <= W - 2.0) & (v >= 1.0) & (v <= H - 2.0)
            gx = 2.0 * (u + 0.5) / W - 1.0; gy = 2.0 * (v + 0.5) / H - 1.0
            grid = torch.stack([gx, gy], -1).view(1, Tn, 1, 2)
            ds = Fn.grid_sample(dg, grid, mode='nearest', padding_mode='border', align_corners=False).view(Tn)
            vis = ok & (ds > 0.05) & ((z - ds).abs() <= tau)
            tv = t - Pg
            dist = torch.sqrt((tv * tv).sum(1)).clamp(min=1e-4)
            cos = (Ng * tv).sum(1).abs() / dist
            cosw = ((cos - 0.05) / 0.95).clamp(min=0.0)
            loc = Fn.grid_sample(lg, grid, mode='bilinear', padding_mode='border', align_corners=False).view(Tn)
            c_raw = Fn.grid_sample(rawg, grid, mode='bilinear', padding_mode='border', align_corners=False).view(3, Tn).t()
            mx = c_raw.max(1).values; mn = c_raw.min(1).values
            clipw = torch.where((mx > 244) | (mn < 6), torch.full_like(mx, 0.04), torch.ones_like(mx))
            qf = max(float(frame_q[i]), 0.03)
            satf = float(frame_sat[i]); fw = float(np.clip(1.0 - 1.0 * satf, 0.25, 1.0))
            luma_i = float(rgb[depth > 0].mean()) if (depth > 0).any() else 130.0
            lw = float(np.clip(0.70 + 0.30 * min(1.0, luma_i / 130.0), 0.70, 1.0))
            base_score = (0.04 + qf * qf) * loc.clamp(min=0.08).pow(1.3) * cosw.pow(1.5) * (1.8 / zs).clamp(0.35, 1.6) * (fw * lw)
            base = torch.where(vis & (cosw > 0), base_score, torch.zeros_like(loc))
            w = (base.pow(a.beta) if a.beta != 1.0 else base) * clipw
            c = c_raw * torch.from_numpy(gains[i]).to(dev)[None, :]
            if mode == 0:
                nonlocal sum_w, sum_wc, sum_wc2
                sum_w += w
                wc = c * w[:, None]
                sum_wc += wc; sum_wc2 += wc * c
            else:
                d2 = ((c - mean) ** 2).max(1).values.clamp(min=0.0)
                fac = gate2 / (gate2 + d2)
                w2 = w * fac
                acc[0] += w2; acc[1] += c * w2[:, None]
            nvis = int((w > 0).sum())
            del pc, x, y, z, zs, u, v, ok, gx, gy, grid, ds, vis, tv, dist, cos, cosw, loc, c_raw, mx, mn, clipw, base, w, c
            return nvis

    t0 = time.time()
    for k, i in enumerate(kframes):
        nvis = view_pass(i, 0)
        if (k + 1) % 20 == 0 or k + 1 == len(kframes):
            print('  pass1 view %3d/%d (frame %4d) visible texels %7d  %.1fs (%.2fs/view) gpu %.2f GB' % (k + 1, len(kframes), i, nvis, time.time() - t0, (time.time() - t0) / (k + 1), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    torch.cuda.empty_cache()
    inv = 1.0 / sum_w.clamp(min=1e-12)
    mean = sum_wc * inv[:, None]
    var = (sum_wc2 * inv[:, None] - mean * mean).clamp(min=0.0)
    sigma = var.max(dim=1).values.sqrt()
    gate = torch.maximum(torch.full_like(sigma, a.gate), sigma * a.gate_k)
    gate2 = gate * gate
    nvalid1 = int((sum_w > 1e-8).sum())
    mean_sigma_val = float(sigma[sum_w > 1e-8].mean()) if nvalid1 > 0 else 0.0
    print('pass1 done %.1fs; texels with >=1 valid view sample: %d / %d (%.4f); holes %d; mean sigma %.2f' % (time.time() - t0, nvalid1, Tn, nvalid1 / Tn, Tn - nvalid1, mean_sigma_val), flush=True)
    del sum_w, sum_wc, sum_wc2
    torch.cuda.empty_cache()
    acc = [torch.zeros(Tn, device=dev), torch.zeros((Tn, 3), device=dev)]
    t0 = time.time()
    for k, i in enumerate(kframes):
        nvis = view_pass(i, 1, mean, gate2, acc)
        if (k + 1) % 20 == 0 or k + 1 == len(kframes):
            print('  pass2 view %3d/%d (frame %4d) visible %7d  %.1fs (%.2fs/view) gpu %.2f GB' % (k + 1, len(kframes), i, nvis, time.time() - t0, (time.time() - t0) / (k + 1), torch.cuda.max_memory_allocated() / 1e9), flush=True)
    sum_w2, sum_wc2f = acc
    valid = sum_w2 > 1e-6
    col = sum_wc2f / sum_w2.clamp(min=1e-12)[:, None]
    col = torch.where(valid[:, None], col, torch.zeros_like(col))
    col_np = col.clamp(0, 255).round().to(torch.uint8).cpu().numpy()
    valid_np = valid.cpu().numpy()
    # effective number of contributing views (for diagnostics): count views with weight>0 would need extra pass; approximate by sum_w2/ (max weight) not needed
    print('pass2 done %.1fs; valid blended texels %d / %d (%.4f); holes %d (%.2f%%)' % (time.time() - t0, int(valid_np.sum()), Tn, valid_np.mean(), int((~valid_np).sum()), 100.0 * (~valid_np).mean()), flush=True)
    out_path = os.path.join(OUT, a.out)
    np.savez(out_path, aty=aty, atx=atx, rgb=col_np, valid=valid_np, chart=chart_id, nviews_note=np.array('blended over %d keyframes, tau=%.3f, gate=%.1f+%.1fx sigma' % (len(kframes), tau, a.gate, a.gate_k)))
    stats = dict(T=int(Tn), valid=int(valid_np.sum()), holes=int((~valid_np).sum()), valid_frac=float(valid_np.mean()), n_keyframes=len(kframes), tau=tau,
                 gate=a.gate, gate_k=a.gate_k, beta=a.beta, raster_eps=a.eps, target_mean_rgb=[float(x) for x in target_rgb], cache=os.path.basename(out_path),
                 blend_time_s=float(time.time() - t_all), mean_sigma=mean_sigma_val)
    json.dump(stats, open(os.path.join(OUT, '_v3_blend_stats.json'), 'w'), indent=1)
    print('saved', out_path, '%.1f MB; total %.1fs' % (os.path.getsize(out_path) / 1e6, time.time() - t_all))
    # quick colour stats of blended valid texels
    c = col_np[valid_np].astype(np.float32)
    print('blended mean RGB (before global balance): %s' % np.round(c.mean(0), 2).tolist())


if __name__ == '__main__':
    main()
