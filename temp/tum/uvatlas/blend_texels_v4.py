"""Atlas v4: spatially-adaptive, depth-residual-weighted multi-view texel fusion.

Stage 'pre'  (cached): rasterise charts -> P,N (3D point / normal per covered texel; saved _v4_geom.npz);
   pass A with broad weights (exponent 1, depth-residual Gaussian sigma_d) -> weighted mean1, colour std sigma1
   (view-disagreement), top-view gradient magnitude (Sobel of its RGB at the texel), top weight share, edge indicator;
   saved _v4_passA.npz.
Stage 'final': adaptive exponent gamma per texel = flat + (edge - flat) * edge^p ; pass B:
   w_i = (8 * base_score_i)^gamma * exp(-(z-d)^2/sigma_d^2) * clipw_i * cauchy_i(mean1, gate1)
   colour = sum w_i c_i / sum w_i.  Saves _v4_blend_cache_<tag>.npz (or --cache-out).

base_score_i = (0.04+q_frame^2) * loc_sharp^1.3 * cosw^1.5 * clamp(1.8/z,0.35,1.6) * frame_quality * luma_w
cosw = clamp((|n.(cam-P)|/dist - 0.05)/0.95, 0, 1);  vis: inside, |z-depth|<=tau.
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


def grad_map(rgb_u8):
    g = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


@njit(cache=True)
def raster_chart(px, py, fids, w, h, fid_out, b1_out, b2_out, eps):
    k = px.shape[0]
    for t in range(k):
        x0 = px[t, 0]; y0 = py[t, 0]; x1 = px[t, 1]; y1 = py[t, 1]; x2 = px[t, 2]; y2 = py[t, 2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        minx = min(x0, x1, x2); maxx = max(x0, x1, x2); miny = min(y0, y1, y2); maxy = max(y0, y1, y2)
        ix0 = int(math.floor(minx)); ix1 = int(math.ceil(maxx)); iy0 = int(math.floor(miny)); iy1 = int(math.ceil(maxy))
        if ix0 < 0: ix0 = 0
        if iy0 < 0: iy0 = 0
        if ix1 > w - 1: ix1 = w - 1
        if iy1 > h - 1: iy1 = h - 1
        if ix0 > ix1 or iy0 > iy1:
            continue
        inv = 1.0 / den; fid = fids[t]
        for iy in range(iy0, iy1 + 1):
            dy = iy - y2
            for ix in range(ix0, ix1 + 1):
                dx = ix - x2
                l0 = ((y1 - y2) * dx + (x2 - x1) * dy) * inv
                l1 = ((y2 - y0) * dx + (x0 - x2) * dy) * inv
                l2 = 1.0 - l0 - l1
                if l0 >= -eps and l1 >= -eps and l2 >= -eps:
                    fid_out[iy, ix] = fid; b1_out[iy, ix] = l1; b2_out[iy, ix] = l2


def geometry():
    """rasterise all charts -> aty, atx, chart, P, N (float32 arrays)."""
    z = np.load(os.path.join(RECON, 'room_fine.npz'))
    V = np.ascontiguousarray(z['V'], np.float32); F = np.ascontiguousarray(z['F'], np.int64); M = len(F)
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(np.float64); poses = an['poses'].astype(np.float32)
    fx, fy, cx, cy = [float(x) for x in K]
    view = np.load(os.path.join(OUT, 'view_final.npy')).astype(np.int16)
    comp = np.load(os.path.join(OUT, 'comp_final.npy')).astype(np.int32)
    ch = np.load(os.path.join(OUT, 'chart_info.npz'))
    sx0 = ch['src_x0'].astype(np.int32); sy0 = ch['src_y0'].astype(np.int32)
    rw = (ch['src_x1'] - ch['src_x0'] + 1).astype(np.int32); rh = (ch['src_y1'] - ch['src_y0'] + 1).astype(np.int32)
    posx = ch['atlas_x'].astype(np.int32); posy = ch['atlas_y'].astype(np.int32); PAD = int(ch['pad']); AW = int(ch['atlas_w']); AH = int(ch['atlas_h'])
    nc = len(sx0)
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    ng = np.cross(v1 - v0, v2 - v0); ar = np.linalg.norm(ng, axis=1); fn = ng / np.maximum(ar, 1e-12)[:, None]
    fn[ar < 1e-12] = np.array([0.0, 0.0, 1.0], np.float32); fn = fn.astype(np.float32)
    U = np.zeros((M, 3), np.float32); Vp = np.zeros((M, 3), np.float32)
    for v in np.unique(view):
        if v < 0: continue
        idx = np.nonzero(view == v)[0]
        T = poses[v]; Rm = T[:3, :3]; t = T[:3, 3]
        p = V[F[idx]]; pc = (p - t) @ Rm
        zc = pc[:, :, 2]; zs = np.maximum(zc, 1e-3)
        U[idx] = fx * pc[:, :, 0] / zs + cx; Vp[idx] = fy * pc[:, :, 1] / zs + cy
    Uc = np.clip(U, 0, W - 1); Vc = np.clip(Vp, 0, H - 1)
    order = np.argsort(comp, kind='stable'); starts = np.searchsorted(comp[order], np.arange(nc + 1))
    aty_l = []; atx_l = []; P_l = []; N_l = []; chart_l = []
    for c in range(nc):
        fs_ = order[starts[c]:starts[c + 1]]; w = int(rw[c]); h = int(rh[c])
        px = np.ascontiguousarray(Uc[fs_] - sx0[c], np.float32); py = np.ascontiguousarray(Vc[fs_] - sy0[c], np.float32)
        fid_out = np.full((h, w), -1, np.int32); b1o = np.zeros((h, w), np.float32); b2o = np.zeros((h, w), np.float32)
        raster_chart(px, py, fs_.astype(np.int32), w, h, fid_out, b1o, b2o, 0.02)
        dy, dx = np.nonzero(fid_out >= 0)
        if len(dy) == 0: continue
        fid = fid_out[dy, dx].astype(np.int64); b1 = b1o[dy, dx]; b2 = b2o[dy, dx]; b0 = 1.0 - b1 - b2
        ft = F[fid]
        P = b0[:, None] * V[ft[:, 0]] + b1[:, None] * V[ft[:, 1]] + b2[:, None] * V[ft[:, 2]]
        P_l.append(P.astype(np.float32)); N_l.append(fn[fid])
        aty_l.append(posy[c] + PAD + dy.astype(np.int32)); atx_l.append(posx[c] + PAD + dx.astype(np.int32))
        chart_l.append(np.full(len(dy), c, np.int32))
    return dict(aty=np.concatenate(aty_l), atx=np.concatenate(atx_l), P=np.concatenate(P_l), N=np.concatenate(N_l), chart=np.concatenate(chart_l), AW=AW, AH=AH)


def load_stats():
    fs = np.load(os.path.join(OUT, 'frame_stats.npz'))
    frame_rgb = fs['rgb']; frame_valid = fs['valid']; frame_sat = fs['sat']; frame_q = fs['q']
    kframes = list(range(0, 1362, 5))
    view = np.load(os.path.join(OUT, 'view_final.npy'))
    used_views = np.unique(view); used_views = used_views[used_views >= 0]
    target_rgb = np.median(frame_rgb[used_views], axis=0).astype(np.float32)
    gains = {}
    for i in kframes:
        g = target_rgb / np.maximum(frame_rgb[i], 1.0) if frame_valid[i] > 0 else np.ones(3, np.float32)
        gains[i] = np.clip(g, 0.55, 1.9).astype(np.float32)
    return kframes, frame_sat, frame_q, gains, target_rgb


def stage_pre(a, dev):
    t0 = time.time()
    G = geometry()
    P = G['P']; N = G['N']; aty = G['aty']; atx = G['atx']; chart = G['chart']; Tn = len(aty)
    np.savez(os.path.join(OUT, '_v4_geom.npz'), aty=aty, atx=atx, chart=chart, P=P, N=N)
    print('geometry saved: T=%d (%.1fs)' % (Tn, time.time() - t0), flush=True)
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(np.float64); poses = an['poses'].astype(np.float32); rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = [float(x) for x in K]
    kframes, frame_sat, frame_q, gains, target_rgb = load_stats()
    Pg = torch.from_numpy(P).to(dev); Ng = torch.from_numpy(N).to(dev)
    sum_w = torch.zeros(Tn, device=dev); sum_wc = torch.zeros((Tn, 3), device=dev); sum_wc2 = torch.zeros((Tn, 3), device=dev)
    topw = torch.zeros(Tn, device=dev); top_grad = torch.zeros(Tn, device=dev); top_view = torch.full((Tn,), -1, dtype=torch.int16, device=dev)
    tau = a.tau; sig_d = a.sigma_d; sd2 = sig_d * sig_d
    t1 = time.time()
    for k, i in enumerate(kframes):
        rgb = pread_rgb(i, rpaths); depth = load_depth_m(i, dpaths); locw = local_sharpness_map(rgb); gr = grad_map(rgb)
        with torch.no_grad():
            T = torch.from_numpy(poses[i]).to(dev); R = T[:3, :3]; t = T[:3, 3]
            rawg = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float().view(1, 3, H, W)
            dg = torch.from_numpy(depth).to(dev).view(1, 1, H, W); lg = torch.from_numpy(locw).to(dev).view(1, 1, H, W); gg = torch.from_numpy(gr).to(dev).view(1, 1, H, W)
            pc = (Pg - t) @ R
            x = pc[:, 0]; y = pc[:, 1]; z = pc[:, 2]; zs = z.clamp(min=1e-4)
            u = fx * x / zs + cx; v = fy * y / zs + cy
            ok = (z > 0.25) & (z < 6.0) & (u >= 1.0) & (u <= W - 2.0) & (v >= 1.0) & (v <= H - 2.0)
            gx = 2.0 * (u + 0.5) / W - 1.0; gy = 2.0 * (v + 0.5) / H - 1.0
            grid = torch.stack([gx, gy], -1).view(1, Tn, 1, 2)
            ds = Fn.grid_sample(dg, grid, mode='nearest', padding_mode='border', align_corners=False).view(Tn)
            r = z - ds
            vis = ok & (ds > 0.05) & (r.abs() <= tau)
            gw = torch.exp(-(r * r) / sd2)
            tv = t - Pg; dist = torch.sqrt((tv * tv).sum(1)).clamp(min=1e-4)
            cos = (Ng * tv).sum(1).abs() / dist
            cosw = ((cos - 0.05) / 0.95).clamp(min=0.0)
            loc = Fn.grid_sample(lg, grid, mode='bilinear', padding_mode='border', align_corners=False).view(Tn)
            grad_s = Fn.grid_sample(gg, grid, mode='bilinear', padding_mode='border', align_corners=False).view(Tn)
            c_raw = Fn.grid_sample(rawg, grid, mode='bilinear', padding_mode='border', align_corners=False).view(3, Tn).t()
            mx = c_raw.max(1).values; mn = c_raw.min(1).values
            clipw = torch.where((mx > 244) | (mn < 6), torch.full_like(mx, 0.04), torch.ones_like(mx))
            qf = max(float(frame_q[i]), 0.03)
            satf = float(frame_sat[i]); fw = float(np.clip(1.0 - 1.0 * satf, 0.25, 1.0))
            luma_i = float(rgb[depth > 0].mean()) if (depth > 0).any() else 130.0
            lw = float(np.clip(0.70 + 0.30 * min(1.0, luma_i / 130.0), 0.70, 1.0))
            base = torch.where(vis & (cosw > 0), (0.04 + qf * qf) * loc.clamp(min=0.08).pow(1.3) * cosw.pow(1.5) * (1.8 / zs).clamp(0.35, 1.6) * (fw * lw), torch.zeros_like(loc))
            w = base * clipw * gw
            c = c_raw * torch.from_numpy(gains[i]).to(dev)[None, :]
            sum_w += w; wc = c * w[:, None]; sum_wc += wc; sum_wc2 += wc * c
            better = w > topw
            if better.any():
                topw = torch.where(better, w, topw); top_grad = torch.where(better, grad_s, top_grad); top_view = torch.where(better, torch.full_like(top_view, i), top_view)
            del pc, x, y, z, zs, u, v, ok, gx, gy, grid, ds, r, vis, gw, tv, dist, cos, cosw, loc, grad_s, c_raw, mx, mn, clipw, base, w, c, wc, better
        if (k + 1) % 60 == 0 or k + 1 == len(kframes):
            print('  pre passA view %3d/%d %.1fs' % (k + 1, len(kframes), time.time() - t1), flush=True)
    inv = 1.0 / sum_w.clamp(min=1e-30)
    mean1 = sum_wc * inv[:, None]
    var = (sum_wc2 * inv[:, None] - mean1 * mean1).clamp(min=0.0)
    sigma1 = var.max(dim=1).values.sqrt()
    share = topw * inv
    validA = sum_w > 1e-20
    # edge indicator: (a) top-view gradient magnitude, (b) inter-view colour disagreement sigma1
    e_grad = ((top_grad - a.g_lo) / a.g_scale).clamp(0.0, 1.0)
    e_sig = ((sigma1 - a.s_lo) / a.s_scale).clamp(0.0, 1.0) * a.s_weight
    edge = torch.maximum(e_grad, e_sig).clamp(0.0, 1.0)
    gate1 = torch.maximum(torch.full_like(sigma1, a.gate), sigma1 * a.gate_k)
    np.savez(os.path.join(OUT, '_v4_passA.npz'),
             mean1=mean1.cpu().numpy().astype(np.float32), sigma1=sigma1.cpu().numpy().astype(np.float32), top_grad=top_grad.cpu().numpy().astype(np.float32),
             share=share.cpu().numpy().astype(np.float32), edge=edge.cpu().numpy().astype(np.float32), gate1=gate1.cpu().numpy().astype(np.float32), validA=validA.cpu().numpy())
    ed = edge.cpu().numpy(); sg = sigma1.cpu().numpy(); tg = top_grad.cpu().numpy()
    st = dict(T=int(Tn), validA=int(validA.sum()), sigma1_p=[float(x) for x in np.percentile(sg[validA.cpu().numpy()], [10, 25, 50, 75, 90, 95])],
              top_grad_p=[float(x) for x in np.percentile(tg[validA.cpu().numpy()], [10, 25, 50, 75, 90, 95])],
              edge_mean=float(ed.mean()), edge_frac_gt25=float((ed > 0.25).mean()), edge_frac_gt50=float((ed > 0.5).mean()), edge_frac_gt75=float((ed > 0.75).mean()),
              tau=tau, sigma_d=sig_d, g_lo=a.g_lo, g_scale=a.g_scale, s_lo=a.s_lo, s_scale=a.s_scale, s_weight=a.s_weight, gate=a.gate, gate_k=a.gate_k,
              n_keyframes=len(kframes), time_s=float(time.time() - t0))
    json.dump(st, open(os.path.join(OUT, '_v4_passA_stats.json'), 'w'), indent=1)
    print('passA done %.1fs; validA %d/%d; sigma1 p50/p90 %.1f/%.1f; top_grad p50/p90 %.1f/%.1f; edge mean %.3f frac>0.5 %.3f frac>0.75 %.3f' % (
        time.time() - t0, int(validA.sum()), Tn, st['sigma1_p'][2], st['sigma1_p'][4], st['top_grad_p'][2], st['top_grad_p'][4], st['edge_mean'], st['edge_frac_gt50'], st['edge_frac_gt75']), flush=True)


def stage_final(a, dev):
    t0 = time.time()
    Gm = np.load(os.path.join(OUT, '_v4_geom.npz'))
    P_tex = Gm['P']; N_tex = Gm['N']; aty = Gm['aty']; atx = Gm['atx']; chart_id = Gm['chart']; Tn = len(aty)
    A = np.load(os.path.join(OUT, '_v4_passA.npz'))
    mean1 = torch.from_numpy(A['mean1']).to(dev); sigma1 = torch.from_numpy(A['sigma1']).to(dev); edge = torch.from_numpy(A['edge']).to(dev); gate1 = torch.from_numpy(A['gate1']).to(dev)
    gate2 = gate1 * gate1
    gamma = a.flat + (a.edge - a.flat) * edge.pow(a.epow)
    print('stage final: gamma flat %.2f edge %.2f epow %.1f -> gamma mean %.2f (p10 %.2f p50 %.2f p90 %.2f p99 %.2f)' % (
        a.flat, a.edge, a.epow, float(gamma.mean()), float(gamma.quantile(0.1)), float(gamma.quantile(0.5)), float(gamma.quantile(0.9)), float(gamma.quantile(0.99))), flush=True)
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(np.float64); poses = an['poses'].astype(np.float32); rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = [float(x) for x in K]
    kframes, frame_sat, frame_q, gains, target_rgb = load_stats()
    Pg = torch.from_numpy(P_tex).to(dev); Ng = torch.from_numpy(N_tex).to(dev)
    sum_w = torch.zeros(Tn, device=dev); sum_wc = torch.zeros((Tn, 3), device=dev)
    tau = a.tau; sd2 = a.sigma_d * a.sigma_d
    t1 = time.time()
    for k, i in enumerate(kframes):
        rgb = pread_rgb(i, rpaths); depth = load_depth_m(i, dpaths); locw = local_sharpness_map(rgb)
        with torch.no_grad():
            T = torch.from_numpy(poses[i]).to(dev); R = T[:3, :3]; t = T[:3, 3]
            rawg = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float().view(1, 3, H, W)
            dg = torch.from_numpy(depth).to(dev).view(1, 1, H, W); lg = torch.from_numpy(locw).to(dev).view(1, 1, H, W)
            pc = (Pg - t) @ R
            x = pc[:, 0]; y = pc[:, 1]; z = pc[:, 2]; zs = z.clamp(min=1e-4)
            u = fx * x / zs + cx; v = fy * y / zs + cy
            ok = (z > 0.25) & (z < 6.0) & (u >= 1.0) & (u <= W - 2.0) & (v >= 1.0) & (v <= H - 2.0)
            gx = 2.0 * (u + 0.5) / W - 1.0; gy = 2.0 * (v + 0.5) / H - 1.0
            grid = torch.stack([gx, gy], -1).view(1, Tn, 1, 2)
            ds = Fn.grid_sample(dg, grid, mode='nearest', padding_mode='border', align_corners=False).view(Tn)
            r = z - ds
            vis = ok & (ds > 0.05) & (r.abs() <= tau)
            gw = torch.exp(-(r * r) / sd2)
            tv = t - Pg; dist = torch.sqrt((tv * tv).sum(1)).clamp(min=1e-4)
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
            base = torch.where(vis & (cosw > 0), (0.04 + qf * qf) * loc.clamp(min=0.08).pow(1.3) * cosw.pow(1.5) * (1.8 / zs).clamp(0.35, 1.6) * (fw * lw), torch.zeros_like(loc))
            bs = (base * 8.0).clamp(min=0.05, max=1e4)
            c = c_raw * torch.from_numpy(gains[i]).to(dev)[None, :]
            d2 = ((c - mean1) ** 2).max(1).values.clamp(min=0.0)
            fac = gate2 / (gate2 + d2)
            w = bs.pow(gamma) * clipw * gw * fac
            w = torch.where(base > 0, w, torch.zeros_like(w))
            sum_w += w; sum_wc += c * w[:, None]
            del pc, x, y, z, zs, u, v, ok, gx, gy, grid, ds, r, vis, gw, tv, dist, cos, cosw, loc, c_raw, mx, mn, clipw, base, bs, c, d2, fac, w
        if (k + 1) % 60 == 0 or k + 1 == len(kframes):
            print('  final passB view %3d/%d %.1fs' % (k + 1, len(kframes), time.time() - t1), flush=True)
    valid = sum_w > 1e-20
    col = sum_wc / sum_w.clamp(min=1e-30)[:, None]
    col = torch.where(valid[:, None], col, torch.zeros_like(col))
    col_np = col.clamp(0, 255).round().to(torch.uint8).cpu().numpy(); valid_np = valid.cpu().numpy()
    out = a.cache_out if a.cache_out else ('_v4_blend_cache_%s.npz' % a.tag)
    np.savez(os.path.join(OUT, out), aty=aty, atx=atx, rgb=col_np, valid=valid_np, chart=chart_id,
             note=np.array('v4 adaptive: flat=%.2f edge=%.2f epow=%.2f sigma_d=%.4f tau=%.3f' % (a.flat, a.edge, a.epow, a.sigma_d, a.tau)))
    st = dict(tag=a.tag, flat=a.flat, edge=a.edge, epow=a.epow, tau=a.tau, sigma_d=a.sigma_d, out=out, T=int(Tn), valid=int(valid_np.sum()), holes=int((~valid_np).sum()),
              valid_frac=float(valid_np.mean()), blend_time_s=float(time.time() - t0), col_mean=[float(x) for x in col_np[valid_np].astype(np.float32).mean(0)])
    json.dump(st, open(os.path.join(OUT, '_v4_blend_stats_%s.json' % a.tag), 'w'), indent=1)
    print('stage final done %.1fs: valid %d/%d (%.4f), holes %d; mean RGB %s; saved %s' % (time.time() - t0, int(valid_np.sum()), Tn, valid_np.mean(), int((~valid_np).sum()), np.round(st['col_mean'], 2).tolist(), out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['pre', 'final'], required=True)
    ap.add_argument('--tau', type=float, default=0.032)
    ap.add_argument('--sigma-d', type=float, default=0.012)
    ap.add_argument('--gate', type=float, default=20.0)
    ap.add_argument('--gate-k', type=float, default=1.5)
    ap.add_argument('--g-lo', type=float, default=14.0)
    ap.add_argument('--g-scale', type=float, default=42.0)
    ap.add_argument('--s-lo', type=float, default=10.0)
    ap.add_argument('--s-scale', type=float, default=26.0)
    ap.add_argument('--s-weight', type=float, default=0.9)
    ap.add_argument('--flat', type=float, default=2.2)
    ap.add_argument('--edge', type=float, default=8.0)
    ap.add_argument('--epow', type=float, default=1.0)
    ap.add_argument('--tag', default='cand')
    ap.add_argument('--cache-out', default='')
    a = ap.parse_args()
    dev = torch.device('cuda')
    if a.stage == 'pre':
        stage_pre(a, dev)
    else:
        stage_final(a, dev)


if __name__ == '__main__':
    main()
