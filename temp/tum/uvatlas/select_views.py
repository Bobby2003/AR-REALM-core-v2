"""Per-FACE best-view selection for the TUM fr1_room fine reconstruction (GPU, torch).

For every triangle of temp/tum/recon/room_fine.npz we scan all 1362 registered frames and score
how good a photo-texture source the frame is for that face:
  - all 3 vertices project inside the frame (2 px margin), z in [0.25, 6.0] m
  - visibility by depth test at 7 barycentric samples (3 verts + centroid + 3 inner points):
        |z_vertex - depth_pixel| <= tau   (tau = 3.5 cm)
  - projected triangle area (px^2)  -> texel density, prefers close views
  - frontal: |n . viewdir|          -> prefers less oblique views
  - frame sharpness (Tenengrad, diag.npz sharp_ten percentile-normalised, squared)
  - local sharpness map at the centroid (Sobel magnitude 7x7 blur / frame median)
  - saturation penalty, image-border penalty

Three tiers:  T0 inner 4/4 samples visible; T1 >=5/7 visible; T2 any valid projection (no vis test).
Best-scoring view per tier is kept; final view = T0 if any else T1 if any else T2.

Outputs temp/tum/uvatlas/faces_best.npz:
  view int16[M] (frame index), score f32[M], vis f32[M] (0..1), parea f32[M] px^2, acos f32[M], tier u8[M]
  and frame_stats.npz (mean RGB/luma of depth-valid pixels per frame).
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
    """tmap: [H,W] (or [C,H,W] as [1,C,H,W]) gpu tensor; u,v: [K] pixel coords (OpenCV, centre=integer)."""
    gx = 2.0 * (u + 0.5) / W - 1.0
    gy = 2.0 * (v + 0.5) / H - 1.0
    grid = torch.stack([gx, gy], -1).view(1, -1, 1, 2)
    r = Fn.grid_sample(tmap, grid, mode=mode, padding_mode='border', align_corners=False)
    return r.view(*r.shape[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=float, default=0.035)
    ap.add_argument('--min-cos', type=float, default=0.12)
    ap.add_argument('--min-area', type=float, default=1.5)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--end', type=int, default=-1)
    ap.add_argument('--save-every', type=int, default=200)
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
        ar2 = torch.linalg.norm(ng, dim=1)  # 2*area
        fn = ng / ar2.clamp(min=1e-12)[:, None]
        fn = torch.where((ar2 > 1e-12)[:, None], fn, torch.tensor([0.0, 0.0, 1.0], device=dev))
        Pc = (v0 + v1 + v2) / 3.0
        # inner barycentric samples (0.6,0.2,0.2), (0.2,0.6,0.2), (0.2,0.2,0.6)
        Q1 = 0.6 * v0 + 0.2 * v1 + 0.2 * v2
        Q2 = 0.2 * v0 + 0.6 * v1 + 0.2 * v2
        Q3 = 0.2 * v0 + 0.2 * v1 + 0.6 * v2
    del v0, v1, v2, ng
    # accumulator tensors (tiers 0,1,2)
    best_score = [torch.zeros((M,), device=dev) for _ in range(3)]
    best_view = [torch.full((M,), -1, dtype=torch.int32, device=dev) for _ in range(3)]
    best_vis = [torch.zeros((M,), device=dev) for _ in range(3)]
    best_inner = [torch.zeros((M,), device=dev) for _ in range(3)]
    best_parea = [torch.zeros((M,), device=dev) for _ in range(3)]
    best_acos = [torch.zeros((M,), device=dev) for _ in range(3)]
    all_f = list(range(0, len(poses) if a.end < 0 else a.end, a.step))
    stats_rgb = np.zeros((len(poses), 3), np.float32)
    stats_luma = np.zeros((len(poses),), np.float32)
    stats_med = np.zeros((len(poses),), np.float32)
    stats_valid = np.zeros((len(poses),), np.float32)
    tau = a.tau
    t0 = time.time(); tload = 0.0
    for k, i in enumerate(all_f):
        tl = time.time()
        rgb = load_rgb(i, rpaths)
        depth = load_depth_m(i, dpaths)
        locw = local_sharpness_map(rgb)
        # frame exposure stats over depth-valid pixels
        dv = depth > 0
        stats_valid[i] = dv.mean()
        if dv.any():
            px = rgb[dv].astype(np.float32)
            stats_rgb[i] = px.mean(0)
            stats_luma[i] = float(px.mean())
            stats_med[i] = float(np.median(px.mean(1)))
        tload += time.time() - tl
        T = torch.from_numpy(poses[i]).to(dev); R = T[:3, :3]; t = T[:3, 3]
        with torch.no_grad():
            dsurf = torch.from_numpy(depth).to(dev).view(1, 1, H, W)
            # ---- vertices
            pc = (Vt - t) @ R
            x = pc[:, 0]; y = pc[:, 1]; zc = pc[:, 2]; zs = zc.clamp(min=1e-4)
            u = fx * x / zs + cx; v = fy * y / zs + cy
            inb = (zc > 0.25) & (zc < 6.0) & (u >= 1.0) & (u <= W - 2.0) & (v >= 1.0) & (v <= H - 2.0)
            ds = sample_map(dsurf, u, v, 'nearest').view(NV)
            sup_v = inb & (ds > 0.05) & ((zc - ds).abs() <= tau)
            sv0 = sup_v[F0].float(); sv1 = sup_v[F1].float(); sv2 = sup_v[F2].float()
            # ---- centroids + inner samples
            def proj_sup(P):
                pp = (P - t) @ R
                zz = pp[:, 2]; zs_ = zz.clamp(min=1e-4)
                uu = fx * pp[:, 0] / zs_ + cx; vv = fy * pp[:, 1] / zs_ + cy
                ok = (zz > 0.25) & (zz < 6.0) & (uu >= 1.0) & (uu <= W - 2.0) & (vv >= 1.0) & (vv <= H - 2.0)
                dd = sample_map(dsurf, uu, vv, 'nearest').view(M)
                sp = ok & (dd > 0.05) & ((zz - dd).abs() <= tau)
                return uu, vv, ok, sp
            uc, vc, okc, sup_c = proj_sup(Pc)
            _, _, ok1, sup_1 = proj_sup(Q1)
            _, _, ok2, sup_2 = proj_sup(Q2)
            _, _, ok3, sup_3 = proj_sup(Q3)
            vis_cnt = sv0 + sv1 + sv2 + sup_c.float() + sup_1.float() + sup_2.float() + sup_3.float()
            inner_cnt = sup_c.float() + sup_1.float() + sup_2.float() + sup_3.float()
            vis = vis_cnt / 7.0
            inner = inner_cnt / 4.0
            # ---- per-face projected triangle in image coords
            u0 = u[F0]; v0 = v[F0]; u1 = u[F1]; v1 = v[F1]; u2 = u[F2]; v2 = v[F2]
            parea = 0.5 * ((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)).abs()
            bmin = torch.minimum(torch.minimum(torch.minimum(u0, v0), torch.minimum(W - 1 - u0, H - 1 - v0)),
                                 torch.minimum(torch.minimum(u1, v1), torch.minimum(W - 1 - u1, H - 1 - v1)))
            bmin = torch.minimum(bmin, torch.minimum(torch.minimum(u2, v2), torch.minimum(W - 1 - u2, H - 1 - v2)))
            bmin = torch.minimum(bmin, torch.minimum(torch.minimum(uc, vc), torch.minimum(W - 1 - uc, H - 1 - vc)))
            c0 = fn[:, 0] * (t[0] - Pc[:, 0]) + fn[:, 1] * (t[1] - Pc[:, 1]) + fn[:, 2] * (t[2] - Pc[:, 2])
            dist = torch.sqrt(((t - Pc) ** 2).sum(1)).clamp(min=1e-4)
            acos = (c0.abs() / dist)
            # ---- local sharpness & colour at centroid
            loc = sample_map(torch.from_numpy(locw).to(dev).view(1, 1, H, W), uc, vc, 'bilinear').view(M)
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float().view(1, 3, H, W)
            gx_ = 2.0 * (uc + 0.5) / W - 1.0; gy_ = 2.0 * (vc + 0.5) / H - 1.0
            gridc = torch.stack([gx_, gy_], -1).view(1, M, 1, 2)
            col = Fn.grid_sample(rgb_t, gridc, mode='bilinear', padding_mode='border', align_corners=False).view(3, M).t()
            mx = col.max(1).values; mn = col.min(1).values
            clipw = torch.where((mx > 248) | (mn < 4), torch.full_like(mx, 0.05), torch.ones_like(mx))
            # ---- geometry validity and score
            qf = max(float(q_all[i]), 0.03)
            acos_w = ((acos - a.min_cos) / (1.0 - a.min_cos)).clamp(min=0.0)
            geom_ok = (zc[F0] > 0.25) & (zc[F1] > 0.25) & (zc[F2] > 0.25) & (zc[F0] < 6.0) & (zc[F1] < 6.0) & (zc[F2] < 6.0) \
                      & (bmin >= 2.0) & (acos > a.min_cos)
            border_w = ((bmin - 1.0) / 6.0).clamp(0.25, 1.0)
            visw = 0.25 + 0.75 * vis * vis
            base = (qf * qf) * (loc.clamp(min=0.08) ** 1.3) * (acos_w * acos_w) * (parea.clamp(min=0.05) ** 0.75) * visw * clipw * border_w
            cand0 = geom_ok & (parea >= a.min_area) & (inner >= 0.999)
            cand1 = geom_ok & (parea >= a.min_area) & (vis_cnt >= 5)
            cand2 = geom_ok & (parea >= 0.05)
            for ti, cand in enumerate((cand0, cand1, cand2)):
                sc = torch.where(cand, base, torch.zeros_like(base))
                upd = sc > best_score[ti]
                if upd.any():
                    best_score[ti][upd] = sc[upd]
                    best_view[ti][upd] = i
                    best_vis[ti][upd] = vis[upd]
                    best_inner[ti][upd] = inner[upd]
                    best_parea[ti][upd] = parea[upd]
                    best_acos[ti][upd] = acos[upd]
        if (k + 1) % 100 == 0 or k + 1 == len(all_f):
            el = time.time() - t0
            print('  frame %4d (%d/%d)  %.1fs (%.3fs/frame, load %.1fs) gpu %.2f GB' % (i, k + 1, len(all_f), el, el / (k + 1), tload, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    # merge tiers
    view = np.full(M, -1, np.int16); score = np.zeros(M, np.float32); viso = np.zeros(M, np.float32); innero = np.zeros(M, np.float32)
    pareao = np.zeros(M, np.float32); acoso = np.zeros(M, np.float32); tier = np.full(M, 255, np.uint8)
    for ti in (2, 1, 0):
        v = best_view[ti].cpu().numpy(); ok = v >= 0
        view[ok] = v[ok].astype(np.int16); score[ok] = best_score[ti].cpu().numpy()[ok]
        viso[ok] = best_vis[ti].cpu().numpy()[ok]; innero[ok] = best_inner[ti].cpu().numpy()[ok]
        pareao[ok] = best_parea[ti].cpu().numpy()[ok]; acoso[ok] = best_acos[ti].cpu().numpy()[ok]
        tier[ok] = ti
    np.savez(os.path.join(OUT, 'faces_best.npz'), view=view, score=score, vis=viso, inner=innero, parea=pareao, acos=acoso, tier=tier)
    np.savez(os.path.join(OUT, 'frame_stats.npz'), rgb=stats_rgb, luma=stats_luma, med=stats_med, valid=stats_valid, q=q_all, ten=ten)
    print('saved faces_best.npz; total %.1fs' % (time.time() - t0))
    print('tier histogram (0 best,1,2,255 none):', np.bincount(tier.astype(np.int64), minlength=256)[[0, 1, 2, 255]].tolist())
    print('unresolved faces:', int((view < 0).sum()), 'unique views used (all tiers):', len(np.unique(view[view >= 0])))
    for ti in (0, 1, 2):
        print('  tier%d unique views %d' % (ti, len(np.unique(best_view[ti].cpu().numpy()[best_view[ti].cpu().numpy() >= 0]))))
    print('vis mean %.3f  parea mean %.2f med %.2f  acos mean %.3f  score mean %.3g' % (viso.mean(), pareao.mean(), np.median(pareao), acoso.mean(), score.mean()))


if __name__ == '__main__':
    main()
