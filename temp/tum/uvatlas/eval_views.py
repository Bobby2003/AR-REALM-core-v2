"""Evaluate final per-face view assignment: depth-test visibility at 7 barycentric samples (3 verts + centroid + 3 inner),
projected area, viewing angle, inside-frame flags in the chosen view. Saves faces_final_metrics.npz.
"""
import os, sys, time
import numpy as np, cv2, torch
import torch.nn.functional as Fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon'); SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room'); OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
W, H = 640, 480


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def load_depth_m(i, dpaths, zmin=0.25, zmax=5.5):
    d = imread_u(os.path.join(SEQ, str(dpaths[i])))
    if d.ndim == 3: d = d[:, :, 0]
    d = d.astype(np.float32) * (0.2 / 1000.0)
    d[(d < zmin) | (d > zmax)] = 0
    return d


def main():
    dev = torch.device('cuda')
    z = np.load(os.path.join(RECON, 'room_fine.npz'))
    V = np.ascontiguousarray(z['V'], np.float32); F = np.ascontiguousarray(z['F'], np.int64); M = len(F)
    an = np.load(os.path.join(RECON, 'assoc.npz')); fx, fy, cx, cy = [float(x) for x in an['K']]; poses = an['poses'].astype(np.float32); dpaths = an['dpaths']
    view = np.load(os.path.join(OUT, 'view_final.npy')).astype(np.int64)
    Vt = torch.from_numpy(V).to(dev)
    vis7 = np.zeros(M, np.uint8); inner4 = np.zeros(M, np.uint8); parea = np.zeros(M, np.float32); acos_o = np.zeros(M, np.float32)
    inside_all = np.zeros(M, bool); zmin_o = np.zeros(M, np.float32); zmax_o = np.zeros(M, np.float32); dist_o = np.zeros(M, np.float32)
    tau = 0.035
    t0 = time.time()
    for v in np.unique(view):
        if v < 0: continue
        idx = np.nonzero(view == v)[0]
        with torch.no_grad():
            T = torch.from_numpy(poses[v]).to(dev); R = T[:3, :3]; t = T[:3, 3]
            d = torch.from_numpy(load_depth_m(int(v), dpaths)).to(dev).view(1, 1, H, W)
            f = torch.from_numpy(np.ascontiguousarray(F[idx])).to(dev)
            p3 = Vt[f]  # [k,3,3]
            def proj(P):
                pc = (P - t) @ R
                zz = pc[..., 2]; zs = zz.clamp(min=1e-4)
                u = fx * pc[..., 0] / zs + cx; w = fy * pc[..., 1] / zs + cy
                ok = (zz > 0.25) & (zz < 6.0) & (u >= 1.0) & (u <= W - 2.0) & (w >= 1.0) & (w <= H - 2.0)
                gx = 2.0 * (u + 0.5) / W - 1.0; gy = 2.0 * (w + 0.5) / H - 1.0
                grid = torch.stack([gx, gy], -1).reshape(1, -1, 1, 2)
                ds = Fn.grid_sample(d, grid, mode='nearest', padding_mode='border', align_corners=False).reshape(-1, *P.shape[1:-1])
                sup = ok & (ds > 0.05) & ((zz - ds).abs() <= tau)
                return u, w, zz, ok, sup
            u, w, zz, ok, sup = proj(p3)  # [k,3]
            Pc = (p3[:, 0] + p3[:, 1] + p3[:, 2]) / 3.0
            Q1 = 0.6 * p3[:, 0] + 0.2 * p3[:, 1] + 0.2 * p3[:, 2]
            Q2 = 0.2 * p3[:, 0] + 0.6 * p3[:, 1] + 0.2 * p3[:, 2]
            Q3 = 0.2 * p3[:, 0] + 0.2 * p3[:, 1] + 0.6 * p3[:, 2]
            sc = proj(Pc)[4]; s1 = proj(Q1)[4]; s2 = proj(Q2)[4]; s3 = proj(Q3)[4]
            ic = sc.float() + s1.float() + s2.float() + s3.float()
            vc = sup.float().sum(1) + ic
            vis7[idx] = vc.round().cpu().numpy().astype(np.uint8)
            inner4[idx] = ic.round().cpu().numpy().astype(np.uint8)
            u0, u1, u2 = u[:, 0], u[:, 1], u[:, 2]; w0, w1, w2 = w[:, 0], w[:, 1], w[:, 2]
            parea[idx] = (0.5 * ((u1 - u0) * (w2 - w0) - (u2 - u0) * (w1 - w0)).abs()).cpu().numpy()
            inside_all[idx] = (ok.all(1)).cpu().numpy()
            zmin_o[idx] = zz.min(1).values.cpu().numpy(); zmax_o[idx] = zz.max(1).values.cpu().numpy()
            ng = torch.cross(p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0], dim=1)
            ar = torch.linalg.norm(ng, dim=1).clamp(min=1e-12)
            fn = ng / ar[:, None]
            dv = t - Pc; dist = torch.linalg.norm(dv, dim=1).clamp(min=1e-4)
            acos_o[idx] = (fn * dv).sum(1).abs().div(dist).cpu().numpy()
            dist_o[idx] = dist.cpu().numpy()
    np.savez(os.path.join(OUT, 'faces_final_metrics.npz'), vis7=vis7, inner4=inner4, parea=parea, acos=acos_o, inside_all=inside_all, zmin=zmin_o, zmax=zmax_o, dist=dist_o)
    print('metrics saved %.1fs' % (time.time() - t0))
    print('vis7 hist 0..7:', np.bincount(vis7, minlength=8).tolist())
    print('inner4 hist 0..4:', np.bincount(inner4, minlength=5).tolist())
    print('inside_all (strict 1..W-2 margin, z 0.25..6): %.4f ; zmin<=0.25: %d' % (inside_all.mean(), int((zmin_o <= 0.25).sum())))
    print('vis==0: %.4f ; vis<4: %.4f ; inner==0: %.4f ; inner<4: %.4f' % ((vis7 == 0).mean(), (vis7 < 4).mean(), (inner4 == 0).mean(), (inner4 < 4).mean()))
    print('parea: med %.2f p10 %.2f p25 %.2f ; <1.5: %.4f ; <0.5: %.4f' % (np.median(parea), np.percentile(parea, 10), np.percentile(parea, 25), (parea < 1.5).mean(), (parea < 0.5).mean()))
    print('acos: med %.3f p10 %.3f ; <0.12: %.4f' % (np.median(acos_o), np.percentile(acos_o, 10), (acos_o < 0.12).mean()))
    # cross-tab with raw unary
    rawp = os.path.join(OUT, '_raw_at_chosen.npy')
    if os.path.exists(rawp):
        raw = np.load(rawp)
        for name, m in [('raw==0', raw == 0), ('raw>0', raw > 0)]:
            print('%s n=%d: vis==0 %.3f, inner==0 %.3f, parea med %.2f, inside %.3f, acos med %.3f' % (name, m.sum(), (vis7[m] == 0).mean(), (inner4[m] == 0).mean(), np.median(parea[m]), inside_all[m].mean(), np.median(acos_o[m])))


if __name__ == '__main__':
    main()
