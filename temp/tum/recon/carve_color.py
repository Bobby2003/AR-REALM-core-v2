"""GPU multi-view visibility analysis + sharpest-view vertex colouring for a reconstructed mesh.

For every vertex of the TSDF mesh (world coords from temp/tum/recon/assoc.npz poses):
  - project into frames; compare camera-space depth z with measured depth d at that pixel
      support   : |z - d| <= tau_sup  (and facing camera)
      violation : z - d > tau_free     (camera looked through the vertex -> ghost / free-space evidence)
  - colour candidates (supported & facing): sample bilinear RGB, weight by frame sharpness * local sharpness *
    facing^2 * distance factor * clipping penalty; keep top-K weighted samples per vertex.
Outputs temp/tum/recon/meshes/<name>_vis.npz with per-vertex stats and colour variants, plus JSON of counts.

Usage: python carve_color.py --mesh meshes/base6_raw.npz --name base6_raw [--step 1] [--start 0] [--end -1] [--topk 4]
"""
import os, sys, time, argparse, json
import numpy as np, cv2
import torch
import torch.nn.functional as Fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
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
    # normalise by median gradient of the frame; blurry regions score < 1, crisp textured > 1
    med = float(np.median(loc)) + 1e-3
    return np.clip(loc / med, 0.08, 3.0).astype(np.float32)

def compute_vertex_normals(V, F):
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True); ln[ln < 1e-12] = 1.0
    return N / ln

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=-1)
    ap.add_argument('--topk', type=int, default=4)
    ap.add_argument('--tau-sup', type=float, default=0.030)
    ap.add_argument('--tau-free', type=float, default=0.070)
    ap.add_argument('--tau-col', type=float, default=0.030)
    ap.add_argument('--min-cos', type=float, default=0.15)
    ap.add_argument('--depth-zmax', type=float, default=5.5)
    ap.add_argument('--save-topk', type=int, default=1)
    a = ap.parse_args()
    dev = torch.device('cuda')
    mp = a.mesh if os.path.isabs(a.mesh) else os.path.join(OUT, a.mesh)
    z = np.load(mp)
    V = np.ascontiguousarray(z['V'], np.float32); Fm = z['F']
    use_decim = 0
    print('mesh', a.mesh, 'verts', len(V), 'faces', len(Fm), flush=True)
    t0 = time.time()
    Nrm = compute_vertex_normals(V.astype(np.float64), Fm.astype(np.int64)).astype(np.float32)
    print('normals %.1fs' % (time.time() - t0), flush=True)
    an = np.load(os.path.join(OUT, 'assoc.npz'))
    K = an['K'].astype(float); poses = an['poses'].astype(np.float32); rpaths = an['rpaths']; dpaths = an['dpaths']
    diag = np.load(os.path.join(OUT, 'diag.npz'))
    fx, fy, cx, cy = K
    sel = list(range(a.start, len(poses) if a.end < 0 else a.end, a.step))
    NV = len(V)
    Pg = torch.from_numpy(poses).to(dev)
    Vt = torch.from_numpy(V).to(dev)
    Nt = torch.from_numpy(Nrm).to(dev)
    K_ = a.topk
    topW = torch.zeros((NV, K_), dtype=torch.float32, device=dev)
    topC = torch.zeros((NV, K_, 3), dtype=torch.uint8, device=dev)
    supp_n = torch.zeros(NV, dtype=torch.int32, device=dev)
    viol_n = torch.zeros(NV, dtype=torch.int32, device=dev)
    supp_w = torch.zeros(NV, dtype=torch.float32, device=dev)
    view_acc = torch.zeros((NV, 3), dtype=torch.float32, device=dev)
    last_frame = torch.full((NV, K_), -1, dtype=torch.int32, device=dev)
    ten = diag['sharp_ten'].astype(np.float32)
    ten_lo = float(np.percentile(ten, 2)); ten_hi = float(np.percentile(ten, 98))
    q_all = np.clip((ten - ten_lo) / (ten_hi - ten_lo), 0.0, 1.0)
    print('frames %d (step %d), ten range %.0f..%.0f, q used' % (len(sel), a.step, ten_lo, ten_hi), flush=True)
    t0 = time.time(); tload = 0.0
    for k, i in enumerate(sel):
        tl = time.time()
        rgb = load_rgb(i, rpaths)
        depth = load_depth_m(i, dpaths, zmax=a.depth_zmax)
        locw = local_sharpness_map(rgb)
        tload += time.time() - tl
        T = Pg[i]; R = T[:3, :3]; t = T[:3, 3]
        # camera-space coords: pc = (V - t) @ R
        pc = (Vt - t) @ R
        x = pc[:, 0]; y = pc[:, 1]; zc = pc[:, 2]
        zs = zc.clamp(min=1e-4)
        u = fx * x / zs + cx; v = fy * y / zs + cy
        inb = (zc > 0.25) & (zc < a.depth_zmax + 0.5) & (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2)
        gx = 2.0 * (u + 0.5) / W - 1.0; gy = 2.0 * (v + 0.5) / H - 1.0
        grid = torch.stack([torch.where(inb, gx, torch.full_like(gx, -10.0)), torch.where(inb, gy, torch.full_like(gy, -10.0))], -1).view(1, NV, 1, 2)
        dsurf = torch.from_numpy(depth).to(dev).view(1, 1, H, W)
        ds = Fn.grid_sample(dsurf, grid, mode='nearest', padding_mode='border', align_corners=False).view(NV)
        has_d = inb & (ds > 0.05)
        delta = zc - ds
        pcn = torch.linalg.norm(pc, dim=1).clamp(min=1e-6)
        fcos = (Nt * (-pc)).sum(1) / pcn
        # support: depth agrees with this surface position (no normal-orientation assumption!
        # the TSDF marching-cubes winding is not reliable on this noisy multi-view mesh)
        sup = has_d & (delta.abs() <= a.tau_sup)
        supp_n += sup.to(torch.int32)
        supp_w += (sup.to(torch.float32) * (0.25 + q_all[i]))
        viewdir = -pc / pcn[:, None]
        view_acc += torch.where(sup[:, None], viewdir, torch.zeros_like(viewdir))
        # violation (free-space): camera measured a surface clearly BEHIND this vertex => it looked through it
        # (delta = z_vertex - d_measured; d > z means the measured surface is farther than the vertex)
        viol = has_d & ((ds - zc) > a.tau_free)
        viol_n += viol.to(torch.int32)
        # colour candidates (use |fcos| for view-angle weighting; sign of winding is unreliable)
        acos = fcos.abs()
        cand = has_d & (delta.abs() <= a.tau_col)
        if cand.any():
            rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev).permute(2, 0, 1).float().view(1, 3, H, W)
            col = Fn.grid_sample(rgb_t, grid, mode='bilinear', padding_mode='border', align_corners=False).view(3, NV).t().clamp(0, 255)
            lw_t = torch.from_numpy(locw).to(dev).view(1, 1, H, W)
            lw = Fn.grid_sample(lw_t, grid, mode='bilinear', padding_mode='border', align_corners=False).view(NV)
            # clipping penalty: saturated pixels get down-weighted
            mx = col.max(dim=1).values; mn = col.min(dim=1).values
            clipw = torch.where((mx > 248) | (mn < 4), torch.full_like(mx, 0.05), torch.ones_like(mx))
            # weight: global frame sharpness (squared) * local sharpness * facing^2 * distance preference
            w = (max(q_all[i], 0.015) ** 2) * lw * ((acos - 0.10).clamp(min=0.0) ** 2) * (2.0 / zs).clamp(0.35, 1.6) * clipw
            w = torch.where(cand & (w > 0), w, torch.zeros_like(w))
            minW, minidx = topW.min(dim=1)
            upd = w > minW
            if upd.any():
                idx = minidx[upd]
                topW[upd, idx] = w[upd]
                col_u8 = torch.round(col[upd]).to(torch.uint8)
                topC[upd, idx] = col_u8
                last_frame[upd, idx] = i
        if (k + 1) % 100 == 0 or k + 1 == len(sel):
            el = time.time() - t0
            print('  frame %4d (%d/%d)  %.1fs  (%.3fs/frame, cpu load %.1fs)  gpu mem %.2f GB' % (i, k + 1, len(sel), el, el / (k + 1), tload, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    # finalise colour variants on GPU
    tw = topW
    csum = (tw[:, :, None] * topC.float()).sum(1)
    wsum = tw.sum(1)
    Cmean = torch.where(wsum[:, None] > 0, csum / wsum[:, None].clamp(min=1e-9), torch.zeros_like(csum)).clamp(0, 255)
    # best single view: slot with max weight
    bestidx = tw.argmax(dim=1)
    Cbest = topC[torch.arange(NV, device=dev), bestidx]
    bestw = tw.max(dim=1).values
    # top1-2 mean alternative
    npos = (tw > 0).sum(1)
    meta = np.load(mp)
    C_tsdf = meta['C'] if 'C' in meta.files else None
    out = dict(V=V, F=Fm,
               C_mean=Cmean.round().to(torch.uint8).cpu().numpy(),
               C_best=Cbest.cpu().numpy(),
               bestw=bestw.float().cpu().numpy(),
               wsum=wsum.float().cpu().numpy(),
               supp_n=supp_n.cpu().numpy(), viol_n=viol_n.cpu().numpy(), supp_w=supp_w.cpu().numpy(), view_acc=view_acc.cpu().numpy(),
               npos=npos.to(torch.int16).cpu().numpy())
    if a.save_topk:
        out.update(topW=topW.cpu().numpy(), topC=topC.cpu().numpy(), topF=last_frame.cpu().numpy())
    os.makedirs(os.path.join(OUT, 'vis'), exist_ok=True)
    op = os.path.join(OUT, 'vis', a.name + '.npz')
    np.savez(op, **out)
    sn = out['supp_n']; vn = out['viol_n']
    print('saved', op, '%.1f MB' % (os.path.getsize(op) / 1e6), flush=True)
    print('support_n histogram (0,1,2,3-5,6-20,21+): %s' % np.histogram(sn, bins=[0, 1, 2, 3, 6, 21, 100000])[0].tolist())
    for r in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]:
        denom = np.maximum(sn + vn, 1)
        keep = (sn >= 2) & (vn / denom <= r)
        print('  rule supp>=2 & viol/(supp+viol)<=%.1f : keep %d (%.3f) vertices' % (r, keep.sum(), keep.mean()))
    for ms in [1, 2, 3]:
        keep = (sn >= ms) & (vn == 0)
        print('  rule supp>=%d & viol==0 : keep %d (%.3f)' % (ms, keep.sum(), keep.mean()))
    tot = time.time() - t0
    json.dump(dict(name=a.name, step=a.step, topk=a.topk, n_frames=len(sel), tau_sup=a.tau_sup, tau_free=a.tau_free, tau_col=a.tau_col, min_cos=a.min_cos,
                   t_total=tot, t_load=tload, nverts=int(NV)), open(os.path.join(OUT, 'vis', a.name + '.json'), 'w'))
    print('done %.1fs' % tot, flush=True)

if __name__ == '__main__':
    main()
