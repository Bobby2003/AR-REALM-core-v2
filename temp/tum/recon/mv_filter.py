"""Multi-view depth consistency filtering + TSDF fusion (GPU checks, CPU Open3D TSDF).

For each depth pixel of frame i, project its 3D point into K reference frames (temporal neighbours + pose-nearest
frames from other passes) and compare camera-space depth zc with measured depth dj:
    support  : |dj - zc| <= tau_sup
    contradict (free-space) : dj - zc > tau_free  (reference camera looked THROUGH the point)
Keep pixel if valid and supported enough / not contradicted; then fuse only kept depth values with TSDF.
Writes masks to temp/tum/recon/mask_<name>.npy and mesh to temp/tum/recon/meshes/<name>.npz.
"""
import os, sys, time, json, argparse
import numpy as np, cv2
import torch
import torch.nn.functional as Fn
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
TEST = os.path.join(ROOT, 'Relight', 'out', 'recon_test')
W, H = 640, 480

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def load_rgb(i, rpaths):
    return imread_u(os.path.join(SEQ, str(rpaths[i])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()

def load_depth_m(i, dpaths):
    d = imread_u(os.path.join(SEQ, str(dpaths[i])))
    if d.ndim == 3: d = d[:, :, 0]
    return d.astype(np.float32) * (0.2 / 1000.0)

def save_png(path, bgr):
    cv2.imencode('.png', bgr)[1].tofile(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='mv6')
    ap.add_argument('--voxel', type=float, default=0.006)
    ap.add_argument('--trunc-vox', type=float, default=4.0)
    ap.add_argument('--zmin', type=float, default=0.25)
    ap.add_argument('--zmax', type=float, default=5.0)
    ap.add_argument('--tau-sup', type=float, default=0.025)
    ap.add_argument('--tau-free', type=float, default=0.05)
    ap.add_argument('--n-ref', type=int, default=8)
    ap.add_argument('--inspect', default='')
    ap.add_argument('--save-masks', type=int, default=1)
    ap.add_argument('--rule', default='A')
    a = ap.parse_args()
    dev = torch.device('cuda')
    an = np.load(os.path.join(OUT, 'assoc.npz'))
    K = an['K'].astype(np.float64); P = an['poses']; rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = K
    N = len(P)
    print('preloading depths...', flush=True)
    t0 = time.time()
    D = np.empty((N, H, W), np.float32)
    for i in range(N):
        D[i] = load_depth_m(i, dpaths)
    print('  %.1fs' % (time.time() - t0), flush=True)
    # reference frame selection
    pos = P[:, :3, 3]; Rm = P[:, :3, :3]
    dpos = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    # correct: trace(R_i^T R_j) = sum_{a,b} R_i[a,b] R_j[a,b] = einsum('ijab...') -> use matmul
    # simpler loop cheap enough
    Rf = Rm.reshape(N, 9)
    cosang = np.clip((Rf @ Rf.T - 1.0) * 0.5, -1.0, 1.0)
    ang = np.arccos(cosang)
    score = dpos + 0.9 * ang
    refs = np.zeros((N, a.n_ref), np.int32)
    for i in range(N):
        sc = score[i].copy(); sc[np.abs(np.arange(N) - i) < 2] = 1e9
        order = np.argsort(sc)
        chosen = list(order[:a.n_ref])
        refs[i] = chosen
    print('refs example i=70:', refs[70].tolist(), 'dpos', dpos[70, refs[70]].round(2).tolist(), 'ang_deg', np.degrees(ang[70, refs[70]]).round(1).tolist(), flush=True)
    # GPU preload
    Dt = torch.from_numpy(D).to(dev)  # [N,H,W]
    Pg = torch.from_numpy(P.astype(np.float32)).to(dev)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    Xc = ((xs - cx) / fx).astype(np.float32); Yc = ((ys - cy) / fy).astype(np.float32)
    XcT = torch.from_numpy(Xc).to(dev); YcT = torch.from_numpy(Yc).to(dev)
    inspect = [int(x) for x in a.inspect.split(',') if x.strip()]
    if inspect:
        for i in inspect:
            di = Dt[i]
            z = di
            valid = (z > a.zmin) & (z < a.zmax)
            x = XcT * z; y = YcT * z
            pw_x = Pg[i, 0, 0] * x + Pg[i, 0, 1] * y + Pg[i, 0, 2] * z + Pg[i, 0, 3]
            pw_y = Pg[i, 1, 0] * x + Pg[i, 1, 1] * y + Pg[i, 2 - 1, 2] * z + Pg[i, 1, 3]
            pw_z = Pg[i, 2, 0] * x + Pg[i, 2, 1] * y + Pg[i, 2, 2] * z + Pg[i, 2, 3]
            pw = torch.stack([pw_x, pw_y, pw_z], -1)  # [H,W,3]
            sup = torch.zeros((H, W), dtype=torch.float32, device=dev); contra = torch.zeros_like(sup); abst = torch.zeros_like(sup)
            for j in refs[i]:
                Tj = Pg[int(j)]
                rel = pw - Tj[:3, 3]
                pj = rel @ Tj[:3, :3]
                zc = pj[..., 2]; zs = zc.clamp(min=1e-4)
                u = fx * pj[..., 0] / zs + cx; v = fy * pj[..., 1] / zs + cy
                inb = (zc > 0.1) & (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2) & valid
                gx = 2 * (u + 0.5) / W - 1; gy = 2 * (v + 0.5) / H - 1
                grid = torch.stack([torch.where(inb, gx, torch.full_like(gx, -10.)), torch.where(inb, gy, torch.full_like(gy, -10.))], -1).view(1, H, W, 2)
                dj = Fn.grid_sample(Dt[int(j)].view(1, 1, H, W), grid, mode='nearest', padding_mode='border', align_corners=False).view(H, W)
                has = inb & (dj > 0.05)
                diff = dj - zc
                sup += (has & (diff.abs() <= a.tau_sup)).float()
                contra += (has & (diff > a.tau_free)).float()
                abst += (~has).float()
            v = valid
            print('frame %d valid %.3f | sup mean %.2f (sup0 %.3f, sup>=1 %.3f, sup>=2 %.3f) | contra>=1 %.3f | ruleA(sup>=1 & contra==0) %.3f | ruleB(sup>=1 & contra<=sup) %.3f | ruleC(sup>=2 & contra<=0) %.3f | ruleD(contra==0 & sup>=0) %.3f' % (
                i, v.float().mean(), sup[v].mean(), ((sup == 0) & v).float().sum() / v.sum(), ((sup >= 1) & v).float().sum() / v.sum(), ((sup >= 2) & v).float().sum() / v.sum(), ((contra >= 1) & v).float().sum() / v.sum(),
                ((sup >= 1) & (contra == 0) & v).float().sum() / v.sum(), ((sup >= 1) & (contra <= sup) & v).float().sum() / v.sum(), ((sup >= 2) & (contra == 0) & v).float().sum() / v.sum(), ((contra == 0) & v).float().sum() / v.sum()), flush=True)
            # overlay: red = contradicted, green = kept (sup>=1 & contra==0), blue = unsupported (sup==0 & contra==0)
            rgb = load_rgb(i, rpaths).astype(np.float32)
            cl = np.zeros((H, W, 3), np.float32)
            s = sup.cpu().numpy(); c = contra.cpu().numpy(); vv = valid.cpu().numpy()
            cl[..., 1] = (vv & (s >= 1) & (c == 0))
            cl[..., 0] = (vv & (c >= 1))
            cl[..., 2] = (vv & (s == 0) & (c == 0))
            out = rgb * 0.55 + cl * 110
            save_png(os.path.join(TEST, 'mvfilter_f%04d.png' % i), np.clip(out, 0, 255).astype(np.uint8)[:, :, ::-1])
            # also save grayscale support map
            sm = np.clip(s / 4.0 * 255, 0, 255).astype(np.uint8); sm[~vv] = 0
            save_png(os.path.join(TEST, 'mvfilter_sup_f%04d.png' % i), sm)
        return
    # full run: masks + TSDF
    voxel = a.voxel
    vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=voxel * a.trunc_vox,
                                                       color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
                                                       volume_unit_resolution=16, depth_sampling_stride=4)
    Kintr = o3d.camera.PinholeCameraIntrinsic(W, H, float(K[0]), float(K[1]), float(K[2]), float(K[3]))
    masks = np.zeros((N, H, W), np.uint8) if a.save_masks else None
    stats = []
    t0 = time.time(); tproc = 0.0; tint = 0.0
    rule = a.rule
    for i in range(N):
        tp = time.time()
        di = Dt[i]
        valid = (di > a.zmin) & (di < a.zmax)
        z = di
        x = XcT * z; y = YcT * z
        Ti = Pg[i]
        pw = torch.stack([Ti[0, 0] * x + Ti[0, 1] * y + Ti[0, 2] * z + Ti[0, 3],
                          Ti[1, 0] * x + Ti[1, 1] * y + Ti[1, 2] * z + Ti[1, 3],
                          Ti[2, 0] * x + Ti[2, 1] * y + Ti[2, 2] * z + Ti[2, 3]], -1)
        sup = torch.zeros((H, W), dtype=torch.float32, device=dev); contra = torch.zeros_like(sup)
        for j in refs[i]:
            j = int(j)
            Tj = Pg[j]
            rel = pw - Tj[:3, 3]
            pj = rel @ Tj[:3, :3]
            zc = pj[..., 2]; zs = zc.clamp(min=1e-4)
            u = fx * pj[..., 0] / zs + cx; v = fy * pj[..., 1] / zs + cy
            inb = (zc > 0.1) & (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2) & valid
            gx = 2 * (u + 0.5) / W - 1; gy = 2 * (v + 0.5) / H - 1
            grid = torch.stack([torch.where(inb, gx, torch.full_like(gx, -10.)), torch.where(inb, gy, torch.full_like(gy, -10.))], -1).view(1, H, W, 2)
            dj = Fn.grid_sample(Dt[j].view(1, 1, H, W), grid, mode='nearest', padding_mode='border', align_corners=False).view(H, W)
            has = inb & (dj > 0.05)
            if j > i:
                # future refs are already in Dt; nothing to do
                pass
            diff = dj - zc
            sup += (has & (diff.abs() <= a.tau_sup)).float()
            contra += (has & (diff > a.tau_free)).float()
        if rule == 'A':
            keep = valid & (sup >= 1) & (contra == 0)
        elif rule == 'B':
            keep = valid & (sup >= 2) & (contra <= 0)
        elif rule == 'C':
            keep = valid & (sup >= 1) & (contra <= sup - 1)
        elif rule == 'D':
            keep = valid & (contra == 0)
        elif rule == 'E':
            keep = valid & (sup >= 2) & (contra <= 0) | (valid & (sup >= 4) & (contra <= 1))
        else:
            keep = valid & (sup >= 1) & (contra <= sup)
        mask = keep.cpu().numpy()
        if masks is not None: masks[i] = mask
        stats.append((float(valid.float().mean().cpu()), float(mask.mean())))
        tproc += time.time() - tp
        ti = time.time()
        dmm = (D[i] * 1000.0) * mask
        dmm = np.ascontiguousarray(dmm.astype(np.float32))
        rgb = load_rgb(i, rpaths)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb), o3d.geometry.Image(dmm), depth_scale=1000.0, depth_trunc=a.zmax + 0.01, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, Kintr, np.linalg.inv(P[i]))
        tint += time.time() - ti
        if (i + 1) % 100 == 0 or i + 1 == N:
            print('  frame %d/%d elapsed %.1fs (gpu %.1fs, cpu+int %.1fs), valid %.3f kept %.3f' % (i + 1, N, time.time() - t0, tproc, tint, stats[-1][0], stats[-1][1]), flush=True)
        del pw, sup, contra, x, y, z, rel, pj, u, v, dj, grid, zc, zs, inb, has, diff, keep
    st = np.array(stats)
    print('MEAN valid %.3f kept(of image) %.3f kept(of valid) %.3f' % (st[:, 0].mean(), st[:, 1].mean(), (st[:, 1].sum() / st[:, 0].sum())), flush=True)
    if masks is not None:
        np.save(os.path.join(OUT, 'mask_' + a.name + '.npy'), masks)
    del Dt
    torch.cuda.empty_cache()
    te = time.time()
    mesh = vol.extract_triangle_mesh()
    V = np.asarray(mesh.vertices, np.float32); F = np.asarray(mesh.triangles, np.uint32)
    C = np.clip(np.asarray(mesh.vertex_colors) * 255.0 + 0.5, 0, 255).astype(np.uint8) if mesh.has_vertex_colors() else np.zeros((len(V), 3), np.uint8)
    area = float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()) if len(F) else 0.0
    print('extract: %d verts %d faces area %.2f m2 bbox %s .. %s (%.1fs)' % (len(V), len(F), area, V.min(0).round(2), V.max(0).round(2), time.time() - te), flush=True)
    os.makedirs(os.path.join(OUT, 'meshes'), exist_ok=True)
    np.savez(os.path.join(OUT, 'meshes', a.name + '.npz'), V=V, F=F, C=C)
    json.dump(dict(name=a.name, voxel=voxel, trunc_vox=a.trunc_vox, zmax=a.zmax, tau_sup=a.tau_sup, tau_free=a.tau_free, n_ref=a.n_ref, rule=rule,
                   nverts=int(len(V)), nfaces=int(len(F)), area=area, t_total=time.time() - t0, t_gpu=tproc, t_integrate=tint, valid_mean=float(st[:, 0].mean()), kept_mean=float(st[:, 1].mean())),
              open(os.path.join(OUT, 'meshes', a.name + '.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
