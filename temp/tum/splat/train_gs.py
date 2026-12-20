"""Compact 3D Gaussian Splatting trainer for TUM RGB-D fr1_room using gsplat.

Usage:
  python temp/tum/splat/train_gs.py                       # full run (default 30 min time budget)
  python temp/tum/splat/train_gs.py --max_steps 60 --bench  # smoke test

Inputs (produced by prep.py):  temp/tum/splat/train_cache.npz, init_pc.npz, test_cache.npz
Outputs: temp/tum/splat/model.pt, ckpt.pt, train_log.json, train_log.txt
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT_PREVIEW = os.path.join(ROOT, 'Relight', 'out', 'splat_test')
W, H = 640, 480
KEY_FRAMES = [70, 300, 1020, 1300]


# ----------------------------------------------------------------------------- utils
def write_png(path, rgb_u8):
    import cv2
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb_u8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.png', bgr)
    assert ok, path
    buf.tofile(path)


def ssim_window(device, size=11, sigma=1.5):
    c = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()
    return w


def ssim_torch(x, y, window):
    """x, y: [B,3,H,W] in [0,1]. Standard SSIM (gaussian 11x11, sigma 1.5)."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    sx = F.conv2d(x * x, window, padding=pad, groups=3) - mu_x * mu_x
    sy = F.conv2d(y * y, window, padding=pad, groups=3) - mu_y * mu_y
    sxy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sx + sy + C2))
    return s.mean()


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)) / (255.0 ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max_steps', type=int, default=30000)
    ap.add_argument('--max_time', type=float, default=1800.0, help='training wall-clock budget in seconds')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--sh_degree', type=int, default=3)
    ap.add_argument('--max_gaussians', type=int, default=1300000)
    ap.add_argument('--refine_start', type=int, default=500)
    ap.add_argument('--refine_stop', type=int, default=15000)
    ap.add_argument('--refine_every', type=int, default=100)
    ap.add_argument('--reset_every', type=int, default=3000)
    ap.add_argument('--grow_grad2d', type=float, default=0.0002)
    ap.add_argument('--grow_scale3d', type=float, default=0.01)
    ap.add_argument('--prune_scale3d', type=float, default=0.1)
    ap.add_argument('--prune_opa', type=float, default=0.005)
    ap.add_argument('--absgrad', action='store_true')
    ap.add_argument('--init_scale', type=float, default=0.012)
    ap.add_argument('--init_points', type=int, default=320000)
    ap.add_argument('--means_lr_mult', type=float, default=1.0)
    ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--sh_deg_schedule', action='store_true', help='increase SH degree 0->3 during training')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--tag', type=str, default='model')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = 'cuda'
    import gsplat
    from gsplat import rasterization, DefaultStrategy
    t_start = time.time()

    # ------------------------------------------------------------------ data
    tc = np.load(os.path.join(HERE, 'train_cache.npz'))
    tr_rgb = torch.from_numpy(tc['rgb'])                 # [N,480,640,3] uint8 CPU
    tr_view = torch.from_numpy(tc['viewmats']).float()   # [N,4,4] w2c OpenCV
    tr_idx = tc['idx']
    K4 = tc['K'].astype(np.float64)
    fx, fy, cx, cy = [float(v) for v in K4]
    Ks3 = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
    te = np.load(os.path.join(HERE, 'test_cache.npz'))
    te_rgb, te_view, te_idx = te['rgb'], torch.from_numpy(te['viewmats']).float(), te['idx']
    N = tr_rgb.shape[0]
    # camera centers for scene scale (same definition as gsplat simple_trainer)
    c2w = np.linalg.inv(tc['viewmats'].astype(np.float64))
    cc = c2w[:, :3, 3]
    scene_scale = float(np.linalg.norm(cc - cc.mean(0), axis=1).max() * 1.1)
    print(f'train frames={N} test frames={len(te_idx)} K={K4.tolist()} scene_scale={scene_scale:.3f}', flush=True)

    # ------------------------------------------------------------------ init gaussians
    pc = np.load(os.path.join(HERE, 'init_pc.npz'))
    xyz = pc['xyz'].astype(np.float32); col = pc['rgb'].astype(np.float32) / 255.0
    if args.bench:
        xyz, col = xyz[:50000], col[:50000]
    elif args.init_points < len(xyz):
        sel = np.random.default_rng(args.seed).choice(len(xyz), args.init_points, replace=False)
        xyz, col = xyz[sel], col[sel]
    P = len(xyz)
    C0 = 0.28209479177387814
    sh0 = (col - 0.5) / C0                                     # [P,3]
    Ksh = (args.sh_degree + 1) ** 2
    params = torch.nn.ParameterDict({
        'means': torch.nn.Parameter(torch.from_numpy(xyz).to(device)),
        'scales': torch.nn.Parameter(torch.full((P, 3), math.log(args.init_scale), device=device)),
        'quats': torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(P, 1)),
        'opacities': torch.nn.Parameter(torch.full((P,), math.log(0.1 / 0.9), device=device)),
        'sh0': torch.nn.Parameter(torch.from_numpy(sh0).unsqueeze(1).to(device).contiguous()),   # [P,1,3]
        'shN': torch.nn.Parameter(torch.zeros((P, Ksh - 1, 3), device=device)),
    })
    print(f'init gaussians={P} sh_degree={args.sh_degree}', flush=True)

    lrs = {
        'means': 1.6e-4 * scene_scale * args.means_lr_mult,
        'scales': 5e-3,
        'quats': 1e-3,
        'opacities': 5e-2,
        'sh0': 2.5e-3,
        'shN': 2.5e-3 / 20.0,
    }
    decay = {'means': 0.01, 'scales': 0.01, 'quats': 0.01, 'opacities': 0.01, 'sh0': 0.01, 'shN': 0.01}
    optimizers = {
        k: torch.optim.Adam([{'params': [params[k]], 'lr': lrs[k]}], eps=1e-15)
        for k in ['means', 'scales', 'quats', 'opacities', 'sh0', 'shN']
    }
    strategy = DefaultStrategy(
        prune_opa=args.prune_opa, grow_grad2d=args.grow_grad2d, grow_scale3d=args.grow_scale3d,
        prune_scale3d=args.prune_scale3d, refine_scale2d_stop_iter=0,
        refine_start_iter=args.refine_start, refine_stop_iter=args.refine_stop,
        reset_every=args.reset_every, refine_every=args.refine_every,
        pause_refine_after_reset=0, absgrad=args.absgrad, revised_opacity=False,
        verbose=False, key_for_gradient='means2d')
    strategy.check_sanity(params, optimizers)
    sstate = strategy.initialize_state(scene_scale=scene_scale)

    window = ssim_window(device)
    rng = np.random.default_rng(args.seed)
    te_by_idx = {int(v): i for i, v in enumerate(te_idx.tolist())}

    def current_sh_degree(step):
        if not args.sh_deg_schedule:
            return args.sh_degree
        prog = min(1.0, step / max(1, args.max_steps - 1))
        return min(args.sh_degree, int(args.sh_degree * prog + 1e-9))  # 0->1->2->3 across training

    @torch.no_grad()
    def render_batch(viewmats, Ks_b, sh_degree=None, bg=None):
        col_all = torch.cat([params['sh0'], params['shN']], dim=1)
        return rasterization(
            means=params['means'], quats=params['quats'], scales=torch.exp(params['scales']),
            opacities=torch.sigmoid(params['opacities']), colors=col_all, viewmats=viewmats,
            Ks=Ks_b, width=W, height=H, sh_degree=(sh_degree if sh_degree is not None else args.sh_degree),
            packed=False, near_plane=0.05, far_plane=80.0, backgrounds=bg)

    def save_ckpt(path, step, elapsed):
        ck = {
            'step': step, 'elapsed': elapsed, 'K': K4.tolist(), 'W': W, 'H': H,
            'sh_degree': args.sh_degree, 'scene_scale': scene_scale,
            'num_gaussians': int(params['means'].shape[0]),
            'args': vars(args),
            'params': {k: params[k].detach().float().cpu().clone() for k in params.keys()},
        }
        tmp = path + '.tmp'
        torch.save(ck, tmp)
        os.replace(tmp, path)

    def preview(step):
        os.makedirs(OUT_PREVIEW, exist_ok=True)
        for f in KEY_FRAMES:
            j = te_by_idx[f]
            v = te_view[j:j + 1].to(device)
            Kb = Ks3[None].to(device)
            rgb_r, alpha_r, _ = render_batch(v, Kb)
            img = torch.clamp(rgb_r[0], 0, 1).cpu().numpy()
            a = torch.clamp(alpha_r[0], 0, 1).cpu().numpy()
            comp = img * a + 0.5 * (1 - a)
            u8 = (np.clip(comp, 0, 1) * 255 + 0.5).astype(np.uint8)
            write_png(os.path.join(OUT_PREVIEW, f'gs_f{f:04d}.png'), u8)
            gt = te_rgb[j]
            p = psnr(u8, gt)
            print(f'  [preview step {step}] f{f:04d} PSNR={p:.2f} dB alpha_mean={a.mean():.3f}', flush=True)

    # ------------------------------------------------------------------ training loop
    log = {'args': vars(args), 'scene_scale': scene_scale, 'init_gaussians': P, 'steps': [], 'previews': []}
    log_path = os.path.join(HERE, f'log_{args.tag}.jsonl')
    logf = open(log_path, 'a')
    step = 0
    perm = rng.permutation(N)
    perm_pos = 0
    t_loop = time.time()
    loss_ema = None
    torch.cuda.reset_peak_memory_stats()
    Ks_b_dev = Ks3[None].expand(args.batch, 3, 3).contiguous().to(device)
    while step < args.max_steps:
        # ---- batch indices
        if perm_pos + args.batch > N:
            perm = rng.permutation(N); perm_pos = 0
        bi = perm[perm_pos:perm_pos + args.batch]; perm_pos += args.batch
        B = len(bi)
        gt = tr_rgb[bi].to(device, non_blocking=False).float().permute(0, 3, 1, 2) / 255.0   # [B,3,H,W]
        views = tr_view[bi].to(device)
        Ks_b = Ks3[None].expand(B, 3, 3).contiguous().to(device)

        # ---- LR schedule
        prog = min(1.0, step / max(1, args.max_steps - 1))
        for k, opt in optimizers.items():
            lr = lrs[k] * (decay[k] ** prog)
            for g in opt.param_groups:
                g['lr'] = lr

        shd = current_sh_degree(step)
        colors = torch.cat([params['sh0'], params['shN']], dim=1)
        renders, alphas, info = rasterization(
            means=params['means'], quats=params['quats'], scales=torch.exp(params['scales']),
            opacities=torch.sigmoid(params['opacities']), colors=colors, viewmats=views, Ks=Ks_b,
            width=W, height=H, sh_degree=shd, packed=True, near_plane=0.05, far_plane=80.0,
            absgrad=args.absgrad, rasterize_mode='classic')
        rgb = renders.permute(0, 3, 1, 2)                    # [B,3,H,W]
        loss_l1 = F.l1_loss(rgb, gt)
        loss_ssim = 1.0 - ssim_torch(rgb.clamp(0, 1), gt, window)
        loss = 0.8 * loss_l1 + 0.2 * loss_ssim
        strategy.step_pre_backward(params, optimizers, sstate, step, info)
        loss.backward()
        strategy.step_post_backward(params, optimizers, sstate, step, info, packed=True)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        del info, renders, alphas, rgb, gt

        l = float(loss.detach())
        loss_ema = l if loss_ema is None else 0.98 * loss_ema + 0.02 * l
        step += 1
        elapsed = time.time() - t_loop

        if step % 100 == 0:
            n_g = int(params['means'].shape[0])
            vram = torch.cuda.max_memory_allocated() / 2 ** 20
            el = time.time() - t_start
            rec = {'step': step, 'loss': l, 'loss_ema': loss_ema, 'l1': float(loss_l1.detach()),
                   'ssim': 1.0 - float(loss_ssim.detach()), 'n_gaussians': n_g, 'elapsed': el,
                   'iters_per_s': step / max(elapsed, 1e-6), 'vram_mb': vram, 'sh_degree': shd}
            print(f'step {step:6d} loss {l:.4f} ema {loss_ema:.4f} L1 {rec["l1"]:.4f} SSIM {rec["ssim"]:.3f} '
                  f'G={n_g / 1000:.0f}k {rec["iters_per_s"]:.2f} it/s elapsed {el:.0f}s vram {vram:.0f}MB', flush=True)
            logf.write(json.dumps(rec) + '\n'); logf.flush()

        # cap number of gaussians: stop densifying once cap reached
        n_g = int(params['means'].shape[0])
        if n_g >= args.max_gaussians and step < strategy.refine_stop_iter:
            strategy.refine_stop_iter = step
            print(f'  [cap] reached {n_g} gaussians at step {step}: densification stopped', flush=True)

        if args.save_every > 0 and step % args.save_every == 0:
            save_ckpt(os.path.join(HERE, f'ckpt_{args.tag}.pt'), step, time.time() - t_start)
            preview(step)

        if (not args.bench) and elapsed > args.max_time:
            print(f'[time budget] stopping at step {step} elapsed {elapsed:.0f}s', flush=True)
            break
        if args.bench and step >= 600:
            break

    train_time = time.time() - t_start
    n_g = int(params['means'].shape[0])
    vram_peak = torch.cuda.max_memory_allocated() / 2 ** 20
    vram_reserved = torch.cuda.max_memory_reserved() / 2 ** 20
    if not args.bench:
        save_ckpt(os.path.join(HERE, 'model.pt'), step, train_time)
        save_ckpt(os.path.join(HERE, f'ckpt_{args.tag}.pt'), step, train_time)
        preview(step)
    log['final'] = {'step': step, 'train_time_s': train_time, 'num_gaussians': n_g,
                    'vram_peak_alloc_mb': vram_peak, 'vram_peak_reserved_mb': vram_reserved,
                    'iters_per_s': step / max(train_time, 1e-6)}
    with open(os.path.join(HERE, f'summary_{args.tag}.json'), 'w') as f:
        json.dump(log, f, indent=1)
    print('DONE', json.dumps(log['final']), flush=True)


if __name__ == '__main__':
    main()
