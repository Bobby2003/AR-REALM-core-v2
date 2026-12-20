"""Renderer / evaluator for the 3DGS model of TUM fr1_room (gsplat).

Quick API (for an HTTP server, keep ONE renderer alive):

    import sys; sys.path.insert(0, r'<repo>/temp/tum/splat')
    from render_views import get_renderer, render_pose
    render_pose(pose4x4_list, out_png_path)          # pose = c2w 4x4 OpenCV (same as npz poses), returns uint8 RGB

Or with the module-level singleton:
    rgb = get_renderer().render_pose(pose4x4, bg=(0.5, 0.5, 0.5))     # np.uint8 [480,640,3] RGB
    rgb, alpha = get_renderer().render_pose(pose4x4, bg=None, return_alpha=True)  # raw (black bg) + alpha

CLI:
    python render_views.py eval      # held-out test frames -> metrics + Relight/out/splat_test/gs_f*.png
    python render_views.py novel     # novel orbit/interp views -> gs_novel_*.png + sheets
    python render_views.py bench     # ms per 640x480 render
    python render_views.py pose --pose-json '[4x4 nested list or {"c2w": ...}]' --out x.png
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MODEL_PATH = os.path.join(HERE, 'model.pt')
OUT_DIR = os.path.join(ROOT, 'Relight', 'out', 'splat_test')
KEY_FRAMES = [70, 300, 1020, 1300]


# ----------------------------------------------------------------------------- image io / metrics
def write_png(path, rgb_u8):
    import cv2
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb_u8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.png', bgr)
    assert ok, path
    buf.tofile(path)


def read_png(path):
    import cv2
    buf = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _ssim_window(device, size=11, sigma=1.5):
    c = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(c ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, size, size).contiguous()


def ssim_torch(x, y, window):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    sx = F.conv2d(x * x, window, padding=pad, groups=3) - mu_x * mu_x
    sy = F.conv2d(y * y, window, padding=pad, groups=3) - mu_y * mu_y
    sxy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sx + sy + C2))
    return s.mean()


def psnr_u8(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)) / (255.0 ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


# ----------------------------------------------------------------------------- geometry helpers
def _rot_to_quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()          # xyzw


def _quat_to_rot(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def slerp_pose(P0, P1, t):
    """Interpolate two c2w 4x4 poses: linear camera centre, slerp rotation."""
    from scipy.spatial.transform import Rotation, Slerp
    P0 = np.asarray(P0, np.float64); P1 = np.asarray(P1, np.float64)
    r = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([P0[:3, :3], P1[:3, :3]])))
    P = np.eye(4)
    P[:3, :3] = r(t).as_matrix()
    P[:3, 3] = (1 - t) * P0[:3, 3] + t * P1[:3, 3]
    return P


def orbit_pose(P, yaw_deg=0.0, pitch_deg=0.0, radius=2.5, dolly=0.0, lateral=0.0, vertical=0.0,
               world_up=False, pivot_world=None):
    """Orbit/translate camera around a look-at pivot.

    yaw/pitch : rotation of the camera about the pivot (camera-local right/up axes, or world Y for yaw if world_up)
    radius    : distance from camera centre to pivot along the optical axis (m)
    dolly/lateral/vertical : camera-frame translation of the camera (m) after the orbit
    Returns new c2w 4x4 (OpenCV convention).
    """
    P = np.asarray(P, np.float64)
    R = P[:3, :3].copy(); C = P[:3, 3].copy()
    T = C + R @ np.array([0.0, 0.0, radius]) if pivot_world is None else np.asarray(pivot_world, np.float64)
    Q = np.eye(3)
    if yaw_deg:
        a = math.radians(yaw_deg)
        Ya = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        Q = Ya @ Q if world_up else Q  # placeholder, handled below
    if world_up:
        a = math.radians(yaw_deg)
        Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        C = T + Ry @ (C - T); R = Ry @ R
    else:
        if yaw_deg:
            a = math.radians(yaw_deg)
            Q = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]) @ Q
        if pitch_deg:
            a = math.radians(pitch_deg)
            Q = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ Q
        C = T + R @ Q @ (R.T @ (C - T))
        R = R @ Q
    C = C + R @ np.array([lateral, vertical, dolly])
    out = np.eye(4); out[:3, :3] = R; out[:3, 3] = C
    return out


# ----------------------------------------------------------------------------- gsplat backend bootstrap
def _ensure_backend():
    """The installed gsplat wheel is source-only: its CUDA extension was JIT-built once into
    %LOCALAPPDATA%/torch_extensions/.../gsplat_cuda/gsplat_cuda.pyd.  gsplat's lazy loader re-runs
    torch cpp_extension.load(), which needs MSVC cl.exe on PATH.  To let ANY plain python process
    (e.g. the lead's HTTP server) import this module without a vcvars shell, load the prebuilt .pyd
    directly and expose it as gsplat.csrc (the loader's first import choice)."""
    import glob, importlib.util
    try:
        import gsplat
    except Exception:
        return
    if getattr(gsplat, 'csrc', None) is not None:
        return
    base = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'torch_extensions')
    cands = glob.glob(os.path.join(base, '**', 'gsplat_cuda*.pyd'), recursive=True) + \
            glob.glob(os.path.join(base, '**', 'gsplat_cuda*.so'), recursive=True)
    if not cands:
        return
    path = max(cands, key=os.path.getmtime)
    try:
        import torch  # noqa: F401  (ensure torch DLLs are loaded first)
        spec = importlib.util.spec_from_file_location('gsplat_cuda', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules['gsplat_cuda'] = mod
        sys.modules['gsplat.csrc'] = mod
        gsplat.csrc = mod
        print(f'[render_views] preloaded gsplat CUDA backend: {path}', flush=True)
    except Exception as e:  # fall back to gsplat's own JIT loader
        print(f'[render_views] backend preload skipped ({type(e).__name__}: {e}); using gsplat JIT loader', flush=True)


# ----------------------------------------------------------------------------- renderer
class GSRenderer:
    def __init__(self, model_path=MODEL_PATH, device='cuda'):
        import gsplat
        _ensure_backend()
        self.gsplat = gsplat
        self.device = torch.device(device)
        ck = torch.load(model_path, map_location='cpu', weights_only=False)
        self.ckpt = {k: v for k, v in ck.items() if k != 'params'}
        p = ck['params']
        self.sh_degree = int(ck.get('sh_degree', 3))
        self.W, self.H = int(ck['W']), int(ck['H'])
        fx, fy, cx, cy = [float(v) for v in ck['K']]
        self.K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=self.device)
        ksh = (self.sh_degree + 1) ** 2
        colors = torch.cat([p['sh0'], p['shN']], dim=1)[:, :ksh, :].contiguous()
        self.means = p['means'].to(self.device, torch.float32).contiguous()
        self.quats = p['quats'].to(self.device, torch.float32).contiguous()
        self.quats = F.normalize(self.quats, dim=-1).contiguous()
        self.scales = torch.exp(p['scales'].to(self.device, torch.float32)).contiguous()
        self.opacities = torch.sigmoid(p['opacities'].to(self.device, torch.float32)).contiguous()
        self.colors = colors.to(self.device, torch.float32).contiguous()
        self.num_gaussians = int(self.means.shape[0])
        self._win = _ssim_window(self.device)

    @torch.no_grad()
    def render_tensors(self, poses, bg=None, packed=True, sh_degree=None, return_alpha=True, chunk=8):
        """poses: c2w 4x4 array [C,4,4] or [4,4] -> rgb float [C,H,W,3] in [0,1] (composited over bg or black), alpha [C,H,W,1]."""
        P = np.asarray(poses, np.float32)
        if P.ndim == 2:
            P = P[None]
        C = P.shape[0]
        viewmats = torch.from_numpy(np.linalg.inv(P.astype(np.float64)).astype(np.float32)).to(self.device)
        Ks = self.K[None].expand(C, 3, 3).contiguous()
        outs, alphas = [], []
        for s in range(0, C, chunk):
            e = min(C, s + chunk)
            bg_t = None
            if bg is not None:
                bg_t = torch.tensor(bg, dtype=torch.float32, device=self.device).reshape(1, 3).expand(e - s, 3).contiguous()
            rgb, alpha, _ = self.gsplat.rasterization(
                means=self.means, quats=self.quats, scales=self.scales, opacities=self.opacities,
                colors=self.colors, viewmats=viewmats[s:e], Ks=Ks[s:e], width=self.W, height=self.H,
                sh_degree=self.sh_degree if sh_degree is None else sh_degree, packed=packed,
                near_plane=0.05, far_plane=80.0, backgrounds=bg_t)
            outs.append(rgb)
            alphas.append(alpha)
        rgb = torch.cat(outs, 0)
        alpha = torch.cat(alphas, 0)
        return rgb.clamp(0, 1), alpha.clamp(0, 1)

    @torch.no_grad()
    def render_pose(self, pose, bg=(0.0, 0.0, 0.0), return_alpha=False, packed=True):
        """pose: c2w 4x4 (OpenCV, same convention as npz poses) or [C,4,4].
        bg: (r,g,b) in [0,1] or None (None -> raw premultiplied RGB over black + alpha).
        Returns uint8 RGB [H,W,3] (or [C,H,W,3]) and optionally alpha uint8 [H,W,1]."""
        P = np.asarray(pose, np.float32)
        single = (P.ndim == 2)
        rgb, alpha = self.render_tensors(P if not single else P[None], bg=bg, packed=packed)
        # rgb is already composited over bg by gsplat when bg is not None; when bg is None it is over black.
        rgb_u8 = (rgb.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        a_u8 = (alpha.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        rgb_u8 = rgb_u8[0] if single else rgb_u8
        a_u8 = a_u8[0] if single else a_u8
        return (rgb_u8, a_u8) if return_alpha else rgb_u8


_RENDERER = None


def get_renderer(model_path=MODEL_PATH, device='cuda'):
    """Module-level singleton (keeps the model on GPU for fast repeated calls)."""
    global _RENDERER
    if _RENDERER is None:
        _RENDERER = GSRenderer(model_path=model_path, device=device)
    return _RENDERER


def render_pose(pose4x4, out_png_path=None, bg=(0.5, 0.5, 0.5), renderer=None, return_alpha=False):
    """One-call entry for the HTTP server.
    pose4x4: c2w 4x4 (or list of 4x4, or [N,4,4]) in OpenCV convention (x right, y down, z forward), metres.
    out_png_path: if given, PNG written via cv2.imencode(...).tofile (non-ASCII safe). For a list of poses, files get _000, _001 suffix.
    bg: (r,g,b) in [0,1]; (0,0,0)=black, (0.5,0.5,0.5)=grey, (1,1,1)=white, None=raw over black.
    Returns uint8 RGB array [H,W,3] (or [N,H,W,3]) (and alpha if return_alpha)."""
    r = renderer if renderer is not None else get_renderer()
    P = np.asarray(pose4x4, np.float32)
    single = (P.ndim == 2)
    rgb, alpha = r.render_tensors(P if not single else P[None], bg=bg)
    u8 = (rgb.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    a8 = (alpha.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    if out_png_path is not None:
        if single:
            write_png(out_png_path, u8[0])
        else:
            base, ext = os.path.splitext(out_png_path)
            for i in range(len(u8)):
                write_png(f'{base}_{i:03d}{ext or ".png"}', u8[i])
    out = u8[0] if single else u8
    return (out, (a8[0] if single else a8)) if return_alpha else out


# ----------------------------------------------------------------------------- CLI tasks
def run_eval(renderer, tag=''):
    te = np.load(os.path.join(HERE, 'test_cache.npz'))
    rgb_gt, poses, idx = te['rgb'], te['poses'], te['idx']
    C = len(idx)
    rows = []
    t0 = time.time()
    chunk = 8
    for s in range(0, C, chunk):
        e = min(C, s + chunk)
        rgb, alpha = renderer.render_tensors(poses[s:e], bg=(0, 0, 0))
        u8 = (rgb.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        a8 = alpha.cpu().numpy()
        for j in range(e - s):
            f = int(idx[s + j]); u = u8[j]; gt = rgb_gt[s + j]
            x = torch.from_numpy(u.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(renderer.device)
            y = torch.from_numpy(gt.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(renderer.device)
            ssim = float(ssim_torch(x, y, renderer._win))
            # coverage: fraction of pixels with alpha > 0.5 ; PSNR over covered pixels too
            cov = float((a8[j][..., 0] > 0.5).mean())
            m = a8[j][..., 0] > 0.5
            if m.any():
                mse_cov = float(np.mean((u[m].astype(np.float32) - gt[m].astype(np.float32)) ** 2)) / 65025.0
                psnr_cov = float(10 * np.log10(1.0 / max(mse_cov, 1e-12)))
            else:
                psnr_cov = 0.0
            rows.append({'frame': f, 'psnr': psnr_u8(u, gt), 'ssim': ssim, 'psnr_cov': psnr_cov,
                         'cov': cov, 'alpha_mean': float(a8[j].mean())})
    dt = time.time() - t0
    ps = np.array([r['psnr'] for r in rows]); ss = np.array([r['ssim'] for r in rows])
    pc = np.array([r['psnr_cov'] for r in rows]); cv = np.array([r['cov'] for r in rows])
    res = {
        'model': os.path.basename(MODEL_PATH), 'num_gaussians': renderer.num_gaussians,
        'downsample_factor': 1, 'image_wh': [renderer.W, renderer.H], 'sh_degree': renderer.sh_degree,
        'n_test': C, 'mean_psnr': float(ps.mean()), 'median_psnr': float(np.median(ps)), 'std_psnr': float(ps.std()),
        'min_psnr': float(ps.min()), 'max_psnr': float(ps.max()),
        'mean_ssim': float(ss.mean()), 'median_ssim': float(np.median(ss)),
        'mean_psnr_cov': float(pc.mean()), 'mean_cov': float(cv.mean()), 'min_cov': float(cv.min()),
        'eval_time_s': dt, 'ms_per_frame': 1000 * dt / C,
        'per_frame': rows,
    }
    out_json = os.path.join(HERE, 'eval_metrics.json')
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    print(f"[eval] n={C} PSNR mean {ps.mean():.2f} median {np.median(ps):.2f} (min {ps.min():.2f} max {ps.max():.2f}) | "
          f"SSIM mean {ss.mean():.4f} | PSNR(cov) {pc.mean():.2f} | coverage {cv.mean():.4f} (min {cv.min():.3f}) | {1000 * dt / C:.1f} ms/frame")
    for r in rows:
        if r['frame'] in KEY_FRAMES:
            print(f"  f{r['frame']:04d}: PSNR {r['psnr']:.2f} SSIM {r['ssim']:.4f} cov {r['cov']:.3f}")
    # save GT-pose renders for key frames + side by side sheet
    by_idx = {int(v): i for i, v in enumerate(idx.tolist())}
    tiles = []
    for f in KEY_FRAMES:
        j = by_idx[f]
        rgb, alpha = renderer.render_tensors(poses[j:j + 1], bg=(0, 0, 0))
        u8 = (rgb[0].cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        write_png(os.path.join(OUT_DIR, f'gs_f{f:04d}.png'), u8)
        tiles.append((f, rgb_gt[j], u8))
    make_sheet(tiles, os.path.join(OUT_DIR, 'gs_compare_sheet.png'),
               header=['ground-truth original frame', '3DGS render (gsplat, 640x480, held-out pose)'])
    return res


def make_sheet(tiles, path, header=None, pad=6):
    import cv2
    h, w = tiles[0][1].shape[:2]
    n = len(tiles)
    cols = 2 + (1 if len(tiles[0]) >= 3 else 0)
    top = 34
    sheet = np.full((top + n * (h + pad) + pad, cols * w + (cols + 1) * pad, 3), 30, np.uint8)
    if header:
        for c, txt in enumerate(header):
            cv2.putText(sheet, txt, (pad + c * (w + pad) + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    for r, row in enumerate(tiles):
        label = row[0] if isinstance(row[0], (int, np.integer)) else None
        imgs = row[1:] if label is not None else row
        for c, im in enumerate(imgs):
            x0 = pad + c * (w + pad); y0 = top + r * (h + pad)
            sheet[y0:y0 + h, x0:x0 + w] = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            if label is not None:
                txt = f'f{int(label):04d}' if c == 0 else (f'f{int(label):04d} 3DGS' if c == 1 else f'f{int(label):04d} view {c}')
                cv2.putText(sheet, txt, (x0 + 8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    write_png(path, cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))


def run_novel(renderer, bg=(0.5, 0.5, 0.5)):
    import cv2
    d = np.load(os.path.join(HERE, '..', 'fr1_room_52full.npz'), allow_pickle=True)
    poses = d['poses'].astype(np.float64)
    rgb = d['rgb']
    P1020 = poses[1020]
    views = {}
    views['orbitL_7'] = orbit_pose(P1020, yaw_deg=-7.0, radius=2.5, world_up=True)
    views['orbitR_7'] = orbit_pose(P1020, yaw_deg=+7.0, radius=2.5, world_up=True)
    views['orbitL_14'] = orbit_pose(P1020, yaw_deg=-14.0, radius=2.5, world_up=True)
    views['orbitR_14'] = orbit_pose(P1020, yaw_deg=+14.0, radius=2.5, world_up=True)
    views['up_5'] = orbit_pose(P1020, pitch_deg=-5.0, radius=2.5)      # camera pitches up (looks higher)
    views['down_5'] = orbit_pose(P1020, pitch_deg=+5.0, radius=2.5)    # camera pitches down
    views['dolly_in_03'] = orbit_pose(P1020, dolly=+0.30)
    views['dolly_back_03'] = orbit_pose(P1020, dolly=-0.30)
    views['lateral_L_03'] = orbit_pose(P1020, lateral=-0.30)
    views['lateral_R_03'] = orbit_pose(P1020, lateral=+0.30)
    views['interp_mid_f1020_f1030'] = slerp_pose(poses[1020], poses[1030], 0.5)
    views['interp_mid_f0300_f0310'] = slerp_pose(poses[300], poses[310], 0.5)
    views['interp_mid_f0600_f0612'] = slerp_pose(poses[600], poses[612], 0.5)
    meta = {}
    for name, P in views.items():
        rgb_u8, alpha = renderer.render_pose(P, bg=bg, return_alpha=True)
        write_png(os.path.join(OUT_DIR, f'gs_novel_{name}.png'), rgb_u8)
        cov = float((alpha[..., 0] > 127).mean())
        dc = float(np.linalg.norm(P[:3, 3] - P1020[:3, 3]))
        meta[name] = {'camera_center': P[:3, 3].tolist(), 'delta_m_from_f1020': dc, 'coverage_alpha>0.5': cov}
        print(f'[novel] {name:26s} d={dc:.3f} m from f1020, coverage {cov:.4f}')
    with open(os.path.join(HERE, 'novel_views.json'), 'w') as f:
        json.dump({k: {'c2w': v.tolist(), **meta[k]} for k, v in views.items()}, f, indent=1)
    # sheets: orbit around f1020 | dolly/interp
    tiles = [(views['orbitL_14'], None, None)]
    tiles = []
    sheet1 = []
    for name in ['orbitL_14', 'orbitL_7', 'orbitR_7', 'orbitR_14']:
        im = read_png(os.path.join(OUT_DIR, f'gs_novel_{name}.png'))
        sheet1.append((name, im))
    write_png(os.path.join(OUT_DIR, 'gs_novel_sheet_orbit.png'), _hcat([im for _, im in sheet1]))
    sheet2 = []
    for name in ['up_5', 'down_5', 'dolly_in_03', 'lateral_L_03', 'lateral_R_03', 'interp_mid_f1020_f1030']:
        sheet2.append(read_png(os.path.join(OUT_DIR, f'gs_novel_{name}.png')))
    write_png(os.path.join(OUT_DIR, 'gs_novel_sheet_misc.png'), _grid(sheet2, cols=3))
    return meta


def _hcat(imgs):
    return np.concatenate(imgs, axis=1)


def _grid(imgs, cols=3, pad=4):
    rows = (len(imgs) + cols - 1) // cols
    h, w = imgs[0].shape[:2]
    out = np.full((rows * (h + pad) + pad, cols * (w + pad) + pad, 3), 30, np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        out[pad + r * (h + pad):pad + r * (h + pad) + h, pad + c * (w + pad):pad + c * (w + pad) + w] = im
    return out


def run_bench(renderer, n=40):
    te = np.load(os.path.join(HERE, 'test_cache.npz'))
    poses = te['poses'][:min(n, len(te['idx']))].astype(np.float32)
    P = np.stack([poses[i % len(poses)] for i in range(n)], 0)
    # warmup
    for i in range(5):
        renderer.render_tensors(P[i:i + 1], bg=(0, 0, 0), packed=True)
    torch.cuda.synchronize()
    res = {}
    for packed in [True, False]:
        ts = []
        for i in range(n):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            renderer.render_tensors(P[i:i + 1], bg=(0, 0, 0), packed=packed)
            torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
        res[f'packed_{packed}_render_only_ms_median'] = float(np.median(ts))
        res[f'packed_{packed}_render_only_ms_mean'] = float(np.mean(ts))
        res[f'packed_{packed}_render_only_ms_p90'] = float(np.percentile(ts, 90))
    # end-to-end: pose -> PNG file
    tmp = os.path.join(HERE, '_bench_tmp.png')
    ts = []
    for i in range(n):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        render_pose(P[i], out_png_path=tmp, bg=(0.5, 0.5, 0.5), renderer=renderer)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    res['e2e_render_plus_png_write_ms_median'] = float(np.median(ts))
    res['e2e_render_plus_png_write_ms_mean'] = float(np.mean(ts))
    try:
        os.remove(tmp)
    except OSError:
        pass
    res['num_gaussians'] = renderer.num_gaussians
    res['sh_degree'] = renderer.sh_degree
    res['vram_alloc_mb'] = torch.cuda.memory_allocated() / 2 ** 20
    print('[bench]', json.dumps(res, indent=1))
    with open(os.path.join(HERE, 'bench.json'), 'w') as f:
        json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['eval', 'novel', 'bench', 'pose', 'both'])
    ap.add_argument('--model', default=MODEL_PATH)
    ap.add_argument('--pose-json', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--bg', default='grey', help='black|grey|white or r,g,b (0-1)')
    args = ap.parse_args()
    r = GSRenderer(args.model)
    print(f'[render_views] loaded {args.model}: {r.num_gaussians} gaussians, sh_degree {r.sh_degree}, {r.W}x{r.H}')
    if args.cmd in ('eval', 'both'):
        run_eval(r)
    if args.cmd in ('novel', 'both'):
        run_novel(r)
    if args.cmd in ('bench', 'both'):
        run_bench(r)
    if args.cmd == 'pose':
        P = json.loads(args.pose_json)
        if isinstance(P, dict):
            P = P.get('c2w', P.get('pose'))
        bg = {'black': (0, 0, 0), 'grey': (0.5, 0.5, 0.5), 'white': (1, 1, 1)}.get(args.bg)
        if bg is None:
            bg = tuple(float(v) for v in args.bg.split(','))
        out = args.out or os.path.join(OUT_DIR, 'gs_pose.png')
        rgb_u8, alpha = render_pose(P, out_png_path=out, bg=bg, renderer=r, return_alpha=True)
        print('wrote', out, 'shape', rgb_u8.shape, 'alpha_mean', float(alpha.mean()) / 255)


if __name__ == '__main__':
    main()
