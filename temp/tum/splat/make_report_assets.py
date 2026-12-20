"""Post-training analysis: aggregate metrics / curves / comparison sheets for REPORT.md.
Run after: render_views.py both
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(ROOT, 'Relight', 'out', 'splat_test')
sys.path.insert(0, HERE)
from render_views import write_png, read_png, GSRenderer, KEY_FRAMES
import cv2

ev = json.load(open(os.path.join(HERE, 'eval_metrics.json')))
bench = json.load(open(os.path.join(HERE, 'bench.json')))
ck = json.load(open(os.path.join(HERE, 'summary_main.json')))
novel = json.load(open(os.path.join(HERE, 'novel_views.json')))
te = np.load(os.path.join(HERE, 'test_cache.npz'))
sharp_te = te['sharp']; idx_te = te['idx']
sharp_map = {int(f): float(s) for f, s in zip(idx_te, sharp_te)}
log = [json.loads(l) for l in open(os.path.join(HERE, 'log_main.jsonl'))]

rows = ev['per_frame']
for r in rows:
    r['sharp'] = sharp_map[r['frame']]
sh = np.array([r['sharp'] for r in rows])
ps = np.array([r['psnr'] for r in rows]); ss = np.array([r['ssim'] for r in rows])
med = np.median(sh)
out = {}
out['final'] = ck['final']
out['ckpt'] = {'step': ck['final']['step'], 'num_gaussians': ev['num_gaussians'], 'sh_degree': ev['sh_degree'],
               'W': ev['image_wh'][0], 'H': ev['image_wh'][1], 'scene_scale': ck['scene_scale'], 'K': ck['args'].get('K')}
out['train_args'] = ck['args']
out['eval'] = {k: ev[k] for k in ev if k != 'per_frame'}
out['bench'] = bench
for name, m in [('sharp_test_frames (sharpness>=median)', sh >= med), ('blurry_test_frames (sharpness<median)', sh < med)]:
    out.setdefault('splits', {})[name] = {'n': int(m.sum()), 'psnr_mean': float(ps[m].mean()), 'psnr_median': float(np.median(ps[m])),
                                          'ssim_mean': float(ss[m].mean())}
out['key_frames'] = [r for r in rows if r['frame'] in KEY_FRAMES]
order = np.argsort(ps)
out['worst5'] = [rows[i] for i in order[:5]]
out['best5'] = [rows[i] for i in order[-5:][::-1]]
# training curve milestones
mil = []
for l in log:
    if l['step'] % 1000 == 0:
        mil.append({k: l[k] for k in ['step', 'loss', 'loss_ema', 'l1', 'ssim', 'n_gaussians', 'elapsed', 'iters_per_s', 'vram_mb']})
out['milestones'] = mil
json.dump(out, open(os.path.join(HERE, 'summary_numbers.json'), 'w'), indent=1)
print(json.dumps({k: out[k] for k in ['final', 'ckpt', 'eval', 'bench', 'splits', 'key_frames', 'worst5', 'best5']}, indent=1))
print('milestones:')
for m in mil:
    print(f"  step {m['step']:6d} loss {m['loss_ema']:.4f} SSIM {m['ssim']:.3f} G {m['n_gaussians']/1000:.0f}k t {m['elapsed']:.0f}s {m['iters_per_s']:.1f} it/s vram {m['vram_mb']:.0f}MB")

# ------------------------------------------------------------------ comparison sheets
def label(img, text, scale=0.6, thick=2):
    im = img.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(im, (0, 0), (tw + 16, th + 14), (20, 20, 20), -1)
    cv2.putText(im, text, (8, th + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), thick, cv2.LINE_AA)
    return im

# 1) original | mesh (final_fXXXX) | 3DGS
for f in KEY_FRAMES:
    te_rgb = te['rgb'][list(idx_te).index(f)]
    gs = read_png(os.path.join(OUT, f'gs_f{f:04d}.png'))
    mp = os.path.join(ROOT, 'Relight', 'out', 'recon_test', f'final_f{f:04d}.png')
    tiles = [label(te_rgb, f'GT original f{f:04d}'), ]
    if os.path.exists(mp):
        tiles.append(label(read_png(mp), f'mesh TSDF render f{f:04d} (baseline)'))
    tiles.append(label(gs, f'3DGS render f{f:04d} (held-out)'))
    write_png(os.path.join(OUT, f'gs_vs_mesh_f{f:04d}.png'), np.concatenate(tiles, axis=1))

# 2) main side-by-side sheet (GT | 3DGS) with labels
tiles = []
for f in KEY_FRAMES:
    j = list(idx_te).index(f)
    gt = label(te['rgb'][j], f'GT original f{f:04d}')
    gs = label(read_png(os.path.join(OUT, f'gs_f{f:04d}.png')), f'3DGS render f{f:04d}  PSNR {ev["per_frame"][j]["psnr"]:.1f} dB / SSIM {ev["per_frame"][j]["ssim"]:.3f}')
    tiles.append(np.concatenate([gt, gs], axis=1))
sheet = np.concatenate(tiles, axis=0)
write_png(os.path.join(OUT, 'gs_compare_sheet.png'), sheet)

# 3) novel views labelled sheets
def sheet_of(names, cols, path, cell=(640, 480)):
    w, h = cell
    rows = (len(names) + cols - 1) // cols
    canvas = np.full((rows * (h + 4) + 4, cols * (w + 4) + 4, 3), 24, np.uint8)
    for i, n in enumerate(names):
        r, c = divmod(i, cols)
        im = label(read_png(os.path.join(OUT, f'gs_novel_{n}.png')), n)
        canvas[4 + r * (h + 4):4 + r * (h + 4) + h, 4 + c * (w + 4):4 + c * (w + 4) + w] = im
    write_png(path, canvas)

sheet_of(['orbitL_7', 'orbitR_7', 'orbitL_14', 'orbitR_14'], 2, os.path.join(OUT, 'gs_novel_sheet_orbit.png'))
sheet_of(['up_5', 'down_5', 'dolly_in_03', 'lateral_L_03', 'lateral_R_03', 'interp_mid_f1020_f1030'], 3,
         os.path.join(OUT, 'gs_novel_sheet_misc.png'))
print('sheets written')
