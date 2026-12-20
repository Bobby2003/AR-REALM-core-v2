"""Diagnostics of TUM fr1_room: RGB sharpness, depth validity, camera speed. Saves contact sheets.
Reads raw PNGs via fast association (temp/tum/recon/assoc.npz)."""
import os, time, sys
import numpy as np, cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
TEST = os.path.join(ROOT, 'Relight', 'out', 'recon_test')
os.makedirs(TEST, exist_ok=True)

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def save(path, bgr):
    cv2.imencode(os.path.splitext(path)[1], bgr)[1].tofile(path)

a = np.load(os.path.join(OUT, 'assoc.npz'))
K = a['K']; P = a['poses']; rpaths = a['rpaths']; dpaths = a['dpaths']
N = len(P)
print('N', N, 'K', K, flush=True)

def load_rgb(i):
    return imread_u(os.path.join(SEQ, str(rpaths[i])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()

def load_depth_mm(i):
    d = imread_u(os.path.join(SEQ, str(dpaths[i])))
    if d.ndim == 3:
        d = d[:, :, 0]
    return d.astype(np.float32) * 0.2  # mm

sharp_lap = np.zeros(N, np.float32)
sharp_ten = np.zeros(N, np.float32)
dvalid = np.zeros(N, np.float32)
dmed = np.zeros(N, np.float32)
dmax = np.zeros(N, np.float32)
dmax_all = np.zeros(N, np.float32)
rgb_sat = np.zeros(N, np.float32)
t0 = time.time()
for i in range(N):
    rgb = load_rgb(i)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gc = g.astype(np.float32)
    lap = cv2.Laplacian(gc, cv2.CV_32F, ksize=3)
    sharp_lap[i] = lap[8:-8, 8:-8].var()
    gx = cv2.Sobel(gc, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gc, cv2.CV_32F, 0, 1, ksize=3)
    sharp_ten[i] = (gx * gx + gy * gy)[8:-8, 8:-8].mean()
    rgb_sat[i] = (rgb.max(axis=2) >= 254).mean()
    d = load_depth_mm(i)
    v = d[d > 0]
    dvalid[i] = v.size / d.size
    if v.size:
        dmed[i] = np.median(v)
        dmax[i] = np.percentile(v, 99.5)
        dmax_all[i] = v.max()
print('metrics in %.1fs' % (time.time() - t0), flush=True)

pos = P[:, :3, 3]
dt = 1.0 / 30.0
vel = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt
ang = []
for i in range(N - 1):
    R = P[i, :3, :3].T @ P[i + 1, :3, :3]
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang.append(np.degrees(np.arccos(c)) / dt)
ang = np.array(ang)

def stats(name, x):
    q = np.percentile(x, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    print('%-12s min %8.3f p1 %8.3f p5 %8.3f p25 %8.3f med %8.3f p75 %8.3f p95 %8.3f p99 %8.3f max %8.3f' % (name, *q))

stats('lapvar', sharp_lap); stats('tenengrad', sharp_ten)
stats('dvalid', dvalid); stats('dmed_mm', dmed); stats('dp99.5_mm', dmax); stats('dmax_mm', dmax_all)
stats('vel_m/s', vel); stats('ang_deg/s', ang); stats('rgb_sat', rgb_sat)
print('corr sharp_ten vs vel %.3f, vs ang %.3f' % (np.corrcoef(sharp_ten[:-1], vel)[0, 1], np.corrcoef(sharp_ten[:-1], ang)[0, 1]), flush=True)
print('frame  lapvar tenengrad dvalid dmed_mm dp99_mm  vel  ang')
for i in range(0, N, 25):
    print('%5d %8.1f %8.1f %.3f %7.1f %7.1f %5.2f %5.1f' % (i, sharp_lap[i], sharp_ten[i], dvalid[i], dmed[i], dmax[i], vel[min(i, N - 2)], ang[min(i, N - 2)]))
np.savez(os.path.join(OUT, 'diag.npz'), sharp_lap=sharp_lap, sharp_ten=sharp_ten, dvalid=dvalid, dmed=dmed, dmax=dmax, dmax_all=dmax_all, vel=vel, ang=ang, rgb_sat=rgb_sat)

idxs = [0, 70, 150, 220, 300, 380, 460, 540, 620, 700, 760, 840, 920, 1000, 1080, 1160, 1240, 1320]
def sheet_rgb(idxs, name, cols=3, scale=0.5):
    rows = (len(idxs) + cols - 1) // cols
    w, h = int(640 * scale), int(480 * scale)
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, i in enumerate(idxs):
        im = load_rgb(i)[:, :, ::-1]
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(im, 'f%d lap%.0f ten%.0f' % (i, sharp_lap[i], sharp_ten[i]), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        r, c = divmod(k, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    save(os.path.join(TEST, name), canvas)

sheet_rgb(idxs, 'diag_rgb_sheet.jpg', cols=3, scale=0.5)
for i in [70, 300, 760, 1020]:
    save(os.path.join(TEST, 'orig_f%04d.png' % i), load_rgb(i)[:, :, ::-1])
order = np.argsort(-sharp_ten)
print('sharpest 12:', order[:12], sharp_ten[order[:12]].round(1))
print('blurriest 12:', order[-12:], sharp_ten[order[-12:]].round(1))
sheet_rgb(list(order[:6]) + [70, 300, 760], 'diag_sharpest.jpg', cols=3, scale=0.5)
sheet_rgb(list(order[-6:]) + [1020, 1320, 1361], 'diag_blurriest.jpg', cols=3, scale=0.5)
for i in [70, 300, 760, 1020]:
    d = load_depth_mm(i) / 1000.0
    dv = np.clip(d / 6.0, 0, 1)
    dimg = cv2.applyColorMap((dv * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    dimg[d <= 0] = 0
    save(os.path.join(TEST, 'depth_f%04d.png' % i), dimg)
print('done')
