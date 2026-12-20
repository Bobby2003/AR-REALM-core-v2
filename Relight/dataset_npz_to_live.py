"""Publish an offline dataset reconstruction (npz with V[n,3] float32, F[m,3] uint32, C[n,3] uint8)
into Relight/live/ for the live_viewer (RLM3 mesh.bin + RAO2 ao.bin + meta.json + color.jpg).

  python dataset_npz_to_live.py --npz temp/tum/recon/room_fine.npz --scene temp/tum/fr1_room_52full.npz \
         --frame 70 --out live --ao-rays 16
"""
import os, sys, json, time, argparse
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--scene', default=os.path.join(HERE, '..', 'temp', 'tum', 'fr1_room_52full.npz'))
    ap.add_argument('--frame', type=int, default=70)
    ap.add_argument('--out', default=os.path.join(HERE, 'live'))
    ap.add_argument('--ao-rays', type=int, default=16)
    ap.add_argument('--no-ao', action='store_true')
    ap.add_argument('--ao-grid', type=float, default=0.05, help='spatial hash cell for AO resampling (viewer uses 0.06)')
    ap.add_argument('--source', default='TUM RGB-D freiburg1_room offline fine reconstruction')
    a = ap.parse_args()
    t0 = time.time(); out = a.out; os.makedirs(out, exist_ok=True)
    d = np.load(a.npz)
    V = np.ascontiguousarray(d['V'], np.float32); F = np.ascontiguousarray(d['F'], np.uint32); C = np.ascontiguousarray(d['C'], np.uint8)
    nV, nF = len(V), len(F)
    print('mesh: %d verts %d faces bbox %s %s' % (nV, nF, V.min(0).round(2), V.max(0).round(2)), flush=True)
    tmp = os.path.join(out, 'mesh.bin.tmp')
    with open(tmp, 'wb') as f:
        f.write(b'RLM3' + np.array([nV, nF], '<u4').tobytes())
        f.write(V.tobytes()); f.write(C.tobytes()); f.write(F.tobytes())
        f.write(np.zeros(nF, np.uint8).tobytes()); f.write(np.zeros(nF, np.uint8).tobytes())
    os.replace(tmp, os.path.join(out, 'mesh.bin'))
    print('mesh.bin %.1f MB' % (os.path.getsize(os.path.join(out, 'mesh.bin')) / 1e6), flush=True)
    ao_meta = None
    if not a.no_ao:
        try:
            import live_ao
            ta = time.time()
            ao = live_ao.ao_for_mesh(V, F, max_dist=2.5, rays=a.ao_rays, min_rays=0)
            print('AO %d verts rays=%d in %.1f s mean %.3f' % (nV, a.ao_rays, time.time() - ta, float(ao.mean())), flush=True)
            tmpa = os.path.join(out, 'ao.bin.tmp')
            with open(tmpa, 'wb') as f:
                f.write(b'RAO2' + np.array([nV], '<u4').tobytes() + ao.astype(np.float32).tobytes() + V.tobytes())
            os.replace(tmpa, os.path.join(out, 'ao.bin'))
            eff = int(live_ao.last_timing.get('rays_effective', a.ao_rays))
            ao_meta = dict(time=time.time(), rays=eff, mean=round(float(ao.mean()), 3), nV=int(nV))
        except Exception:
            import traceback; traceback.print_exc()
    s = np.load(a.scene, allow_pickle=False)
    K = np.asarray(s['K'], float).ravel(); P = s['poses']; rgb = s['rgb']; H, W = rgb.shape[1:3]
    fi = int(a.frame) % len(P); pose = np.asarray(P[fi], float).reshape(4, 4)
    cv2.imencode('.jpg', cv2.cvtColor(np.asarray(rgb[fi]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(out, 'color.jpg'))
    meta = dict(time=time.time(), frames=int(len(P)), fps=0.0, verts=int(nV), faces=int(nF), lost=0, voxel=0.0,
                cls={'0': int(nV)}, planes=[], texplanes=[], source=a.source, offline=True,
                pose=pose.tolist(), intr=[float(K[0]), float(K[1]), float(K[2]), float(K[3]), int(W), int(H)],
                cam=[float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])], dataset_frame=fi)
    if ao_meta: meta['ao'] = ao_meta
    tm = os.path.join(out, 'meta.json.tmp'); open(tm, 'w').write(json.dumps(meta)); os.replace(tm, os.path.join(out, 'meta.json'))
    # neutralise shells / window quads / extras from previous live sessions
    now = time.time()
    for fn, obj in (('shell.json', dict(time=now, quads=[], bbox=None, skipped=[])), ('window.json', dict(time=now, quads=[]))):
        tp = os.path.join(out, fn + '.tmp'); open(tp, 'w').write(json.dumps(obj)); os.replace(tp, os.path.join(out, fn))
    for fn in os.listdir(out):
        if fn.startswith('tex_') and fn.endswith('.png'):
            try: os.remove(os.path.join(out, fn))
            except OSError: pass
    print('meta.json written; frame', fi, 'total %.1f s' % (time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
