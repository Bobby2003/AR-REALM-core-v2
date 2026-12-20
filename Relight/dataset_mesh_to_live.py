"""Convert a dataset-derived high-resolution mesh (e.g. RoomStudio room02 room_mesh.ply, Offline/Oasis outputs)
into the live viewer's world (Relight/live/*): mesh.bin (RLM3) + ao.bin (RAO2) + meta.json (+ color.jpg).

Used for the dataset-driven acceptance run (camera device offline): the scene comes from the recorded
room02 dataset (RoomStudio/room02/scene.npz: 298 keyframes, 275 train views) and its room mesh.
"""
import sys, os, json, time, argparse
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

def read_ply(path):
    with open(path, 'rb') as f:
        raw = f.read()
    iend = raw.index(b'end_header'); j = raw.index(b'\n', iend) + 1
    txt = raw[:j].decode('ascii')
    data = raw[j:]
    nv = nf = 0
    for l in txt.splitlines():
        if l.startswith('element vertex'): nv = int(l.split()[-1])
        elif l.startswith('element face'): nf = int(l.split()[-1])
    vdt = np.dtype([('x', '<f8'), ('y', '<f8'), ('z', '<f8'), ('nx', '<f8'), ('ny', '<f8'), ('nz', '<f8'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    V = np.frombuffer(data[:nv * vdt.itemsize], dtype=vdt)
    pos = np.stack([V['x'], V['y'], V['z']], 1).astype(np.float32)
    col = np.stack([V['r'], V['g'], V['b']], 1).astype(np.uint8)
    fdt = np.dtype([('c', 'u1'), ('i0', '<u4'), ('i1', '<u4'), ('i2', '<u4')])
    fb = data[nv * vdt.itemsize: nv * vdt.itemsize + nf * fdt.itemsize]
    F = np.frombuffer(fb, dtype=fdt)
    assert int(F['c'][0]) == 3 and int(F['c'].max()) == 3, 'only triangle meshes supported'
    faces = np.stack([F['i0'], F['i1'], F['i2']], 1).astype(np.uint32)
    assert int(faces.max()) < nv
    return pos, col, faces

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', default=os.path.join(HERE, '..', 'RoomStudio', 'room02', 'room_mesh.ply'))
    ap.add_argument('--scene', default=os.path.join(HERE, '..', 'RoomStudio', 'room02', 'scene.npz'))
    ap.add_argument('--out', default=os.path.join(HERE, 'live'))
    ap.add_argument('--frame', type=int, default=230)
    ap.add_argument('--ao-rays', type=int, default=16)
    ap.add_argument('--no-ao', action='store_true')
    ap.add_argument('--name', default='RoomStudio room02 room_mesh.ply (dataset-derived)')
    a = ap.parse_args()
    t0 = time.time()
    V, C, F = read_ply(a.ply)
    nV, nF = len(V), len(F)
    print('ply: %d verts %d faces  (%.1f s)  bbox %s %s' % (nV, nF, time.time() - t0, V.min(0).round(2), V.max(0).round(2)), flush=True)
    out = a.out
    os.makedirs(out, exist_ok=True)
    # RLM3: magic, nV, nF, verts f32, colours u8, faces u32, labels u8[nF], plane_ids u8[nF]
    with open(os.path.join(out, 'mesh.bin'), 'wb') as f:
        f.write(b'RLM3' + np.array([nV, nF], '<u4').tobytes())
        f.write(np.ascontiguousarray(V, np.float32).tobytes())
        f.write(np.ascontiguousarray(C, np.uint8).tobytes())
        f.write(np.ascontiguousarray(F, np.uint32).tobytes())
        f.write(np.zeros(nF, np.uint8).tobytes())
        f.write(np.zeros(nF, np.uint8).tobytes())
    print('mesh.bin written %.1f MB' % (os.path.getsize(os.path.join(out, 'mesh.bin')) / 1e6), flush=True)
    ao_meta = None
    if not a.no_ao:
        try:
            import live_ao
            ta = time.time()
            ao = live_ao.ao_for_mesh(V, F, max_dist=2.5, rays=a.ao_rays, min_rays=0)
            print('AO: %d verts rays=%d in %.2f s mean %.3f' % (nV, a.ao_rays, time.time() - ta, float(ao.mean())), flush=True)
            with open(os.path.join(out, 'ao.bin'), 'wb') as f:
                f.write(b'RAO2' + np.array([nV], '<u4').tobytes() + ao.astype(np.float32).tobytes() + np.ascontiguousarray(V, np.float32).tobytes())
            eff = int(live_ao.last_timing.get('rays_effective', a.ao_rays))
            ao_meta = dict(time=time.time(), rays=eff, mean=round(float(ao.mean()), 3), nV=int(nV))
        except Exception as e:
            import traceback; traceback.print_exc()
    s = np.load(a.scene, allow_pickle=False)
    K = np.asarray(s['K'], float).ravel(); P = s['poses']; rgb = s['rgb']
    fi = int(a.frame) % len(P)
    pose = np.asarray(P[fi], float).reshape(4, 4)
    cv2.imencode('.jpg', cv2.cvtColor(np.asarray(rgb[fi]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(out, 'color.jpg'))
    # vertex height classes for the status line (world +Y down)
    ys = np.percentile(V[:, 1], [1, 99])
    meta = dict(time=time.time(), frames=int(len(P)), fps=0.0, verts=int(nV), faces=int(nF), lost=0, voxel=0.0,
                cls={'0': int(nV)}, planes=[], texplanes=[], source=a.name,
                pose=pose.tolist(), intr=[float(K[0]), float(K[1]), float(K[2]), float(K[3]), 640, 400],
                cam=[float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])],
                dataset_frame=fi, dataset_y_p01=[float(ys[0]), float(ys[1])])
    if ao_meta: meta['ao'] = ao_meta
    tmp = os.path.join(out, 'meta.json.tmp'); open(tmp, 'w').write(json.dumps(meta)); os.replace(tmp, os.path.join(out, 'meta.json'))
    print('meta.json written; total %.1f s' % (time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
