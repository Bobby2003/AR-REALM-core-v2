"""Export final deliverables: room_fine.npz (recommended: Taubin-4 geometry + blended sharp/TSDF colour + normals),
room_fine_smooth.npz (Taubin-8 geometry + smooth TSDF colour), room_fine_sharp.npz (Taubin-2 + best-single-view colour),
and binary PLYs matching Relight/dataset_mesh_to_live.py read_ply."""
import os, sys, json, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
os.chdir(ROOT)

def write_ply(path, V, F, C, N):
    nv, nf = len(V), len(F)
    header = ('ply\n'
              'format binary_little_endian 1.0\n'
              'comment AR-REALM TUM fr1_room offline TSDF recon (multi-view filtered, Taubin smoothed)\n'
              'element vertex %d\n'
              'property double x\nproperty double y\nproperty double z\n'
              'property double nx\nproperty double ny\nproperty double nz\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              'element face %d\n'
              'property list uchar uint vertex_indices\n'
              'end_header\n' % (nv, nf)).encode('ascii')
    vdt = np.dtype([('x', '<f8'), ('y', '<f8'), ('z', '<f8'), ('nx', '<f8'), ('ny', '<f8'), ('nz', '<f8'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    fdt = np.dtype([('c', 'u1'), ('i0', '<u4'), ('i1', '<u4'), ('i2', '<u4')])
    va = np.empty(nv, dtype=vdt)
    for k, nm in enumerate(['x', 'y', 'z']): va[nm] = V[:, k].astype(np.float64)
    for k, nm in enumerate(['nx', 'ny', 'nz']): va[nm] = N[:, k].astype(np.float64)
    for k, nm in enumerate(['r', 'g', 'b']): va[nm] = C[:, k]
    fa = np.empty(nf, dtype=fdt); fa['c'] = 3; fa['i0'] = F[:, 0]; fa['i1'] = F[:, 1]; fa['i2'] = F[:, 2]
    with open(path, 'wb') as f:
        f.write(header); f.write(va.tobytes()); f.write(fa.tobytes())
    return os.path.getsize(path)

def main():
    cand = os.path.join(OUT, 'cand')
    t0 = time.time()
    info = {}
    # recommended: t4 geometry, C_blend albedo
    z4 = np.load(os.path.join(cand, 't4.npz'))
    V = z4['V'].astype(np.float32); F = z4['F'].astype(np.uint32); N = z4['N'].astype(np.float32)
    assert len(V) < 2 ** 32 and F.max() < len(V)
    C_blend = z4['C_blend']; C_tsdf = z4['C_tsdf']; C_best = z4['C_best']; C_mean = z4['C_mean']
    np.savez(os.path.join(OUT, 'room_fine.npz'), V=V, F=F, C=C_blend, N=N, C_tsdf=C_tsdf, C_best=C_best, C_mean=C_mean)
    sz_ply = write_ply(os.path.join(OUT, 'room_fine.ply'), V, F, C_blend, N)
    info['room_fine'] = dict(nverts=int(len(V)), nfaces=int(len(F)), npz_bytes=os.path.getsize(os.path.join(OUT, 'room_fine.npz')), ply_bytes=sz_ply,
                             bbox_min=V.min(0).tolist(), bbox_max=V.max(0).tolist(), mean_normal_norm=float(np.linalg.norm(N, axis=1).mean()),
                             n_zero_normals=int((np.linalg.norm(N, axis=1) < 0.5).sum()),
                             colour='C_blend = 0.5*TSDF + 0.5*sharpest-view top-4 weighted mean', taubin=4)
    # smooth variant: t8 geometry, TSDF albedo
    z8 = np.load(os.path.join(cand, 't8.npz'))
    V8 = z8['V'].astype(np.float32); F8 = z8['F'].astype(np.uint32); N8 = z8['N'].astype(np.float32)
    Ct8 = z8['C_tsdf']
    np.savez(os.path.join(OUT, 'room_fine_smooth.npz'), V=V8, F=F8, C=Ct8, N=N8, C_blend=z8['C_blend'], C_best=z8['C_best'])
    sz_ply8 = write_ply(os.path.join(OUT, 'room_fine_smooth.ply'), V8, F8, Ct8, N8)
    info['room_fine_smooth'] = dict(nverts=int(len(V8)), nfaces=int(len(F8)), npz_bytes=os.path.getsize(os.path.join(OUT, 'room_fine_smooth.npz')), ply_bytes=sz_ply8,
                                    colour='C_tsdf (TSDF-integrated RGB, smooth)', taubin=8,
                                    mean_normal_norm=float(np.linalg.norm(N8, axis=1).mean()), n_zero_normals=int((np.linalg.norm(N8, axis=1) < 0.5).sum()))
    # sharp variant: t2 geometry, best-single-view colour
    z2 = np.load(os.path.join(cand, 't2.npz'))
    V2 = z2['V'].astype(np.float32); F2 = z2['F'].astype(np.uint32); N2 = z2['N'].astype(np.float32)
    Cb2 = z2['C_best']
    np.savez(os.path.join(OUT, 'room_fine_sharp.npz'), V=V2, F=F2, C=Cb2, N=N2, C_mean=z2['C_mean'], C_tsdf=z2['C_tsdf'])
    info['room_fine_sharp'] = dict(nverts=int(len(V2)), nfaces=int(len(F2)), npz_bytes=os.path.getsize(os.path.join(OUT, 'room_fine_sharp.npz')),
                                   colour='C_best (single sharpest/highest-weight view per vertex)', taubin=2)
    json.dump(info, open(os.path.join(OUT, 'final_export.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))
    # verify PLY with the project's own reader (import only; no edits to Relight)
    sys.path.insert(0, os.path.join(ROOT, 'Relight'))
    import dataset_mesh_to_live as D
    Vp, Cp, Fp = D.read_ply(os.path.join(OUT, 'room_fine.ply'))
    print('read_ply verify room_fine.ply: V %s C %s F %s maxdiff V %.2e C %d F %d' % (Vp.shape, Cp.shape, Fp.shape, np.abs(Vp - V).max(), int(np.abs(Cp.astype(int) - C_blend.astype(int)).max()), int(np.abs(Fp.astype(np.int64) - F.astype(np.int64)).max())))
    Vp8, Cp8, Fp8 = D.read_ply(os.path.join(OUT, 'room_fine_smooth.ply'))
    print('read_ply verify room_fine_smooth.ply: V %s C %s F %s maxdiff V %.2e C %d F %d' % (Vp8.shape, Cp8.shape, Fp8.shape, np.abs(Vp8 - V8).max(), int(np.abs(Cp8.astype(int) - Ct8.astype(int)).max()), int(np.abs(Fp8.astype(np.int64) - F8.astype(np.int64)).max())))
    print('export done %.1fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
