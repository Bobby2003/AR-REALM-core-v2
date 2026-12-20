"""Fine offline TSDF fusion of TUM RGB-D fr1_room using GT mocap poses (Open3D ScalableTSDFVolume, CPU).
Reads raw PNGs directly with verified association (temp/tum/recon/assoc.npz).
Writes extracted triangle mesh to temp/tum/recon/meshes/<name>.npz (V f32, F u32, C u8 vertex colours from TSDF)
and a JSON stats file.

Usage: python run_tsdf.py --name base6 --voxel 0.006 --trunc-vox 4 --depth-trunc 6.0 --filter raw
"""
import os, sys, time, json, argparse
import numpy as np, cv2
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def load_rgb(i, rpaths):
    im = imread_u(os.path.join(SEQ, str(rpaths[i])), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(im[:, :, ::-1])

def load_depth_mm(i, dpaths):
    d = imread_u(os.path.join(SEQ, str(dpaths[i])))
    if d.ndim == 3:
        d = d[:, :, 0]
    return d.astype(np.float32) * 0.2  # raw png value = depth_m*5000 -> mm = val*0.2


def filter_depth_mm(d_mm, mode, zmin=0.25, zmax=8.5):
    """Return filtered depth in mm (float32). mode: raw | bilat | fly | bilat_fly"""
    if mode == 'raw':
        d = d_mm.copy()
        d[(d < zmin * 1000) | (d > zmax * 1000)] = 0
        return d
    z = d_mm.astype(np.float32) / 1000.0
    valid = (z >= zmin) & (z <= zmax)
    zv = np.where(valid, z, 0).astype(np.float32)
    if mode in ('bilat', 'bilat_fly'):
        # fill invalid pixels (for filter support only) via nearest-valid-ish inpainting on uint8-quantised depth
        z16 = np.clip(zv * 1000.0, 0, 65535).astype(np.uint16)
        # inpaint only works on 8-bit or 32F? cv2.inpaint supports 8-bit 1/3ch. Use distance-transform nearest neighbour instead.
        if (~valid).any():
            # fast nearest-valid fill via cv2.distanceTransformWithLabels on invalid mask
            inv = (~valid).astype(np.uint8)
            # cv2.distanceTransformWithLabels: labels of nearest zero pixel
            dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            # labels index zero pixels in scan order; build lookup of valid pixel coordinates in scan order
            ys, xs = np.nonzero(inv == 0)
            lut_y = np.zeros(labels.max() + 1, np.int32); lut_x = np.zeros(labels.max() + 1, np.int32)
            lut_y[labels[ys, xs]] = ys; lut_x[labels[ys, xs]] = xs
            zfill = zv[lut_y[labels], lut_x[labels]]
        else:
            zfill = zv.copy()
        zf = cv2.bilateralFilter(zfill.astype(np.float32), d=5, sigmaColor=0.025, sigmaSpace=1.5)
        out = np.where(valid, zf, 0).astype(np.float32)
    else:
        out = np.where(valid, z, 0).astype(np.float32)
    if mode in ('fly', 'bilat_fly'):
        # reject flying pixels: compare with 3x3 local median of valid depth (medianBlur on masked float: set invalid to large value? use median of raw with zeros excluded)
        # simple approach: median filter on filled depth, reject if |d - med| > thr
        zsrc = out if mode == 'bilat_fly' else np.where(valid, z, 0).astype(np.float32)
        if valid.any() and (~valid).any():
            inv = (~valid).astype(np.uint8)
            dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(inv == 0)
            lut_y = np.zeros(labels.max() + 1, np.int32); lut_x = np.zeros(labels.max() + 1, np.int32)
            lut_y[labels[ys, xs]] = ys; lut_x[labels[ys, xs]] = xs
            zfill = zsrc[lut_y[labels], lut_x[labels]]
        else:
            zfill = zsrc.copy()
        med = cv2.medianBlur(zfill.astype(np.float32), 3)
        thr = 0.015 + 0.012 * zsrc  # metres
        keep = valid & (np.abs(zsrc - med) <= thr)
        out = np.where(keep, zsrc, 0).astype(np.float32)
    return (out * 1000.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--voxel', type=float, default=0.006)
    ap.add_argument('--trunc-vox', type=float, default=4.0)
    ap.add_argument('--depth-trunc', type=float, default=6.0)
    ap.add_argument('--filter', default='raw', choices=['raw', 'bilat', 'fly', 'bilat_fly'])
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=-1)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--min-ten', type=float, default=0.0, help='skip frames with tenengrad below this')
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--color', default='rgb8', choices=['rgb8', 'gray32'])
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--unit', type=int, default=16)
    ap.add_argument('--extract', type=int, default=1)
    ap.add_argument('--cluster', type=int, default=1)
    ap.add_argument('--mask-npy', default='')
    a = ap.parse_args()

    a_npz = np.load(os.path.join(OUT, 'assoc.npz'))
    K = a_npz['K'].astype(float); poses = a_npz['poses']; rpaths = a_npz['rpaths']; dpaths = a_npz['dpaths']
    N = len(poses)
    end = N if a.end < 0 else min(a.end, N)
    diag = np.load(os.path.join(OUT, 'diag.npz'))
    sel = [i for i in range(a.start, end, a.step) if diag['sharp_ten'][i] >= a.min_ten]
    if a.max_frames:
        sel = sel[:a.max_frames]
    print('frames selected: %d of %d (range %d..%d step %d min-ten %.0f)' % (len(sel), N, a.start, end, a.step, a.min_ten), flush=True)

    MASK = None
    if a.mask_npy:
        MASK = np.load(a.mask_npy if os.path.isabs(a.mask_npy) else os.path.join(OUT, a.mask_npy))
        print('mask loaded', MASK.shape, MASK.dtype, 'mean', float(MASK.mean()), flush=True)
    voxel = a.voxel; sdf_trunc = voxel * a.trunc_vox
    coltype = o3d.pipelines.integration.TSDFVolumeColorType.RGB8 if a.color == 'rgb8' else o3d.pipelines.integration.TSDFVolumeColorType.Gray32
    vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel, sdf_trunc=sdf_trunc, color_type=coltype,
                                                        volume_unit_resolution=a.unit, depth_sampling_stride=a.stride)
    Kintr = o3d.camera.PinholeCameraIntrinsic(640, 480, float(K[0]), float(K[1]), float(K[2]), float(K[3]))
    t0 = time.time(); tload = 0.0; tfilter = 0.0
    for k, i in enumerate(sel):
        tl = time.time()
        rgb = load_rgb(i, rpaths)
        dmm = load_depth_mm(i, dpaths)
        tload += time.time() - tl
        tf = time.time()
        if a.filter != 'raw':
            dmm = filter_depth_mm(dmm, a.filter)
        else:
            dmm[(dmm < 250) | (dmm > 8500)] = 0
        if a.mask_npy:
            dmm = dmm * MASK[i]
        tfilter += time.time() - tf
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(np.ascontiguousarray(dmm)),
            depth_scale=1000.0, depth_trunc=a.depth_trunc, convert_rgb_to_intensity=False)
        T_cw = np.linalg.inv(poses[i])
        vol.integrate(rgbd, Kintr, T_cw)
        if (k + 1) % 100 == 0 or k + 1 == len(sel):
            print('  integrated %d/%d  elapsed %.1fs (load %.1fs filter %.1fs) last-frame %.3fs' % (k + 1, len(sel), time.time() - t0, tload, tfilter, time.time() - tl - (tfilter - 0) + 0), flush=True)
    tint = time.time() - t0
    print('integration done %.1fs (load %.1fs, filter %.1fs, integrate %.1fs)' % (tint, tload, tfilter, tint - tload - tfilter), flush=True)
    stats = dict(name=a.name, voxel=voxel, sdf_trunc=sdf_trunc, trunc_vox=a.trunc_vox, depth_trunc=a.depth_trunc, filter=a.filter,
                 n_frames=len(sel), min_ten=a.min_ten, start=a.start, end=end, step=a.step, stride=a.stride, unit=a.unit,
                 t_integrate=tint, t_load=tload, t_filter=tfilter)
    if a.extract:
        te = time.time()
        mesh = vol.extract_triangle_mesh()
        V = np.asarray(mesh.vertices, np.float32); F = np.asarray(mesh.triangles, np.uint32)
        C = np.clip(np.asarray(mesh.vertex_colors) * 255.0 + 0.5, 0, 255).astype(np.uint8) if mesh.has_vertex_colors() else np.zeros((len(V), 3), np.uint8)
        text = time.time() - te
        print('extract mesh: %d verts %d faces in %.1fs' % (len(V), len(F), text), flush=True)
        area = float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()) if len(F) else 0.0
        stats.update(nverts=int(len(V)), nfaces=int(len(F)), t_extract=text, area=area,
                     bbox_min=V.min(0).tolist() if len(V) else None, bbox_max=V.max(0).tolist() if len(V) else None)
        os.makedirs(os.path.join(OUT, 'meshes'), exist_ok=True)
        if a.cluster:
            tc = time.time()
            tm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.astype(np.float64)), o3d.utility.Vector3iVector(F.astype(np.int32)))
            labels = np.asarray(tm.cluster_connected_triangles()[0])
            cnt = np.bincount(labels); order = np.argsort(-cnt)
            print('components: %d, top sizes %s (%.1fs)' % (len(order), cnt[order[:12]].tolist(), time.time() - tc), flush=True)
            stats.update(comp_sizes=cnt[order[:20]].tolist(), ncomp=int(len(order)))
            np.savez(os.path.join(OUT, 'meshes', a.name + '.npz'), V=V, F=F, C=C, comp_labels=labels.astype(np.int32), comp_sizes=cnt)
        else:
            np.savez(os.path.join(OUT, 'meshes', a.name + '.npz'), V=V, F=F, C=C)
        print('mesh area %.2f m2, bbox %s .. %s' % (area, V.min(0).round(2), V.max(0).round(2)), flush=True)
    stats['t_total'] = time.time() - t0
    json.dump(stats, open(os.path.join(OUT, 'meshes', a.name + '.json'), 'w'), indent=1)
    print('STATS', json.dumps({k: stats[k] for k in ['name', 'voxel', 'n_frames', 't_integrate', 't_extract', 'nverts', 'nfaces', 'ncomp', 'area'] if k in stats}), flush=True)

if __name__ == '__main__':
    main()
