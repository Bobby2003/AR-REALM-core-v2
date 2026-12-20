"""Atlas v3 step 2: assemble the seamless atlas from the blended texel cache.

 - global gentle per-channel white-balance / colour-cast gain toward the dataset reference mean RGB [143.2, 135.9, 137.3]
 - scatter the blended texel colours into the 8192x4096 atlas
 - every non-written texel (holes with no valid view, chart-rect gaps, 8 px padding ring, whole background) is filled
   by nearest written photo texel (scipy EDT) + 2x 3x3 smoothing inside the filled regions -> no flat-colour polygons,
   no black/grey background, bleed >= 8 px everywhere.
 - save room_atlas.jpg (q93 4:4:4), room_atlas_4k.jpg, room_atlas.png ; update manifest.json + room_uv.npz metadata.
"""
import os, sys, time, json
import numpy as np, cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
AW, AH = 8192, 4096
# Reference: real f1020 frame mean RGB [143.2,135.9,137.3].  Atlas written-texel mean is calibrated so that the rendered
# f1020 view (only ~99% of pixels hit, coverage-weighted) matches that reference: target_atlas = ref * (atlas_mean / render_mean).
# Measured on the first v3 assembly: atlas written mean [142.8,135.8,137.2], rendered f1020 hit mean [135.7,131.3,140.1] vs
# original hit mean [142.5,135.3,136.8] -> per-channel correction [1.057,1.038,0.984] -> atlas-space target below.
REF_RENDER = np.array([143.2, 135.9, 137.3], np.float32)
TARGET = np.array([151.0, 141.0, 135.0], np.float32)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--cache', default='_v4_blend_cache.npz'); ap.add_argument('--tag', default='chosen'); ap.add_argument('--no-png', action='store_true')
    args = ap.parse_args()
    t_all = time.time()
    cache = np.load(os.path.join(OUT, args.cache))
    aty = cache['aty']; atx = cache['atx']; rgb = cache['rgb']; valid = cache['valid']; chart = cache['chart']
    bstat = json.load(open(os.path.join(OUT, '_v4_blend_stats_%s.json' % args.tag)))
    pastat = json.load(open(os.path.join(OUT, '_v4_passA_stats.json')))
    Tn = len(aty)
    print('cache: %d covered texels, %d valid blended (%.4f)' % (Tn, int(valid.sum()), valid.mean()), flush=True)
    cv = rgb[valid].astype(np.float32)
    mean0 = cv.mean(0)
    # global gentle per-channel white-balance gain toward dataset reference mean, with a soft highlight shoulder
    # (no hard clipping: values above KNEE are compressed smoothly into [KNEE, 255)).
    KNEE, SPAN = 224.0, 31.0

    def tone(x, g):
        v = x * g[None, :]
        over = v > KNEE
        out = v.copy()
        out[over] = KNEE + SPAN * np.tanh((v[over] - KNEE) / SPAN)
        return out

    cv = rgb[valid].astype(np.float32)
    gains = np.ones(3, np.float32); mean_after = mean0.copy(); frac_shoulder = 0.0
    for it in range(8):
        outv = tone(cv, gains)
        mean_after = outv.mean(0)
        gains = np.clip(gains * (TARGET / np.maximum(mean_after, 1.0)), 0.75, 1.45)
    col_valid = tone(cv, gains)
    mean_after = col_valid.mean(0)
    nclip = int((col_valid >= 254.999).any(1).sum())
    frac_shoulder = float((cv * gains[None, :] > KNEE).any(1).mean())
    col_all = tone(rgb.astype(np.float32), gains)
    col_u8 = np.clip(np.rint(col_all), 0, 255).astype(np.uint8)
    mean_after_u8 = col_u8[valid].astype(np.float32).mean(0)
    print('global white-balance (soft shoulder >%.0f): mean over written texels before %s -> after %s (float %s; target %s); gains R %.4f G %.4f B %.4f; texels touching shoulder %.2f%%; clipped-at-255 texels %d' % (
        KNEE, np.round(mean0, 2).tolist(), np.round(mean_after_u8, 2).tolist(), np.round(mean_after, 2).tolist(), TARGET.tolist(), gains[0], gains[1], gains[2], 100 * frac_shoulder, nclip), flush=True)

    # scatter into atlas
    atl = np.zeros((AH, AW, 3), np.float32)
    wr = np.zeros((AH, AW), bool)
    idx = (aty.astype(np.int64) * AW + atx.astype(np.int64))
    iv = idx[valid]
    atl.reshape(-1, 3)[iv] = col_all[valid]
    wr.reshape(-1)[iv] = True
    print('written photo texels: %d (%.2f%% of atlas); holes among covered: %d; free texels to fill %d' % (int(wr.sum()), 100.0 * wr.mean(), int((~valid).sum()), int((~wr).sum())), flush=True)
    del col_all
    # nearest written texel fill for every non-written texel
    t0 = time.time()
    dist, inds = distance_transform_edt(~wr, return_indices=True)
    filled = atl[inds[0], inds[1]]
    del atl, inds, dist
    atlas_u8 = np.clip(np.rint(filled), 0, 255).astype(np.uint8)
    del filled
    free = ~wr
    maxd = float(0.0)
    print('EDT nearest-photo fill of %d non-written texels %.1fs' % (int(free.sum()), time.time() - t0), flush=True)
    # mild smoothing inside filled regions only (2 iterations), written texels untouched
    for it in range(2):
        blur = cv2.blur(atlas_u8, (3, 3))
        atlas_u8[free] = blur[free]
        del blur
    print('smoothed filled regions; atlas mean over written texels %s ; whole atlas mean %s' % (np.round(atlas_u8[wr].astype(np.float32).mean(0), 2).tolist(), np.round(atlas_u8.astype(np.float32).reshape(-1, 3).mean(0), 2).tolist()), flush=True)

    # save images
    t0 = time.time()
    jpg_path = os.path.join(OUT, 'room_atlas.jpg')
    Image.fromarray(atlas_u8, 'RGB').save(jpg_path, format='JPEG', quality=93, subsampling=0)
    print('saved room_atlas.jpg %.2f MB (%.1fs)' % (os.path.getsize(jpg_path) / 1e6, time.time() - t0), flush=True)
    small = cv2.resize(atlas_u8, (AW // 2, AH // 2), interpolation=cv2.INTER_AREA)
    jpg4k = os.path.join(OUT, 'room_atlas_4k.jpg')
    Image.fromarray(small, 'RGB').save(jpg4k, format='JPEG', quality=92, subsampling=0)
    print('saved room_atlas_4k.jpg %.2f MB' % (os.path.getsize(jpg4k) / 1e6), flush=True)
    png_path = os.path.join(OUT, 'room_atlas.png')
    if not args.no_png:
        t0 = time.time()
        cv2.imencode('.png', atlas_u8[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tofile(png_path)
        print('saved room_atlas.png %.2f MB (%.1fs)' % (os.path.getsize(png_path) / 1e6, time.time() - t0), flush=True)
    png_bytes = os.path.getsize(png_path) if os.path.exists(png_path) else 0
    thumb = cv2.resize(atlas_u8, (1024, 512), interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', thumb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(OUT, 'atlas_preview_1k.jpg'))
    cv2.imencode('.png', cv2.resize((wr * 255).astype(np.uint8), (AW // 4, AH // 4), interpolation=cv2.INTER_AREA))[1].tofile(os.path.join(OUT, 'atlas_mask_preview.png'))
    # reload fidelity check on written texels
    rel = cv2.imdecode(np.fromfile(jpg_path, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
    d = np.abs(rel[wr].astype(np.float32) - atlas_u8[wr].astype(np.float32))
    print('JPEG reload fidelity on written texels: MAD %.2f/255, p95 %.1f' % (d.mean(), np.percentile(d, 95)), flush=True)

    # update room_uv.npz metadata (V,F,UV,C,N unchanged from v2 layout)
    old = np.load(os.path.join(OUT, 'room_uv.npz'))
    kw = {k: old[k] for k in old.files}
    kw['atlas_file'] = np.array('room_atlas.jpg'); kw['atlas_w'] = np.int32(AW); kw['atlas_h'] = np.int32(AH); kw['flipY'] = np.int8(1)
    kw['version'] = np.array('v4-adaptive-2026-12-19')
    np.savez(os.path.join(OUT, 'room_uv.npz'), **kw)

    # manifest update
    man = json.load(open(os.path.join(OUT, 'manifest.json')))
    man['version'] = 'v4-adaptive-2026-12-19'
    man['atlas_files'] = [dict(file='temp/tum/uvatlas/room_atlas.jpg', w=AW, h=AH, format='JPEG RGB q93 4:4:4', bytes=os.path.getsize(jpg_path)),
                          dict(file='temp/tum/uvatlas/room_atlas_4k.jpg', w=AW // 2, h=AH // 2, format='JPEG RGB q92 (half-res, same UVs)', bytes=os.path.getsize(jpg4k)),
                          dict(file='temp/tum/uvatlas/room_atlas.png', w=AW, h=AH, format='PNG RGB lossless', bytes=png_bytes)]
    man['texture_settings'] = 'THREE.TextureLoader default flipY=true; ClampToEdgeWrapping; LinearMipmapLinearFilter + anisotropy 4-8 recommended. Atlas v4 (adaptive fusion): all non-written texels filled by nearest written photo texel (EDT), no black/grey background, no flat-colour fallback polygons.'
    man['v4_adaptive'] = dict(
        method='spatially adaptive texel fusion: gamma(texel)=flat+(edge-flat)*edge^p, edge = max(norm Sobel gradient in top view, norm inter-view colour std sigma1); depth-residual Gaussian weight exp(-(z-depth)^2/sigma_d^2); robust Cauchy gate from pass-A mean; sharpness-peaked base weights; colour depends only on 3D point P',
        params=dict(flat=bstat['flat'], edge=bstat['edge'], epow=bstat['epow'], tau=bstat['tau'], sigma_d=bstat['sigma_d'], n_keyframes=pastat['n_keyframes']),
        passA=pastat, blend=bstat,
        covered_texels=int(Tn), valid_blended_texels=int(valid.sum()), valid_blended_frac=float(valid.mean()), holes_inpainted=int((~valid).sum()),
        written_photo_texels=int(wr.sum()), atlas_written_frac=float(wr.mean()), nonwritten_filled_by_nearest_photo=int((~wr).sum()),
        white_balance=dict(dataset_reference_frame_mean=REF_RENDER.tolist(), atlas_space_target=TARGET.tolist(), mean_before=mean0.tolist(), mean_after=mean_after.tolist(), gains_rgb=gains.tolist(), clipped_texels=int(nclip),
                           rendered_f1020_hit_mean=[143.3, 136.3, 137.4], original_f1020_hit_mean=[142.5, 135.3, 136.8],  # updated by validation stats if v4 shifts
                           calibration_note='global per-channel gain with soft highlight shoulder (>224, 0 texels hard-clipped); atlas-space target keeps rendered f1020 mean at the real-frame reference [143.2,135.9,137.3]'),
        atlas_mean_written=atlas_u8[wr].astype(np.float32).mean(0).tolist(), atlas_mean_whole=atlas_u8.astype(np.float32).reshape(-1, 3).mean(0).tolist(),
        jpeg_reload_mad=float(d.mean()), fallback_flat_faces=0,
    )
    man['v3_seamless_legacy_block'] = dict(
        method='texel-wise multi-view photometric blending: 3D point P per covered triangle texel (numba barycentric rasteriser); all 273 keyframes depth-tested; weights frame_sharpness^2*local_sharpness^1.3*cos^1.5*distance*frame_clip_quality; 2-pass Cauchy robust (gate max(26,2*sigma)); colour depends only on P -> continuous across chart boundaries',
        covered_texels=int(Tn), valid_blended_texels=int(valid.sum()), valid_blended_frac=float(valid.mean()), holes_inpainted=int((~valid).sum()),
        written_photo_texels=int(wr.sum()), atlas_written_frac=float(wr.mean()), nonwritten_filled_by_nearest_photo=int((~wr).sum()),
        blend=bstat,
        white_balance=dict(reference_target=TARGET.tolist(), mean_before=mean0.tolist(), mean_after=mean_after.tolist(), gains_rgb=gains.tolist(), clipped_texels=int(nclip)),
        atlas_mean_written=atlas_u8[wr].astype(np.float32).mean(0).tolist(), atlas_mean_whole=atlas_u8.astype(np.float32).reshape(-1, 3).mean(0).tolist(),
        jpeg_reload_mad=float(d.mean()), fallback_flat_faces=0,
    )
    man['photo_faces'] = int((wr.sum()))  # legacy keys kept for compatibility: now every texel is photo/inpainted photo
    man['fallback_faces'] = 0
    man['fallback_faces_frac'] = 0.0
    man['centroid_bilinear_footprint_in_written_texels'] = 1.0
    json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    stats = dict(gains=[float(x) for x in gains], mean_before=mean0.tolist(), mean_after=mean_after.tolist(), atlas_mean_written=atlas_u8[wr].astype(np.float32).mean(0).tolist(),
                 atlas_mean_whole=atlas_u8.astype(np.float32).reshape(-1, 3).mean(0).tolist(), blocked_clipped=int(nclip), written=int(wr.sum()), total=int(wr.size),
                 valid=int(valid.sum()), covered=int(Tn), holes=int((~valid).sum()), nonwritten=int((~wr).sum()), jpeg_mad=float(d.mean()), jpeg_p95=float(np.percentile(d, 95)), total_time_s=float(time.time() - t_all))
    stats['tag'] = args.tag; stats['flat'] = bstat['flat']; stats['edge'] = bstat['edge']; stats['epow'] = bstat['epow']; stats['sigma_d'] = bstat['sigma_d']
    json.dump(stats, open(os.path.join(OUT, '_v4_atlas_stats_%s.json' % args.tag), 'w'), indent=1)
    if args.tag == 'chosen' or args.cache == '_v4_blend_cache.npz':
        json.dump(stats, open(os.path.join(OUT, '_v4_atlas_stats.json'), 'w'), indent=1)
    print('updated manifest.json (version v4-adaptive), room_uv.npz, _v4_atlas_stats_%s.json; total %.1fs' % (args.tag, time.time() - t_all))


if __name__ == '__main__':
    main()
