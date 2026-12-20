"""Build the photo-texture atlas + UV mesh for temp/tum/recon/room_fine.npz  (v2, 2026-12-19).

v2 changes after real-viewer feedback:
  * every face gets a base fill in the atlas: photo pixels for TRUSTED faces, flat vertex colour (C_blend)
    for fallback faces (bad visibility/tiny/grazing/clipped/outside in their chart's view) -> no unwritten
    texels inside any UV triangle, no rainbow noise patches from occluded views.
  * larger padding / bleed (default 8 px each, was 4) and the unused atlas background is filled with the
    mean atlas colour instead of black -> no dark mip/averaging halos at chart borders.
  * per-view exposure / white-balance normalisation: each source frame is multiplied by a per-channel gain so
    that its mean RGB over depth-valid pixels equals the median over used keyframes (auto-exposure flicker
    caused flat grey / white patches of the same wall at different brightness).
  * chart view selection (select_kf.py + smooth_select.py) now rejects clipped/over-exposed frames.

Pipeline:
  1. read view_final.npy / comp_final.npy (smooth_select.py), faces_final_metrics.npz (eval_views.py),
     _raw_at_chosen.npy (unary score of the chosen view), frame_stats.npz (exposure stats of keyframes)
  2. perspective-project every triangle's 3 vertices into its chart's source frame -> UV px
  3. chart source-rect = bbox of projected triangles; skyline-pack padded rects into atlas
  4. per chart: corrected source ROI -> trusted triangles mask + fallback triangles painted vertex colour
  5. bleed PAD px from covered texels into padding; fill remaining background with mean atlas colour
  6. save room_atlas.jpg (RGB 4:4:4 JPEG q93) + half-res room_atlas_4k.jpg + room_atlas.png
  7. split seam vertices (chart, vertex) -> V2,F2,UV2,C2,N2 ; save room_uv.npz + chart_info.npz + manifest.json

UV convention (three.js): image row 0 = top. For vertex projected to source pixel coordinate (u,v)
(OpenCV pixel centres at integers), atlas dest texel centre = (px+PAD)+(u-sx0), (py+PAD)+(v-sy0):
    UV.u = (dest_x + 0.5) / atlas_w
    UV.v = 1 - (dest_y + 0.5) / atlas_h        (v up, THREE.TextureLoader default flipY = true)
"""
import os, sys, time, argparse, json
import numpy as np, cv2
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon')
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
W, H = 640, 480


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def pread_rgb(i, rpaths):
    return imread_u(os.path.join(SEQ, str(rpaths[i])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def skyline_pack(rects, W, H):
    idxs = list(range(len(rects)))
    idxs.sort(key=lambda i: (-rects[i][1], -rects[i][0]))
    sky = [(0, 0, W)]; pos = [None] * len(rects); maxy = 0
    for idx in idxs:
        w, h = rects[idx]
        best = None
        for i in range(len(sky)):
            x = sky[i][0]
            if x + w > W: break
            y = 0; rem = w; j = i
            while rem > 0:
                if sky[j][1] > y: y = sky[j][1]
                rem -= sky[j][2]; j += 1
            if y + h > H: continue
            key = (y + h, x)
            if best is None or key < best[0]: best = (key, x, y)
        if best is None: return None, None
        _, x, y = best; top = y + h; maxy = max(maxy, top); pos[idx] = (x, y)
        new = []
        for (sx, sy, sw) in sky:
            ex = sx + sw
            if ex <= x or sx >= x + w:
                new.append((sx, sy, sw)); continue
            if sx < x: new.append((sx, sy, x - sx))
            if ex > x + w: new.append((x + w, sy, ex - (x + w)))
        new.append((x, top, w)); new.sort(key=lambda s: s[0])
        merged = []
        for s in new:
            if merged and merged[-1][1] == s[1] and merged[-1][0] + merged[-1][2] == s[0]:
                px_, py_, pw_ = merged[-1]; merged[-1] = (px_, py_, pw_ + s[2])
            else:
                merged.append(s)
        sky = merged
    return pos, maxy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--atlas-w', type=int, default=8192)
    ap.add_argument('--atlas-h', type=int, default=4096)
    ap.add_argument('--pad', type=int, default=8)
    ap.add_argument('--bleed', type=int, default=8)
    ap.add_argument('--jpg-quality', type=int, default=93)
    ap.add_argument('--min-vis', type=int, default=2)
    ap.add_argument('--min-area', type=float, default=0.35)
    ap.add_argument('--min-acos', type=float, default=0.10)
    ap.add_argument('--no-gain', action='store_true')
    ap.add_argument('--no-png', action='store_true')
    a = ap.parse_args()
    AW, AH, PAD, BLEED = a.atlas_w, a.atlas_h, a.pad, a.bleed
    t_all = time.time()
    z = np.load(os.path.join(RECON, 'room_fine.npz'))
    V = np.ascontiguousarray(z['V'], np.float32); F = np.ascontiguousarray(z['F'], np.int64); C = np.ascontiguousarray(z['C'], np.uint8)
    N = z['N'] if 'N' in z.files else None
    M = len(F); NV = len(V)
    view = np.load(os.path.join(OUT, 'view_final.npy')).astype(np.int16)
    comp = np.load(os.path.join(OUT, 'comp_final.npy')).astype(np.int32)
    nc = int(comp.max()) + 1
    sel_stats = json.load(open(os.path.join(OUT, 'select_stats.json')))
    an = np.load(os.path.join(RECON, 'assoc.npz'))
    K = an['K'].astype(np.float64); poses = an['poses'].astype(np.float32); rpaths = an['rpaths']; dpaths = an['dpaths']
    fx, fy, cx, cy = [float(x) for x in K]
    print('mesh %d verts %d faces; charts %d; atlas %dx%d pad %d bleed %d' % (NV, M, nc, AW, AH, PAD, BLEED), flush=True)

    # ---------- 0. trust flags (photo texture vs vertex-colour fallback) + exposure gains
    met = np.load(os.path.join(OUT, 'faces_final_metrics.npz'))
    vis7 = met['vis7']; inner4 = met['inner4']; parea = met['parea']; acos = met['acos']; inside = met['inside_all']
    raw = np.load(os.path.join(OUT, '_raw_at_chosen.npy'))
    trust = (raw > 0) & (vis7 >= a.min_vis) & (parea >= a.min_area) & (acos >= a.min_acos) & inside
    nfb = int((~trust).sum())
    print('trusted photo faces %d (%.4f), fallback vertex-colour faces %d (%.4f)' % (int(trust.sum()), trust.mean(), nfb, (~trust).mean()), flush=True)
    views_used = np.unique(view).astype(np.int32); views_used = views_used[views_used >= 0]
    fs = np.load(os.path.join(OUT, 'frame_stats.npz'))
    frame_rgb = fs['rgb']; frame_valid = fs['valid']
    ok_stats = frame_valid[views_used] > 0
    if not ok_stats.all():
        print('WARNING: %d used views lack frame stats' % int((~ok_stats).sum()))
    target_rgb = np.median(frame_rgb[views_used[ok_stats]], axis=0).astype(np.float32)
    gains = {}
    for v in views_used:
        g = target_rgb / np.maximum(frame_rgb[int(v)], 1.0) if (not a.no_gain and frame_valid[int(v)] > 0) else np.ones(3, np.float32)
        gains[int(v)] = np.clip(g, 0.55, 1.9).astype(np.float32)
    gl = np.array([gains[int(v)].mean() for v in views_used])
    print('exposure normalisation: target mean RGB %s ; gains %.2f..%.2f (median %.2f), %s' % (np.round(target_rgb, 1).tolist(), gl.min(), gl.max(), np.median(gl), 'ON' if not a.no_gain else 'OFF'), flush=True)

    # ---------- 1. per-face projection in assigned view
    t0 = time.time()
    U = np.zeros((M, 3), np.float32); Vp = np.zeros((M, 3), np.float32); Zc = np.zeros((M, 3), np.float32)
    for v in np.unique(view):
        if v < 0: continue
        idx = np.nonzero(view == v)[0]
        T = poses[v]; Rm = T[:3, :3]; t = T[:3, 3]
        p = V[F[idx]]
        pc = (p - t) @ Rm
        zc = pc[:, :, 2]; Zc[idx] = zc; zs = np.maximum(zc, 1e-3)
        U[idx] = fx * pc[:, :, 0] / zs + cx
        Vp[idx] = fy * pc[:, :, 1] / zs + cy
    raw_in = ((U >= 0) & (U <= W - 1) & (Vp >= 0) & (Vp <= H - 1) & (Zc > 0.2)).all(1)
    Uc = np.clip(U, 0, W - 1); Vc = np.clip(Vp, 0, H - 1)
    print('projection %.1fs; faces fully inside source frame & z>0.2: %d (%.4f)' % (time.time() - t0, int(raw_in.sum()), raw_in.mean()), flush=True)

    # ---------- 2. face & chart rects
    x0 = np.clip(np.floor(Uc.min(1)).astype(np.int32), 0, W - 1); x1 = np.clip(np.ceil(Uc.max(1)).astype(np.int32), 0, W - 1)
    y0 = np.clip(np.floor(Vc.min(1)).astype(np.int32), 0, H - 1); y1 = np.clip(np.ceil(Vc.max(1)).astype(np.int32), 0, H - 1)
    sx0 = np.full(nc, W, np.int32); sx1 = np.full(nc, -1, np.int32); sy0 = np.full(nc, H, np.int32); sy1 = np.full(nc, -1, np.int32)
    np.minimum.at(sx0, comp, x0); np.maximum.at(sx1, comp, x1); np.minimum.at(sy0, comp, y0); np.maximum.at(sy1, comp, y1)
    assert (sx1 >= sx0).all() and (sy1 >= sy0).all()
    rw = (sx1 - sx0 + 1).astype(np.int64); rh = (sy1 - sy0 + 1).astype(np.int64)
    chart_view = np.zeros(nc, np.int16); chart_view[comp] = view
    chart_nf = np.bincount(comp, minlength=nc).astype(np.int32)
    chart_fb = np.bincount(comp, weights=(~trust).astype(np.float32), minlength=nc).astype(np.int32)
    rects = [(int(rw[c] + 2 * PAD), int(rh[c] + 2 * PAD)) for c in range(nc)]
    t0 = time.time()
    pos, maxy = skyline_pack(rects, AW, AH)
    if pos is None:
        print('PACK FAILED for %dx%d' % (AW, AH)); sys.exit(2)
    posx = np.array([p[0] for p in pos], np.int32); posy = np.array([p[1] for p in pos], np.int32)
    padded_area = sum(w * h for w, h in rects)
    print('packed %d rects in %.1fs; max y %d / %d; padded area %.2fM px (%.1f%% of atlas)' % (nc, time.time() - t0, maxy, AH, padded_area / 1e6, 100.0 * padded_area / (AW * AH)), flush=True)

    # ---------- 3. atlas rasterisation (photo for trusted faces, vertex colour for fallback faces)
    order = np.argsort(comp, kind='stable'); starts = np.searchsorted(comp[order], np.arange(nc + 1))
    atlas = np.zeros((AH, AW, 3), np.uint8)
    mask = np.zeros((AH, AW), np.uint8)
    tx_all = (Uc - sx0[comp][:, None] + PAD); ty_all = (Vc - sy0[comp][:, None] + PAD)
    rgbF = C[F].astype(np.float32).mean(1)  # flat vertex colour per face (C_blend)
    cache = {}
    t0 = time.time(); ntri_tex = 0; ntri_fb = 0; zero_charts = 0
    for c in range(nc):
        v = int(chart_view[c])
        rgbc = cache.get(v)
        if rgbc is None:
            rgb = pread_rgb(v, rpaths)
            if not a.no_gain:
                rgb = np.clip(rgb.astype(np.float32) * gains[v][None, None, :] + 0.5, 0, 255).astype(np.uint8)
            rgbc = rgb; cache[v] = rgbc
        w = int(rw[c]); h = int(rh[c]); px = int(posx[c]); py = int(posy[c]); pw = w + 2 * PAD; ph = h + 2 * PAD
        src_roi = rgbc[int(sy0[c]):int(sy0[c]) + h, int(sx0[c]):int(sx0[c]) + w]
        roi_rgb = np.zeros((ph, pw, 3), np.uint8)
        roi_rgb[PAD:PAD + h, PAD:PAD + w] = src_roi
        fs_ = order[starts[c]:starts[c + 1]]
        tri = np.stack([tx_all[fs_], ty_all[fs_]], -1)
        ints = np.rint(tri * 16.0).astype(np.int32)
        ints[..., 0] = np.clip(ints[..., 0], 0, (pw - 1) * 16)
        ints[..., 1] = np.clip(ints[..., 1], 0, (ph - 1) * 16)
        good = trust[fs_]
        ig = np.nonzero(good)[0]; ib = np.nonzero(~good)[0]
        if len(ib) == 0:
            roi_tex = np.zeros((ph, pw), np.uint8)
            cv2.fillPoly(roi_tex, [ints[j] for j in ig], 255, shift=4)
            ntri_tex += len(ig)
            roi_mask = roi_tex
        else:
            roi_fb = np.zeros((ph, pw), np.uint8)
            for j in ib:
                cv2.fillPoly(roi_fb, [ints[j]], 255, shift=4)
            # vertex-colour base fill under the fallback triangles
            roi_rgb[roi_fb > 0] = 0
            for j in ib:
                col = rgbF[fs_[j]]
                cv2.fillPoly(roi_rgb, [ints[j]], (int(col[0] + 0.5), int(col[1] + 0.5), int(col[2] + 0.5)), shift=4)
            roi_tex = np.zeros((ph, pw), np.uint8)
            if len(ig) > 0:
                cv2.fillPoly(roi_tex, [ints[j] for j in ig], 255, shift=4)
                tex_src = np.zeros_like(roi_rgb); tex_src[PAD:PAD + h, PAD:PAD + w] = src_roi
                mt = roi_tex > 0
                roi_rgb[mt] = tex_src[mt]
                del tex_src
            ntri_tex += len(ig); ntri_fb += len(ib)
            roi_mask = roi_tex | roi_fb
            del roi_fb
        ntri_fb += 0
        if roi_mask.any():
            atlas[py:py + ph, px:px + pw] = roi_rgb
            mask[py:py + ph, px:px + pw] |= roi_mask
        else:
            zero_charts += 1
        if (c + 1) % 1500 == 0 or c + 1 == nc:
            print('  chart %4d/%d  %.1fs  (%.2f ms/chart)  mask px %.2fM  cache %d views  [tex tris %d, fb tris %d]' % (c + 1, nc, time.time() - t0, 1000 * (time.time() - t0) / (c + 1), (mask > 0).sum() / 1e6, len(cache), ntri_tex, ntri_fb), flush=True)
    print('rasterised trusted tris %d, fallback tris %d; charts with empty mask: %d; covered texels %d (%.2fM, %.1f%% of atlas)' % (ntri_tex, ntri_fb, zero_charts, int((mask > 0).sum()), (mask > 0).sum() / 1e6, 100.0 * (mask > 0).sum() / (AW * AH)), flush=True)
    del cache, tx_all, ty_all

    # ---------- 4. bleed + background fill
    t0 = time.time()
    atlas[mask == 0] = 0
    k3 = np.ones((3, 3), np.uint8)
    for it in range(BLEED):
        nd = cv2.dilate(mask, k3)
        fill = (mask == 0) & (nd > 0)
        if not fill.any(): break
        dil = cv2.dilate(atlas, k3)
        atlas[fill] = dil[fill]
        mask[fill] = 255
        del dil, nd
    bg = np.round(atlas[mask > 0].astype(np.float32).mean(0)).astype(np.uint8)
    nbg = int((mask == 0).sum())
    atlas[mask == 0] = bg
    print('bleed %d px in %.1fs; valid texels %d; background texels %d filled with mean atlas colour %s' % (BLEED, time.time() - t0, int((mask > 0).sum()), nbg, bg.tolist()), flush=True)
    # sanity: texel coverage under the bilinear footprint of every face centroid
    uvx = (Uc - sx0[comp][:, None]) + (posx + PAD)[comp][:, None] + 0.5
    uvy = (Vc - sy0[comp][:, None]) + (posy + PAD)[comp][:, None] + 0.5
    cxg = uvx.mean(1) - 0.5; cyg = uvy.mean(1) - 0.5
    x0i = np.floor(cxg).astype(np.int32); y0i = np.floor(cyg).astype(np.int32)
    foot_ok = (mask[np.clip(y0i, 0, AH - 1), np.clip(x0i, 0, AW - 1)] > 0) & (mask[np.clip(y0i, 0, AH - 1), np.clip(x0i + 1, 0, AW - 1)] > 0) & \
              (mask[np.clip(y0i + 1, 0, AH - 1), np.clip(x0i, 0, AW - 1)] > 0) & (mask[np.clip(y0i + 1, 0, AH - 1), np.clip(x0i + 1, 0, AW - 1)] > 0)
    print('bilinear footprint of face centroids inside written texels: %d / %d (%.5f)' % (int(foot_ok.sum()), M, foot_ok.mean()), flush=True)

    # ---------- 5. save atlas images
    t0 = time.time()
    jpg_path = os.path.join(OUT, 'room_atlas.jpg')
    Image.fromarray(atlas, 'RGB').save(jpg_path, format='JPEG', quality=a.jpg_quality, subsampling=0)
    print('saved room_atlas.jpg %.2f MB (%.1fs)' % (os.path.getsize(jpg_path) / 1e6, time.time() - t0), flush=True)
    small = cv2.resize(atlas, (AW // 2, AH // 2), interpolation=cv2.INTER_AREA)
    jpg4k = os.path.join(OUT, 'room_atlas_4k.jpg')
    Image.fromarray(small, 'RGB').save(jpg4k, format='JPEG', quality=92, subsampling=0)
    print('saved room_atlas_4k.jpg %dx%d %.2f MB' % (AW // 2, AH // 2, os.path.getsize(jpg4k) / 1e6), flush=True)
    if not a.no_png:
        t0 = time.time()
        png_path = os.path.join(OUT, 'room_atlas.png')
        ok, buf = cv2.imencode('.png', atlas[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        buf.tofile(png_path)
        print('saved room_atlas.png %.2f MB (%.1fs)' % (os.path.getsize(png_path) / 1e6, time.time() - t0), flush=True)
    mprev = cv2.resize(mask, (AW // 4, AH // 4), interpolation=cv2.INTER_AREA)
    cv2.imencode('.png', mprev)[1].tofile(os.path.join(OUT, 'atlas_mask_preview.png'))
    # small preview of atlas for reports
    thumb = cv2.resize(atlas, (1024, 512), interpolation=cv2.INTER_AREA)
    cv2.imencode('.jpg', thumb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(OUT, 'atlas_preview_1k.jpg'))

    # ---------- 6. UVs and seam vertex split
    t0 = time.time()
    ax_c = (posx + PAD).astype(np.float32); ay_c = (posy + PAD).astype(np.float32)
    axf = ax_c[comp][:, None]; ayf = ay_c[comp][:, None]
    sx0f = sx0[comp][:, None].astype(np.float32); sy0f = sy0[comp][:, None].astype(np.float32)
    gx = (Uc - sx0f) + axf + 0.5
    gy = (Vc - sy0f) + ayf + 0.5
    corners_uv = np.stack([gx / AW, 1.0 - gy / AH], -1).astype(np.float32)
    print('uv range u %.5f..%.5f v %.5f..%.5f' % (corners_uv[..., 0].min(), corners_uv[..., 0].max(), corners_uv[..., 1].min(), corners_uv[..., 1].max()))
    keys = (comp[:, None].astype(np.int64) * NV + F)
    uk, inv = np.unique(keys.reshape(-1), return_inverse=True)
    n2 = len(uk)
    orig_vid = (uk % NV).astype(np.int64); key_chart = (uk // NV).astype(np.int32)
    V2 = np.ascontiguousarray(V[orig_vid], np.float32); C2 = np.ascontiguousarray(C[orig_vid], np.uint8)
    N2 = np.ascontiguousarray(N[orig_vid], np.float32) if N is not None else None
    UV2 = np.zeros((n2, 2), np.float32); UV2[inv] = corners_uv.reshape(-1, 2)
    F2 = inv.reshape(M, 3).astype(np.uint32)
    assert np.isfinite(UV2).all() and UV2.min() >= 0.0 and UV2.max() <= 1.0
    assert int(F2.max()) < n2 and F2.shape == (M, 3)
    assert (orig_vid[F2.astype(np.int64)] == F).all(), 'vertex identity broken'
    assert (key_chart[F2.astype(np.int64)] == comp[:, None]).all(), 'chart identity broken'
    assert np.abs(V2[F2] - V[F]).max() < 1e-6, 'geometry changed'
    print('split vertices: %d -> %d (+%d seam duplicates, %.1f%%); UV2 %.1fs' % (NV, n2, n2 - NV, 100.0 * (n2 - NV) / NV, time.time() - t0), flush=True)

    # ---------- 7. save room_uv.npz / chart_info.npz / manifest.json
    view_counts = {int(v): int((view == v).sum()) for v in views_used}
    atlas_file = 'room_atlas.jpg'
    save_kw = dict(V=V2, F=F2, UV=UV2, C=C2, atlas_file=np.array(atlas_file), atlas_w=np.int32(AW), atlas_h=np.int32(AH),
                   flipY=np.int8(1), uv_convention=np.array('uv.u = dest_px_x / atlas_w ; uv.v = 1 - dest_px_y / atlas_h (three.js flipY=true)'),
                   n_charts=np.int32(nc), views_used=views_used)
    if N2 is not None: save_kw['N'] = N2
    npz_path = os.path.join(OUT, 'room_uv.npz')
    np.savez(npz_path, **save_kw)
    np.savez(os.path.join(OUT, 'chart_info.npz'), view=chart_view, nfaces=chart_nf, nfaces_fallback=chart_fb, src_x0=sx0, src_y0=sy0, src_x1=sx1, src_y1=sy1,
             atlas_x=posx, atlas_y=posy, atlas_w=AW, atlas_h=AH, pad=PAD, bleed=BLEED, comp=comp)
    manifest = dict(version='v2-2026-12-19', mesh='temp/tum/recon/room_fine.npz (V,F,C,N unchanged topology, seam-split)',
        npz='temp/tum/uvatlas/room_uv.npz',
        atlas_files=[dict(file='temp/tum/uvatlas/room_atlas.jpg', w=AW, h=AH, format='JPEG RGB q%d 4:4:4' % a.jpg_quality, bytes=os.path.getsize(jpg_path)),
                     dict(file='temp/tum/uvatlas/room_atlas_4k.jpg', w=AW // 2, h=AH // 2, format='JPEG RGB q92 (half-res, same UVs)', bytes=os.path.getsize(jpg4k))],
        atlas_w=int(AW), atlas_h=int(AH), atlas_file=atlas_file, flipY=True, uv_convention=save_kw['uv_convention'].item(),
        texture_settings='THREE.TextureLoader default flipY=true; wrapS=wrapT=ClampToEdgeWrapping; minFilter LinearMipmapLinearFilter recommended; anisotropy 4-8; atlas padding 8 px + 8 px bleed so mip levels up to 3 are safe; background filled with mean atlas RGB %s' % bg.tolist(),
        nV=int(n2), nF=int(m2 if False else F2.shape[0]), nV_source=int(NV), nF_source=int(M), nCharts=int(nc), views_used=[int(v) for v in views_used],
        views_used_count=int(len(views_used)), pad_px=int(PAD), bleed_px=int(BLEED),
        photo_faces=int(trust.sum()), fallback_faces=int(nfb), photo_faces_frac=float(trust.mean()), fallback_faces_frac=float((~trust).mean()),
        fallback_criteria=dict(raw_unary_positive=True, min_vis_samples=int(a.min_vis), min_projected_area_px=float(a.min_area), min_abs_cos=float(a.min_acos), fully_inside_source=True),
        exposure_normalisation=None if a.no_gain else dict(target_mean_rgb=[float(x) for x in target_rgb], gain_min=float(gl.min()), gain_max=float(gl.max()), gain_median=float(np.median(gl))),
        background_rgb=[int(x) for x in bg],
        chart_stats=dict(n_charts=int(nc), faces_min=int(chart_nf.min()), faces_median=float(np.median(chart_nf)), faces_mean=float(chart_nf.mean()), faces_max=int(chart_nf.max()),
                         charts_with_fallback=int((chart_fb > 0).sum()), charts_all_photo=int((chart_fb == 0).sum()), fallback_faces_in_charts=int(chart_fb.sum()),
                         src_rect_w_median=float(np.median(rw)), src_rect_h_median=float(np.median(rh)), src_rect_w_max=int(rw.max()), src_rect_h_max=int(rh.max()),
                         rects_used_height_px=int(maxy), sum_src_rect_area_px=int((rw * rh).sum()), sum_padded_area_px=int(padded_area),
                         atlas_covered_texels=int((mask > 0).sum()), atlas_coverage_frac=float((mask > 0).sum() / (AW * AH)),
                         atlas_used_height_px=int(maxy), n_triangles_photo=int(ntri_tex), n_triangles_fallback=int(ntri_fb)),
        faces_fully_inside_source=int(raw_in.sum()), faces_outside_source_clamped=int((~raw_in).sum()),
        centroid_bilinear_footprint_in_written_texels=float(foot_ok.mean()),
        selection=sel_stats, source_frames=[dict(index=int(v), faces=int(view_counts[int(v)])) for v in views_used],
        uv_convention_notes='Image row 0 is top. Source pixel centres at integer (u,v). Atlas destination texel centre = (px+PAD)+(u-sx0), (py+PAD)+(v-sy0). UV stored for three.js TextureLoader default flipY=true: u=dest_x_center/atlas_w, v=1-dest_y_center/atlas_h. Use ClampToEdgeWrapping, no repeat. Bilinear filtering; texel centre offset 0.5 already included.',
    )
    json.dump(manifest, open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1)
    print('saved room_uv.npz %.1f MB, chart_info.npz, manifest.json; total %.1fs' % (os.path.getsize(npz_path) / 1e6, time.time() - t_all))
    print('nV %d -> %d ; nF %d ; charts %d ; views used %d ; photo faces %d ; fallback faces %d' % (NV, n2, F2.shape[0], nc, len(views_used), int(trust.sum()), nfb))


if __name__ == '__main__':
    main()
