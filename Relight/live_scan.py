"""Live RGB-D scan (CUDA TSDF backend): Gemini 336L -> RGB-D odometry -> CUDA TSDF -> MC ->
(voxel colour) -> plane classification (worker thread) -> live/mesh.bin + meta.json.

    cd Relight
    python serve.py
    python live_scan.py --seconds 600          # default: CUDA backend (rt3d_ext from torch cache)
    python live_scan.py --backend open3d ...   # fallback (Open3D CPU ScalableTSDFVolume)

World = first camera frame (OpenCV axes: x right, y down, z forward).
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'ALL'))
sys.path.insert(0, str(HERE))
import live_texture  # noqa: E402
import live_ao  # noqa: E402
import live_posegraph as pgmod  # noqa: E402
import live_shell  # noqa: E402  (online parametric room shell: extends observed planes to the room bbox)
sys.path.insert(0, str(ROOT / 'RealityEdit'))


def atomic_write(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    # on Windows the HTTP server / browser may hold the target open for a moment: retry
    for i in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.015 * (i + 1))
    try:
        path.write_bytes(data)
    except Exception:
        pass


def load_rt3d():
    """Load the prebuilt RT3D CUDA extensions from the torch_extensions cache (they load OK
    there even though the copies under tree/RealTime3D/ext fail with a missing DLL)."""
    base = os.path.join(os.environ['LOCALAPPDATA'], 'torch_extensions', 'torch_extensions',
                        'Cache', 'py310_cu124')
    mods = {}
    import torch  # noqa: F401  (must be imported before loading the extensions)
    for n in ('rt3d_tsdf', 'rt3d_mc'):
        p = os.path.join(base, n, n + '.pyd')
        if not os.path.isfile(p):
            return None
        try:
            spec = importlib.util.spec_from_file_location(n, p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            mods[n] = m
        except Exception as e:            # noqa: BLE001
            print('load', n, 'failed:', e)
            return None
    return mods


def filter_islands(V, F, C, min_faces=200):
    """Drop tiny disconnected mesh islands (floating TSDF fragments)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    g = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    n, lab = connected_components(g, directed=False)
    if n <= 1:
        return V, F, C
    fc = lab[F[:, 0]]
    counts = np.bincount(fc, minlength=n)
    keep = counts >= min_faces
    if keep.all():
        return V, F, C
    fkeep = keep[fc]
    F2 = F[fkeep]
    used = np.zeros(len(V), bool); used[F2.ravel()] = True
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(int(used.sum()))
    return V[used], remap[F2].astype(np.uint32), C[used]


def _plane_basis(n):
    up = np.array([0., -1., 0.])
    e1 = np.cross(n, up)
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.array([1., 0., 0.])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1); e2 = e2 / np.linalg.norm(e2)
    return e1, e2


try:
    import numba as _nb

    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _ransac_nb_par(P, dist, iters, seed):
        M = P.shape[0]
        counts = np.zeros(iters, np.int32)
        models = np.zeros((iters, 4), np.float32)
        for it in _nb.prange(iters):
            state = np.uint64(seed + it * 2654435761 + 12345)
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            i0 = np.int64((state >> np.uint64(33)) % np.uint64(M))
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            i1 = np.int64((state >> np.uint64(33)) % np.uint64(M))
            state = state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            i2 = np.int64((state >> np.uint64(33)) % np.uint64(M))
            if i0 == i1 or i1 == i2 or i0 == i2:
                counts[it] = 0
                continue
            ax = P[i1, 0] - P[i0, 0]; ay = P[i1, 1] - P[i0, 1]; az = P[i1, 2] - P[i0, 2]
            bx = P[i2, 0] - P[i0, 0]; by = P[i2, 1] - P[i0, 1]; bz = P[i2, 2] - P[i0, 2]
            nx = ay * bz - az * by; ny = az * bx - ax * bz; nz = ax * by - ay * bx
            ln = np.sqrt(nx * nx + ny * ny + nz * nz)
            if ln < np.float32(1e-9):
                counts[it] = 0
                continue
            nx /= ln; ny /= ln; nz /= ln
            d = -(nx * P[i0, 0] + ny * P[i0, 1] + nz * P[i0, 2])
            c = 0
            for j in range(M):
                dd = nx * P[j, 0] + ny * P[j, 1] + nz * P[j, 2] + d
                if abs(dd) < dist:
                    c += 1
            counts[it] = c
            models[it, 0] = nx; models[it, 1] = ny; models[it, 2] = nz; models[it, 3] = d
        best = 0; bc = counts[0]
        for it in range(1, iters):
            if counts[it] > bc:
                bc = counts[it]; best = it
        return models[best, 0], models[best, 1], models[best, 2], models[best, 3], bc

    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _face_label_nb(V, F, pn, pd, pk, labels, fidx):
        nF = F.shape[0]
        np_ = pn.shape[0]
        for i in _nb.prange(nF):
            a = F[i, 0]; b = F[i, 1]; c = F[i, 2]
            cx = (V[a, 0] + V[b, 0] + V[c, 0]) * np.float32(1.0 / 3.0)
            cy = (V[a, 1] + V[b, 1] + V[c, 1]) * np.float32(1.0 / 3.0)
            cz = (V[a, 2] + V[b, 2] + V[c, 2]) * np.float32(1.0 / 3.0)
            best = np.float32(1e9); bl = np.uint8(0); bf = np.uint8(0)
            for p in range(np_):
                dd = abs(cx * pn[p, 0] + cy * pn[p, 1] + cz * pn[p, 2] + pd[p])
                kind = pk[p]
                if kind == 1 or kind == 3:
                    thr = np.float32(.15)
                elif kind == 2:
                    thr = np.float32(.12)
                else:
                    thr = np.float32(.10)
                if dd < thr and dd < best:
                    best = dd; bl = np.uint8(kind); bf = np.uint8(p + 1)
            labels[i] = bl
            fidx[i] = bf
except Exception:                      # numba missing -> pure numpy / Open3D path below
    _ransac_nb_par = None
    _face_label_nb = None


try:
    import numba as _nb

    @_nb.njit(cache=True)
    def _adj_build(F, nV):
        """directed adjacency rows: per face (a,b,c) -> a->b, b->c, c->a  (same as the scipy CSRs used before)"""
        nf = F.shape[0]
        deg = np.zeros(nV, np.int32)
        for f in range(nf):
            deg[F[f, 0]] += 1; deg[F[f, 1]] += 1; deg[F[f, 2]] += 1
        indptr = np.zeros(nV + 1, np.int32)
        for i in range(nV):
            indptr[i + 1] = indptr[i] + deg[i]
        pos = indptr[:nV].copy()
        indices = np.empty(nf * 3, np.int32)
        for f in range(nf):
            a = F[f, 0]; b = F[f, 1]; c = F[f, 2]
            q = pos[a]; indices[q] = b; pos[a] = q + 1
            q = pos[b]; indices[q] = c; pos[b] = q + 1
            q = pos[c]; indices[q] = a; pos[c] = q + 1
        return indptr, indices, deg.astype(np.float32)

    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _smooth_c3(indptr, indices, deg, cc, lam):
        nV = indptr.shape[0] - 1
        out = np.empty_like(cc)
        for i in _nb.prange(nV):
            s0 = 0.0; s1 = 0.0; s2 = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                j = indices[k]
                s0 += cc[j, 0]; s1 += cc[j, 1]; s2 += cc[j, 2]
            dg = deg[i]
            if dg > 0.0:
                inv = 1.0 / dg
                out[i, 0] = cc[i, 0] + lam * (s0 * inv - cc[i, 0])
                out[i, 1] = cc[i, 1] + lam * (s1 * inv - cc[i, 1])
                out[i, 2] = cc[i, 2] + lam * (s2 * inv - cc[i, 2])
            else:
                out[i, 0] = cc[i, 0]; out[i, 1] = cc[i, 1]; out[i, 2] = cc[i, 2]
        return out

    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _diffuse_c(indptr, indices, deg, cc, bad):
        """one hop of colour diffusion into unknown vertices (only from known neighbours)"""
        nV = indptr.shape[0] - 1
        out = cc.copy()
        for i in _nb.prange(nV):
            if bad[i]:
                s0 = 0.0; s1 = 0.0; s2 = 0.0; c = 0.0
                for k in range(indptr[i], indptr[i + 1]):
                    j = indices[k]
                    if not bad[j]:
                        s0 += cc[j, 0]; s1 += cc[j, 1]; s2 += cc[j, 2]; c += 1.0
                if c > 0.0:
                    out[i, 0] = s0 / c; out[i, 1] = s1 / c; out[i, 2] = s2 / c
        return out

    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _smooth_v3(indptr, indices, deg, V, lam):
        nV = indptr.shape[0] - 1
        out = np.empty_like(V)
        for i in _nb.prange(nV):
            sx = 0.0; sy = 0.0; sz = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                j = indices[k]
                sx += V[j, 0]; sy += V[j, 1]; sz += V[j, 2]
            dg = deg[i]
            if dg > 0.0:
                inv = 1.0 / dg
                out[i, 0] = V[i, 0] + lam * (sx * inv - V[i, 0])
                out[i, 1] = V[i, 1] + lam * (sy * inv - V[i, 1])
                out[i, 2] = V[i, 2] + lam * (sz * inv - V[i, 2])
            else:
                out[i, 0] = V[i, 0]; out[i, 1] = V[i, 1]; out[i, 2] = V[i, 2]
        return out
except Exception:
    _adj_build = None
    _smooth_c3 = None
    _smooth_v3 = None
    _diffuse_c = None


def classify_mesh(V, F, dist=.035, max_planes=4, track=None):
    """Tracked-plane refit + RANSAC for new planes -> labels, face->plane index, planes.

    `track` is the dict of previously textured planes (id -> {n,d,...}); known planes are
    re-fitted on the new mesh (so ids stay stable), RANSAC only looks for new ones.
    Each returned plane carries: n, d, kind, e1, e2, lo, hi, cen, count, pid (matched id or None).
    """
    labels = np.zeros(len(F), np.uint8)
    fidx = np.zeros(len(F), np.uint8)
    planes = []
    if len(V) < 500:
        return labels, fidx, planes
    alive = np.ones(len(V), bool)

    def add_plane(n, d, pid=None):
        sel = np.abs(V @ n + d) < dist
        if int(sel.sum()) < 300:
            return
        pts = V[sel]
        e1, e2 = _plane_basis(n)
        u = pts @ e1; v = pts @ e2
        lo = [float(np.percentile(u, 1)), float(np.percentile(v, 1))]
        hi = [float(np.percentile(u, 99)), float(np.percentile(v, 99))]
        planes.append(dict(n=n, d=d, pid=pid, e1=e1, e2=e2, count=int(sel.sum()),
                           cen=pts.mean(0), lo=lo, hi=hi))

    # --- 1) re-fit known planes on the new mesh (stable ids) -------------------------------
    claimed = np.zeros(len(V), bool)
    for pid, q in sorted((track or {}).items(), key=lambda kv: -int(kv[1].get('count', 0))):
        n0 = np.asarray(q['n'], float); d0 = float(q['d'])
        sel = alive & (np.abs(V @ n0 + d0) < dist) & ~claimed
        if int(sel.sum()) < 400:
            continue
        pts = V[sel]; cc = pts.mean(0)
        cov = np.cov((pts - cc).T)
        ev, evec = np.linalg.eigh(cov)
        n = evec[:, 0]
        if float(n @ n0) < 0:
            n = -n
        if abs(float(n @ n0)) < .95:
            continue
        d = -float(n @ cc)
        if float(np.sqrt(np.mean((pts @ n + d) ** 2))) > .04:
            continue
        add_plane(n, d, pid)
        own = np.abs(V @ n + d) < dist
        claimed |= own
        alive &= ~own

    # --- 2) RANSAC for new planes (only on what is left) ----------------------------------
    import open3d as o3d
    for _ in range(max_planes):
        idx = np.flatnonzero(alive)
        if len(idx) < 600:
            break
        ks = idx[:: (len(idx) // 15000 + 1)] if len(idx) > 15000 else idx
        if _ransac_nb_par is not None and not os.environ.get('LS_O3D_RANSAC'):
            P32 = np.ascontiguousarray(V[ks], np.float32)
            nx_, ny_, nz_, d_, bc = _ransac_nb_par(P32, np.float32(dist), 220, 1)
            n_inl = int(bc)
            if n_inl < 1200:
                break
            n = np.array([nx_, ny_, nz_], float); d = float(d_)
            nn = np.linalg.norm(n); n /= nn; d /= nn
        else:
            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(V[ks].astype(np.float64))
            try:
                model, inl = pc.segment_plane(dist, 3, 220)
            except RuntimeError:
                break
            if len(inl) < 1200:
                break
            n = np.asarray(model[:3], float); d = float(model[3])
            nn = np.linalg.norm(n); n /= nn; d /= nn
        if n[int(np.argmax(np.abs(n)))] < 0:       # canonical sign
            n = -n; d = -d
        dup = False
        for q in planes:
            nd = float(n @ q['n'])
            dd = abs(d - q['d']) if nd > 0 else abs(d + q['d'])
            if abs(nd) > .90 and dd < .20:
                dup = True
                break
        mask = np.abs(V @ n + d) < dist
        alive &= ~mask
        if dup or int(mask.sum()) < 2500:
            continue
        add_plane(n, d, None)

    if not planes:
        return labels, fidx, planes
    # --- merge near-duplicate planes (keep the larger / tracked one) ----------------------
    merged = []
    for p in sorted(planes, key=lambda q: -int(q['count'])):
        dup = False
        for q in merged:
            nd = float(p['n'] @ q['n'])
            dd = abs(p['d'] - q['d']) if nd > 0 else abs(p['d'] + q['d'])
            if abs(nd) > .90 and dd < .20:
                dup = True
                break
        if not dup:
            merged.append(p)
    planes = merged
    # --- kinds from normals ---------------------------------------------------------------
    horiz = [p for p in planes if abs(p['n'][1]) > .85]
    ys = [p['cen'][1] for p in horiz]
    for p in planes:
        ny = abs(p['n'][1])
        if ny > .85:
            y = p['cen'][1]
            p['kind'] = 2 if (ys and y > max(ys) - .2) else (3 if (ys and y < min(ys) + .2) else 0)
        elif ny < .45:
            p['kind'] = 1
        else:
            p['kind'] = 0
    if _face_label_nb is not None and len(planes) and len(F):
        pn = np.ascontiguousarray(np.stack([p['n'] for p in planes]).astype(np.float32))
        pd = np.ascontiguousarray(np.array([p['d'] for p in planes], np.float32))
        pk = np.ascontiguousarray(np.array([p['kind'] for p in planes], np.int32))
        _face_label_nb(np.ascontiguousarray(V, np.float32), np.ascontiguousarray(F, np.int32), pn, pd, pk,
                       labels, fidx)
        return labels, fidx, planes
    cen = V[F].mean(1).astype(np.float64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    best = np.full(len(F), 1e9)
    for i, p in enumerate(planes):
        dd = np.abs(cen @ p['n'] + p['d'])
        al = np.abs(fn @ p['n'])
        thr = .15 if p['kind'] in (1, 3) else (.12 if p['kind'] == 2 else .10)
        # (normal-alignment check was tried: TSDF face normals are too noisy -> dropped 27%->18% coverage)
        sel = (dd < thr) & (dd < best)
        fidx[sel] = i + 1
        labels[sel] = p['kind']
        best[sel] = dd[sel]
    labels[fidx == 0] = 0
    return labels, fidx, planes


def skirting_geometry(planes):
    """10 cm x 1.5 cm strips along the wall x floor intersection lines (world +Y is down)."""
    walls = [p for p in planes if p['kind'] == 1]
    floors = [p for p in planes if p['kind'] == 2]
    if not walls or not floors:
        return None, None
    fl = max(floors, key=lambda q: q['count'])
    nf, df = fl['n'], fl['d']
    verts, faces = [], []
    base = 0
    up0 = np.array([0., -1., 0.])
    for w in walls:
        nw, dw = w['n'], w['d']
        dirv = np.cross(nw, nf); nd = float(np.linalg.norm(dirv))
        if nd < 1e-6:
            continue
        dirv = dirv / nd
        A = np.stack([nw, nf]); b = np.array([-dw, -df])
        try:
            x0 = A.T @ np.linalg.solve(A @ A.T, b)
        except np.linalg.LinAlgError:
            continue
        lo, hi = w['lo'], w['hi']
        t0, t1 = -1e9, 1e9
        for e, lo_c, hi_c in ((w['e1'], lo[0], hi[0]), (w['e2'], lo[1], hi[1])):
            c0 = float(x0 @ e); cd = float(dirv @ e)
            if abs(cd) < 1e-6:
                if c0 < lo_c or c0 > hi_c:
                    t0, t1 = 1., 0.
                continue
            a1 = (lo_c - c0) / cd; a2 = (hi_c - c0) / cd
            t0 = max(t0, min(a1, a2)); t1 = min(t1, max(a1, a2))
        if t1 - t0 < 0.3:
            continue
        if t1 - t0 > 4.0:
            t1 = t0 + 4.0
        p0 = x0 + t0 * dirv; p1 = x0 + t1 * dirv
        up = up0 - float(up0 @ nw) * nw
        nu = float(np.linalg.norm(up))
        if nu < 1e-3:
            continue
        up = up / nu
        if up[1] > 0:
            up = -up
        s = 1. if dw > 0 else -1.
        off = s * nw * 0.015
        hgt = 0.10
        q = np.stack([p0 + off, p1 + off, p1 + off + hgt * up, p0 + off + hgt * up]).astype(np.float32)
        verts.append(q)
        faces.append(np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]], np.uint32))
        base += 4
    if not verts:
        return None, None
    return np.vstack(verts), np.vstack(faces)


def write_extra(out_dir: Path, V, F):
    hdr = b'RXT1' + np.array([len(V), len(F)], '<u4').tobytes()
    atomic_write(out_dir / 'extra.bin', hdr + V.astype(np.float32).tobytes() + F.astype(np.uint32).tobytes())


def detect_windows(rgb, depth, T_wc, planes, parser):
    """ADE window mask -> 3D points -> points on a wall plane -> largest cluster -> rectangle."""
    if parser is None or not planes:
        return []
    walls = [p for p in planes if p['kind'] == 1]
    if not walls:
        return []
    try:
        lab = parser.predict(rgb)
    except Exception as e:  # noqa: BLE001
        print('ADE predict failed:', e, flush=True)
        return []
    mask = (lab == 3) & (depth > 200)      # Parser.predict returns the 5-class LUT (3 = window)
    if int(mask.sum()) < 300:
        return []
    vv, uu = np.nonzero(mask)
    zz = depth[vv, uu].astype(np.float64) * .001
    Pc = np.stack([(uu - CX) / FX * zz, (vv - CY) / FY * zz, zz], 1)
    R = T_wc[:3, :3]; tt = T_wc[:3, 3]
    Pw = Pc @ R.T + tt
    out = []
    from scipy import ndimage
    for w in walls:
        n, d = w['n'], w['d']
        dd = np.abs(Pw @ n + d)
        sel = dd < .25          # the window sits in a recess behind the wall plane
        if int(sel.sum()) < 300:
            continue
        pts = Pw[sel]
        u = pts @ w['e1']; v = pts @ w['e2']
        inrect = (u >= w['lo'][0] - .1) & (u <= w['hi'][0] + .1) & (v >= w['lo'][1] - .1) & (v <= w['hi'][1] + .1)
        if int(inrect.sum()) < 300:
            continue
        u = u[inrect]; v = v[inrect]
        cell = .2
        iu = np.floor((u - w['lo'][0]) / cell).astype(int); iv = np.floor((v - w['lo'][1]) / cell).astype(int)
        gu = max(1, int(np.ceil((w['hi'][0] - w['lo'][0]) / cell)))
        gv = max(1, int(np.ceil((w['hi'][1] - w['lo'][1]) / cell)))
        grid = np.zeros((gv, gu), bool)
        ok = (iu >= 0) & (iu < gu) & (iv >= 0) & (iv < gv)
        grid[iv[ok], iu[ok]] = True
        lbl, nl = ndimage.label(grid)
        if nl == 0:
            continue
        sizes = ndimage.sum(grid, lbl, range(1, nl + 1))
        ci = int(np.argmax(sizes)) + 1
        if sizes[ci - 1] * cell * cell < .15:
            continue
        comp = lbl[iv[ok], iu[ok]] == ci
        uu2 = u[ok][comp]; vv2 = v[ok][comp]
        u0, u1 = np.percentile(uu2, 2), np.percentile(uu2, 98)
        v0, v1 = np.percentile(vv2, 2), np.percentile(vv2, 98)
        ww = float(u1 - u0); hh = float(v1 - v0)
        if not (0.3 < ww < 5. and 0.3 < hh < 4. and ww * hh >= .25):
            continue
        uc = (u0 + u1) / 2; vc = (v0 + v1) / 2
        cen = uc * w['e1'] + vc * w['e2'] - d * n
        out.append(dict(center=[float(x) for x in cen], e1=[float(x) for x in w['e1']],
                        e2=[float(x) for x in w['e2']], n=[float(x) for x in n],
                        w=round(ww, 3), h=round(hh, 3)))
    # drop near-duplicate overlapping quads (same window emitted twice with slightly different sizes)
    out.sort(key=lambda q: -(q['w'] * q['h']))
    kept = []
    for q in out:
        c = np.array(q['center'])
        dup = False
        for k in kept:
            d = float(np.linalg.norm(c - np.array(k['center'])))
            if d < 0.35 or d < 0.5 * min(k['w'], k['h']):
                dup = True
                break
        if not dup:
            kept.append(q)
    return kept


def write_window(out_dir: Path, quads):
    atomic_write(out_dir / 'window.json', json.dumps(dict(time=time.time(), quads=quads)).encode())


def write_rlm(out_dir: Path, V, F, C, labels, plane_ids, meta):
    hdr = b'RLM3' + np.array([len(V), len(F)], '<u4').tobytes()
    atomic_write(out_dir / 'mesh.bin',
                 hdr + V.astype(np.float32).tobytes() + C.astype(np.uint8).tobytes()
                 + F.astype(np.uint32).tobytes() + labels.astype(np.uint8).tobytes()
                 + plane_ids.astype(np.uint8).tobytes())
    atomic_write(out_dir / 'meta.json', json.dumps(meta).encode())


def mesh_from_volume(x0, y0, z0, tsdf_s, w_s, cs_s, cw_s, voxel, ox, oy, oz, rgb, depth, T_wc, fx, fy, cx, cy):
    """skimage marching cubes on the occupied TSDF sub-volume + trilinear voxel colour +
    screen-aligned photo colour.  (the GPU rt3d_mc kernel produced cracked topology: ~50% of its
    edges are boundary edges -> the "swiss cheese" hatch seen in r/t/v; skimage MC is manifold.)"""
    from skimage import measure
    vol = np.where(w_s > 0, tsdf_s, 1.0).astype(np.float32)
    v, f, _, _ = measure.marching_cubes(vol, level=0.0)
    F = f.astype(np.uint32)
    shape = np.array(vol.shape)
    N = len(v)
    idx = np.clip(v, 0, shape - 1.001)
    i0 = np.floor(idx).astype(np.int32)
    fr = (idx - i0).astype(np.float32)
    acc = np.zeros((N, 3), np.float32); wsum = np.zeros(N, np.float32)
    for dx in (0, 1):
        wx = fr[:, 0] if dx else 1.0 - fr[:, 0]
        ii = i0[:, 0] + dx
        for dy in (0, 1):
            wy = fr[:, 1] if dy else 1.0 - fr[:, 1]
            jj = i0[:, 1] + dy
            for dz in (0, 1):
                wz = fr[:, 2] if dz else 1.0 - fr[:, 2]
                kk = i0[:, 2] + dz
                w = wx * wy * wz
                acc += cs_s[ii, jj, kk] * w[:, None]
                wsum += cw_s[ii, jj, kk] * w
    cc = acc / np.maximum(wsum, 1e-3)[:, None]
    cc = np.where(wsum[:, None] > 0.5, cc, 0.5)
    V = np.stack([ox + (x0 + v[:, 0]) * voxel, oy + (y0 + v[:, 1]) * voxel,
                  oz + (z0 + v[:, 2]) * voxel], 1).astype(np.float32)
    return postprocess_mesh(V, F, cc, rgb, depth, T_wc, fx, fy, cx, cy)


def postprocess_mesh(V, F, cc, rgb, depth, T_wc, fx, fy, cx, cy):
    """world-space mesh V + triangle index F + voxel colour cc (float 0..1) ->
    colour adjacency smoothing (2 rounds) + Taubin geometry smoothing (2 passes) +
    screen-aligned photo colour for vertices visible in the current frame.
    Returns V float32, F uint32, C uint8.  (shared by the skimage 'vol' path and the GPU 'mesh' path)"""
    V = np.asarray(V, np.float32); cc = np.ascontiguousarray(cc, np.float32)
    nV = len(V)
    # voxel colour unknown (set to 0.5 grey by the colour kernel / trilinear fallback)?
    unk = np.abs(cc - np.float32(0.5)).max(1) < 0.008
    _indptr = None
    if _adj_build is not None and not os.environ.get('LS_SCIPY_SMOOTH'):
        # P0-d: numba adjacency build + parallel smoothing (scipy CSR build alone was 24 ms)
        F32 = np.ascontiguousarray(np.asarray(F, np.int32))
        indptr, indices, deg = _adj_build(F32, nV)
        for _ in range(int(os.environ.get('LS_CSMOOTH', '2'))):        # colour smoothing rounds (tunable)
            cc = _smooth_c3(indptr, indices, deg, np.ascontiguousarray(cc, np.float32), float(os.environ.get('LS_CLAM', '0.5')))
        for lam in [float(_x) for _x in os.environ.get('LS_VSMOOTH', '0.5,-0.53,0.5,-0.53').split(',') if _x.strip()]:   # Taubin passes
            V = _smooth_v3(indptr, indices, deg, np.ascontiguousarray(V, np.float32), lam)
        _F = np.asarray(F)
        _indptr, _indices, _deg = indptr, indices, deg
    else:
        from scipy.sparse import csr_matrix
        F = np.asarray(F).astype(np.int64)
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
        A = csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(nV, nV))
        deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1.0
        for _ in range(2):
            cc = 0.5 * cc + 0.5 * np.asarray(A @ cc.astype(np.float32)) / deg[:, None]
        for lam in (0.5, -0.53, 0.5, -0.53):
            avg = np.asarray(A @ V) / deg[:, None]
            V = (V + lam * (avg - V)).astype(np.float32)
        _F = F
    R = T_wc[:3, :3]; t3 = T_wc[:3, 3]
    pc = (V - t3) @ R                       # camera coords
    zc = pc[:, 2]; ok = zc > 0.2
    zs = np.where(ok, zc, 1.0)
    ui = np.round(fx * pc[:, 0] / zs + cx).astype(np.int64)
    vi = np.round(fy * pc[:, 1] / zs + cy).astype(np.int64)
    H, W = depth.shape[:2]
    inb = ok & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    uic = np.clip(ui, 0, W - 1); vic = np.clip(vi, 0, H - 1)
    dcam = depth[vic, uic].astype(np.float32) * 0.001
    vis = inb & (np.abs(zc - dcam) < 0.08)
    if vis.any():
        cproj = rgb[vic, uic].astype(np.float32) / 255.0
        cc = np.where(vis[:, None], 0.96 * cproj + 0.04 * cc, cc)
    # hidden / unobserved vertices: instead of leaving them grey (0.5) diffuse the photo colours of
    # visible neighbours into them (8 hops) -> removes the big grey smudges in the r/v views
    if _indptr is not None and _diffuse_c is not None and unk.any():
        bad = unk & ~vis
        if bool(bad.any()) and not bool(bad.all()):
            cc = np.ascontiguousarray(cc, np.float32)
            for _ in range(int(os.environ.get('LS_DIFF', '8'))):
                cc = _diffuse_c(_indptr, _indices, _deg, cc, bad)
            # BUG FIX: the diffused colours were overwritten by the global mean (-> grey blobs in r/v/t).
            # only vertices that are STILL 0.5-grey (unreached by diffusion) get the mean colour.
            still = bad & (np.abs(cc - np.float32(0.5)).max(1) < 0.008)
            if bool(still.any()):
                cc[still] = cc[~bad].mean(0)
    C = (np.clip(cc, 0, 1) * 255.0).astype(np.uint8)
    return V.astype(np.float32), _F.astype(np.uint32), C


def pub_loop(q, q_tex, q_kf, q_ret, out_dir, fx_, fy_, cx_, cy_, voxel_g, ox_g, oy_g, oz_g):
    """Separate process: classification, texture accumulation/export, AO, skirting, window, writes.
    Runs in its own interpreter so the tracking loop keeps the full GIL / CPU."""
    global FX, FY, CX, CY
    FX, FY, CX, CY = fx_, fy_, cx_, cy_
    out_dir = Path(out_dir)
    text = live_texture.PlaneTexturer()
    last_meta = {}
    ao_state = {'last': 0.}
    win_state = {'parser': None, 'last': 0.}
    pub_count = 0
    # ---- keyframe pose graph (ORB loop closure) --------------------------------------
    small_intr = (fx_ / 2, fy_ / 2, cx_ / 2, cy_ / 2)
    pg = pgmod.PoseGraph()
    feats = []
    nloops = [0]

    cooldown = [-100]
    reset_last = [-1e9]
    shell_sig = [None]         # last written shell.json signature (only rewrite when quads change)
    shell_store = {}           # persistent room shell: key=(axis, sign) -> quad (union; a flickering plane never punches a hole)
    hold_reset = [False]       # after an auto-reset: suppress publishing until the new mesh is substantial
    hold_reset_min = int(os.environ.get('LS_RESET_HOLD', '22000'))
    bad_idx = {}                 # idx -> failed loop attempts (negative cache: 3 strikes -> never retry)
    last_try = [-100.0]          # wall time of the last loop-closure attempt (throttle)

    def handle_kf(ki):
        kf_idx, rgb_s, dep_s, pose, delta = ki
        if kf_idx != len(pg.poses):     # out-of-order / dropped message: resync defensively
            kf_idx = len(pg.poses)
        f = pgmod.Features(rgb_s, dep_s, small_intr)
        if pg.poses:
            M = np.asarray(delta, float)        # raw odometry increment between keyframes
            node_pose = pg.poses[kf_idx - 1] @ M
            pg.add_node(node_pose)
            pg.add_edge(kf_idx - 1, kf_idx, M, 1.0)
        else:
            node_pose = np.asarray(pose, float)
            pg.add_node(node_pose)
        feats.append(f)
        pose = node_pose
        if kf_idx < cooldown[0] + 12:           # let the previous loop correction settle
            last_meta['pg'] = dict(kfs=len(pg.poses), loops=int(nloops[0]))
            return
        # P0-b: a loop storm (hundreds of rejected candidates) once starved the publish path for
        # 10 minutes.  Now: at most one attempt every LOOP_EVERY seconds, <= 4 candidates, candidates
        # that already failed 3 times are blacklisted.
        if time.time() - last_try[0] < 0.6:
            last_meta['pg'] = dict(kfs=len(pg.poses), loops=int(nloops[0]))
            return
        last_try[0] = time.time()
        cpos = pose[:3, 3]
        cands = []
        for idx in range(0, max(0, kf_idx - 19)):
            if idx >= len(pg.poses):
                break
            if bad_idx.get(idx, 0) >= 3:
                continue
            d = float(np.linalg.norm(pg.poses[idx][:3, 3] - cpos))
            if d < 1.2:
                cands.append((d, idx))
        cands.sort()
        tried = 0
        for d, idx in cands[:6]:
            r = feats[idx].match_pose(f)
            if r is None:
                continue
            T, ninl, nm = r
            if ninl < 30 or ninl < .25 * nm:
                continue
            if float(np.linalg.norm(T[:3, 3])) > 2.0:
                continue
            ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
            if ang > 60:
                continue
            # redundant loop? (measurement agrees with the current odometry chain) -> skip
            M_pred = np.linalg.inv(pg.poses[idx]) @ pg.poses[kf_idx]
            D = np.linalg.inv(M_pred) @ np.linalg.inv(T)
            dtr = float(np.linalg.norm(D[:3, 3]))
            dang = float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))
            if dtr < 0.03 and dang < 1.5:
                continue
            if tried >= 2:                 # at most two graph optimisations per keyframe
                break
            tried += 1
            pg.add_edge(idx, kf_idx, np.linalg.inv(T), 2.0)
            _t0 = time.perf_counter()
            new, r0, r1 = pg.optimize()
            # the new loop edge's own residual after optimisation + whether the graph really improved
            er = float(np.linalg.norm(pgmod.se3_log(np.linalg.inv(pg.edges[-1][2]) @
                                                     np.linalg.inv(new[idx]) @ new[kf_idx])))
            # inlier floor 200 -> 120: in dim / low-texture views good loops arrive with 100-190 inliers
            # (resid 0.52->0.06, edge 0.003) and were all rejected -> drift.  Residual gates still guard.
            r1_lim = max(0.15, 0.02 + 0.00018 * kf_idx)   # graph residual grows with the number of keyframes
            if not (ninl >= 120 and r1 < 0.75 * r0 and r1 < r1_lim and er < 0.05):
                pg.edges.pop()                  # reject: the loop conflicts with the graph
                bad_idx[idx] = bad_idx.get(idx, 0) + 1
                print('   loop %d<->%d rejected (inl %d/%d, resid %.3f->%.3f, edge %.3f) bad=%d' % (
                    idx, kf_idx, ninl, nm, r0, r1, er, bad_idx[idx]), flush=True)
                continue
            print('   GN %.0f ms  edge_res %.3f' % ((time.perf_counter() - _t0) * 1000, er), flush=True)
            pg.poses = new
            nloops[0] += 1
            cooldown[0] = kf_idx
            try:
                q_ret.put_nowait(('poses', [p.copy() for p in new],
                                  dict(loop=[int(idx), int(kf_idx)], inl=int(ninl), r0=float(r0), r1=float(r1))))
            except Exception:
                pass
            last_meta['pg'] = dict(kfs=len(pg.poses), loops=int(nloops[0]), last=[int(idx), int(kf_idx)],
                                   inl=int(ninl), rms=round(float(r1), 4))
            print('LOOP kf %d <-> %d inliers %d/%d  resid %.4f -> %.4f  kfs %d' % (
                idx, kf_idx, ninl, nm, r0, r1, len(pg.poses)), flush=True)
            break
        last_meta['pg'] = dict(kfs=len(pg.poses), loops=int(nloops[0]))

    while True:
        # ---- P0-b priority loop: a waiting publish is ALWAYS processed before any keyframe /
        # texture work; keyframes are handled one at a time (bounded) so a loop-closure storm
        # can no longer starve the mesh output.
        try:
            item = q.get_nowait()
        except Exception:
            item = None
            got = False
            try:
                ki = q_kf.get_nowait()
                if ki is not None:
                    try:
                        handle_kf(ki)
                    except Exception:          # noqa: BLE001
                        import traceback
                        traceback.print_exc()
            except Exception:                  # queue empty
                pass
            try:
                for _ in range(4):
                    tu = q_tex.get_nowait()
                    if tu is not None:
                        try:
                            text.update(*tu)
                        except Exception:          # noqa: BLE001
                            pass
            except Exception:                  # queue empty
                pass
            try:
                item = q.get(timeout=0.02)
            except Exception:                  # nothing published yet
                continue
            got = True
        else:
            got = True
        if item is None and got:
            return
        try:
            if isinstance(item[0], str) and item[0] == 'vol':
                _, xs0, ys0, zs0, tsdf_s, w_s, cs_s, cw_s, snap, rgb, depth, T_wc = item
                tm0 = time.perf_counter()
                V, F, C = mesh_from_volume(xs0, ys0, zs0, tsdf_s, w_s, cs_s, cw_s, voxel_g, ox_g, oy_g, oz_g,
                                           rgb, depth, T_wc, fx_, fy_, cx_, cy_)
                snap['timings']['mc'] = round((time.perf_counter() - tm0) * 1000, 1)
            else:
                _, V, F, C, snap, rgb, depth, T_wc = item
                if isinstance(item[0], str) and item[0] == 'mesh':
                    tm0 = time.perf_counter()
                    V, F, C = postprocess_mesh(V, F, np.asarray(C, np.float32) / 255.0, rgb, depth, T_wc,
                                               fx_, fy_, cx_, cy_)
                    snap['timings']['mc'] = round((time.perf_counter() - tm0) * 1000, 1)
            pub_count += 1
            # ---- drift blow-up guard: when the mesh keeps accumulating layers (drift), a fresh
            # start is far better than a degraded map -> ask the tracking loop to clear TSDF and
            # reset the pose graph (controlled auto-reset).
            _maxv = int(os.environ.get('LS_MAX_VERTS', '240000'))   # 0 = never auto-reset
            if _maxv > 0 and len(V) > _maxv and (time.time() - reset_last[0]) > 15.0 and len(pg.poses) >= 24:
                reset_last[0] = time.time()
                # SLIDING-WINDOW RE-SEED (replaces the clear-everything reset): keep the last W
                # keyframes (poses + ORB features + odometry edges) in the pose graph, drop older
                # ones.  Main re-integrates exactly those retained keyframes into a fresh TSDF, so
                # the recent coverage survives the reset instead of rebuilding from nothing.
                _kW = int(os.environ.get('LS_RESET_KFS', '140'))   # NOTE: do not name it W (worker uses W as image width in places)
                n_old = len(pg.poses)
                # keep only a FRESH window: at most half of the current keyframes (capped at _kW), so the
                # re-seeded TSDF is actually smaller/fresher than the drifted map it replaces.
                _keep = min(_kW, max(12, n_old // 2)) if _kW > 0 else n_old
                _keep = min(_keep, n_old)
                if _keep < n_old:
                    keep_poses = [p.copy() for p in pg.poses[-_keep:]]
                    keep_feats = feats[-_keep:]
                else:
                    keep_poses = [p.copy() for p in pg.poses]
                    keep_feats = list(feats)
                pg2 = pgmod.PoseGraph()
                for _i, _p in enumerate(keep_poses):
                    pg2.add_node(_p)
                    if _i > 0:
                        try:
                            pg2.add_edge(_i - 1, _i, np.linalg.inv(keep_poses[_i - 1]) @ _p, 1.0)
                        except Exception:
                            pass
                pg = pg2
                feats[:] = keep_feats
                nloops[0] = 0
                cooldown[0] = -100
                bad_idx.clear()
                last_try[0] = -100.0
                try:
                    while True:
                        q_kf.get_nowait()
                except Exception:
                    pass
                try:
                    q_ret.put_nowait(('reset', int(len(V)), time.time(), int(len(keep_poses)), int(n_old)))
                except Exception:
                    pass
                print('AUTO-RESET requested: verts=%d > %d (sliding-window re-seed: keep %d of %d kfs)' % (
                    len(V), _maxv, len(keep_poses), n_old), flush=True)
                hold_reset[0] = True
                continue
            if hold_reset[0]:
                # keep the viewer on the last complete mesh while the fresh TSDF is still small
                if len(V) < hold_reset_min:
                    continue
                hold_reset[0] = False
                print('AUTO-RESET: publishing resumed (new mesh %d verts)' % len(V), flush=True)
            if (pub_count % 12 == 1 or snap.get('final_replay')) and len(F) > 1000:
                tf0 = time.perf_counter()
                V, F, C = filter_islands(V, F, C, 200)
                snap['timings']['flt'] = round((time.perf_counter() - tf0) * 1000, 1)
            t0 = time.perf_counter()
            if os.getenv('LS_STREAM') and _adj_build is not None:
                from mesh_patch import patch
                ind,adj,_ = _adj_build(np.ascontiguousarray(F,np.int32),len(V))
                V,F,C,snap['repair'] = patch(V,F,C,ind,adj)
                snap['repair']['added_faces'] = len(F)-len(adj)//3
            lab, fidx, planes = classify_mesh(V, F, track=dict(text.planes))
            t1 = time.perf_counter()
            snap['timings']['cls'] = round((t1 - t0) * 1000, 1)
            if text.next_id > 240:
                text.planes.clear(); text.next_id = 1
            ids = text.match(planes)
            if planes and pub_count % 5 == 1:
                last_meta['texplanes'] = text.export(out_dir)
            snap['timings']['exp'] = round((time.perf_counter() - t1) * 1000, 1)
            remap = np.zeros(len(planes) + 1, np.uint8)
            for i, pid in enumerate(ids):
                remap[i + 1] = pid
            fplane = remap[fidx] if len(planes) else fidx
            snap['verts'] = int(len(V)); snap['faces'] = int(len(F))
            snap['planes'] = [[round(float(x), 3) for x in p['n']] + [round(float(p['d']), 3), int(p['kind'])]
                              for p in planes]
            snap['texplanes'] = last_meta.get('texplanes', [])
            snap['cls'] = {int(k): int((lab == k).sum()) for k in (0, 1, 2, 3)}
            # ---- online parametric room shell: extend observed planes / textures to the room bbox ----
            try:
                _sh = live_shell.shell_from_state(planes, snap['texplanes'], V)
                # UNION with previously seen quads keyed by (dominant axis, sign): plane classification
                # flickers (nplanes 0..9) and every miss used to remove a shell wall -> big black holes.
                for _q in _sh.get('quads', []):
                    _n = _q.get('n')
                    if not _n or len(_n) != 3:
                        continue
                    _ax = max(range(3), key=lambda i: abs(_n[i]))
                    if abs(_n[_ax]) < 1e-6:
                        continue
                    shell_store[(_ax, 1 if _n[_ax] > 0 else -1)] = _q
                # NOTE: an automatic bbox-face fallback shell was tried and REVERTED: the trimmed mesh
                # bbox faces are not necessarily walls (a cut through the floor near the camera became a
                # huge grey 'wall' in front of the room).  Only detected planes (+ union store) are used.
                if shell_store:
                    _sh['quads'] = list(shell_store.values())
                _sig = repr(_sh.get('quads'))
                if _sig != shell_sig[0]:
                    shell_sig[0] = _sig
                    live_shell.write_shell(out_dir, _sh)
                    snap['shell'] = len(_sh.get('quads', []))
            except Exception:          # never let the shell break publishing
                pass
            # ---- AO for THIS publish's vertices (same V as mesh.bin -> ao.nV always matches) ----
            # 16 rays when the mesh is small enough for the ~0.87 s publish budget, fewer rays for large
            # meshes (adaptive), always smoothed (bilateral, rays 16->0.8 s at 172k verts).
            # AO every ~4 s (worker has no budget for 0.8 s AO on every 0.86 s publish: doing so starved
            # keyframe/loop processing and made drift worse).  ao.bin now uses 'RAO2' = AO + the vertex
            # positions it belongs to; the viewer nearest-resamples it onto each new mesh, so AO stays
            # valid across publishes even though vertex order changes every time.
            if not os.environ.get('LS_NOAO') and (time.time() - ao_state['last']) > 4.0:
                ao_state['last'] = time.time()
                tao = time.perf_counter()
                try:
                    _nv = len(V)
                    _ar = int(os.environ.get('LS_AO_RAYS', '0')) or (16 if _nv < 100000 else 12)
                    ao = live_ao.ao_for_mesh(V, F, max_dist=2.5, rays=_ar, min_rays=0)
                    atomic_write(out_dir / 'ao.bin',
                                 b'RAO2' + np.array([len(ao)], '<u4').tobytes() + ao.astype(np.float32).tobytes()
                                 + np.ascontiguousarray(V, np.float32).tobytes())
                    try:
                        _re = int(live_ao.last_timing.get('rays_effective', _ar))
                    except Exception:
                        _re = _ar
                    last_meta['ao'] = dict(time=time.time(), rays=_re, mean=round(float(ao.mean()), 3), nV=int(len(ao)))
                    snap['timings']['ao'] = round((time.perf_counter() - tao) * 1000, 1)
                except Exception as _e:          # never let AO break publishing
                    print('ao failed:', repr(_e), flush=True)
            tsk = time.perf_counter()
            sv, sf = skirting_geometry(planes)
            if sv is not None:
                write_extra(out_dir, sv, sf)
                last_meta['extra'] = dict(time=time.time(), strips=int(len(sv) // 4))
            snap['timings']['extra'] = round((time.perf_counter() - tsk) * 1000, 1)
            if time.time() - win_state['last'] > 6.0 and rgb is not None and planes:
                win_state['last'] = time.time()
                if win_state['parser'] is None:
                    try:
                        from semantics import Parser
                        win_state['parser'] = Parser()
                    except Exception as e:      # noqa: BLE001
                        print('ADE parser unavailable:', e, flush=True)
                        win_state['parser'] = False
                parser = win_state['parser'] if win_state['parser'] else None
                tw = time.perf_counter()
                try:
                    quads = [] if os.environ.get('LS_NOWIN') else detect_windows(rgb, depth, T_wc, planes, parser)
                except Exception as e:          # noqa: BLE001
                    print('window detect failed:', e, flush=True)
                    quads = []
                write_window(out_dir, quads)
                last_meta['window'] = dict(time=time.time(), quads=len(quads))
                snap['timings']['win'] = round((time.perf_counter() - tw) * 1000, 1)
            snap.update(last_meta)
            snap['time'] = time.time()
            write_rlm(out_dir, V, F, C, lab, fplane, snap)
            print('pub verts=%d tris=%d nplanes=%d fb=%d %s' % (
                snap['verts'], snap['faces'], len(snap['texplanes']), snap.get('fallbacks', 0),
                ' '.join('%s=%s' % (k, v) for k, v in snap['timings'].items())), flush=True)
        except Exception:              # noqa: BLE001
            import traceback
            traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=60.)
    ap.add_argument('--backend', choices=['cuda', 'open3d'], default='cuda')
    ap.add_argument('--voxel', type=float, default=1 / 32.)
    ap.add_argument('--trunc', type=float, default=.06)
    ap.add_argument('--mesh-every', type=int, default=24)
    ap.add_argument('--depth-trunc', type=float, default=4.5)
    ap.add_argument('--out', type=Path, default=HERE / 'live')
    ap.add_argument('--replay', type=str, default='')          # dataset scene.npz (rgb/depth/K/poses) instead of the camera
    ap.add_argument('--replay-loops', type=int, default=1)
    ap.add_argument('--replay-run-odo', action='store_true')   # estimate odometry instead of using the dataset poses
    a = ap.parse_args()
    if a.replay and 'LS_MAX_VERTS' not in os.environ:
        os.environ['LS_MAX_VERTS'] = '0'                     # drift-free dataset poses: never auto-reset
    import faulthandler
    faulthandler.dump_traceback_later(60, repeat=True)   # stack dump every 60 s -> stderr (watchdog)
    a.out.mkdir(parents=True, exist_ok=True)
    print('backend:', a.backend, 'voxel', a.voxel, flush=True)

    replay = None
    sc = None
    if a.replay:
        # ---- DATASET REPLAY (camera may be offline): feed rgb/depth frames from a scene.npz ----
        _d = np.load(a.replay, allow_pickle=False)
        _K = np.asarray(_d['K'], float).ravel()
        fx, fy, cx, cy = float(_K[0]), float(_K[1]), float(_K[2]), float(_K[3])
        W, H = int(_d['rgb'].shape[2]), int(_d['rgb'].shape[1])
        replay = dict(rgb=_d['rgb'], depth=_d['depth'], poses=_d['poses'], n=int(len(_d['rgb'])), i=0,
                      loops=0, T_rep=None, gt=(not a.replay_run_odo), loops_max=max(1, a.replay_loops))
        globals().update(FX=fx, FY=fy, CX=cx, CY=cy)
        print('REPLAY dataset %s: %d frames %dx%d fx=%.2f fy=%.2f cx=%.2f cy=%.2f loops=%d gt_poses=%s' % (
            a.replay, replay['n'], W, H, fx, fy, cx, cy, replay['loops_max'], replay['gt']), flush=True)
    else:
        from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
        sc = Gemini336LScanner(width=640, height=400, align='hw', depth_preset='High Accuracy')
        if not sc.init():
            print('camera init failed'); return 1
        cal = sc.get_calibration()
        fx, fy, cx, cy = cal['fx'], cal['fy'], cal['cx'], cal['cy']
        W, H = 640, 400
        globals().update(FX=fx, FY=fy, CX=cx, CY=cy)
        print('camera', cal, flush=True)

    import open3d as o3d
    # Tensor multi-scale RGB-D odometry on CPU: 3-4.5 ms/frame at 160x100 (legacy API was 37-145 ms)
    OW, OH = W // 2, H // 2
    Kt = o3d.core.Tensor(np.array([[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]], np.float64))
    # iterations per pyramid level: [8,5,3] -> [6,4,3] (odometry is ~9 ms/frame; depth agreement checked in the ODO log)
    _oci = [int(x) for x in os.environ.get('LS_ODO_ITERS', '6,4,3').split(',')]
    odo_crit = [o3d.t.pipelines.odometry.OdometryConvergenceCriteria(v) for v in _oci]
    # IMPORTANT: the tensor Hybrid/Intensity jacobians are broken in this Open3D build (a 6 deg frame
    # pair came back as ~0 deg -> the mesh stacked into layers as soon as the camera moved).
    # PointToPlane matches the legacy Hybrid result: 0.5 deg error on the room_02 keyframe pairs.
    odo_method = o3d.t.pipelines.odometry.Method.PointToPlane
    odo_init = o3d.core.Tensor(np.eye(4))

    def rgbd_for_odom(rgb, depth):
        r = cv2.resize(rgb, (OW, OH)).astype(np.float32)
        dd = cv2.resize(depth, (OW, OH)).astype(np.float32)
        return o3d.t.geometry.RGBDImage(o3d.t.geometry.Image(o3d.core.Tensor(r)),
                                        o3d.t.geometry.Image(o3d.core.Tensor(dd)))

    mods = load_rt3d() if a.backend == 'cuda' else None
    if a.backend == 'cuda' and mods is None:
        print('CUDA modules not found -> fallback to open3d'); a.backend = 'open3d'

    if a.backend == 'cuda':
        import torch
        dev = 'cuda'
        voxel = a.voxel
        nx, ny, nz = [int(v) for v in os.environ.get('LS_GRID', '320,160,320').split(',')]
        ox, oy, oz = [float(v) for v in os.environ.get('LS_GORIGIN', '-5,-2.5,-4').split(',')]
        bs = 8
        bxb, byb, bzb = nx // bs, ny // bs, nz // bs
        tsdf = torch.zeros(nx * ny * nz, device=dev)
        weight = torch.zeros(nx * ny * nz, device=dev)
        dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
        col_sum = torch.zeros((nx * ny * nz, 3), device=dev)
        col_w = torch.zeros(nx * ny * nz, device=dev)
        print('grid %dx%dx%d voxel %.4f origin %s' % (nx, ny, nz, voxel, (ox, oy, oz)), flush=True)
        # ---- GPU marching cubes + GPU vertex colour (numba.cuda, opt-gpu prototype) ----------
        if not os.environ.get('LS_CPU_MC'):
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).resolve().parent / 'opt' / 'gpu'))
            from bench_mc_gpu import GPUMarchingCubes
            gmc = GPUMarchingCubes(max_verts=1_500_000, max_tris=3_000_000)
            print('GPU MC ready (numba.cuda)', flush=True)
        # ---- P0-e: fused colour accumulation kernel: one launch replaces ~10 torch ops ----
        try:
            from numba import cuda as _nbc
            import math as _math

            @_nbc.jit
            def _accum_color_kernel(depth_m, rgb, Rf, tf, fx_, fy_, cx_, cy_, ox_, oy_, oz_, inv_vox,
                                    nx, ny, nz, col_sum, col_w):
                i = _nbc.grid(1)
                npx = 200 * 320
                if i >= npx:
                    return
                uu = (i % 320) * 2
                vv = (i // 320) * 2
                z = depth_m[vv * 640 + uu]
                if z <= 0.2 or z >= 4.5:
                    return
                xc = ((uu - cx_) / fx_) * z
                yc = ((vv - cy_) / fy_) * z
                wx = Rf[0] * xc + Rf[1] * yc + Rf[2] * z + tf[0]
                wy = Rf[3] * xc + Rf[4] * yc + Rf[5] * z + tf[1]
                wz = Rf[6] * xc + Rf[7] * yc + Rf[8] * z + tf[2]
                ix = int(_math.floor((wx - ox_) * inv_vox))
                iy = int(_math.floor((wy - oy_) * inv_vox))
                iz = int(_math.floor((wz - oz_) * inv_vox))
                if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                    return
                flat = ix + iy * nx + iz * nx * ny
                k = (vv * 640 + uu) * 3
                _nbc.atomic.add(col_sum, (flat, 0), rgb[k] * 0.00392156862745098)
                _nbc.atomic.add(col_sum, (flat, 1), rgb[k + 1] * 0.00392156862745098)
                _nbc.atomic.add(col_sum, (flat, 2), rgb[k + 2] * 0.00392156862745098)
                _nbc.atomic.add(col_w, flat, 1.0)

            def _accum_colour(d_m, rgb, T_wc):
                rgb_d = torch.from_numpy(np.ascontiguousarray(rgb)).to(dev)
                Rf = torch.from_numpy(T_wc[:3, :3].astype(np.float32).ravel()).to(dev)
                tf = torch.from_numpy(T_wc[:3, 3].astype(np.float32).ravel()).to(dev)
                _accum_color_kernel[250, 256](
                    _nbc.as_cuda_array(d_m.view(-1)), _nbc.as_cuda_array(rgb_d.view(-1)),
                    _nbc.as_cuda_array(Rf), _nbc.as_cuda_array(tf),
                    float(fx), float(fy), float(cx), float(cy), float(ox), float(oy), float(oz),
                    float(1.0 / voxel), nx, ny, nz,
                    _nbc.as_cuda_array(col_sum), _nbc.as_cuda_array(col_w))
        except Exception as _e:      # no numba.cuda -> torch path below
            print('accum kernel unavailable:', repr(_e), flush=True)
            _accum_colour = None
    else:
        vol = o3d.pipelines.integration.ScalableTSDFVolume(
            a.voxel, a.trunc, o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        Kfull = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)

    # ---- precomputed half-resolution pixel rays (no per-frame meshgrid) -------------------
    us = np.arange(0, W, 2); vs = np.arange(0, H, 2)
    Xg = np.broadcast_to(((us - cx) / fx).astype(np.float32)[None, :], (len(vs), len(us))).copy()
    Yg = np.broadcast_to(((vs - cy) / fy).astype(np.float32)[:, None], (len(vs), len(us))).copy()
    if a.backend == 'cuda':
        Xg_t = torch.from_numpy(Xg).to(dev)
        Yg_t = torch.from_numpy(Yg).to(dev)

    # ---- publish worker = separate process (no GIL contention with the tracking loop) -------
    import multiprocessing as mp
    mpctx = mp.get_context('spawn')
    q_pub = mpctx.Queue(maxsize=1)
    q_tex = mpctx.Queue(maxsize=2)
    q_kf = mpctx.Queue(maxsize=8)
    q_ret = mpctx.Queue(maxsize=4)
    cfg_o = (ox, oy, oz) if a.backend == 'cuda' else (-5.0, -2.5, -4.0)
    proc = mpctx.Process(target=pub_loop, args=(q_pub, q_tex, q_kf, q_ret, str(a.out), fx, fy, cx, cy, float(a.voxel), cfg_o[0], cfg_o[1], cfg_o[2]),
                         name='pub_loop', daemon=True)
    proc.start()

    # ---- odometry failure detection + legacy RGB-D hybrid fallback -------------------------
    FXh, FYh, CXh, CYh = fx / 2, fy / 2, cx / 2, cy / 2
    Xh = np.broadcast_to(((us - cx) / fx).astype(np.float32)[None, :], (len(vs), len(us)))
    Yh = np.broadcast_to(((vs - cy) / fy).astype(np.float32)[:, None], (len(vs), len(us)))
    Kc4 = o3d.camera.PinholeCameraIntrinsic(W // 4, H // 4, fx / 4, fy / 4, cx / 4, cy / 4)
    leg_opt = o3d.pipelines.odometry.OdometryOption()
    leg_opt.depth_diff_max = .1
    leg_opt.depth_min = .2
    leg_opt.depth_max = 4.5
    leg_opt.iteration_number_per_pyramid_level = o3d.utility.IntVector([10, 5, 3])

    Xhf = Xh.ravel(); Yhf = Yh.ravel()

    def depth_agree(dc, dp, T):
        """Fraction of current-frame points whose reprojected depth matches the previous frame (5 cm)."""
        z = dc.ravel(); val = (z > .2) & (z < 4.5)
        idx = np.flatnonzero(val)[::2]          # half the points is plenty for a pass/fail score
        if len(idx) < 100:
            return 0.
        z2 = z[idx]
        Pc = np.stack([Xhf[idx] * z2, Yhf[idx] * z2, z2], 1)
        Pw = Pc @ T[:3, :3].T + T[:3, 3]
        zz = Pw[:, 2]; ok = zz > .2
        zs = np.where(ok, zz, 1.)
        ui = np.round(FXh * Pw[:, 0] / zs + CXh).astype(np.int64)
        vi = np.round(FYh * Pw[:, 1] / zs + CYh).astype(np.int64)
        inb = ok & (ui >= 0) & (ui < len(us)) & (vi >= 0) & (vi < len(vs))
        if int(inb.sum()) < 100:
            return 0.
        dz = np.abs(dp[vi[inb], ui[inb]] - zz[inb])
        return float((dz < .05).mean())

    def legacy_odom(rgb_a, dep_a, rgb_b, dep_b):
        """Legacy Open3D Hybrid RGB-D odometry at 160x100 (uses colour, ~55 ms) - fallback only."""
        def mk(a, d):
            g = cv2.cvtColor(cv2.resize(a, (W // 4, H // 4)), cv2.COLOR_RGB2GRAY)
            dd = cv2.resize(d, (W // 4, H // 4))
            return o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(g)), o3d.geometry.Image(np.ascontiguousarray(dd)),
                depth_scale=1000., depth_trunc=4.5, convert_rgb_to_intensity=True)
        try:
            ok, T, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
                mk(rgb_a, dep_a), mk(rgb_b, dep_b), Kc4, np.eye(4),
                o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(), leg_opt)
            return T if ok and np.isfinite(T).all() else None
        except RuntimeError:
            return None

    fb_count = [0]
    try:
        accum_use = [bool(a.backend == 'cuda' and not os.environ.get('LS_CPU_MC') and _accum_colour is not None)]
    except NameError:
        accum_use = [False]
    odo_bad_run = [0]          # consecutive frames where PointToPlane was rejected
    odo_last_fb = [-100]       # frame index of the last legacy fallback attempt
    fb_wait = int(os.environ.get('LS_FB_WAIT', '2'))    # bad frames before trying legacy
    fb_cool = int(os.environ.get('LS_FB_COOL', '4'))    # min frames between legacy attempts
    T_wc = np.eye(4)
    prev = None
    prev_depth_h = None
    prev_rgb = None
    prev_depth = None
    frames = 0
    lost = 0
    skipped = 0
    stream = None
    if os.getenv('LS_STREAM'):
        from stream_room import Stream
        stream = Stream(a.out, [float(fx),float(fy),float(cx),float(cy),int(W),int(H)], atomic_write)
    t_start = time.time()
    last_print = 0.
    tim = dict(track=[], fuse=[], mesh=[], tex=[])
    odo_init = np.eye(4)
    kfs = []                       # keyframes kept in this process for (re-)fusion
    pending_kf = []
    force_publish = False

    def refusion():
        """Reset the TSDF and re-integrate every keyframe with its (pose-graph corrected) pose."""
        tsdf.zero_(); weight.zero_(); col_sum.zero_(); col_w.zero_()
        for kf in kfs:
            d_m = torch.from_numpy(np.ascontiguousarray(kf['depth'])).to(dev).float() / 1000.0   # (200,320)
            T_w2c = torch.from_numpy(np.linalg.inv(kf['pose']).astype(np.float32)).to(dev)
            mods['rt3d_tsdf'].integrate(d_m, [fx / 2, fy / 2, cx / 2, cy / 2], T_w2c, tsdf, weight,
                                        [nx, ny, nz], [ox, oy, oz], voxel, a.trunc, 4.0, dirty)
            val = (d_m > .2) & (d_m < 4.5)
            if bool(val.any()):
                Pc = torch.stack([Xg_t[val] * d_m[val], Yg_t[val] * d_m[val], d_m[val]], 1)
                Rg = torch.from_numpy(kf['pose'][:3, :3].astype(np.float32)).to(dev)
                tg = torch.from_numpy(kf['pose'][:3, 3].astype(np.float32)).to(dev)
                Pw = Pc @ Rg.T + tg
                ix = torch.floor((Pw[:, 0] - ox) / voxel).long()
                iy = torch.floor((Pw[:, 1] - oy) / voxel).long()
                iz = torch.floor((Pw[:, 2] - oz) / voxel).long()
                inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                if bool(inb.any()):
                    flat = ix[inb] + iy[inb] * nx + iz[inb] * nx * ny
                    rgbt = torch.from_numpy(np.ascontiguousarray(kf['rgb'])).to(dev)[val][inb].float() / 255.0
                    col_sum.index_add_(0, flat, rgbt)
                    col_w.index_add_(0, flat, torch.ones(len(flat), device=dev))
        torch.cuda.synchronize()

    while time.time() - t_start < a.seconds:
        _tc0 = time.perf_counter()
        if replay is not None:
            if replay['i'] >= replay['n']:
                replay['loops'] += 1
                if replay['loops'] >= replay['loops_max']:
                    break
                replay['i'] = 0
            _ri = replay['i']
            rgb = np.asarray(replay['rgb'][_ri])
            depth = np.asarray(replay['depth'][_ri]).astype(np.uint16)
            replay['T_rep'] = np.asarray(replay['poses'][_ri], float).copy()
            replay['i'] = _ri + 1
            _sleep_s = float(os.environ.get('LS_REPLAY_SLEEP', '0.06'))
            if _sleep_s > 0:
                time.sleep(max(0.,t_start+(frames+1)*_sleep_s-time.time()))
            if replay['gt']:
                T_wc = replay['T_rep'].copy()
        else:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            rgb = np.asarray(pkt['color_rgb'])
            depth = np.asarray(pkt['depth']).astype(np.uint16)
            if rgb.shape[:2] != (H, W):
                rgb = np.ascontiguousarray(cv2.resize(rgb, (W, H)))
            if depth.shape != (H,W):
                depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
        arrival_ms = time.time()*1000
        tim.setdefault('cam', []).append((time.perf_counter() - _tc0) * 1000)
        # robustness guard: near-dark frames / almost no valid depth would only inject noise into the
        # TSDF (seen: a dark period grew 250k noise triangles).  Skip them instead of fusing garbage.
        if not os.environ.get('LS_NOGUARD') and replay is None:
            _bright = float(rgb.mean())
            _vfrac = float(((depth > 200) & (depth < 4500)).mean())
            if _bright < 8.0 or _vfrac < 0.03:
                skipped += 1
                if skipped % 40 == 1:
                    print('SKIP dark/invalid frame: bright=%.1f valid_depth=%.3f (skipped %d)' % (
                        _bright, _vfrac, skipped), flush=True)
                continue
        now = time.perf_counter()
        _t_frame = now                       # frame arrival time (for end-to-end publish latency)
        cur = rgbd_for_odom(rgb, depth)
        depth_h = depth[::2, ::2].astype(np.float32) * .001
        good = True
        if prev is not None and not (replay is not None and replay['gt']):
            T_cand = None; agree = 0.; fit = 0.
            try:
                res = o3d.t.pipelines.odometry.rgbd_odometry_multi_scale(
                    cur, prev, Kt, o3d.core.Tensor(odo_init.astype(np.float64)), 1000.0, a.depth_trunc,
                    odo_crit, method=odo_method)
                T_rel = res.transformation.numpy(); fit = float(res.fitness)
                if fit > 0.05 and np.isfinite(T_rel).all():
                    ang = float(np.degrees(np.arccos(np.clip((np.trace(T_rel[:3, :3]) - 1) / 2, -1, 1))))
                    tr = float(np.linalg.norm(T_rel[:3, 3]))
                    if ang < 25. and tr < 0.4:      # a 30 fps frame never moves that much: reject spikes
                        T_cand = T_rel
                        agree = depth_agree(depth_h, prev_depth_h, T_cand)
            except RuntimeError:
                T_cand = None
            used_fb = '-'
            c_fit, c_agree = fit, agree
            # NOTE: tensor PointToPlane fitness is only ~0.07 in low-texture views even when the
            # solution is right (depth agreement 0.90-0.93) -> gate on depth agreement only.
            if T_cand is None or agree < 0.45:
                # suspicious -> state machine: legacy Hybrid RGB-D (colour resolves the planar
                # aperture problem) costs ~55 ms, so it is throttled: only after `fb_wait`
                # consecutive bad frames and at most once per `fb_cool` frames.
                odo_bad_run[0] += 1
                if odo_bad_run[0] >= fb_wait and (frames - odo_last_fb[0]) >= fb_cool:
                    odo_last_fb[0] = frames
                    tl = legacy_odom(rgb, depth, prev_rgb, prev_depth)
                    used_fb = 'L'
                    if tl is not None:
                        a_l = depth_agree(depth_h, prev_depth_h, tl)
                        ang_l = float(np.degrees(np.arccos(np.clip((np.trace(tl[:3, :3]) - 1) / 2, -1, 1))))
                        tr_l = float(np.linalg.norm(tl[:3, 3]))
                        if ang_l < 25. and tr_l < 0.4 and (T_cand is None or a_l > agree + 0.02):
                            T_cand = tl; agree = a_l
                            fb_count[0] += 1
                            tim.setdefault('fb', []).append(1.)
            else:
                odo_bad_run[0] = 0
            if T_cand is not None and agree >= 0.30:
                T_wc = T_wc @ T_cand
                odo_init = T_cand.copy()
            else:
                good = False; lost += 1; odo_init = np.eye(4)
            if frames % 25 == 0 or used_fb == 'L':
                print('ODO f=%d pt_fit=%.3f pt_agree=%.3f | fit=%.3f agree=%.3f fb=%s badrun=%d good=%d' % (frames, c_fit, c_agree, fit, agree, used_fb, odo_bad_run[0], int(good)), flush=True)
        if replay is not None and replay['gt']:
            T_wc = replay['T_rep'].copy(); good = True     # dataset ground-truth camera pose
        prev = cur
        prev_depth_h = depth_h
        prev_rgb = rgb.copy()
        prev_depth = depth.copy()
        tim['track'].append((time.perf_counter() - now) * 1000)
        tf = time.perf_counter()
        if a.backend == 'cuda':
            d_m = torch.from_numpy(np.ascontiguousarray(depth)).to(dev).float() / 1000.0
            if good:
                T_w2c = torch.from_numpy(np.linalg.inv(T_wc).astype(np.float32)).to(dev)
                mods['rt3d_tsdf'].integrate(d_m, [fx, fy, cx, cy], T_w2c, tsdf, weight,
                                            [nx, ny, nz], [ox, oy, oz], voxel, a.trunc, 4.0, dirty)
                # ---- voxel colour accumulation (P0-e fused numba.cuda kernel; torch fallback) ----
                if accum_use[0]:
                    try:
                        _accum_colour(d_m, rgb, T_wc)
                    except Exception as _e:
                        accum_use[0] = False
                        print('accum kernel failed -> torch fallback:', repr(_e), flush=True)
                if not accum_use[0]:
                    zs = d_m[::2, ::2]
                    val = (zs > .2) & (zs < 4.5)
                    if bool(val.any()):
                        Pc = torch.stack([Xg_t[val] * zs[val], Yg_t[val] * zs[val], zs[val]], 1)
                        Rg = torch.from_numpy(T_wc[:3, :3].astype(np.float32)).to(dev)
                        tg = torch.from_numpy(T_wc[:3, 3].astype(np.float32)).to(dev)
                        Pw = Pc @ Rg.T + tg
                        ix = torch.floor((Pw[:, 0] - ox) / voxel).long()
                        iy = torch.floor((Pw[:, 1] - oy) / voxel).long()
                        iz = torch.floor((Pw[:, 2] - oz) / voxel).long()
                        inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                        if bool(inb.any()):
                            flat = ix[inb] + iy[inb] * nx + iz[inb] * nx * ny
                            rgbs = torch.from_numpy(rgb).to(dev)[::2, ::2][val][inb].float() / 255.0
                            col_sum.index_add_(0, flat, rgbs)
                            col_w.index_add_(0, flat, torch.ones(len(flat), device=dev))
                # ---- plane texture update every 3rd frame (CPU, full point set) -------
                if frames % 2 == 1 and not os.environ.get('LS_NOTEX'):   # 2x sample rate -> faster texel coverage (valid was 0.25-0.57)
                    tx0 = time.perf_counter()
                    zc = depth[vs][:, us].astype(np.float32) * .001
                    vc = (zc > .2) & (zc < 4.5)
                    if bool(vc.any()):
                        uu = np.broadcast_to(us[None, :], zc.shape)[vc]
                        vv = np.broadcast_to(vs[:, None], zc.shape)[vc]
                        zs2 = zc[vc]
                        Pc2 = np.stack([Xg[vc] * zs2, Yg[vc] * zs2, zs2], 1)
                        Pw2 = (Pc2 @ T_wc[:3, :3].T + T_wc[:3, 3]).astype(np.float32)
                        try:
                            # full half-res point set (was [::2] subsampled) -> 2x texel density for the plane atlases
                            q_tex.put_nowait((Pw2, rgb[vv, uu].copy(),
                                              T_wc[:3, 3].astype(np.float32)))
                        except Exception:      # worker busy -> drop this update
                            pass
                    tim['tex'].append((time.perf_counter() - tx0) * 1000)
        else:
            if good:
                im = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(np.ascontiguousarray(rgb)), o3d.geometry.Image(depth),
                    depth_scale=1000., depth_trunc=a.depth_trunc, convert_rgb_to_intensity=False)
                vol.integrate(im, Kfull, np.linalg.inv(T_wc))
        tim['fuse'].append((time.perf_counter() - tf) * 1000)
        frames += 1
        # ---- loop-closure result first, so the next keyframe uses the corrected frame ---
        try:
            msg = q_ret.get_nowait()
        except Exception:
            msg = None
        if msg is not None and msg[0] == 'reset' and a.backend == 'cuda' and replay is None:
            # worker hit the drift blow-up threshold -> SLIDING-WINDOW RE-SEED: keep only the last
            # `keep_n` keyframes (the ones the worker kept in its pose graph), clear TSDF and
            # re-integrate those with their (graph-corrected) poses.  Recent coverage is preserved.
            _keepW = int(os.environ.get('LS_RESET_KFS', '140'))   # NOT 'W' (W is the image width 640 here)
            keep_n = int(msg[3]) if len(msg) > 3 else 0
            keep_n = max(0, min(keep_n, len(kfs)))
            if _keepW > 0:
                keep_n = min(keep_n, _keepW)
            if keep_n > 0:
                kfs[:] = kfs[len(kfs) - keep_n:]
            else:
                kfs.clear()
            refusion()                      # zeroes tsdf/colour then integrates the retained kfs
            pending_kf.clear()
            T_wc = kfs[-1]['pose'].copy() if kfs else np.eye(4)
            odo_init = np.eye(4)
            prev = None; prev_depth_h = None; prev_rgb = None; prev_depth = None
            lost = 0
            force_publish = True
            print('AUTO-RESET: sliding-window re-seed: kept %d kfs (worker kept %s of %s) T_wc from last kf' % (
                len(kfs), msg[3] if len(msg) > 3 else '?', msg[4] if len(msg) > 4 else '?'), flush=True)
        if msg is not None and msg[0] == 'poses' and a.backend == 'cuda' and replay is None:
            newposes = msg[1]; info = msg[2]
            K = len(newposes)
            if K and len(kfs) >= K:
                C = newposes[K - 1] @ np.linalg.inv(kfs[K - 1]['pose'])
                T_wc = C @ T_wc
                odo_init = np.eye(4)
                for k in range(K):
                    kfs[k]['pose'] = newposes[k]
                tt = time.perf_counter()
                refusion()
                print('RE-FUSE loop %s: %d kfs in %.0f ms' % (info.get('loop'), K,
                                                              (time.perf_counter() - tt) * 1000), flush=True)
                force_publish = True
        # ---- keyframe capture ------------------------------------------------------------
        if frames % 20 == 0 and len(kfs) < 1200:
            kf_idx = len(kfs)
            kdelta = (np.linalg.inv(kfs[kf_idx - 1]['pose']) @ T_wc) if kf_idx > 0 else T_wc.copy()
            rgb_s = cv2.resize(rgb, (320, 200), interpolation=cv2.INTER_AREA)
            dep_s = cv2.resize(depth, (320, 200), interpolation=cv2.INTER_NEAREST)
            kfs.append(dict(rgb=rgb_s, depth=dep_s, pose=T_wc.copy()))   # half-res: 0.32 MB / kf
            pending_kf.append((kf_idx, rgb_s, dep_s, T_wc.copy(), kdelta))
        while pending_kf:                # flush to the worker without ever dropping a keyframe
            try:
                q_kf.put_nowait(pending_kf[0])
                pending_kf.pop(0)
            except Exception:
                break
        final_replay = (replay is not None and replay['i'] == replay['n']
                        and replay['loops'] + 1 == replay['loops_max'])
        if stream:
            stream.push(rgb,depth,T_wc,frames,arrival_ms,replay is not None,good,
                        msg is not None and msg[0]=='reset' and replay is None)
        if frames % 2 == 0 or final_replay:
            _tj = time.perf_counter()
            okj, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if okj:
                atomic_write(a.out / 'color.jpg', buf.tobytes())
            tim.setdefault('jpg', []).append((time.perf_counter() - _tj) * 1000)
        # ---- publish: hand the occupied TSDF sub-volume to the worker (skimage marching cubes) --
        do_pub = (frames % a.mesh_every == 0) or force_publish or final_replay
        if do_pub and not os.environ.get('LS_NOMESH'):
            force_publish = False
            tm = time.perf_counter()
            snap = dict(frames=frames, replay=replay is not None, final_replay=final_replay, lost=lost, fallbacks=int(fb_count[0]), voxel=a.voxel, backend=a.backend,
                        t_elapsed=round(time.time() - t_start, 1),
                        fps=round(frames / max(1e-6, time.time() - t_start), 1),
                        cam=T_wc[:3, 3].round(3).tolist(),
                        pose=[[round(float(x), 5) for x in row] for row in T_wc],
                        intr=[float(fx), float(fy), float(cx), float(cy), int(W), int(H)],
                        timings={k: round(float(np.median(v[-30:])), 1) for k, v in tim.items() if v})
            item = None
            if a.backend == 'cuda':
                blk = weight.view(nx, ny, nz).view(bxb, bs, byb, bs, bzb, bs).amax(dim=(1, 3, 5)) > 0
                nb = torch.nonzero(blk)
                if int(nb.numel()) == 0:
                    continue
                bmin = nb.min(0).values; bmax = nb.max(0).values + 1
                x0 = int(bmin[0]) * bs; y0 = int(bmin[1]) * bs; z0 = int(bmin[2]) * bs
                x1 = min(nx, int(bmax[0]) * bs); y1 = min(ny, int(bmax[1]) * bs); z1 = min(nz, int(bmax[2]) * bs)
                if a.backend == 'cuda' and not os.environ.get('LS_CPU_MC'):
                    # GPU MC + GPU trilinear colour -> only V/F/C (~2 MB) crosses to the worker
                    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
                    tsdf_sub = tsdf.view(nx, ny, nz)[x0:x1, y0:y1, z0:z1].contiguous()
                    w_sub = weight.view(nx, ny, nz)[x0:x1, y0:y1, z0:z1].contiguous()
                    tmc = time.perf_counter()
                    nv, nt = gmc.run(tsdf_sub.view(-1), w_sub.view(-1), sx, sy, sz)
                    tim.setdefault('mc', []).append((time.perf_counter() - tmc) * 1000)
                    if nv > 0 and nt > 0 and nv < gmc.max_verts and nt < gmc.max_tris:
                        cs_sub = col_sum.view(nx, ny, nz, 3)[x0:x1, y0:y1, z0:z1].contiguous()
                        cw_sub = col_w.view(nx, ny, nz)[x0:x1, y0:y1, z0:z1].contiguous()
                        tcol = time.perf_counter()
                        cc = gmc.color(cs_sub.view(-1), cw_sub.view(-1), sx, sy, sz, nv)
                        tim.setdefault('col', []).append((time.perf_counter() - tcol) * 1000)
                        off = torch.tensor([ox + x0 * voxel, oy + y0 * voxel, oz + z0 * voxel],
                                           dtype=torch.float32, device=dev)
                        Vg = (gmc.verts[:nv].float() * float(voxel) + off).contiguous()
                        Fg = gmc.faces.view(-1)[:nt * 3].reshape(nt, 3).to(torch.int32)
                        Cg = (cc.clamp(0.0, 1.0) * 255.0).to(torch.uint8).contiguous()
                        item = ('mesh', Vg.cpu().numpy(), Fg.cpu().numpy(), Cg.cpu().numpy(),
                                snap, rgb, depth, T_wc)
                if item is None:
                    tsdf_s = tsdf.view(nx, ny, nz)[x0:x1, y0:y1, z0:z1].contiguous().cpu().numpy()
                    w_s = weight.view(nx, ny, nz)[x0:x1, y0:y1, z0:z1].contiguous().cpu().numpy()
                    cs_s = col_sum.view(nx, ny, nz, 3)[x0:x1, y0:y1, z0:z1].contiguous().cpu().numpy()
                    cw_s = col_w.view(nx, ny, nz)[x0:x1, y0:y1, z0:z1].contiguous().cpu().numpy()
                    item = ('vol', x0, y0, z0, tsdf_s, w_s, cs_s, cw_s, snap, rgb, depth, T_wc)
            else:
                mesh = vol.extract_triangle_mesh()
                V = np.asarray(mesh.vertices, np.float32)
                F = np.asarray(mesh.triangles, np.uint32)
                Cn = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.zeros((len(V), 3))
                C = np.clip(Cn * 255., 0, 255).astype(np.uint8)
                item = ('mesh', V, F, C, snap, rgb, depth, T_wc)
            tim['mesh'].append((time.perf_counter() - tm) * 1000)
            # real-time latency: frame arrival -> snapshot handed to the publish worker (includes tracking/fusion/mesh)
            tim.setdefault('lat', []).append((time.perf_counter() - _t_frame) * 1000)
            if item is not None and not os.environ.get('LS_NOWORK'):
                _tp = time.perf_counter()
                if final_replay:
                    q_pub.put(item, timeout=20)
                else:
                    try:
                        q_pub.put_nowait(item)
                    except queue.Full:
                        pass
                tim.setdefault('put', []).append((time.perf_counter() - _tp) * 1000)
        tim.setdefault('loop', []).append((time.perf_counter() - _tc0) * 1000 + tim.get('_s', [0])[-1] if False else (time.perf_counter() - _tc0) * 1000)
        if time.time() - last_print > 2.0:
            last_print = time.time()
            print('f=%d fps=%.1f | %s' % (frames, frames / max(1e-6, time.time() - t_start),
                                          ' '.join('%s=%.1f ms' % (k, float(np.median(v[-30:])))
                                                   for k, v in tim.items() if v)), flush=True)
    if stream:
        stream.close()
    try:
        q_pub.put(None, timeout=20 if replay else 1.0)
    except Exception:                  # queue full -> the worker is still busy with the last item
        pass
    try:
        proc.join(20 if replay else 2.0)
    except Exception:
        pass
    if proc.is_alive():
        proc.terminate()
        proc.join(1.0)
    for _q in (q_pub, q_tex, q_kf, q_ret):
        try:
            _q.cancel_join_thread()
            _q.close()
        except Exception:
            pass
    time.sleep(0.2)
    if sc is not None:
        sc.close()
    print('done frames', frames, 'lost', lost, 'elapsed %.1fs' % (time.time() - t_start))


if __name__ == '__main__':
    main()
