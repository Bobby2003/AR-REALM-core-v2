"""Online parametric room shell for the live RGB-D scan.

Pure, online, no pre-scan: takes the planes that the worker has already detected
(``classify_mesh`` dicts or the compact ``[nx,ny,nz,d,kind]`` rows stored in
``live/meta.json``) plus their photo textures (``meta['texplanes']``) and the
current room extent (mesh bbox), and extends every usable plane into a rectangle
covering the whole observed room box.  When no ceiling plane exists but >= 2
walls do and the bbox is plausible, a synthetic ceiling is added at the top of the
bbox so the room shell can be closed even while the camera has never looked up.

World convention (same as live_scan.py / live_viewer.html):
    +X right, +Y DOWN (floor has the LARGER y, ceiling the SMALLER y), +Z forward.
    A plane is  n . p + d = 0  with |n| = 1.

Public API
----------
build_shell(planes, texplanes, bbox, *, min_wall_extent=0.6,
            allow_synthetic_ceiling=True, ...) -> dict
    Pure function (no I/O).  Returns {'quads': [...], 'bbox': [...], 'time': ...,
    'skipped': [...], 'stats': {...}, ...}.  All floats are rounded to 4 decimals
    and the result is json.dumps-able (no NaN / Inf).

write_shell(out_dir, shell) -> None
    Atomically writes out_dir/shell.json (tmp file + os.replace, Windows retry).

shell_from_state(planes, texplanes, V_or_bbox, *, trim=0.01, bbox_pad=0.03, **kw)
    Convenience wrapper: derives the room bbox from vertices (1%-99% quantile
    per axis to ignore stray vertices), pads it by bbox_pad (so a RANSAC plane
    sitting a few mm outside the trimmed vertex hull is still recovered) and
    calls build_shell.

vertex_bbox(V, trim=0.01) -> np.ndarray(6,) | None
    [xmin, ymin, zmin, xmax, ymax, zmax] of the (trimmed) vertices.

Quad / UV convention
--------------------
* ``corners``: 4 world points, counter-clockwise seen from the inward-facing
  normal ``n`` (right-hand rule: (c1-c0) x (c2-c0) points along ``n``).  ``n`` is
  oriented toward the room (the bbox centre) and ``d`` refers to that ``n``.
* ``uv``:  u = (p.e1_t - lo[0]) / (hi[0] - lo[0]),
           v = (p.e2_t - lo[1]) / (hi[1] - lo[1])
  with the matched texplane's own e1_t / e2_t / lo / hi (row 0 of tex_*.png is
  v = lo[1], exactly like PlaneTexturer wrote it).  May leave [0, 1]; the
  viewer is expected to clamp-to-edge.  ``extended`` is True when any corner
  is outside [0, 1].
* ``uv_three``: the same UV pre-flipped for three.js: (u, 1 - v) for a texture
  with the default flipY = true (this is what live_viewer.buildTexGeometry
  does).  Alternatively use ``uv`` directly with texture.flipY = false.
* ``extended`` only refers to texture extension; untextured quads have
  tex=None, color=[r,g,b] (palette by kind, see DEFAULT_COLORS) and a canonical
  [0,1] UV rectangle.

Robustness rules
----------------
* planes may be dicts (n, d, kind, pid/id, count, e1/e2/cen optional) or compact
  sequences [nx, ny, nz, d, kind] (what live/meta.json contains).  kind may be
  missing / 0 / wrong.
* Only axis-aligned planes are extended: dominant |n_i| >= axis_tol (0.9);
  oblique planes are skipped with reason 'oblique'.
* kind is resolved from geometry: vertical dominant axis -> wall (1); horizontal
  -> floor (2) if the plane lies in the lower half of the bbox (larger y), else
  ceiling (3).  A supplied kind 1/2/3 that agrees is kept ('given'); a supplied
  kind that clearly contradicts geometry is corrected ('corrected'); a missing /
  0 / invalid kind is inferred ('inferred').
* Coplanar duplicates are dropped ('duplicate').
* Texture matching: one-to-one greedy assignment.  A plane's pid == texplane id
  is preferred; otherwise |n . (e1_t x e2_t)| >= match_tol.  If a texplane also
  carries optional 'd' (or 'cen') a plane-distance check |dd| <= match_dist is
  applied.  Texplanes without a matching current plane are ignored (their plane
  offset along n is not part of the texplane schema).
* Every problem / drop is recorded in ``skipped`` as
  {'scope': 'plane'|'texplane'|'synthetic_ceiling', 'index': ..., 'reason': ...}.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np

__all__ = ['build_shell', 'write_shell', 'shell_from_state', 'vertex_bbox', 'SHELL_VERSION']

SHELL_VERSION = 1
WALL, FLOOR, CEILING = 1, 2, 3
KIND_NAMES = {WALL: 'wall', FLOOR: 'floor', CEILING: 'ceiling'}

# Neutral palette used for quads without a matched photo texture (sRGB 0..1).
# The synthetic ceiling uses ceiling_color ([0.82, 0.82, 0.80] by default).
DEFAULT_COLORS = {
    WALL: (0.86, 0.86, 0.84),
    FLOOR: (0.56, 0.52, 0.47),
    CEILING: (0.82, 0.82, 0.80),
}

UV_CONVENTION = ('uv = ((p.e1_t - lo[0])/(hi[0]-lo[0]), (p.e2_t - lo[1])/(hi[1]-lo[1])); '
                 'uv_three = (u, 1-v) for three.js flipY=true; wrap = clamp-to-edge; '
                 'corners CCW seen from inward normal n; +Y is down')


# --------------------------------------------------------------------------- helpers
def _r(x):
    """float -> python float rounded to 4 decimals (also normalises -0.0)."""
    v = round(float(x), 4)
    if v == 0.0:
        v = 0.0
    return v


def _vec(a):
    return [_r(x) for x in a]


def _color(c, fallback):
    try:
        a = [float(x) for x in c][:3]
        if len(a) != 3 or not all(np.isfinite(a)):
            raise ValueError
        return tuple(min(1.0, max(0.0, x)) for x in a)
    except Exception:
        return tuple(float(x) for x in fallback)


def _as_id(x):
    """int / str id or None (numpy scalars converted to plain python)."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if np.isfinite(x) and float(x).is_integer():
            return int(x)
        return None
    if isinstance(x, str):
        return x
    return None


def _kind_of(x):
    """Supplied kind -> 1/2/3 or None (missing / 0 / other / invalid -> None)."""
    if x is None or isinstance(x, (bool, np.bool_)):
        return None
    try:
        fv = float(x)
        iv = int(round(fv))
        if not np.isfinite(fv) or abs(fv - iv) > 1e-6:
            return None
    except Exception:
        return None
    return iv if iv in (WALL, FLOOR, CEILING) else None


def _parse_bbox(bbox):
    """-> (lo(3,), hi(3,), reason).  reason is None on success."""
    if bbox is None:
        return None, None, 'bad_bbox'
    try:
        a = np.asarray(bbox, dtype=float)
    except Exception:
        return None, None, 'bad_bbox'
    if a.shape == (2, 3):
        lo = a[0].astype(float).copy()
        hi = a[1].astype(float).copy()
    elif a.ndim == 2 and a.size == 6:
        lo = a.reshape(6)[:3].astype(float).copy()
        hi = a.reshape(6)[3:].astype(float).copy()
    elif a.ndim == 1 and a.size == 6:
        lo = a[:3].astype(float).copy()
        hi = a[3:].astype(float).copy()
    else:
        return None, None, 'bad_bbox'
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return None, None, 'bad_bbox'
    lo2 = np.minimum(lo, hi)
    hi2 = np.maximum(lo, hi)
    if np.any(hi2 - lo2 <= 1e-6):
        return None, None, 'degenerate_bbox'
    return lo2, hi2, None


def vertex_bbox(V, trim=0.01):
    """[xmin, ymin, zmin, xmax, ymax, zmax] of vertices V (N,3), per-axis trimmed.

    trim=0.01 uses the 1% / 99% quantile on every axis so a few stray vertices do
    not blow the bbox up.  Returns a float64 array of shape (6,) or None when V
    has no finite vertices.
    """
    if V is None:
        return None
    try:
        a = np.asarray(V, dtype=float)
    except Exception:
        return None
    if a.ndim != 2 or a.shape[1] != 3 or len(a) == 0:
        return None
    a = a[np.all(np.isfinite(a), axis=1)]
    if len(a) == 0:
        return None
    try:
        t = float(trim)
    except Exception:
        t = 0.0
    if not np.isfinite(t) or t <= 0.0:
        lo = a.min(0)
        hi = a.max(0)
    else:
        t = min(t, 0.49)
        q = np.percentile(a, [100.0 * t, 100.0 * (1.0 - t)], axis=0)
        lo, hi = q[0], q[1]
    return np.concatenate([lo, hi]).astype(float)


def state_bbox(V_or_bbox, trim=0.01):
    """Normalise a vertex array / bbox into a 6-vector [xmin,ymin,zmin,xmax,ymax,zmax] or None."""
    if V_or_bbox is None:
        return None
    try:
        a = np.asarray(V_or_bbox, dtype=float)
    except Exception:
        return None
    if a.ndim == 1 and a.size == 6:
        return a.astype(float).copy()
    if a.shape == (2, 3):
        lo = np.minimum(a[0], a[1])
        hi = np.maximum(a[0], a[1])
        return np.concatenate([lo, hi]).astype(float)
    if a.ndim == 2 and a.shape[1] == 3:
        return vertex_bbox(a, trim=trim)
    return None


# --------------------------------------------------------------------------- plane parsing
def _parse_plane(p):
    """Normalise one plane entry.  Raises ValueError(reason)."""
    raw_kind = None
    pid = None
    count = 0.0
    e1 = e2 = None
    if isinstance(p, Mapping):
        if p.get('n') is not None:
            try:
                n = np.asarray(p['n'], dtype=float).reshape(-1)
            except Exception:
                raise ValueError('bad_normal')
            if n.shape != (3,):
                raise ValueError('bad_normal')
        else:
            a = p.get('e1')
            b = p.get('e2')
            if a is None or b is None:
                raise ValueError('bad_normal')
            try:
                n = np.cross(np.asarray(a, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1))
            except Exception:
                raise ValueError('bad_normal')
            if n.shape != (3,):
                raise ValueError('bad_normal')
        if not np.all(np.isfinite(n)):
            raise ValueError('nonfinite')
        nrm = float(np.linalg.norm(n))
        if not np.isfinite(nrm) or nrm < 1e-8:
            raise ValueError('bad_normal')
        n = n / nrm
        raw_d = p.get('d')
        if raw_d is not None:
            try:
                d = float(raw_d) / nrm
            except Exception:
                raise ValueError('missing_d')
        elif p.get('cen') is not None:
            try:
                cen = np.asarray(p['cen'], dtype=float).reshape(-1)
            except Exception:
                raise ValueError('nonfinite')
            if cen.shape != (3,) or not np.all(np.isfinite(cen)):
                raise ValueError('nonfinite')
            d = -float(n @ cen)
        else:
            raise ValueError('missing_d')
        if not np.isfinite(d):
            raise ValueError('nonfinite')
        raw_kind = p.get('kind')
        pid = _as_id(p.get('pid'))
        if pid is None:
            pid = _as_id(p.get('id'))
        try:
            c = p.get('count')
            count = float(c) if c is not None and np.isfinite(float(c)) else 0.0
        except Exception:
            count = 0.0
        try:
            if p.get('e1') is not None:
                e1 = np.asarray(p['e1'], dtype=float).reshape(-1)
                if e1.shape != (3,) or not np.all(np.isfinite(e1)):
                    e1 = None
            if p.get('e2') is not None:
                e2 = np.asarray(p['e2'], dtype=float).reshape(-1)
                if e2.shape != (3,) or not np.all(np.isfinite(e2)):
                    e2 = None
        except Exception:
            e1 = e2 = None
    else:
        try:
            arr = np.asarray(p, dtype=float).reshape(-1)
        except Exception:
            raise ValueError('bad_plane')
        if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
            raise ValueError('nonfinite' if arr.size >= 4 else 'bad_plane')
        n = arr[:3].astype(float).copy()
        nrm = float(np.linalg.norm(n))
        if not np.isfinite(nrm) or nrm < 1e-8:
            raise ValueError('bad_normal')
        n = n / nrm
        d = float(arr[3]) / nrm
        if arr.size >= 5 and np.isfinite(arr[4]):
            raw_kind = float(arr[4])
    kind_valid = _kind_of(raw_kind)
    return dict(n=n, d=float(d), kind_raw=raw_kind, kind_valid=kind_valid, pid=pid,
                count=count, e1=e1, e2=e2)


def _parse_texplanes(texplanes, min_tex_valid, skipped):
    """Normalise texplanes; invalid entries are recorded in skipped with scope 'texplane'."""
    out = []
    if not texplanes:
        return out
    for j, t in enumerate(texplanes):
        reason = None
        try:
            if not isinstance(t, Mapping):
                raise ValueError('bad_texplane')
            file = t.get('file')
            if not isinstance(file, str) or not file.strip():
                raise ValueError('no_file')
            if t.get('e1') is None or t.get('e2') is None:
                raise ValueError('bad_basis')
            try:
                e1 = np.asarray(t['e1'], dtype=float).reshape(-1)
                e2 = np.asarray(t['e2'], dtype=float).reshape(-1)
            except Exception:
                raise ValueError('bad_basis')
            if e1.shape != (3,) or e2.shape != (3,) or not (np.all(np.isfinite(e1)) and np.all(np.isfinite(e2))):
                raise ValueError('bad_basis')
            n1 = float(np.linalg.norm(e1))
            n2 = float(np.linalg.norm(e2))
            if n1 < 1e-8 or n2 < 1e-8:
                raise ValueError('bad_basis')
            nt = np.cross(e1, e2)
            ntn = float(np.linalg.norm(nt))
            if not np.isfinite(ntn) or ntn < 1e-6 * max(1.0, n1 * n2) or ntn < 1e-10:
                raise ValueError('bad_basis')
            nt = nt / ntn
            if t.get('lo') is None or t.get('hi') is None:
                raise ValueError('bad_bounds')
            try:
                lo = np.asarray(t['lo'], dtype=float).reshape(-1)
                hi = np.asarray(t['hi'], dtype=float).reshape(-1)
            except Exception:
                raise ValueError('bad_bounds')
            if lo.shape != (2,) or hi.shape != (2,) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                raise ValueError('bad_bounds')
            lo2 = np.minimum(lo, hi).astype(float)
            hi2 = np.maximum(lo, hi).astype(float)
            if np.any(hi2 - lo2 < 1e-9):
                raise ValueError('bad_bounds')
            valid = t.get('valid')
            if valid is not None:
                try:
                    valid = float(valid)
                except Exception:
                    valid = None
                if valid is not None and not np.isfinite(valid):
                    valid = None
                if valid is not None and valid < min_tex_valid:
                    raise ValueError('low_valid')
            d_t = t.get('d')
            if d_t is not None:
                try:
                    d_t = float(d_t)
                    if not np.isfinite(d_t):
                        d_t = None
                except Exception:
                    d_t = None
            cen_t = t.get('cen')
            if cen_t is not None:
                try:
                    cen_t = np.asarray(cen_t, dtype=float).reshape(-1)
                    if cen_t.shape != (3,) or not np.all(np.isfinite(cen_t)):
                        cen_t = None
                except Exception:
                    cen_t = None
            w = t.get('w')
            h = t.get('h')
            out.append(dict(
                index=j, id=_as_id(t.get('id')), file=file,
                kind=_kind_of(t.get('kind')),
                e1=e1, e2=e2, nt=nt, lo=lo2, hi=hi2,
                valid=valid,
                w=int(w) if isinstance(w, (int, np.integer)) else None,
                h=int(h) if isinstance(h, (int, np.integer)) else None,
                d=d_t, cen=cen_t,
            ))
        except ValueError as e:
            reason = str(e)
        except Exception:
            reason = 'bad_texplane'
        if reason is not None:
            skipped.append({'scope': 'texplane', 'index': j, 'reason': reason})
    return out


# --------------------------------------------------------------------------- geometry
def _basis(n):
    """In-plane axes for unit n: a1 = world axis least aligned with n projected into the plane,
    a2 = n x a1.

    a1, a2, n are orthonormal and a1 x a2 = n, so the rectangle corners
    c00, c10, c11, c01 are counter-clockwise seen from +n.
    """
    k = int(np.argmin(np.abs(n)))
    e = np.zeros(3)
    e[k] = 1.0
    a1 = e - float(e @ n) * n          # project the world axis into the plane (n . a1 == 0)
    a1 = a1 / float(np.linalg.norm(a1))
    a2 = np.cross(n, a1)               # unit, in-plane, a1 x a2 = n
    return a1, a2


def _clip_half(poly, axis, bound, keep_ge, tol=1e-9):
    """Sutherland-Hodgman clip of a 3D polygon against one axis-aligned half-space."""
    out = []
    m = len(poly)
    for i in range(m):
        A = poly[i]
        B = poly[(i + 1) % m]
        fa = (A[axis] - bound) if keep_ge else (bound - A[axis])
        fb = (B[axis] - bound) if keep_ge else (bound - B[axis])
        ina = fa >= -tol
        inb = fb >= -tol
        if ina:
            out.append(A)
        if ina != inb:
            den = fa - fb
            if abs(den) > 1e-15:
                t = fa / den
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                out.append(A + t * (B - A))
    return out


def _clip_rect(n, d, a1, a2, lo, hi):
    """Largest rectangle (in plane axes a1, a2) covering plane {n.p+d=0} intersected with box [lo,hi].

    Returns (corners(4,3) CCW from +n, extent_alpha, extent_beta) or None when the plane does not
    cut the box (or only touches it along a zero-area set).
    """
    xs = (lo[0], hi[0])
    ys = (lo[1], hi[1])
    zs = (lo[2], hi[2])
    C8 = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float)
    al = C8 @ a1
    be = C8 @ a2
    m = 1.0
    a_lo = float(al.min()) - m
    a_hi = float(al.max()) + m
    b_lo = float(be.min()) - m
    b_hi = float(be.max()) + m

    def P(alpha, beta):
        return alpha * a1 + beta * a2 - d * n

    poly = [P(a_lo, b_lo), P(a_hi, b_lo), P(a_hi, b_hi), P(a_lo, b_hi)]
    for ax in range(3):
        poly = _clip_half(poly, ax, float(lo[ax]), True)
        if len(poly) < 3:
            return None
        poly = _clip_half(poly, ax, float(hi[ax]), False)
        if len(poly) < 3:
            return None
    pts = []
    for p in poly:
        if not pts or float(np.linalg.norm(p - pts[-1])) > 1e-7:
            pts.append(p)
    if len(pts) > 1 and float(np.linalg.norm(pts[0] - pts[-1])) < 1e-7:
        pts.pop()
    if len(pts) < 3:
        return None
    P2 = np.array(pts, dtype=float)
    al = P2 @ a1
    be = P2 @ a2
    area2 = float(np.dot(al, np.roll(be, -1)) - np.dot(be, np.roll(al, -1)))
    if abs(area2) * 0.5 < 1e-10:
        return None
    aa0, aa1 = float(al.min()), float(al.max())
    bb0, bb1 = float(be.min()), float(be.max())
    if aa1 - aa0 < 1e-9 or bb1 - bb0 < 1e-9:
        return None
    corners = np.array([P(aa0, bb0), P(aa1, bb0), P(aa1, bb1), P(aa0, bb1)], dtype=float)
    return corners, aa1 - aa0, bb1 - bb0


def _resolve_kind(n, d, raw_valid, lo, hi, ambiguous_frac=0.08):
    """-> (kind, source).  n is the unit plane normal, raw_valid in {None,1,2,3}."""
    ax = int(np.argmax(np.abs(n)))
    if ax == 1:          # horizontal plane (normal along Y): +Y is down
        y0 = -d / float(n[1])
        ymid = 0.5 * (lo[1] + hi[1])
        H = float(hi[1] - lo[1])
        geom = FLOOR if y0 >= ymid else CEILING
        if raw_valid == geom:
            return geom, 'given'
        if raw_valid in (FLOOR, CEILING) and abs(y0 - ymid) <= ambiguous_frac * H:
            return raw_valid, 'given'       # borderline plane: trust the supplied kind
        if raw_valid is None:
            return geom, 'inferred'
        return geom, 'corrected'
    # vertical plane: wall
    if raw_valid == WALL:
        return WALL, 'given'
    if raw_valid is None:
        return WALL, 'inferred'
    return WALL, 'corrected'


def _canonical_uv():
    return [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def _uv_from_tex(corners, t):
    """UV per spec + extended flag (evaluated on the 4-decimal rounded uv)."""
    e1, e2 = t['e1'], t['e2']
    l0, l1 = float(t['lo'][0]), float(t['lo'][1])
    su = float(t['hi'][0]) - l0
    sv = float(t['hi'][1]) - l1
    uv = []
    for p in corners:
        u = _r((float(np.dot(p, e1)) - l0) / su)
        v = _r((float(np.dot(p, e2)) - l1) / sv)
        uv.append([u, v])
    ext = any((u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0) for u, v in uv)
    return uv, bool(ext)


# --------------------------------------------------------------------------- public API
def build_shell(planes, texplanes, bbox, *,
                min_wall_extent=0.6,
                allow_synthetic_ceiling=True,
                axis_tol=0.9,
                match_tol=0.9,
                match_dist=0.25,
                min_tex_valid=0.02,
                min_horiz_extent=0.25,
                min_walls_for_ceiling=2,
                bbox_pad=0.0,
                dedup=True,
                dedup_cos=0.995,
                dedup_dist=0.06,
                min_room_width=0.5,
                min_room_height=0.3,
                max_room_height=8.0,
                max_room_span=20.0,
                wall_color=DEFAULT_COLORS[WALL],
                floor_color=DEFAULT_COLORS[FLOOR],
                ceiling_color=DEFAULT_COLORS[CEILING],
                now=None):
    """Extend detected planes into a parametric room shell (pure function, no I/O).

    Parameters
    ----------
    planes : list of dicts (classify_mesh) or compact [nx,ny,nz,d,kind] rows.
    texplanes : list of meta['texplanes'] entries (id, kind, file, w, h, valid, e1, e2, lo, hi).
    bbox : (xmin, ymin, zmin, xmax, ymax, zmax) or [[xmin,ymin,zmin],[xmax,ymax,zmax]].
    min_wall_extent : minimum in-plane extent (m) of a wall rectangle (both axes).
    allow_synthetic_ceiling : synthesise a ceiling when no ceiling plane exists.
    axis_tol : a plane is axis-aligned if max |n_i| >= axis_tol (else 'oblique').
    match_tol : minimum |n . n_tex| to attach a texplane to a plane.
    match_dist : optional distance tolerance when a texplane carries 'd' / 'cen'.
    min_tex_valid : texplanes with valid below this are ignored ('low_valid').
    min_horiz_extent : minimum in-plane extent (m) for floor / ceiling rectangles.
    bbox_pad : expand the clipping box by this many metres on every side (default 0.0
               here; shell_from_state defaults to 0.03 because its bbox is trimmed).
    dedup : drop coplanar duplicates (same kind, |n.n'| >= dedup_cos, |offset| <= dedup_dist).
    wall_color / floor_color / ceiling_color : sRGB 0..1 palette for untextured quads.
               The synthetic ceiling uses ceiling_color.
    now : optional timestamp override (time.time() when None).

    Returns
    -------
    dict with keys: quads, bbox, time, skipped, stats, version, bbox_pad, axis_tol,
    uv_convention.  See module docstring for the quad schema.
    """
    t_start = time.time() if now is None else float(now)
    wall_col = _color(wall_color, DEFAULT_COLORS[WALL])
    floor_col = _color(floor_color, DEFAULT_COLORS[FLOOR])
    ceil_col = _color(ceiling_color, DEFAULT_COLORS[CEILING])
    palette = {WALL: wall_col, FLOOR: floor_col, CEILING: ceil_col}

    try:
        axis_tol = float(axis_tol)
        match_tol = float(match_tol)
        match_dist = float(match_dist)
        min_wall_extent = float(min_wall_extent)
        min_horiz_extent = float(min_horiz_extent)
        min_tex_valid = float(min_tex_valid)
        bbox_pad = float(bbox_pad)
    except Exception:
        pass
    if not np.isfinite(bbox_pad) or bbox_pad < 0.0:
        bbox_pad = 0.0

    skipped = []
    stats = {
        'planes_in': 0 if planes is None else len(planes),
        'planes_used': 0, 'tex_in': 0 if texplanes is None else len(texplanes),
        'tex_parsed': 0, 'tex_matched': 0, 'tex_unused': 0,
        'quads': 0, 'wall': 0, 'floor': 0, 'ceiling': 0,
        'ceiling_real': 0, 'ceiling_synthetic': 0, 'synthetic': 0,
        'textured': 0, 'extended': 0, 'untextured': 0, 'skipped': 0,
    }

    lo, hi, breason = _parse_bbox(bbox)

    def _ret(quads_out, bbox_out):
        stats['quads'] = len(quads_out)
        stats['wall'] = sum(1 for q in quads_out if q['kind'] == WALL)
        stats['floor'] = sum(1 for q in quads_out if q['kind'] == FLOOR)
        stats['ceiling'] = sum(1 for q in quads_out if q['kind'] == CEILING)
        stats['ceiling_real'] = sum(1 for q in quads_out if q['kind'] == CEILING and not q['synthetic'])
        stats['ceiling_synthetic'] = sum(1 for q in quads_out if q['kind'] == CEILING and q['synthetic'])
        stats['synthetic'] = sum(1 for q in quads_out if q['synthetic'])
        stats['textured'] = sum(1 for q in quads_out if q['tex'] is not None)
        stats['extended'] = sum(1 for q in quads_out if q['extended'])
        stats['untextured'] = sum(1 for q in quads_out if q['tex'] is None)
        stats['tex_matched'] = stats['textured']
        stats['tex_unused'] = max(0, stats['tex_parsed'] - stats['textured'])
        stats['skipped'] = len(skipped)
        return {
            'quads': quads_out,
            'bbox': bbox_out,
            'time': _r(t_start),
            'skipped': skipped,
            'stats': stats,
            'version': SHELL_VERSION,
            'bbox_pad': _r(bbox_pad),
            'axis_tol': _r(axis_tol),
            'uv_convention': UV_CONVENTION,
        }

    if lo is None:
        skipped.append({'scope': 'bbox', 'index': None, 'reason': breason or 'bad_bbox'})
        return _ret([], None)

    bbox_out = [_r(lo[0]), _r(lo[1]), _r(lo[2]), _r(hi[0]), _r(hi[1]), _r(hi[2])]
    elo = lo - bbox_pad
    ehi = hi + bbox_pad
    ctr = 0.5 * (lo + hi)

    texs = _parse_texplanes(texplanes, min_tex_valid, skipped)
    stats['tex_parsed'] = len(texs)

    # ---- 1) real planes -> oriented plane rectangle clipped to the (padded) room box
    cands = []
    planes_seq = [] if planes is None else list(planes)
    stats['planes_in'] = len(planes_seq)
    for i, p in enumerate(planes_seq):
        try:
            pr = _parse_plane(p)
        except ValueError as e:
            skipped.append({'scope': 'plane', 'index': i, 'reason': str(e)})
            continue
        except Exception:
            skipped.append({'scope': 'plane', 'index': i, 'reason': 'bad_plane'})
            continue
        n0 = pr['n']
        d0 = pr['d']
        ax = int(np.argmax(np.abs(n0)))
        maxabs = float(abs(n0[ax]))
        if maxabs < axis_tol:
            skipped.append({'scope': 'plane', 'index': i, 'reason': 'oblique',
                            'detail': {'axis': 'xyz'[ax], 'max_abs_n': _r(maxabs)}})
            continue
        kind, ksrc = _resolve_kind(n0, d0, pr['kind_valid'], lo, hi)
        # inward-facing normal (toward the room = bbox centre)
        n = n0.copy()
        d = float(d0)
        if float(n @ ctr) + d < 0.0:
            n = -n
            d = -d
        a1, a2 = _basis(n)
        res = _clip_rect(n, d, a1, a2, elo, ehi)
        if res is None:
            det = {'kind': kind}
            if ax == 1:
                det['plane_y'] = _r(-d0 / float(n0[1]))
            skipped.append({'scope': 'plane', 'index': i, 'reason': 'outside_bbox', 'detail': det})
            continue
        corners, ex, ey = res
        lim = min_wall_extent if kind == WALL else min_horiz_extent
        if ex < lim or ey < lim:
            skipped.append({'scope': 'plane', 'index': i, 'reason': 'too_small',
                            'detail': {'kind': kind, 'extent': [_r(ex), _r(ey)], 'need': _r(lim)}})
            continue
        q = {
            'plane_id': pr['pid'],
            'index': i,
            'src': 'plane',
            'kind': int(kind),
            'kind_given': pr['kind_valid'],
            'kind_source': ksrc,
            'synthetic': False,
            '_n': n, '_d': float(d),
            '_corners': corners,
            '_extent': (float(ex), float(ey)),
            '_area': float(ex) * float(ey),
            '_pid': pr['pid'],
            '_count': pr['count'],
            '_e1': pr['e1'], '_e2': pr['e2'],
            '_pref': (1 if pr['pid'] is not None else 0, pr['count'], float(ex) * float(ey)),
            'tex': None, 'tex_id': None, 'valid': None,
            'extended': False, 'color': palette[int(kind)],
            '_uv': _canonical_uv(),
        }
        # ---- coplanar dedup
        dup_at = None
        if dedup:
            for k, qq in enumerate(cands):
                if qq['kind'] != q['kind']:
                    continue
                s = float(q['_n'] @ qq['_n'])
                if abs(s) < dedup_cos:
                    continue
                if abs(q['_d'] - s * qq['_d']) <= dedup_dist:
                    dup_at = k
                    break
        if dup_at is None:
            cands.append(q)
        else:
            keep = cands[dup_at]
            if q['_pref'] > keep['_pref']:
                skipped.append({'scope': 'plane', 'index': int(keep['index']), 'reason': 'duplicate',
                                'detail': {'kept_index': i}})
                cands[dup_at] = q
            else:
                skipped.append({'scope': 'plane', 'index': i, 'reason': 'duplicate',
                                'detail': {'kept_index': int(keep['index'])}})

    # ---- 2) attach photo textures: one-to-one greedy (pid/id match first, then |n.n_tex|)
    pairs = []
    used_t = set()
    for qi, q in enumerate(cands):
        n = q['_n']
        d = q['_d']
        for ti, t in enumerate(texs):
            dot_signed = float(n @ t['nt'])
            dot = abs(dot_signed)
            if dot < match_tol:
                continue
            if t['d'] is not None:
                s = 1.0 if dot_signed >= 0.0 else -1.0
                if abs(d - s * t['d']) > match_dist:
                    continue
            if t['cen'] is not None:
                if abs(float(n @ t['cen']) + d) > match_dist:
                    continue
            tier = 0 if (q['_pid'] is not None and t['id'] is not None and q['_pid'] == t['id']) else 1
            score = dot
            if q['_e1'] is not None and q['_e2'] is not None:
                try:
                    score += 1e-3 * (abs(float(q['_e1'] @ t['e1'])) + abs(float(q['_e2'] @ t['e2'])))
                except Exception:
                    pass
            if t['valid'] is not None:
                score += 1e-5 * max(0.0, min(1.0, float(t['valid'])))
            if q['kind'] == t['kind']:
                score += 1e-4
            pairs.append((tier, score, qi, ti))
    pairs.sort(key=lambda x: (x[0], -x[1], x[2], x[3]))   # tier 0 (pid == tex id) first, then score desc
    assigned = {}
    for tier, score, qi, ti in pairs:
        if qi in assigned or ti in used_t:
            continue
        assigned[qi] = ti
        used_t.add(ti)
    for qi, ti in assigned.items():
        q = cands[qi]
        t = texs[ti]
        uv, ext = _uv_from_tex(q['_corners'], t)
        q['tex'] = t['file']
        q['tex_id'] = t['id']
        q['valid'] = t['valid']
        q['extended'] = ext
        q['color'] = None
        q['_uv'] = uv
    # unique ids: explicit pid/id first, then matched tex id, then the input index
    _used_ids = set(q['plane_id'] for q in cands if q['plane_id'] is not None)
    for q in cands:
        if q['plane_id'] is None:
            cand_id = q['tex_id'] if q['tex_id'] is not None else q['index']
            if cand_id in _used_ids:
                cand_id = 'plane_%d' % int(q['index'])
            q['plane_id'] = cand_id
            _used_ids.add(cand_id)

    # ---- 3) synthetic ceiling when none exists
    real_quads = list(cands)
    has_ceiling = any(q['kind'] == CEILING for q in real_quads)
    walls = [q for q in real_quads if q['kind'] == WALL]
    synthetic_quads = []
    if not has_ceiling:
        dx = float(hi[0] - lo[0])
        dy = float(hi[1] - lo[1])
        dz = float(hi[2] - lo[2])
        spans_ok = (dx >= min_room_width and dz >= min_room_width
                    and min_room_height <= dy <= max_room_height
                    and max(dx, dy, dz) <= max_room_span)
        if not allow_synthetic_ceiling:
            skipped.append({'scope': 'synthetic_ceiling', 'index': None, 'reason': 'disabled'})
        elif len(walls) < int(min_walls_for_ceiling):
            skipped.append({'scope': 'synthetic_ceiling', 'index': None, 'reason': 'too_few_walls',
                            'detail': {'walls': len(walls), 'need': int(min_walls_for_ceiling)}})
        elif not spans_ok:
            skipped.append({'scope': 'synthetic_ceiling', 'index': None, 'reason': 'unreasonable_bbox',
                            'detail': {'spans': [_r(dx), _r(dy), _r(dz)]}})
        else:
            # horizontal plane at the top of the (padded) bbox; inward normal +Y (down into the room)
            ns = np.array([0.0, 1.0, 0.0])
            ds = -float(elo[1])
            a1, a2 = _basis(ns)
            res = _clip_rect(ns, ds, a1, a2, elo, ehi)
            if res is None:
                skipped.append({'scope': 'synthetic_ceiling', 'index': None, 'reason': 'degenerate'})
            else:
                corners, ex, ey = res
                synthetic_quads.append({
                    'plane_id': 'synthetic_ceiling', 'index': None, 'src': 'synthetic',
                    'kind': CEILING, 'kind_given': None, 'kind_source': 'synthetic', 'synthetic': True,
                    '_n': ns, '_d': ds, '_corners': corners, '_extent': (float(ex), float(ey)),
                    'tex': None, 'tex_id': None, 'valid': None, 'extended': False,
                    'color': ceil_col, '_uv': _canonical_uv(),
                })

    all_quads = real_quads + synthetic_quads
    stats['planes_used'] = len(real_quads)

    # ---- 4) finalise: round every float to 4 decimals, pure python types
    out = []
    for q in all_quads:
        ex, ey = q['_extent']
        uv = q['_uv']
        us = [p[0] for p in uv]
        vs = [p[1] for p in uv]
        out.append({
            'plane_id': q['plane_id'],
            'index': q['index'],
            'src': q['src'],
            'kind': int(q['kind']),
            'kind_given': q['kind_given'],
            'kind_source': q['kind_source'],
            'synthetic': bool(q['synthetic']),
            'n': _vec(q['_n']),
            'd': _r(q['_d']),
            'corners': [_vec(c) for c in q['_corners']],
            'uv': [[_r(u), _r(v)] for u, v in uv],
            'uv_three': [[_r(u), _r(1.0 - v)] for u, v in uv],
            'uv_range': [[_r(min(us)), _r(max(us))], [_r(min(vs)), _r(max(vs))]],
            'extended': bool(q['extended']) if q['tex'] is not None else False,
            'tex': q['tex'] if q['tex'] is not None else None,
            'tex_id': q['tex_id'],
            'valid': None if q['valid'] is None else _r(q['valid']),
            'color': None if q['color'] is None else _vec(q['color']),
            'extent': [_r(ex), _r(ey)],
            'area': _r(ex * ey),
        })
    return _ret(out, bbox_out)


def shell_from_state(planes, texplanes, V_or_bbox, *, trim=0.01, bbox_pad=0.03, **kwargs):
    """Convenience wrapper around build_shell working directly on the live worker state.

    V_or_bbox: mesh vertices (N,3) (bbox = q%-quantile per axis, trim=0.01 i.e. 1%-99%),
               or an explicit bbox (6 values / (2,3)) which is used as-is (no trim).
    bbox_pad:  clipping pad in metres (default 0.03 here; planes may sit a few mm
               outside the trimmed vertex hull).  Overridable through kwargs.
    kwargs:    forwarded to build_shell (min_wall_extent, allow_synthetic_ceiling, ...).
    """
    bb = state_bbox(V_or_bbox, trim=trim)
    opts = {'bbox_pad': bbox_pad}
    opts.update(kwargs)
    return build_shell(planes, texplanes, bb, **opts)


def write_shell(out_dir, shell):
    """Atomically write out_dir/shell.json (shell.json.tmp + os.replace, Windows retries)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'shell.json'
    tmp = out / 'shell.json.tmp'
    data = json.dumps(shell, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    for i in range(8):
        try:
            os.replace(tmp, target)
            return None
        except PermissionError:
            time.sleep(0.015 * (i + 1))
        except OSError:
            break
    # last resort on Windows when a reader holds the target open for a moment
    try:
        target.write_bytes(data)
    except Exception:
        pass
    try:
        if tmp.exists():
            tmp.unlink()
    except Exception:
        pass
    return None
