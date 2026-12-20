"""Per-plane world-space photo atlas for the live scan (t-version, G3 upgrade).

Each detected plane gets a photo texture grid (default 7 mm/px): live RGB-D points are projected
onto the plane and accumulated online.  Compared with the first version (weighted average at
1 cm/px, hard alpha, 2-pass fill) this module adds:

  * robust sequential accumulation (per texel): bounded effective sample mass (EMA-like forgetting),
    variance-driven Cauchy down-weighting of samples far from the running mean, and a small
    change-point accumulator that lets a texel switch to a new consistent colour after an occluder
    (curtain / frame / heating) disappears;
  * optional depth consistency culling: ``update(..., depth=, T_wc=, intr=)`` rejects world points
    that no longer agree with the live depth frame (stale points after a pose jump).  Without these
    optional arguments the behaviour is unchanged (millions of legacy callers need no change);
  * bilinear sample footprint (each sample feeds its 4 neighbouring texels) -> much fewer pin-holes
    at the finer resolution, higher valid coverage;
  * export: feathered alpha (box blur of the observed mask, default radius 2 texels), finite
    <=6 px normalized-blur RGB diffusion into unobserved texels (no global grey fill), confidence
    and noise statistics, fast PNG compression and budgeted round-robin refresh so a single call
    never re-encodes every plane at once.

Plane ids are kept stable across mesh re-extractions by matching (|n·n'|, |d-d'|).

    text = PlaneTexturer()
    ids = text.match(planes)            # planes from classify_mesh (dicts with n,d,kind,e1,e2,lo,hi)
    text.update(Pw, rgb, cam)           # per frame: world points + colours (uint8) + camera centre
    texplanes = text.export(out_dir)    # writes live/tex_<id>.png -> list for meta.json

Environment knobs (all optional, read at construction):
    LS_TEX_RES (0.007 m/px)   LS_TEX_MAX_SIDE (800)   LS_TEX_FEATHER (2 px radius, 0=off)
    LS_TEX_FILL_PX (2)        LS_TEX_ROBUST (1)       LS_TEX_K (3.0)   LS_TEX_SIGMA_FLOOR (0.05)
    LS_TEX_WCAP (3.0)         LS_TEX_RESET_RATIO (0.4)  LS_TEX_SPLAT (1)  LS_TEX_CONF_WREF (1.0)
    LS_TEX_PNG_LEVEL (0)      LS_TEX_EXPORT_MS (40)      (PNG level 0 = fastest; 1..9 smaller files)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import cv2

RES = 0.007          # m / texel  (was 0.01)
MAX_SIDE = 800


def _env(name, default, cast=float):
    v = os.environ.get(name)
    if v is None or v == '':
        return default
    try:
        return cast(v)
    except Exception:       # noqa: BLE001
        return default


class PlaneTexturer:
    def __init__(self, res=None, max_side=None, *, robust=None, feather=None, fill_px=None,
                 gate_k=None, sigma_floor=None, w_cap=None, reset_ratio=None, splat=None,
                 conf_wref=None, png_level=None, export_budget_ms=None, reset_adapt=None):
        res = float(_env('LS_TEX_RES', RES) if res is None else res)
        res = min(0.05, max(0.002, res))
        self.res = res
        self.max_side = int(_env('LS_TEX_MAX_SIDE', MAX_SIDE) if max_side is None else max_side)
        self.robust = bool(int(_env('LS_TEX_ROBUST', 1))) if robust is None else bool(robust)
        self.feather = int(_env('LS_TEX_FEATHER', 2) if feather is None else feather)
        self.feather = max(0, min(3, self.feather))
        self.fill_px = int(_env('LS_TEX_FILL_PX', 2) if fill_px is None else fill_px)
        self.fill_px = max(0, min(6, self.fill_px))
        self.gate_k = float(_env('LS_TEX_K', 3.0) if gate_k is None else gate_k)
        self.sigma_floor = float(_env('LS_TEX_SIGMA_FLOOR', 0.05) if sigma_floor is None else sigma_floor)
        self.w_cap = float(_env('LS_TEX_WCAP', 3.0) if w_cap is None else w_cap)
        self.reset_ratio = float(_env('LS_TEX_RESET_RATIO', 0.4) if reset_ratio is None else reset_ratio)
        self.reset_w = max(0.25, self.reset_ratio * self.w_cap) if self.robust else float('inf')
        self.reset_adapt = bool(int(_env('LS_TEX_RESET_ADAPT', 1))) if reset_adapt is None else bool(reset_adapt)
        self.splat = bool(int(_env('LS_TEX_SPLAT', 1))) if splat is None else bool(splat)
        self.conf_wref = float(_env('LS_TEX_CONF_WREF', 1.0) if conf_wref is None else conf_wref)
        self.png_level = int(_env('LS_TEX_PNG_LEVEL', 0) if png_level is None else png_level)
        self.png_level = max(0, min(9, self.png_level))
        self.export_budget_ms = float(_env('LS_TEX_EXPORT_MS', 40.0) if export_budget_ms is None
                                      else export_budget_ms)
        self.planes = {}          # id -> dict(n, d, kind, e1, e2, lo, hi, res, m, w, m2, r, ...)
        self.next_id = 1
        self.last_export_stats = dict(planes=0, refreshed=0, skipped=0, ms=0.0)
        self.last_update_stats = dict(samples=0, ms=0.0)

    # ------------------------------------------------------------------ matching
    def match(self, planes):
        """Match freshly detected planes to existing textured planes; returns id per plane."""
        used = set()
        ids = []
        items = list(self.planes.items())
        for p in planes:
            n = np.asarray(p['n'], float); d = float(p['d'])
            hint = p.get('pid')
            if hint is not None and hint in self.planes and hint not in used:
                used.add(hint)
                self._update(hint, p)
                ids.append(hint)
                continue
            best = None
            best_score = 1e9
            for pid, q in items:
                if pid in used:
                    continue
                ndot = float(n @ q['n'])
                if abs(ndot) < .94:
                    continue
                dd = abs(d - q['d']) if ndot > 0 else abs(d + q['d'])
                if dd > .25:
                    continue
                sc = dd + (1 - abs(ndot)) * 2
                if sc < best_score:
                    best_score = sc; best = pid
            if best is None:
                pid = self.next_id; self.next_id += 1
                self._create(pid, p)
                items.append((pid, self.planes[pid]))
            else:
                pid = best
                used.add(pid)
                self._update(pid, p)
            ids.append(pid)
        keep = set(ids)
        for k, q in self.planes.items():
            if k in keep:
                q['miss'] = 0
            else:
                q['miss'] = q.get('miss', 0) + 1
        # prune only after several misses so a plane that flickers keeps its texture
        self.planes = {k: v for k, v in self.planes.items() if v.get('miss', 0) < 12}   # hysteresis: plane ids survive flicker
        return ids

    def _alloc(self, lo, hi, res):
        w = max(8, int(np.ceil((hi[0] - lo[0]) / res)))
        h = max(8, int(np.ceil((hi[1] - lo[1]) / res)))
        if max(w, h) > self.max_side:
            f = max(w, h) / float(self.max_side)
            res = res * f
            w = max(8, int(np.ceil((hi[0] - lo[0]) / res)))
            h = max(8, int(np.ceil((hi[1] - lo[1]) / res)))
        return w, h, res

    def _create(self, pid, p):
        lo = [float(p['lo'][0]), float(p['lo'][1])]
        hi = [float(p['hi'][0]), float(p['hi'][1])]
        w, h, res = self._alloc(lo, hi, self.res)
        self.planes[pid] = dict(n=np.asarray(p['n'], float), d=float(p['d']), kind=int(p['kind']),
                                e1=np.asarray(p['e1'], float), e2=np.asarray(p['e2'], float),
                                lo=lo, hi=hi, res=res,
                                m=np.zeros((h, w, 3), np.float32),      # robust weighted mean colour
                                w=np.zeros((h, w), np.float32),        # effective sample weight
                                m2=np.zeros((h, w), np.float32),       # weighted sum of squared RGB dev
                                r=np.zeros((h, w), np.float32),        # rejected-weight accumulator
                                _rev=0, _exp_rev=-1, _exp_meta=None, _exp_time=0.0, _render_ms=0.0)

    def _update(self, pid, p):
        q = self.planes[pid]
        q['n'] = np.asarray(p['n'], float); q['d'] = float(p['d']); q['kind'] = int(p['kind'])
        q['e1'] = np.asarray(p['e1'], float); q['e2'] = np.asarray(p['e2'], float)
        lo = [min(q['lo'][0], float(p['lo'][0])), min(q['lo'][1], float(p['lo'][1]))]
        hi = [max(q['hi'][0], float(p['hi'][0])), max(q['hi'][1], float(p['hi'][1]))]
        if lo[0] == q['lo'][0] and lo[1] == q['lo'][1] and hi[0] == q['hi'][0] and hi[1] == q['hi'][1]:
            return
        # expand the texture arrays (shift content by whole texels)
        w, h, res = self._alloc(lo, hi, q['res'])
        if res != q['res']:                     # big plane: accept a coarser grid (resample)
            sc = q['res'] / res
            for key in ('m', 'w', 'm2', 'r'):
                old = q[key]
                nh, nw = max(8, int(old.shape[0] * sc)), max(8, int(old.shape[1] * sc))
                q[key] = cv2.resize(old, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
            q['res'] = res
        H0, W0 = q['w'].shape
        du = int(round((lo[0] - q['lo'][0]) / q['res']))
        dv = int(round((lo[1] - q['lo'][1]) / q['res']))
        Wn, Hn = w, h
        s = np.zeros((Hn, Wn, 3), np.float32); ws = np.zeros((Hn, Wn), np.float32)
        m2 = np.zeros((Hn, Wn), np.float32); rr = np.zeros((Hn, Wn), np.float32)
        # copy old into new (old lo corresponds to new lo - du*res)
        x0 = -du; y0 = -dv
        sx0 = max(0, -x0); sy0 = max(0, -y0)
        dx0 = max(0, x0); dy0 = max(0, y0)
        cw = min(W0 - sx0, Wn - dx0); ch = min(H0 - sy0, Hn - dy0)
        if cw > 0 and ch > 0:
            s[dy0:dy0 + ch, dx0:dx0 + cw] = q['m'][sy0:sy0 + ch, sx0:sx0 + cw]
            ws[dy0:dy0 + ch, dx0:dx0 + cw] = q['w'][sy0:sy0 + ch, sx0:sx0 + cw]
            m2[dy0:dy0 + ch, dx0:dx0 + cw] = q['m2'][sy0:sy0 + ch, sx0:sx0 + cw]
            rr[dy0:dy0 + ch, dx0:dx0 + cw] = q['r'][sy0:sy0 + ch, sx0:sx0 + cw]
        q['m'] = s; q['w'] = ws; q['m2'] = m2; q['r'] = rr
        q['lo'] = lo; q['hi'] = hi
        q['_rev'] = q.get('_rev', 0) + 1

    # ------------------------------------------------------------------ optional depth consistency cull
    @staticmethod
    def _depth_consistent(Pw, depth, T_wc, intr, tol_abs=0.04, tol_rel=0.015):
        """World points vs. the depth frame that (should have) produced them.

        depth: HxW uint16 in millimetres (float arrays are interpreted as metres);
        T_wc: 4x4 world->camera (OpenCV: +z forward); intr: (fx, fy, cx, cy).
        Returns a bool mask of points whose projected depth agrees with the depth image.
        This removes stale world points after pose jumps / dropped frames; it cannot see behind
        an occluder that is not represented in the depth buffer.
        """
        try:
            D = np.asarray(depth)
            if D.ndim != 2 or D.size == 0:
                return np.ones(len(Pw), bool)
            fx, fy, cx, cy = [float(x) for x in intr[:4]]
            R = np.asarray(T_wc, float)[:3, :3]; t = np.asarray(T_wc, float)[:3, 3]
            Pc = (Pw.astype(np.float64) - t) @ R
            z = Pc[:, 2]
            safe = np.maximum(z, 1e-6)
            u = fx * Pc[:, 0] / safe + cx
            v = fy * Pc[:, 1] / safe + cy
            H, W = D.shape[:2]
            ui = np.rint(u).astype(np.int64); vi = np.rint(v).astype(np.int64)
            inb = (z > 0.12) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            if not inb.any():
                return np.zeros(len(Pw), bool)
            dm = D[vi[inb], ui[inb]].astype(np.float64)
            if D.dtype.kind != 'f':
                dm = dm * 0.001
            zz = z[inb]
            good = (dm > 0.1) & (np.abs(dm - zz) <= np.maximum(tol_abs, tol_rel * zz))
            out = np.zeros(len(Pw), bool)
            out[inb] = good
            return out
        except Exception:      # noqa: BLE001  -- optional safeguard must never break accumulation
            return np.ones(len(Pw), bool)

    # ------------------------------------------------------------------ per-frame accumulation
    def update(self, Pw, rgb, cam, dist=.03, facing_min=.2, depth=None, T_wc=None, intr=None):
        """Pw: (N,3) world points; rgb: (N,3) uint8; cam: (3,) camera centre.

        Optional depth/T_wc/intr enable the depth-consistency cull (all three required).
        """
        t_start = time.perf_counter()
        n_acc = 0
        if not self.planes or len(Pw) == 0:
            self.last_update_stats = dict(samples=0, ms=round((time.perf_counter() - t_start) * 1000, 3))
            return
        if depth is not None and T_wc is not None and intr is not None:
            km = self._depth_consistent(Pw, depth, T_wc, intr)
            if not km.all():
                Pw = Pw[km]; rgb = rgb[km]
                if len(Pw) == 0:
                    self.last_update_stats = dict(samples=0, ms=round((time.perf_counter() - t_start) * 1000, 3))
                    return
        cam = np.asarray(cam, float)
        robust = self.robust
        splat = self.splat
        k_gate = self.gate_k
        floor2 = self.sigma_floor * self.sigma_floor
        w_cap = self.w_cap
        reset_w = self.reset_w
        for q in self.planes.values():
            n = q['n']
            dists = Pw @ n + q['d']
            msk = np.abs(dists) < dist
            if not msk.any():
                continue
            pts = Pw[msk]
            view = cam[None, :] - pts
            dn = np.linalg.norm(view, axis=1) + 1e-6
            facing = np.abs((view / dn[:, None]) @ n)
            keep = facing > facing_min
            if not keep.any():
                continue
            pts = pts[keep]; dn = dn[keep]; facing = facing[keep]
            cols = rgb[msk][keep].astype(np.float32) / 255.
            u = pts @ q['e1']; v = pts @ q['e2']
            res = q['res']; lo0 = q['lo'][0]; lo1 = q['lo'][1]
            H, W = q['w'].shape
            npx = H * W
            fu = (u - lo0) / res
            fv = (v - lo1) / res
            wgt = ((facing ** 3) / (0.5 + dn)).astype(np.float32)
            if splat:
                ix = np.floor(fu).astype(np.int64); iy = np.floor(fv).astype(np.int64)
                tx = (fu - ix).astype(np.float32); ty = (fv - iy).astype(np.float32)
                ix1 = ix + 1; iy1 = iy + 1
                okx0 = (ix >= 0) & (ix < W); okx1 = (ix1 >= 0) & (ix1 < W)
                oky0 = (iy >= 0) & (iy < H); oky1 = (iy1 >= 0) & (iy1 < H)
                idxs = []; wws = []; ccs = []
                corners = ((ix, iy, okx0 & oky0, (1 - tx) * (1 - ty)),
                           (ix1, iy, okx1 & oky0, tx * (1 - ty)),
                           (ix, iy1, okx0 & oky1, (1 - tx) * ty),
                           (ix1, iy1, okx1 & oky1, tx * ty))
                for cx_, cy_, okc, tw in corners:
                    if not okc.any():
                        continue
                    idxs.append(cy_[okc] * W + cx_[okc])
                    wws.append(wgt[okc] * tw[okc])
                    ccs.append(cols[okc])
                if not idxs:
                    continue
                if len(idxs) == 1:
                    idx = idxs[0]; ww = wws[0]; cc = ccs[0]
                else:
                    idx = np.concatenate(idxs); ww = np.concatenate(wws); cc = np.concatenate(ccs, axis=0)
            else:
                c_ = np.floor(fu).astype(np.int64); r_ = np.floor(fv).astype(np.int64)
                ok = (c_ >= 0) & (c_ < W) & (r_ >= 0) & (r_ < H)
                if not ok.any():
                    continue
                idx = r_[ok] * W + c_[ok]
                ww = wgt[ok]; cc = cols[ok]
            # drop zero-weight splat corners (samples lying exactly on a texel boundary) so every
            # aggregated texel has a strictly positive weight
            pos = ww > 0
            if not pos.any():
                continue
            if not pos.all():
                idx = idx[pos]; ww = ww[pos]; cc = cc[pos]
            # ---- aggregate the (few) duplicate texel hits of this frame: sort + reduceat on the
            # small occupied set; much cheaper than 4 full-array bincounts at 400-800 px sides
            order = np.argsort(idx, kind='quicksort')
            si = idx[order]; sw = ww[order]; sc = cc[order]
            change = np.empty(si.size, bool)
            change[0] = True
            change[1:] = si[1:] != si[:-1]
            starts = np.flatnonzero(change)
            uni = si[starts]
            bwz = np.add.reduceat(sw, starts).astype(np.float32, copy=False)
            cb = np.empty((uni.size, 3), np.float32)
            for ch in range(3):
                cb[:, ch] = np.add.reduceat(sw * sc[:, ch], starts)
            cb /= bwz[:, None]
            mf = q['m'].reshape(-1, 3); wf = q['w'].reshape(-1)
            m2f = q['m2'].reshape(-1); rf = q['r'].reshape(-1)
            mz = mf[uni]; wz = wf[uni]; m2z = m2f[uni]; rz = rf[uni]
            delta = cb - mz
            d2 = np.einsum('ij,ij->i', delta, delta)
            n_acc += int(uni.size)
            if robust:
                first = wz < 1e-8
                # E||c-m||^2 / 3 = per-channel variance (RGB 0..1 units), floored by sigma_floor
                s2 = np.maximum(m2z / (3.0 * np.maximum(wz, 1e-8)), floor2)
                gate = k_gate * np.sqrt(s2)
                g2 = gate * gate
                f = g2 / (g2 + d2 + 1e-12)                     # Cauchy influence = 1/(1+(d/gate)^2)
                f[first] = 1.0
                accepted = first | (d2 <= g2)
                wbe = bwz * f
                # rejected samples accumulate evidence of a regime change (occluder gone / new colour)
                r_acc = rz + bwz
                r_acc[accepted] = 0.0
                # adaptive change-point threshold: a texel whose colour rests on little evidence
                # (e.g. one stray outlier was its first sample) switches after a single contrary
                # hit; well-supported texels need ~3 consecutive contrary hits (reset_w).
                if self.reset_adapt:
                    reset = r_acc >= np.minimum(reset_w, 0.6 * wz + 0.1)
                else:
                    reset = r_acc >= reset_w
                Wn = wz + wbe
                scale = np.minimum(1.0, w_cap / np.maximum(Wn, 1e-9))
                W0 = wz * scale
                wb0 = wbe * scale
                Wnew = W0 + wb0
                mnew = mz + delta * (wb0 / Wnew)[:, None]
                # winsorized deviation for the variance update: outliers cannot inflate sigma
                ratio = np.minimum(1.0, gate / np.sqrt(np.maximum(d2, 1e-12)))
                dw = delta * ratio[:, None]
                m2new = m2z * scale + wb0 * (W0 / Wnew) * np.einsum('ij,ij->i', dw, dw)
                if reset.any():
                    mnew[reset] = cb[reset]
                    Wnew[reset] = np.minimum(bwz[reset], w_cap)
                    m2new[reset] = 0.0
                    r_acc[reset] = 0.0
                mf[uni] = mnew; wf[uni] = Wnew; m2f[uni] = m2new; rf[uni] = r_acc
            else:
                # plain weighted mean with unbounded memory (escape hatch / legacy semantics)
                Wnew = wz + bwz
                mnew = mz + delta * (bwz / Wnew)[:, None]
                m2new = m2z + bwz * (wz / Wnew) * d2
                mf[uni] = mnew; wf[uni] = Wnew; m2f[uni] = m2new
            q['_rev'] = q.get('_rev', 0) + 1
        self.last_update_stats = dict(samples=n_acc, ms=round((time.perf_counter() - t_start) * 1000, 3))

    # ------------------------------------------------------------------ export helpers
    def _diffuse_fill(self, col, vmask, max_px):
        """Fill unobserved texels from observed neighbours only, <= max_px pixels.

        Each iteration grows the observed region by one texel (3x3 normalized convolution,
        incremental: the masked product is updated only at the newly filled texels).
        Texels farther than max_px from any observation keep alpha = 0 and RGB = 0 (never a
        global mean / grey wash).
        """
        m = vmask.astype(np.float32)
        prod = col * m[..., None]
        k3 = np.ones(3, np.float32)
        for _ in range(int(max_px)):
            if float(m.min()) > 0.5:
                break
            num = cv2.sepFilter2D(prod, -1, k3, k3, borderType=cv2.BORDER_REFLECT_101)
            den = cv2.blur(m, (3, 3))
            newly = (m < 0.5) & (den > 1e-4)
            if not newly.any():
                break
            vals = num[newly] / den[newly, None]
            col[newly] = vals
            prod[newly] = vals
            m[newly] = 1.0
        return col

    def _render(self, pid, q, out_dir):
        t_render = time.perf_counter()
        m = q['m']; w = q['w']
        H, W = w.shape
        if H < 8 or W < 8 or float(w.max()) <= 1e-3:
            return None
        vmask = w > 1e-6
        nf = int(vmask.sum())
        if nf <= 0:
            return None
        # visible alpha>0 texels reach at most `feather` px outside the observed mask -> diffusing
        # max(fill_px, feather) px (default 2, <=6) covers every non-transparent texel; distant
        # texels stay RGB=0 / alpha=0.
        fill_iter = 0 if (self.fill_px <= 0 and self.feather <= 0) else min(6, max(int(self.fill_px), int(self.feather)))
        col = m if nf == H * W else self._diffuse_fill(m.copy(), vmask, fill_iter)
        img = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if self.feather > 0:
            k = 2 * self.feather + 1
            af = cv2.blur(vmask.astype(np.float32), (k, k))
            alpha = np.clip(af * 255.0 + 0.5, 0, 255).astype(np.uint8)
            alpha_mode = 'feather'
        else:
            alpha = vmask.astype(np.uint8) * 255
            alpha_mode = 'mask'
        rgba = np.empty((H, W, 4), np.uint8)
        rgba[..., 0] = img[..., 2]; rgba[..., 1] = img[..., 1]; rgba[..., 2] = img[..., 0]
        rgba[..., 3] = alpha
        fn = 'tex_%02d.png' % pid
        ok, buf = cv2.imencode('.png', rgba, [cv2.IMWRITE_PNG_COMPRESSION, self.png_level])
        if ok:
            buf.tofile(str(Path(out_dir) / fn))
        # statistics over truly observed texels
        wv = w[vmask]
        m2v = q['m2'][vmask]
        conf = float(np.mean(1.0 - np.exp(-wv / max(self.conf_wref, 1e-6))))
        sig = np.sqrt(np.maximum(m2v / np.maximum(wv, 1e-8), 0.0) / 3.0)
        noise = float(np.median(sig)) * 255.0
        res = float(q['res'])
        meta = dict(id=int(pid), kind=int(q['kind']), file=fn, w=int(W), h=int(H),
                    valid=round(float(vmask.mean()), 3),
                    e1=[float(x) for x in q['e1']], e2=[float(x) for x in q['e2']],
                    lo=[float(q['lo'][0]), float(q['lo'][1])],
                    hi=[float(q['lo'][0] + W * res), float(q['lo'][1] + H * res)],
                    res=round(res, 6), valid_texels=nf,
                    conf=round(conf, 3), noise=round(noise, 2),
                    feather=int(self.feather), fill_px=int(fill_iter),
                    alpha_mode=alpha_mode, px=int(W * H))
        q['_render_ms'] = (time.perf_counter() - t_render) * 1000.0
        return meta

    # ------------------------------------------------------------------ export
    def export(self, out_dir):
        """Write the per-plane textures; returns the texplanes list for meta.json.

        Dirty planes are re-rendered in a fair round-robin order (least recently refreshed first).
        Once no refresh budget remains, planes that already have a cached PNG + metadata keep
        returning that cached entry, so a call costs at most ~export_budget_ms after the first
        export; the remaining dirty planes are refreshed by the next calls.  The first export of
        a newly created plane is always rendered (otherwise the viewer would have no file).
        """
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        if not out_dir.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
        budget = self.export_budget_ms
        items = [(pid, q) for pid, q in sorted(self.planes.items())]
        dirty_need = []; dirty_opt = []
        for pid, q in items:
            if q.get('_exp_meta') is not None and q.get('_exp_rev', -1) == q.get('_rev', 0):
                continue
            (dirty_opt if q.get('_exp_meta') is not None else dirty_need).append((pid, q))
        dirty_opt.sort(key=lambda kv: kv[1].get('_exp_time', 0.0))
        refreshed = skipped = 0
        for pid, q in dirty_need + dirty_opt:
            # cached planes: always refresh the stalest dirty plane first, then keep adding
            # planes only while the elapsed time + estimated render time of the next plane fit
            # the budget (the estimate is 0.7 x its last measured render time).
            if q.get('_exp_meta') is not None and budget > 0 and refreshed >= 1:
                elapsed = (time.perf_counter() - t0) * 1000.0
                est = 0.7 * float(q.get('_render_ms', 0.0))
                if elapsed >= budget or elapsed + est > budget:
                    skipped += 1
                    continue
            meta = self._render(pid, q, out_dir)
            q['_exp_meta'] = meta
            q['_exp_rev'] = q.get('_rev', 0)
            q['_exp_time'] = time.time()
            refreshed += 1
        out = [q['_exp_meta'] for _, q in items if q.get('_exp_meta') is not None]
        self.last_export_stats = dict(planes=len(out), refreshed=refreshed, skipped=skipped,
                                      ms=round((time.perf_counter() - t0) * 1000.0, 2))
        return out
