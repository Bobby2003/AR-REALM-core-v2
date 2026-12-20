"""Per-vertex hemisphere ambient occlusion for the live mesh (v2: 16-ray default + bilateral smoothing).

The scanner worker calls::

    ao = live_ao.ao_for_mesh(V, F, max_dist=2.5, rays=4)

without knowing about this module's ray budget.  ``rays=4`` is kept as a *compatible* call, but any
request below ``MIN_RAYS`` (module default 16, override with the ``LIVE_AO_MIN_RAYS`` environment
variable; set it to 0 to get the literal old behaviour) is promoted to ``MIN_RAYS``.  So the
unchanged worker automatically gets 16 rays, and callers can ask for 16 / 24 / 32 explicitly.

What changed vs. the original 4-ray version
-------------------------------------------
* cosine-weighted hemisphere sampling with a per-vertex randomly shifted R2 low-discrepancy
  sequence (stratified => much lower variance than 4 independent uniform samples);
* Open3D RaycastingScene is built straight from float32 / uint32 tensors (no legacy mesh copy);
* AO is computed at 16-32 rays => 17-33 raw quantization levels instead of 5;
* a boundary-preserving bilateral smoothing pass (1-2 iterations) over the mesh adjacency:
  weight = edge-length gaussian * normal gaussian * AO-range gaussian, so it removes ray noise
  inside a surface but does NOT bleed across creases (wall/floor) or occlusion boundaries;
* output stays ``float32[nV]`` in [0, 1]; the worker still writes 'RAO1' + u32 nV + f32[nV].

``last_timing`` holds the wall-clock breakdown of the most recent call.

    ao_for_mesh(V, F, max_dist=2.5, rays=16) -> float32[nV]
"""
from __future__ import annotations

import os
import time

import numpy as np

#: effective ray floor applied even if a legacy caller asks for fewer rays (0 = never promote)
MIN_RAYS = int(os.environ.get('LIVE_AO_MIN_RAYS', '16'))
#: default number of bilateral smoothing iterations (0 disables)
SMOOTH_ITERS = int(os.environ.get('LIVE_AO_SMOOTH', '2'))
#: AO-value range sigma of the bilateral filter (in AO units, AO in [0, 1])
SIGMA_A = float(os.environ.get('LIVE_AO_SIGMA_A', '0.08'))

#: timing/statistics of the most recent ao_for_mesh call
last_timing: dict = {}


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (bincount scatter, ~10x faster than np.add.at on 300k faces)."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nV = len(V)
    idx = F.reshape(-1)
    N = np.empty((nV, 3), np.float64)
    for k in range(3):
        N[:, k] = np.bincount(idx, weights=np.repeat(fn[:, k], 3), minlength=nV)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N


def _edges_from_faces(F: np.ndarray, nV: int):
    """Unique undirected mesh edges (u < v) from the triangle list."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0).astype(np.int64)
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    key = e[:, 0] * nV + e[:, 1]
    key = np.unique(key)
    return key // nV, key % nV


def smooth_ao(ao: np.ndarray, V, F, N=None, iters: int = 2, sigma_a: float = SIGMA_A,
              w_self: float = 1.0):
    """Boundary-preserving bilateral smoothing of per-vertex AO over the mesh adjacency.

    Each iteration:  ao_i <- (w_self*ao_i + sum_j w_ij * b(ao_i, a_delta_j?) * ao_j) /
                            (w_self       + sum_j w_ij * b(...))
    with  w_ij = exp(-(L_ij / (2*L_med))^2) * clamp(n_i . n_j, 0, 1)^2
          b_ij = exp(-(ao_i - ao_j)^2 / (2*sigma_a^2)).
    The normal term blocks wall/floor creases, the range term blocks occlusion boundaries.
    """
    if iters <= 0 or F is None or len(F) == 0:
        return np.asarray(ao, np.float32)
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    nV = len(V)
    a = np.asarray(ao, np.float64).copy()
    if N is None:
        N = _vertex_normals(V, F)
    u, v = _edges_from_faces(F, nV)
    L = np.linalg.norm(V[u] - V[v], axis=1)
    med = float(np.median(L)) if len(L) else 1.0
    sigma_x = max(2.0 * med, 1e-6)
    w_len = np.exp(-(L / sigma_x) ** 2)
    dot = np.clip((N[u] * N[v]).sum(1), 0.0, 1.0)
    w_geom = w_len * dot * dot
    keep = w_geom > 1e-4
    u, v, w_geom = u[keep], v[keep], w_geom[keep]
    inv2s2 = 0.5 / max(sigma_a * sigma_a, 1e-8)
    for _ in range(int(iters)):
        diff = a[u] - a[v]
        w = w_geom * np.exp(-diff * diff * inv2s2)
        num = w_self * a + np.bincount(u, weights=w * a[v], minlength=nV) \
                          + np.bincount(v, weights=w * a[u], minlength=nV)
        den = w_self + np.bincount(u, weights=w, minlength=nV) \
                      + np.bincount(v, weights=w, minlength=nV)
        a = num / np.maximum(den, 1e-12)
    return a.astype(np.float32)


def ao_for_mesh(V, F, max_dist=2.5, rays=12, seed=0, smooth_iters=None, min_rays=None,
                sigma_a=None):
    """Cosine-weighted hemisphere AO for every vertex.

    Parameters
    ----------
    V, F : array-like (nV,3) float, (nF,3) int   triangle mesh in world space
    max_dist : float                               occluder range (m)
    rays : int                                     requested rays; promoted to MIN_RAYS if smaller
    seed : int                                     RNG seed for the per-vertex sample rotation
    smooth_iters : int | None                      bilateral iterations (None -> SMOOTH_ITERS)
    min_rays : int | None                          override module MIN_RAYS for this call
    sigma_a : float | None                         bilateral range sigma (None -> SIGMA_A)
    Returns float32[nV] in [0, 1] (1 = open, 0 = fully occluded).
    """
    t0 = time.perf_counter()
    import open3d as o3d

    V = np.ascontiguousarray(V, np.float32)
    F = np.ascontiguousarray(F, np.uint32)
    nV = len(V)
    req_rays = int(rays)
    floor = MIN_RAYS if min_rays is None else int(min_rays)
    n_rays = max(req_rays, floor) if floor > 0 else req_rays
    n_rays = max(1, min(n_rays, 128))

    # ---- BVH (RaycastingScene) straight from tensors --------------------------------
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(F))
    t1 = time.perf_counter()

    V64 = V.astype(np.float64)
    F64 = F.astype(np.int64)
    N = _vertex_normals(V64, F64)

    # ---- cosine-weighted hemisphere samples: per-vertex shifted R2 low-discrepancy sequence
    rng = np.random.default_rng(seed)
    k = np.arange(n_rays, dtype=np.float64)[None, :]
    # R2 sequence (plastic constant) -> well distributed (u1, u2) in [0,1)^2 for any ray count
    g = 1.32471795724474602596
    a1, a2 = 1.0 / g, 1.0 / (g * g)
    off1 = rng.random((nV, 1))
    off2 = rng.random((nV, 1))
    U = (0.5 + k * a1 + off1) % 1.0
    W = (0.5 + k * a2 + off2) % 1.0
    # local tangent frame per vertex (same construction as before, vectorised over all vertices)
    up = np.where(np.abs(N[:, 1:2]) > .9, np.array([[1., 0., 0.]]), np.array([[0., 1., 0.]]))
    t1v = np.cross(up, N)
    t1v /= np.maximum(np.linalg.norm(t1v, axis=1, keepdims=True), 1e-9)
    t2v = np.cross(N, t1v)

    ao = np.ones(nV, np.float32)
    chunk = 20000
    for s in range(0, nV, chunk):
        e = min(s + chunk, nV)
        m = e - s
        n = N[s:e]
        u1 = U[s:e]
        r = np.sqrt(u1)
        phi = 2.0 * np.pi * W[s:e]
        dx = r * np.cos(phi)
        dy = r * np.sin(phi)
        dz = np.sqrt(np.maximum(1.0 - u1, 0.0))
        dirs = (dx[..., None] * t1v[s:e, None, :] + dy[..., None] * t2v[s:e, None, :]
                + dz[..., None] * n[:, None, :])
        org = np.broadcast_to((V64[s:e] + n * 0.01)[:, None, :], dirs.shape)
        rr = np.concatenate([org, dirs], -1).reshape(-1, 6).astype(np.float32)
        t_hit = sc.cast_rays(o3d.core.Tensor(rr))['t_hit'].numpy().reshape(m, n_rays)
        occl = np.isfinite(t_hit) & (t_hit < max_dist)
        ao[s:e] = (1.0 - occl.mean(1)).astype(np.float32)
    t2 = time.perf_counter()

    # ---- boundary-preserving bilateral smoothing ------------------------------------
    iters = SMOOTH_ITERS if smooth_iters is None else int(smooth_iters)
    if iters > 0:
        ao = smooth_ao(ao, V64, F64, N=N, iters=iters,
                       sigma_a=SIGMA_A if sigma_a is None else float(sigma_a))
    t3 = time.perf_counter()
    last_timing.clear()
    last_timing.update(rays_requested=req_rays, rays_effective=n_rays, nV=nV, nF=len(F),
                       build_s=round(t1 - t0, 4), cast_s=round(t2 - t1, 4),
                       smooth_s=round(t3 - t2, 4), total_s=round(t3 - t0, 4),
                       smooth_iters=iters, min_rays=floor)
    return ao
