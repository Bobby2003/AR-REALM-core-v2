"""Keyframe pose graph with ORB loop closure for the live scanner.

Why: the per-frame PointToPlane odometry is accurate (0.5 deg on a 6 deg frame pair) but its
errors random-walk: walking around the room leaves the walls/floor stacked in several layers.
Whenever a new keyframe sees a place an older keyframe already saw, an ORB + PnP loop
constraint is added and the whole keyframe chain is re-optimised (scipy least squares); the
scanner then re-fuses the TSDF from all keyframes with the corrected poses.

Conventions
    P_k   : camera-to-world 4x4 of keyframe k (OpenCV axes, world = first camera frame)
    edge  : (i, j, M)  with  inv(P_i) @ P_j == M   (M = relative pose i -> j)
    loop  : ORB/PnP gives T (p_j = T p_i)  ->  M = inv(T)
"""
from __future__ import annotations

import numpy as np
import cv2


# --------------------------------------------------------------------------- SE(3) helpers
def _hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], float)


def se3_exp(xi):
    """xi = (rho[3], phi[3]) -> 4x4 : R = exp(hat(phi)), t = V(phi) rho."""
    rho = np.asarray(xi[:3], float); phi = np.asarray(xi[3:], float)
    th = float(np.linalg.norm(phi))
    if th < 1e-9:
        R = np.eye(3) + _hat(phi)
        V = np.eye(3) + 0.5 * _hat(phi)
    else:
        K = _hat(phi) / th
        R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
        V = np.eye(3) + (1 - np.cos(th)) / th * K + (1 - np.sin(th) / th) * (K @ K)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = V @ rho
    return T


def se3_log(T):
    """4x4 -> xi = (rho, phi)  (inverse of se3_exp)."""
    R = T[:3, :3]; t = T[:3, 3]
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = float(np.arccos(c))
    if th < 1e-9:
        phi = np.zeros(3); V = np.eye(3) + 0.5 * _hat(t * 0)  # placeholder
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
        phi = w
        V = np.eye(3) + 0.5 * _hat(phi)
    else:
        K = _hat(np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])) / (2 * np.sin(th))
        phi = th * np.array([K[2, 1], K[0, 2], K[1, 0]])
        V = np.eye(3) + (1 - np.cos(th)) / th * K + (1 - np.sin(th) / th) * (K @ K)
    rho = np.linalg.solve(V, t)
    return np.concatenate([rho, phi])


# --------------------------------------------------------------------------- ORB features
class Features:
    def __init__(self, rgb_small, depth_small, K_small, nfeatures=600):
        """rgb_small: (h,w,3) uint8 RGB; depth_small: (h,w) uint16 mm; K_small: (fx,fy,cx,cy)."""
        self.h, self.w = rgb_small.shape[:2]
        self.K = np.array([[K_small[0], 0, K_small[2]], [0, K_small[1], K_small[3]],
                           [0, 0, 1]], np.float64)
        gray = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY)
        orb = cv2.ORB_create(nfeatures=nfeatures, scaleFactor=1.2, nlevels=6, fastThreshold=15)
        kp, des = orb.detectAndCompute(gray, None)
        self.kp = np.array([k.pt for k in kp], np.float32) if kp else np.zeros((0, 2), np.float32)
        self.des = des if des is not None else np.zeros((0, 32), np.uint8)
        # 3D point of every keypoint (old-frame camera coords), NaN if depth invalid
        self.pts = np.full((len(self.kp), 3), np.nan, np.float32)
        if len(self.kp):
            ui = np.clip(np.round(self.kp[:, 0]).astype(int), 0, self.w - 1)
            vi = np.clip(np.round(self.kp[:, 1]).astype(int), 0, self.h - 1)
            z = depth_small[vi, ui].astype(np.float32) * .001
            ok = (z > .2) & (z < 4.5)
            self.pts[ok] = np.stack([(self.kp[ok, 0] - K_small[2]) / K_small[0] * z[ok],
                                     (self.kp[ok, 1] - K_small[3]) / K_small[1] * z[ok], z[ok]], 1)

    def match_pose(self, other, min_inliers=25, ratio=.78):
        """Estimate T (p_other = T p_self) from ORB matches + PnP; returns (T, n_inliers, n_matches) or None."""
        if len(self.des) < 20 or len(other.des) < 20:
            return None
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(self.des, other.des, k=2)
        good = []
        for m in knn:
            if len(m) == 2 and m[0].distance < ratio * m[1].distance:
                good.append(m[0])
        if len(good) < min_inliers:
            return None
        obj = np.array([self.pts[m.queryIdx] for m in good], np.float32)
        img = np.array([other.kp[m.trainIdx] for m in good], np.float32)
        ok = np.isfinite(obj).all(1)
        if int(ok.sum()) < min_inliers:
            return None
        obj = obj[ok]; img = img[ok]
        try:
            res = cv2.solvePnPRansac(obj, img, other.K, None, flags=cv2.SOLVEPNP_EPNP,
                                     reprojectionError=3.0, iterationsCount=300, confidence=0.999)
        except cv2.error:
            return None
        if res is None or not res[0]:
            return None
        rvec, tvec, inl = res[1], res[2], res[3]
        n_inl = 0 if inl is None else int(len(inl))
        if n_inl < min_inliers:
            return None
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj[inl.ravel()], img[inl.ravel()], other.K, None, rvec, tvec)
        except cv2.error:
            pass
        R, _ = cv2.Rodrigues(rvec)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tvec.ravel()
        return T, n_inl, len(good)


def _adjoint(T):
    """6x6 adjoint of a 4x4 SE(3) (ordering rho, phi)."""
    R = T[:3, :3]; t = T[:3, 3]
    A = np.zeros((6, 6)); A[:3, :3] = R; A[:3, 3:] = _hat(t) @ R; A[3:, 3:] = R
    return A


def _left_jac_inv(xi):
    """Inverse left Jacobian of SE(3) (series to 2nd order; residuals are small)."""
    phi = xi[3:]; rho = xi[:3]
    ad = np.zeros((6, 6)); ad[:3, :3] = _hat(phi); ad[:3, 3:] = _hat(rho); ad[3:, 3:] = _hat(phi)
    return np.eye(6) - 0.5 * ad + (1.0 / 12.0) * (ad @ ad)


# --------------------------------------------------------------------------- pose graph
class PoseGraph:
    def __init__(self):
        self.poses = []                 # current estimates
        self.edges = []                 # (i, j, M, w)

    def add_node(self, P):
        self.poses.append(np.asarray(P, float).copy())
        return len(self.poses) - 1

    def add_edge(self, i, j, M, w=1.0):
        self.edges.append((int(i), int(j), np.asarray(M, float), float(w)))

    def optimize(self, max_iter=14, window=300, verbose=False):
        """Rigid pose graph Gauss-Newton with analytic SE(3) Jacobians (sparse normal equations).

        Only the last `window` nodes are free variables (older nodes are frozen): keeps the cost
        bounded for long scans (1000+ keyframes) while every loop closure still relaxes the
        recent trajectory.
        P_k = Exp(delta_k) P_k0 (free k) ; residual_e = w * Log( inv(M) inv(P_i) P_j ) ;
        first free node pinned (10*delta).   Returns (new_poses, r_before, r_after).
        """
        K = len(self.poses); edges = self.edges
        if K < 2 or not edges:
            return [p.copy() for p in self.poses], 0., 0.
        lo = max(0, K - window)
        active = list(range(lo, K))
        amap = {n: k for k, n in enumerate(active)}
        na = len(active)
        P0 = [p.copy() for p in self.poses]
        # edges touching at least one free node (frozen-frozen edges are constant -> ignored)
        E_list = [(e[0], e[1], e[2], e[3]) for e in edges if (e[0] >= lo or e[1] >= lo)]
        E = len(E_list)
        Minvs = [np.linalg.inv(e[2]) for e in E_list]
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import spsolve

        def evaluate(delta):
            P = [p.copy() for p in P0]
            for n in active:
                k = amap[n]
                P[n] = se3_exp(delta[6 * k:6 * k + 6]) @ P0[n]
            Pinv = [np.linalg.inv(p) for p in P]
            r = np.zeros(6 * E + 6)
            rows = []; cols = []; vals = []
            for e, (i, j, M, w) in enumerate(E_list):
                xi = se3_log(Minvs[e] @ Pinv[i] @ P[j])
                r[6 * e:6 * e + 6] = w * xi
                G = w * (_left_jac_inv(xi) @ _adjoint(Pinv[j]))
                ai = amap.get(i); aj = amap.get(j)
                if ai is None and aj is None:
                    continue
                for rr in range(6):
                    for cc in range(6):
                        if ai is not None:
                            rows.append(6 * e + rr); cols.append(6 * ai + cc); vals.append(-G[rr, cc])
                        if aj is not None:
                            rows.append(6 * e + rr); cols.append(6 * aj + cc); vals.append(G[rr, cc])
            r[6 * E:6 * E + 6] = 10.0 * delta[:6]
            for k in range(6):
                rows.append(6 * E + k); cols.append(k); vals.append(10.0)
            J = coo_matrix((vals, (rows, cols)), shape=(6 * E + 6, 6 * na)).tocsc()
            return P, r, J

        delta = np.zeros(6 * na)
        P, r, J = evaluate(delta)
        cost = float(r @ r); r0 = np.sqrt(cost)
        lam = 1e-4
        for it in range(max_iter):
            H = (J.T @ J).tocsc(); g = J.T @ r
            improved = False
            for trial in range(4):
                Hd = H.copy(); dd = Hd.diagonal(); dd[:] = dd + lam; Hd.setdiag(dd)
                try:
                    step = spsolve(Hd, -g)
                except Exception:
                    lam *= 10; continue
                if not np.isfinite(step).all():
                    lam *= 10; continue
                dn = delta + step
                Pn, rn, Jn = evaluate(dn)
                cn = float(rn @ rn)
                if cn < cost:
                    delta = dn; P = Pn; r = rn; J = Jn; cost = cn
                    lam = max(lam * 0.3, 1e-6); improved = True
                    break
                lam *= 10
            if not improved:
                break
            if (r0 - np.sqrt(cost)) < 1e-4 * max(1e-3, r0):
                break
        if verbose:
            print('posegraph GN done (%d active nodes), rms %.4f -> %.4f' % (na, r0, np.sqrt(cost)))
        return P, float(r0), float(np.sqrt(cost))
