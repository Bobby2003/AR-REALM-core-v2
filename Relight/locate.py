"""Locate a live camera frame against the keyframe database (visual relocalisation).

    locator = Locator()
    out = locator.locate(img_bgr, hfov_deg=90)
    # -> dict(ok=bool, kf=int, inliers=int, matches=int, pose=4x4 list or None)

Pipeline: tiny-image retrieval (64x40 correlation) -> ORB match against the top few
keyframes -> PnP-RANSAC using the keyframes' depth back-projection -> camera pose in the
same world frame the viewer uses.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent


class Locator:
    def __init__(self, db=None):
        d = np.load(str(db or (HERE / 'out/locdb.npz')))
        self.kf = d['kf']
        self.tiny = d['tiny']
        self.n = len(self.kf)
        self.kps = [d['kp_%d' % i] for i in range(self.n)]
        self.desc = [d['desc_%d' % i] for i in range(self.n)]
        self.w3 = [d['w3_%d' % i] for i in range(self.n)]
        self.orb = cv2.ORB_create(nfeatures=1500, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def locate(self, img_bgr, hfov_deg=90.0, topk=6, min_matches=20):
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        g640 = cv2.resize(gray, (640, 400))
        tiny = cv2.resize(g640, (64, 40)).astype(np.float32)
        tiny = (tiny - tiny.mean()) / (tiny.std() + 1e-6)
        sim = self.tiny @ tiny.ravel() / 2560.
        cand = np.argsort(-sim)[:topk]
        kps_q, desc_q = self.orb.detectAndCompute(g640, None)
        if desc_q is None or len(kps_q) < 12:
            return dict(ok=False, why='few query features')
        pts_q = np.array([kp.pt for kp in kps_q], np.float32)
        best = None
        for ci in cand:
            try:
                m = self.matcher.knnMatch(desc_q, self.desc[ci], k=2)
            except cv2.error:
                continue
            good = [a for a, b in m if a.distance < 0.75 * b.distance and a.distance < 64]
            if best is None or len(good) > len(best[1]):
                best = (int(ci), good)
        if best is None or len(best[1]) < min_matches:
            return dict(ok=False, why='not enough good matches', matches=0 if best is None else len(best[1]))
        ci, good = best
        qi = np.array([g.queryIdx for g in good])
        ki = np.array([g.trainIdx for g in good])
        w3 = self.w3[ci][ki]
        p2 = pts_q[qi]
        valid = np.abs(w3).sum(1) > 1e-6
        if valid.sum() < 12:
            return dict(ok=False, why='no 3D points', matches=len(good))
        w3 = w3[valid].astype(np.float64); p2 = p2[valid].astype(np.float64)
        fx = (w / 2.) / np.tan(np.deg2rad(hfov_deg) / 2.)
        K = np.array([[fx, 0, w / 2.], [0, fx, h / 2.], [0, 0, 1.]], np.float64)
        try:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(w3, p2, K, None, iterationsCount=300,
                                                     reprojectionError=4., flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return dict(ok=False, why='pnp failed', matches=len(good))
        if not ok or inl is None or len(inl) < 10:
            return dict(ok=False, why='pnp few inliers', matches=len(good),
                        inliers=0 if inl is None else int(len(inl)))
        rvec, tvec = cv2.solvePnPRefineLM(w3[inl[:, 0]], p2[inl[:, 0]], K, None, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        # world->cam (R, t); camera centre C = -R^T t ; C2W rotation = R^T
        Rwc = R.T
        C = (-R.T @ tvec).ravel()
        pose = np.eye(4)
        pose[:3, :3] = Rwc
        pose[:3, 3] = C
        return dict(ok=True, kf=int(self.kf[ci]), inliers=int(len(inl)), matches=int(len(good)),
                    score=float(sim[ci]), pose=pose.tolist(),
                    depth_med=float(np.median(np.linalg.norm(w3[inl[:, 0]] - C, axis=1))))
