"""点云 ICP 跟踪器：直接用第一步清洗后的点云做帧间 ICP。

与工作区 RGBD tracker 的区别：
- 不再需要 RGBD preprocessor / 深度图缩放，直接吃点云（相机系，带法线）；
- 多尺度 ICP（0.50 -> 0.20 -> 0.08 对应距离）+ point-to-plane；
- 质量门（fitness/rmse/单帧跳变），失败时保持上一帧位姿；
- 输出 T_wc（world->camera）与 TrackingResult 兼容。
"""
from __future__ import annotations

import time

import numpy as np
import open3d as o3d

from Pointcloud2mesh.common.types import TrackingResult


class PointCloudTracker:
    def __init__(
        self,
        stages=((0.30, 8), (0.12, 10)),
        min_fitness: float = 0.30,
        max_rmse: float = 0.05,
        max_delta_trans: float = 0.20,
        max_delta_rot_deg: float = 20.0,
    ):
        self.stages = list(stages)
        self.min_fitness = float(min_fitness)
        self.max_rmse = float(max_rmse)
        self.max_delta_trans = float(max_delta_trans)
        self.max_delta_rot_deg = float(max_delta_rot_deg)
        self.T_wc = np.eye(4, dtype=np.float64)
        self.prev_pcd: o3d.geometry.PointCloud | None = None
        self.track_ms = 0.0
        self.success_count = 0
        self.fail_count = 0

    @staticmethod
    def _rot_deg(R: np.ndarray) -> float:
        c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
        return float(np.degrees(np.arccos(c)))

    def track(self, pts_cam: np.ndarray, normals_cam: np.ndarray,
              frame_id: int, timestamp: float) -> TrackingResult:
        t0 = time.perf_counter()
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_cam.astype(np.float64))
        pcd.normals = o3d.utility.Vector3dVector(normals_cam.astype(np.float64))
        # ICP 前降采样（全分辨率点云做 ICP 太慢；voxel 0.04 保留结构即可）
        if len(pcd.points) > 6000:
            pcd = pcd.voxel_down_sample(0.04)
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.12, max_nn=20))
        if self.prev_pcd is None:
            self.prev_pcd = pcd
            self.T_wc = np.eye(4)
            self.track_ms = (time.perf_counter() - t0) * 1000.0
            return TrackingResult(frame_id=frame_id, timestamp=timestamp, success=True,
                                  T_wc=self.T_wc.copy(), score=1.0, mode="init")
        T = np.eye(4)
        r = None
        for max_corr, iters in self.stages:
            try:
                r = o3d.pipelines.registration.registration_icp(
                    pcd, self.prev_pcd, max_corr, T,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iters),
                )
                T = r.transformation
            except Exception:
                break
        self.track_ms = (time.perf_counter() - t0) * 1000.0
        if r is None or r.fitness < self.min_fitness or r.inlier_rmse > self.max_rmse:
            self.fail_count += 1
            return TrackingResult(frame_id=frame_id, timestamp=timestamp, success=False,
                                  T_wc=self.T_wc.copy(), score=0.0, mode="lost",
                                  extras={"fitness": 0.0, "rmse": 0.0,
                                          "reason": "icp_rejected"})
        delta_t = float(np.linalg.norm(T[:3, 3]))
        delta_rot = self._rot_deg(T[:3, :3])
        if delta_t > self.max_delta_trans or delta_rot > self.max_delta_rot_deg:
            self.fail_count += 1
            return TrackingResult(frame_id=frame_id, timestamp=timestamp, success=False,
                                  T_wc=self.T_wc.copy(), score=0.0, mode="lost",
                                  extras={"fitness": float(r.fitness), "rmse": float(r.inlier_rmse),
                                          "reason": "jump_rejected", "delta_t": delta_t,
                                          "delta_rot": delta_rot})
        # T: 当前点云 -> 上一帧相机系  =>  T_wc_cur = T @ T_wc_prev
        self.T_wc = T @ self.T_wc
        self.prev_pcd = pcd
        self.success_count += 1
        return TrackingResult(frame_id=frame_id, timestamp=timestamp, success=True,
                              T_wc=self.T_wc.copy(), score=float(r.fitness), mode="tracking",
                              extras={"fitness": float(r.fitness),
                                      "rmse": float(r.inlier_rmse),
                                      "delta_t": delta_t, "delta_rot": delta_rot})

