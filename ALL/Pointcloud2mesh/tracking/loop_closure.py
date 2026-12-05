"""
cpu_rgbd 上的有界回环。只用 Open3D legacy RANSAC，不用 tensor ICP。

关键帧保存下采样点云和 FPFH。隔若干帧才对少数旧关键帧做一次全局配准。
配准放在后台线程里，跟踪线程只拷贝点，不等待 RANSAC。

成功时只修正当前跟踪位姿，让之后的融合对齐旧表面。
已经写进 TSDF 的体素不会被改写，离开再回来之前叠上的层去不掉。
"""

from __future__ import annotations

import threading

import numpy as np
import open3d as o3d


def _pose_delta(T_new, T_old):
    delta = np.asarray(T_new, dtype=np.float64) @ np.linalg.inv(np.asarray(T_old, dtype=np.float64))
    rotation = delta[:3, :3]
    trace = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(np.degrees(np.arccos(trace)))
    trans = float(np.linalg.norm(delta[:3, 3]))
    return trans, rot_deg


def corrected_pose(T_reg, T_wc_old, T_wc_current, T_wc_at_submit):
    """
    p_old = T_reg @ p_curr。
    提交那一帧应有的 world->camera 是 inv(T_reg) @ T_wc_old。
    之后的实时位姿用同一个右乘修正，避免把排队期间的新运动抹掉。
    """
    T_submit = np.linalg.inv(np.asarray(T_reg, dtype=np.float64)) @ np.asarray(T_wc_old, dtype=np.float64)
    return (
        np.asarray(T_wc_current, dtype=np.float64)
        @ np.linalg.inv(np.asarray(T_wc_at_submit, dtype=np.float64))
        @ T_submit
    )


def _cloud_and_feature(points, voxel_size, max_points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    pcd = pcd.voxel_down_sample(float(voxel_size))
    count = len(pcd.points)
    if count > max_points:
        pcd = pcd.random_down_sample(float(max_points) / float(count))
    if len(pcd.points) < 40:
        return None, None
    radius = float(voxel_size) * 4.0
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=20))
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2.0, max_nn=30),
    )
    return pcd, feature


def register_clouds(source_pcd, source_fpfh, target_pcd, target_fpfh, voxel_size, max_iteration):
    distance = float(voxel_size) * 1.5
    checkers = [
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance),
    ]
    criteria = o3d.pipelines.registration.RANSACConvergenceCriteria(int(max_iteration), 0.999)
    return o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_pcd,
        target_pcd,
        source_fpfh,
        target_fpfh,
        True,
        distance,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,
        checkers,
        criteria,
    )


class CpuLoopClosure:
    def __init__(
        self,
        voxel_size=0.06,
        max_points=800,
        max_keyframes=12,
        min_keyframe_gap=6,
        attempt_interval=20,
        min_keyframe_trans=0.12,
        min_keyframe_rot_deg=10.0,
        ransac_iterations=800,
        min_fitness=0.45,
        max_rmse=0.05,
        min_correction_rot_deg=3.0,
        max_correction_rot_deg=35.0,
        min_correction_trans=0.04,
        max_correction_trans=0.60,
    ):
        self.voxel_size = float(voxel_size)
        self.max_points = int(max_points)
        self.max_keyframes = int(max_keyframes)
        self.min_keyframe_gap = int(min_keyframe_gap)
        self.attempt_interval = max(1, int(attempt_interval))
        self.min_keyframe_trans = float(min_keyframe_trans)
        self.min_keyframe_rot_deg = float(min_keyframe_rot_deg)
        self.ransac_iterations = int(ransac_iterations)
        self.min_fitness = float(min_fitness)
        self.max_rmse = float(max_rmse)
        self.min_correction_rot_deg = float(min_correction_rot_deg)
        self.max_correction_rot_deg = float(max_correction_rot_deg)
        self.min_correction_trans = float(min_correction_trans)
        self.max_correction_trans = float(max_correction_trans)

        self.keyframes = []
        self.last_info = {
            "attempted": False,
            "accepted": False,
            "reason": "idle",
        }
        self._lock = threading.Lock()
        self._busy = False
        self._generation = 0
        self._considers = 0
        self._pending = None

    def reset(self):
        with self._lock:
            self._generation += 1
            self.keyframes.clear()
            self._pending = None
            self._considers = 0
            self._busy = False
            self.last_info = {"attempted": False, "accepted": False, "reason": "reset"}

    def consider(self, pcd, T_wc, frame_id):
        """跟踪线程调用。忙的时候直接返回，不把 RANSAC 堆进跟踪线程。"""
        if pcd is None:
            return
        try:
            points = np.asarray(pcd.points, dtype=np.float64)
        except Exception:
            return
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 80:
            return
        points = np.array(points, dtype=np.float64, copy=True)
        pose = np.array(T_wc, dtype=np.float64, copy=True)
        with self._lock:
            if self._busy:
                return
            self._busy = True
            self._considers += 1
            generation = self._generation
            do_attempt = (self._considers % self.attempt_interval) == 0 and len(self.keyframes) > self.min_keyframe_gap
            targets = [dict(item) for item in self._eligible_targets_unlocked()] if do_attempt else []
        worker = threading.Thread(
            target=self._worker,
            args=(points, pose, int(frame_id), generation, targets),
            daemon=True,
            name="cpu-loop-closure",
        )
        worker.start()

    def apply_pending(self, T_wc_current):
        """把已经算完的修正应用到当前位姿。没有修正时返回 None。"""
        with self._lock:
            pending = self._pending
            self._pending = None
            generation = self._generation
        if pending is None or pending.get("generation") != generation:
            return None
        T_new = corrected_pose(
            pending["T_reg"],
            pending["T_wc_old"],
            T_wc_current,
            pending["T_wc_submit"],
        )
        trans, rot_deg = _pose_delta(T_new, T_wc_current)
        if trans > self.max_correction_trans or rot_deg > self.max_correction_rot_deg:
            self.last_info = {
                "attempted": True,
                "accepted": False,
                "reason": "correction_grew_before_apply",
                "trans": trans,
                "rot_deg": rot_deg,
            }
            return None
        info = dict(pending["info"])
        info["applied_trans"] = trans
        info["applied_rot_deg"] = rot_deg
        self.last_info = info
        return {"T_wc": T_new, "info": info}

    def try_match(self, source_points, source_T, target_points, target_T):
        """同步配准，给测试和一次性核对用。失败时 accepted=False，不编造成功。"""
        try:
            source = _cloud_and_feature(source_points, self.voxel_size, self.max_points)
            target = _cloud_and_feature(target_points, self.voxel_size, self.max_points)
        except Exception as exc:
            return None, {"attempted": True, "accepted": False, "reason": f"feature_failed:{exc!r}"}
        if source[0] is None or target[0] is None:
            return None, {"attempted": True, "accepted": False, "reason": "too_few_points"}
        try:
            result = register_clouds(
                source[0],
                source[1],
                target[0],
                target[1],
                self.voxel_size,
                self.ransac_iterations,
            )
        except Exception as exc:
            return None, {"attempted": True, "accepted": False, "reason": f"ransac_failed:{exc!r}"}
        return self._accept_result(result, target_T, source_T)

    def _eligible_targets_unlocked(self):
        if len(self.keyframes) <= self.min_keyframe_gap:
            return []
        eligible = self.keyframes[: len(self.keyframes) - self.min_keyframe_gap]
        if not eligible:
            return []
        picks = [eligible[0], eligible[len(eligible) // 2], eligible[-1]]
        unique = []
        seen = set()
        for item in picks:
            marker = id(item)
            if marker in seen:
                continue
            seen.add(marker)
            unique.append(item)
        return unique[:3]

    def _worker(self, points, pose, frame_id, generation, targets):
        try:
            with self._lock:
                if generation != self._generation:
                    return
            cloud = _cloud_and_feature(points, self.voxel_size, self.max_points)
            if cloud[0] is None:
                return
            self._maybe_store_keyframe(cloud[0], cloud[1], pose, frame_id, generation)
            best = None
            best_info = None
            for target in targets:
                if target.get("pcd") is None or target.get("fpfh") is None:
                    continue
                try:
                    result = register_clouds(
                        cloud[0],
                        cloud[1],
                        target["pcd"],
                        target["fpfh"],
                        self.voxel_size,
                        self.ransac_iterations,
                    )
                except Exception as exc:
                    self.last_info = {
                        "attempted": True,
                        "accepted": False,
                        "reason": f"ransac_failed:{exc!r}",
                        "frame_id": frame_id,
                    }
                    continue
                corrected, info = self._accept_result(result, target["T_wc"], pose)
                info["frame_id"] = frame_id
                info["target_frame_id"] = target.get("frame_id")
                if corrected is None:
                    best_info = info
                    continue
                best = {
                    "generation": generation,
                    "T_reg": np.asarray(result.transformation, dtype=np.float64),
                    "T_wc_old": np.asarray(target["T_wc"], dtype=np.float64),
                    "T_wc_submit": pose,
                    "info": info,
                }
                best_info = info
                break
            with self._lock:
                if generation != self._generation:
                    return
                if best is not None:
                    self._pending = best
                if best_info is not None:
                    self.last_info = best_info
        except Exception as exc:
            self.last_info = {
                "attempted": True,
                "accepted": False,
                "reason": f"worker_failed:{exc!r}",
                "frame_id": frame_id,
            }
        finally:
            with self._lock:
                if generation == self._generation:
                    self._busy = False

    def _maybe_store_keyframe(self, pcd, feature, pose, frame_id, generation):
        with self._lock:
            if generation != self._generation:
                return
            if self.keyframes:
                trans, rot_deg = _pose_delta(pose, self.keyframes[-1]["T_wc"])
                if trans < self.min_keyframe_trans and rot_deg < self.min_keyframe_rot_deg:
                    return
            self.keyframes.append(
                {
                    "pcd": pcd,
                    "fpfh": feature,
                    "T_wc": np.array(pose, dtype=np.float64, copy=True),
                    "frame_id": int(frame_id),
                }
            )
            if len(self.keyframes) > self.max_keyframes:
                del self.keyframes[: len(self.keyframes) - self.max_keyframes]

    def _accept_result(self, result, T_wc_old, T_wc_submit):
        fitness = float(getattr(result, "fitness", 0.0))
        rmse = float(getattr(result, "inlier_rmse", 1.0))
        info = {
            "attempted": True,
            "accepted": False,
            "fitness": fitness,
            "rmse": rmse,
            "reason": "weak_match",
        }
        if fitness < self.min_fitness or rmse > self.max_rmse:
            return None, info
        T_reg = np.asarray(result.transformation, dtype=np.float64)
        if T_reg.shape != (4, 4) or not np.all(np.isfinite(T_reg)):
            info["reason"] = "bad_transform"
            return None, info
        T_corrected = corrected_pose(T_reg, T_wc_old, T_wc_submit, T_wc_submit)
        trans, rot_deg = _pose_delta(T_corrected, T_wc_submit)
        info["trans"] = trans
        info["rot_deg"] = rot_deg
        wild = trans > self.max_correction_trans or rot_deg > self.max_correction_rot_deg
        useful = trans >= self.min_correction_trans or rot_deg >= self.min_correction_rot_deg
        if wild or not useful:
            info["reason"] = "correction_out_of_range"
            return None, info
        info["accepted"] = True
        info["reason"] = "loop_closed"
        return T_corrected, info
