"""建图位姿门限：远离上次融合锚点的包一直跳过，小步长逐帧融合。"""

import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_PARENT = CURRENT_DIR.parent.parent
sys.path.insert(0, str(PACKAGE_PARENT))

from Pointcloud2mesh.common.queue_utils import BoundedDropQueue
from Pointcloud2mesh.common.types import MapPacket, RGBDFrame, TrackingResult
from Pointcloud2mesh.config import PipelineConfig
from Pointcloud2mesh.imu.onboard_relative import relative_camera_motion, summarize_interval
from Pointcloud2mesh.mapping.mapper import Mapper
from Pointcloud2mesh.pipeline_api import build_mapper, build_tracker, local_map_required
from Pointcloud2mesh.tracking.loop_closure import CpuLoopClosure, corrected_pose
from Pointcloud2mesh.tracking.tracker import Tracker


H = 24
W = 32


class CaptureLogger:
    def __init__(self):
        self.warnings = []
        self.mapping = []

    def warning(self, message, frame_id=None, force=True):
        self.warnings.append(message)

    def mapping_state(self, message, frame_id=None, force=False):
        self.mapping.append(message)

    def profile(self, message, frame_id=None, force=False):
        return None


def yaw_pose(deg):
    th = np.deg2rad(deg)
    c = float(np.cos(th))
    s = float(np.sin(th))
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0] = c
    pose[0, 2] = s
    pose[2, 0] = -s
    pose[2, 2] = c
    return pose


def trans_pose(z_m):
    pose = np.eye(4, dtype=np.float64)
    pose[2, 3] = float(z_m)
    return pose


def make_mapper(logger):
    mapper = Mapper(
        width=W,
        height=H,
        fx=20.0,
        fy=20.0,
        cx=W / 2.0,
        cy=H / 2.0,
        depth_scale=1000.0,
        depth_trunc=3.0,
        integrate_only_when_motion=True,
        min_integrate_rot_deg=0.30,
        max_integrate_rot_deg=6.0,
        min_integrate_trans_m=0.0008,
        mesh_update_interval=10**9,
        max_mapping_pose_jump_trans=0.08,
        max_mapping_pose_jump_rot_deg=12.0,
        logger=logger,
    )
    # 跳过「还没有 mesh 就强制融合」的启动分支，让运动门限生效。
    mapper.last_mesh = object()
    return mapper


def make_packet(frame_id, pose, vo_rot=0.0, trans_norm=0.0, extras=None):
    color = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 1000, dtype=np.uint16)
    mask = np.ones((H, W), dtype=np.uint8)
    frame = RGBDFrame(
        frame_id=frame_id,
        device_timestamp=frame_id * 0.03,
        host_timestamp=frame_id * 0.03,
        color=color,
        depth=depth,
        mask=mask,
    )
    payload = {
        "vo_rot_deg": float(vo_rot),
        "translation_norm": float(trans_norm),
    }
    if extras:
        payload.update(extras)
    tracking = TrackingResult(
        frame_id=frame_id,
        timestamp=frame.device_timestamp,
        success=True,
        T_wc=pose,
        mode="tracking",
        extras=payload,
    )
    return MapPacket(frame=frame, tracking=tracking)


def gate_reason(snapshot):
    info = snapshot.map_data.get("pose_gate_info")
    if not info:
        return None
    return info.get("reason")


def test_small_steps_integrate_without_reanchor():
    logger = CaptureLogger()
    mapper = make_mapper(logger)
    snap = mapper.update(make_packet(0, yaw_pose(0.0), vo_rot=0.5))
    assert snap.map_data["integrated"] is True

    for step in range(1, 7):
        snap = mapper.update(make_packet(step, yaw_pose(step * 2.0), vo_rot=2.0))
        assert snap.map_data["integrated"] is True, step
        assert gate_reason(snap) == "ok"
    assert mapper.integrated_frames == 7
    assert mapper.mapping_pose_reject_count == 0
    assert logger.warnings == []
    assert all("pose re-anchor" not in line for line in logger.mapping)


def test_motion_gate_then_large_gap_stays_rejected():
    logger = CaptureLogger()
    mapper = make_mapper(logger)
    mapper.update(make_packet(0, yaw_pose(0.0), vo_rot=0.5))
    frame_id = 0
    for step in range(1, 31):
        frame_id += 1
        snap = mapper.update(make_packet(frame_id, yaw_pose(step * 0.5), vo_rot=0.1))
        assert snap.map_data["integrated"] is False, step
    assert mapper.integrated_frames == 1
    assert mapper.mapping_pose_reject_count == 0

    frame_id += 1
    snap = mapper.update(make_packet(frame_id, yaw_pose(15.4), vo_rot=0.4))
    assert snap.map_data["integrated"] is False
    assert gate_reason(snap) == "mapping_pose_jump"
    assert mapper.integrated_frames == 1
    assert mapper.mapping_pose_reject_count == 1
    assert "pose re-anchor" not in " ".join(logger.mapping)


def test_teleport_stays_rejected_until_back_near_anchor():
    logger = CaptureLogger()
    mapper = make_mapper(logger)

    mapper.update(make_packet(0, yaw_pose(0.0), vo_rot=0.5))
    for frame_id, yaw in ((1, 30.0), (2, 30.4), (3, 31.0), (4, 30.0)):
        snap = mapper.update(make_packet(frame_id, yaw_pose(yaw), vo_rot=0.4))
        assert snap.map_data["integrated"] is False
        assert gate_reason(snap) == "mapping_pose_jump"
    assert mapper.integrated_frames == 1
    assert mapper.mapping_pose_reject_count == 4
    assert logger.mapping == []

    snap = mapper.update(make_packet(5, yaw_pose(4.0), vo_rot=4.0))
    assert snap.map_data["integrated"] is False
    assert gate_reason(snap) == "mapping_pose_jump"
    assert snap.map_data["gap_state"] == "PENDING_GAP"
    assert mapper.integrated_frames == 1
    assert mapper.mapping_pose_reject_count == 5
    assert np.allclose(mapper.last_integrated_T_wc, yaw_pose(0.0))

    snap = mapper.update(make_packet(6, yaw_pose(1.5), vo_rot=1.5))
    assert snap.map_data["integrated"] is True
    assert gate_reason(snap) in ("gap_recovered", "gap_recovered_large")
    assert mapper.integrated_frames == 2


def test_translation_chain_and_far_steps_stay_skipped():
    logger = CaptureLogger()
    mapper = make_mapper(logger)
    mapper.update(make_packet(0, trans_pose(0.0), trans_norm=0.01))
    z = 0.0
    frame_id = 0
    while z < 0.06 - 1e-9:
        z += 0.02
        frame_id += 1
        snap = mapper.update(make_packet(frame_id, trans_pose(z), trans_norm=0.02))
        assert snap.map_data["integrated"] is True, z
        assert gate_reason(snap) == "ok"
    assert mapper.integrated_frames == 4

    for extra in (0.20, 0.21, 0.22):
        frame_id += 1
        snap = mapper.update(make_packet(frame_id, trans_pose(extra), trans_norm=0.01))
        assert snap.map_data["integrated"] is False
        assert gate_reason(snap) == "mapping_pose_jump"
    assert mapper.integrated_frames == 4
    assert mapper.mapping_pose_reject_count == 3


def test_one_packet_translation_teleport_is_rejected():
    logger = CaptureLogger()
    mapper = make_mapper(logger)
    mapper.update(make_packet(0, trans_pose(0.0), trans_norm=0.01))
    snap = mapper.update(make_packet(1, trans_pose(0.15), trans_norm=0.01))
    assert snap.map_data["integrated"] is False
    assert gate_reason(snap) == "mapping_pose_jump"
    assert mapper.integrated_frames == 1


def test_continuous_integrate_does_not_reanchor():
    logger = CaptureLogger()
    mapper = make_mapper(logger)
    for i in range(20):
        snap = mapper.update(make_packet(i, yaw_pose(i * 0.8), vo_rot=0.5))
        assert snap.map_data["integrated"] is True
        assert gate_reason(snap) in ("first_integrated_pose", "ok")
    assert mapper.integrated_frames == 20
    assert mapper.mapping_pose_reject_count == 0
    assert logger.warnings == []


def test_failed_tracking_does_not_cross_the_gap():
    mapper = make_mapper(CaptureLogger())
    mapper.last_integrated_T_wc = yaw_pose(0.0)
    mapper.last_received_T_wc = yaw_pose(29.6)
    ok, info = mapper._check_mapping_pose_jump(
        yaw_pose(30.0),
        frame_id=1,
        tracking_success=False,
    )
    assert ok is False
    assert info["reason"] == "mapping_pose_jump"
    assert np.allclose(mapper.last_integrated_T_wc, yaw_pose(0.0))


def test_imu_residual_skip_does_not_integrate():
    mapper = make_mapper(CaptureLogger())
    mapper.update(make_packet(0, yaw_pose(0.0), vo_rot=0.5))
    snap = mapper.update(
        make_packet(
            1,
            yaw_pose(2.0),
            vo_rot=2.0,
            extras={"imu_residual_skip": True},
        )
    )
    assert snap.map_data["integrated"] is False
    assert snap.map_data["reason"] == "imu_residual_skip"
    assert mapper.integrated_frames == 1
    assert np.allclose(mapper.last_integrated_T_wc, yaw_pose(0.0))


def test_tracking_lost_and_vo_recovery_do_not_move_anchor():
    mapper = make_mapper(CaptureLogger())
    mapper.update(make_packet(0, yaw_pose(0.0), vo_rot=0.5))
    lost = make_packet(1, yaw_pose(20.0), vo_rot=1.0)
    lost.tracking.success = False
    snap = mapper.update(lost)
    assert snap.map_data["integrated"] is False
    assert np.allclose(mapper.last_integrated_T_wc, yaw_pose(0.0))

    frozen = mapper.update(
        make_packet(2, yaw_pose(3.0), vo_rot=1.0, extras={"vo_degraded": True})
    )
    assert frozen.map_data["integrated"] is False
    recovered = mapper.update(
        make_packet(3, yaw_pose(25.0), vo_rot=1.0, extras={"vo_recovered": True})
    )
    assert recovered.map_data["integrated"] is False
    assert gate_reason(recovered) == "mapping_pose_jump"
    assert np.allclose(mapper.last_integrated_T_wc, yaw_pose(0.0))


def test_local_map_follows_backend():
    cfg = PipelineConfig()
    assert local_map_required(cfg) is True
    cfg.tracking.tracking_backend = "cpu_rgbd"
    assert local_map_required(cfg) is False
    cfg.tracking.enable_local_map = True
    assert local_map_required(cfg) is True
    cfg.tracking.tracking_backend = "gpu_icp"
    cfg.tracking.enable_local_map = False
    assert local_map_required(cfg) is False


def test_config_is_the_only_threshold_source():
    cfg = PipelineConfig()
    assert cfg.tracking.max_rotation_deg_per_frame == 15.0
    assert cfg.tracking.max_translation_per_frame == 0.35
    assert cfg.tracking.max_translation_when_rotating == 0.15
    assert cfg.tracking.max_translation_when_rotating < cfg.tracking.max_translation_per_frame
    assert cfg.mapping.max_integrate_rot_deg == 8.0
    assert cfg.mapping.max_mapping_pose_jump_rot_deg == 22.5
    assert cfg.mapping.max_mapping_pose_jump_trans == 0.55
    assert cfg.mapping.MAX_GAP_FRAMES == 30
    assert cfg.mapping.MAX_GAP_SECONDS == 3.0
    assert cfg.mapping.MAX_DIRTY_BLOCKS == 4096
    assert cfg.mapping.gap_resume_trans_m == 0.02
    assert cfg.mapping.gap_resume_rot_deg == 2.0
    assert cfg.tracking.output_mapping_stride == 1
    assert cfg.mapping.queue_size == 64

    center = (PACKAGE_PARENT / "Center_pipeline.py").read_text(encoding="utf-8")
    assert "cfg.tracking.max_rotation_deg_per_frame" not in center
    assert "cfg.tracking.max_translation_per_frame" not in center

    cfg.mapping.max_integrate_rot_deg = 7.25
    with tempfile.TemporaryDirectory() as tmp:
        cfg.mapping.model_dir = tmp
        mapper = build_mapper(cfg)
    assert mapper.max_integrate_rot_deg == 7.25

    cfg.tracking.tracking_backend = "cpu_rgbd"
    tracker = build_tracker(cfg)
    assert tracker.imu_manager is None
    assert tracker.max_rotation_deg_per_frame == 15.0
    assert tracker.max_translation_per_frame == 0.35
    assert tracker.max_translation_when_rotating == 0.15


def test_rotation_dominant_translation_cap_is_stricter():
    tracker = Tracker(
        max_rotation_deg_per_frame=8.0,
        rotation_dominant_angle_deg=8.0,
        max_translation_when_rotating=0.03,
        max_translation_per_frame=0.05,
        min_translation_per_frame=0.0001,
        min_info_trace=1.0e5,
    )
    assert tracker._translation_decision(0.04, 0.0, 1.0e5)[0] == "accept"
    assert tracker._translation_decision(0.06, 0.0, 1.0e5)[0] == "reject_frame"
    decision, cap = tracker._translation_decision(0.04, 8.0, 1.0e5)
    assert decision == "zero"
    assert cap == 0.03
    decision, cap = tracker._translation_decision(0.02, 8.0, 1.0e5)
    assert decision == "accept"
    assert cap == 0.03
    assert tracker._translation_decision(0.09, 8.0, 1.0e5)[0] == "zero"
    assert tracker._gyro_bridge_ok(6.0, prior_ok=True, serial_ok=False) is True
    assert tracker._gyro_bridge_ok(9.0, prior_ok=True, serial_ok=False) is False
    assert tracker._gyro_bridge_ok(4.0, prior_ok=False, serial_ok=False) is False


def test_accel_is_not_integrated_and_gravity_locks_pitch():
    samples = []
    for i in range(1, 6):
        t_us = int(i * 20_000)
        samples.append({"kind": "gyro", "t_us": t_us, "xyz": (0.0, 0.0, 0.2)})
        samples.append({"kind": "accel", "t_us": t_us, "xyz": (0.0, 20.0, 0.0)})
    transform, info = relative_camera_motion(samples, 0.0, 0.1)
    assert transform is not None
    assert np.allclose(transform[:3, 3], 0.0)
    assert info["imu_init_trans_m"] == 0.0
    assert info["imu_init_used"] is True

    still = []
    for i in range(1, 4):
        t_us = int(i * 10_000)
        still.append({"kind": "gyro", "t_us": t_us, "xyz": (0.0, 0.0, 0.01)})
        still.append({"kind": "accel", "t_us": t_us, "xyz": (0.0, 9.81, 0.0)})
    summary = summarize_interval(still, 0.0, 0.05)
    assert summary["stationary"] is True
    moving = summarize_interval(
        [{"kind": "gyro", "t_us": 10000, "xyz": (0.0, 2.0, 0.0)},
         {"kind": "gyro", "t_us": 20000, "xyz": (0.0, 2.0, 0.0)},
         {"kind": "accel", "t_us": 15000, "xyz": (0.0, 9.81, 0.0)}],
        0.0,
        0.05,
    )
    assert moving["stationary"] is False

    tracker = Tracker()
    tracker.T_c_w = np.eye(4, dtype=np.float64)
    level = {
        "stationary": True,
        "accel_mean": np.array([0.0, 9.81, 0.0]),
        "accel_mean_norm": 9.81,
        "gyro_max_rad_s": 0.01,
    }
    assert tracker._apply_gravity_lock(level) == 0.0
    pitch = np.deg2rad(10.0)
    c = float(np.cos(pitch))
    s = float(np.sin(pitch))
    tracker.T_c_w[:3, :3] = np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float64,
    )
    applied = tracker._apply_gravity_lock(level)
    assert applied > 5.0
    predicted = tracker.T_c_w[:3, :3] @ tracker._gravity_world
    predicted = predicted / np.linalg.norm(predicted)
    assert np.dot(predicted, np.array([0.0, 1.0, 0.0])) > 0.999


def test_mapping_queue_keeps_order_when_full():
    queue = BoundedDropQueue(maxsize=1)
    queue.put_blocking("first", timeout=0.2)
    holder = []

    def try_second():
        try:
            queue.put_blocking("second", timeout=0.15)
            holder.append("put")
        except Exception as exc:
            holder.append(type(exc).__name__)

    thread = threading.Thread(target=try_second)
    thread.start()
    thread.join()
    assert holder == ["Full"]
    assert queue.get(timeout=0.2) == "first"
    ordered = BoundedDropQueue(maxsize=2)
    ordered.put_blocking("a", timeout=0.2)
    ordered.put_blocking("b", timeout=0.2)
    assert ordered.get(timeout=0.2) == "a"
    assert ordered.get(timeout=0.2) == "b"


def test_loop_closure_recovers_a_known_offset():
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, 36), np.linspace(0.0, 0.8, 30))
    zs = 0.12 * np.sin(4.0 * xs) * np.cos(3.0 * ys)
    zs = zs + 0.08 * (xs > 0.62) * (ys > 0.45)
    source = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    delta = yaw_pose(15.0)
    delta[0, 3] = 0.10
    homo = np.concatenate([source, np.ones((source.shape[0], 1))], axis=1)
    target = (delta @ homo.T).T[:, :3]

    closure = CpuLoopClosure(
        voxel_size=0.04,
        max_points=3000,
        ransac_iterations=4000,
        min_fitness=0.25,
        max_rmse=0.08,
    )
    corrected, info = closure.try_match(source, np.eye(4), target, np.eye(4))
    assert info.get("accepted") is True, info
    assert corrected is not None
    got = np.linalg.inv(corrected)
    assert abs(tracker_rot_deg(got[:3, :3]) - 15.0) < 5.0
    assert abs(float(np.linalg.norm(got[:3, 3])) - 0.10) < 0.05

    current = yaw_pose(4.0) @ delta
    updated = corrected_pose(np.linalg.inv(corrected), np.eye(4), current, delta)
    # corrected_pose(T_reg, old, current, submit) with T_reg = inv(corrected)
    # is checked against the direct formula below.
    direct = current @ np.linalg.inv(delta) @ corrected
    assert np.allclose(updated, direct)


def tracker_rot_deg(rotation):
    trace = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(trace)))


def main():
    test_small_steps_integrate_without_reanchor()
    test_motion_gate_then_large_gap_stays_rejected()
    test_teleport_stays_rejected_until_back_near_anchor()
    test_translation_chain_and_far_steps_stay_skipped()
    test_one_packet_translation_teleport_is_rejected()
    test_continuous_integrate_does_not_reanchor()
    test_failed_tracking_does_not_cross_the_gap()
    test_imu_residual_skip_does_not_integrate()
    test_tracking_lost_and_vo_recovery_do_not_move_anchor()
    test_local_map_follows_backend()
    test_config_is_the_only_threshold_source()
    test_rotation_dominant_translation_cap_is_stricter()
    test_accel_is_not_integrated_and_gravity_locks_pitch()
    test_mapping_queue_keeps_order_when_full()
    test_loop_closure_recovers_a_known_offset()
    print("mapping pose reanchor tests passed")


if __name__ == "__main__":
    main()
