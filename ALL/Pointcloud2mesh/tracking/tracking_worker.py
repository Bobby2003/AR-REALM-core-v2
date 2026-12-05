import time
import threading
from queue import Full
from typing import Callable, Optional

from ..common.types import MapPacket
from ..common.timing import FPSCounter, Timer

class TrackingWorker(threading.Thread):
    """
    高优先级 tracking 线程：
    - 永远优先处理最新帧
    - 不追历史
    - 成功结果送 mapping
    """

    def __init__(
        self,
        latest_frame_slot,
        tracker,
        shared_state,
        mapping_queue,
        stop_event,
        sleep_ms=1,
        enable_log=True,
        mapping_stride=1,
        logger=None,
        tracking_enabled_fn: Optional[Callable[[], bool]] = None,
        tracking_result_observer: Optional[Callable[..., None]] = None,
    ):
        super().__init__(daemon=True)
        self.latest_frame_slot = latest_frame_slot
        self.tracker = tracker
        self.shared_state = shared_state
        self.mapping_queue = mapping_queue
        self.stop_event = stop_event
        self.sleep_ms = sleep_ms
        self.enable_log = enable_log
        self.mapping_stride = max(1, int(mapping_stride))
        self.logger = logger

        self._tracking_enabled_fn = tracking_enabled_fn or (lambda: True)
        self._tracking_result_observer = tracking_result_observer

        self.fps_counter = FPSCounter()
        self.processed_frames = 0
        self.pushed_to_mapping = 0
        self.failed_frames = 0
        self.last_frame_id = None

        # 推送建图前的质量拒推统计：跟踪成功但被门控拦下的帧数。
        # 用于发现“tracker 判成功、mapper 收不到包”的静默自锁（历史上因此丢过整段建图）。
        self.quality_rejected = 0
        self._quality_reject_streak = 0
        self._quality_reject_since_log = 0
        self._quality_reject_last_mode = None

        self.last_error = None
        self.last_error_frame_id = None
        self._next_kf_id = 0

    def _log(self, msg: str, level: str = "status", force: bool = False):
        if not self.enable_log:
            return

        if self.logger is None:
            return

        if level == "warning":
            self.logger.warning(msg, force=force)
        elif level == "debug":
            self.logger.debug(msg, force=force)
        elif level == "profile":
            if hasattr(self.logger, "profile"):
                self.logger.profile(msg, force=force)
            else:
                self.logger.status(msg, force=force)
        else:
            self.logger.status(msg, force=force)

    def run(self):
        self._log("started", force=True)

        while not self.stop_event.is_set():
            frame = self.latest_frame_slot.get_latest()

            if frame is None:
                time.sleep(self.sleep_ms / 1000.0)
                continue

            if self.last_frame_id == frame.frame_id:
                time.sleep(self.sleep_ms / 1000.0)
                continue

            if not self._tracking_enabled_fn():
                time.sleep(self.sleep_ms / 1000.0)
                continue

            timer = Timer()
            timer.start()

            try:
                tracking = self.tracker.track(frame)
            except Exception as e:
                self.failed_frames += 1
                self.last_error = repr(e)
                self.last_error_frame_id = getattr(frame, "frame_id", None)
                self._log(
                    f"exception on frame={getattr(frame, 'frame_id', 'unknown')}: {e}",
                    level="warning",
                    force=True,
                )
                continue

            elapsed = timer.stop()
            fps = self.fps_counter.tick()

            self.shared_state.set_latest_tracking(tracking)

            if self._tracking_result_observer is not None:
                try:
                    self._tracking_result_observer(tracking)
                except Exception:
                    pass

            self.processed_frames += 1
            self.last_frame_id = frame.frame_id

            if not tracking.success:
                self.failed_frames += 1

            extras = tracking.extras if tracking.extras is not None else {}

            # 后端 extras 字段名不统一：gpu_icp 用 fitness/inlier_rmse，
            # cpu_rgbd(Tracker) 用 icp_fitness/icp_rmse。统一取值，缺失才用默认。
            fitness = float(extras.get("fitness", extras.get("icp_fitness", 1.0)))
            rmse = float(extras.get("inlier_rmse", extras.get("icp_rmse", 0.0)))
            icp_estimation = extras.get("icp_estimation", "")
            tracker_backend = str(extras.get("tracker_backend", "") or "")

            # 信任 tracker 自己给出的质量结论：tracker 内部（gpu_icp 的
            # fitness/rmse 门控、cpu_rgbd 的 depth ICP）已经据同一批指标判定 success，
            # 此处不再叠加更严的二次门控。历史自锁链条：worker 二次门控拒推 →
            # mapper 收不到包 → local_map 无新点 → tracker 退化 frame-to-frame(阈值放宽)
            # → 轻运动帧落在 [0.12, 0.20) → 又被 worker 静默拒推 → mapper 永久饿死。
            # 注意：此处不再按 backend 分支，否则 cpu_rgbd 会因字段名不同而被误拦。
            mapping_quality_ok = (
                bool(tracking.success) and
                icp_estimation != "icp_failed"
            )

            should_push_mapping = (
                tracking.success and
                mapping_quality_ok and
                (
                    tracking.mode == "init"
                    or (frame.frame_id % self.mapping_stride == 0)
                )
            )

            if tracking.success and not mapping_quality_ok:
                self.quality_rejected += 1
                self._quality_reject_streak += 1
                self._quality_reject_since_log += 1
                mode_changed = self._quality_reject_last_mode != tracking.mode
                self._quality_reject_last_mode = tracking.mode
                # 限流：每 50 次拒推或跟踪模式切换时打一条 warning，避免刷屏又能暴露问题
                if self._quality_reject_since_log >= 50 or mode_changed:
                    self._quality_reject_since_log = 0
                    self._log(
                        "quality reject: "
                        f"frame={frame.frame_id} "
                        f"backend={tracker_backend or 'unknown'} "
                        f"mode={tracking.mode} "
                        f"fitness={fitness:.3f} "
                        f"rmse={rmse:.4f} "
                        f"est={icp_estimation or 'none'} "
                        f"streak={self._quality_reject_streak} "
                        f"total={self.quality_rejected}",
                        level="warning",
                        force=True,
                    )
            else:
                self._quality_reject_streak = 0
                self._quality_reject_last_mode = None
                self._quality_reject_since_log = 0

            if should_push_mapping:
                extras = dict(tracking.extras or {})
                self._next_kf_id += 1
                extras["kf_id"] = self._next_kf_id
                extras["pose_suspect"] = bool(extras.get("pose_suspect", False))
                tracking.extras = extras
                pkt = MapPacket(frame=frame, tracking=tracking)
                # 阻塞直到 mapper 取走更早的包。丢掉中间位姿会让下一次融合相对锚点跳一大段。
                waits = 0
                while not self.stop_event.is_set():
                    try:
                        self.mapping_queue.put_blocking(pkt, timeout=0.05)
                        self.pushed_to_mapping += 1
                        break
                    except Full:
                        waits += 1
                        if waits == 20:
                            self._log(
                                "mapping queue full; tracking waits so intermediate poses are kept",
                                level="warning",
                                force=True,
                            )

            # 控制日志量：不是每帧都狂打
            if self.enable_log and (self.processed_frames % 10 == 0 or not tracking.success):
                if self.logger is not None:
                    # lost 帧必须自带出口原因：此前 TRACKING 行只有 mode/success/score，
                    # 一旦 ODOM 行没开（profile_print_interval 限流），"从某帧起全局 lost"
                    # 就只能靠猜。reason 直接指明是预处理/有效点不足/odometry 失败/平移超限
                    # 中的哪一个，streak 与 ref_resets 一起说明兜底是否已经介入。
                    detail = ""
                    if not tracking.success:
                        tex = tracking.extras or {}
                        detail = (
                            f" reason={tex.get('reason', 'unknown')}"
                            f" streak={tex.get('vo_fail_streak', 0)}"
                            f" ref_resets={tex.get('vo_reference_resets', 0)}"
                            f" vo_degraded={tex.get('vo_degraded', False)}"
                            f" imu_now={tex.get('imu_now', 'na')}"
                            f" imu_win={tex.get('imu_window_n', -1)}"
                            f"/gyro={tex.get('imu_window_gyro', -1)}"
                        )
                    self.logger.tracking_state(
                        f"frame={frame.frame_id} "
                        f"mode={tracking.mode} "
                        f"success={tracking.success} "
                        f"score={tracking.score:.3f} "
                        f"valid={frame.valid_pixel_count} "
                        f"time={elapsed * 1000:.2f}ms "
                        f"fps={fps:.2f}"
                        f"{detail}",
                        frame_id=frame.frame_id,
                        force=not tracking.success,
                    )

        self._log("stopped", force=True)

    def get_stats(self) -> dict:
        return {
            "processed_frames": self.processed_frames,
            "pushed_to_mapping": self.pushed_to_mapping,
            "quality_rejected": self.quality_rejected,
            "failed_frames": self.failed_frames,
            "last_frame_id": self.last_frame_id,
            "fps": self.fps_counter.fps,
            "last_error": self.last_error,
            "last_error_frame_id": self.last_error_frame_id,
        }