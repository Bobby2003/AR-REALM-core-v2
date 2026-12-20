"""
Orbbec Gemini 336L：彩色 + 对齐深度 + 机内 IMU。

深度默认硬件对齐到彩色（D2C）。IMU 在同一条 Pipeline 的回调里缓存，
避免只在 30fps 视频帧上丢中间样本。get_rgb_and_depth() 仍按视频帧拉取，
并附带该帧时刻附近的加速度计 / 陀螺仪。
"""

import os
import threading
import time
from collections import deque

import cv2
import numpy as np

from pyorbbecsdk import (
    AlignFilter,
    Config,
    OBAccelFullScaleRange,
    OBAlignMode,
    OBFormat,
    OBFrameAggregateOutputMode,
    OBGyroFullScaleRange,
    OBGyroSampleRate,
    OBSensorType,
    OBStreamType,
    Pipeline,
)


_IMU_RATE = {
    50: OBGyroSampleRate.SAMPLE_RATE_50_HZ,
    100: OBGyroSampleRate.SAMPLE_RATE_100_HZ,
    200: OBGyroSampleRate.SAMPLE_RATE_200_HZ,
    500: OBGyroSampleRate.SAMPLE_RATE_500_HZ,
    1000: OBGyroSampleRate.SAMPLE_RATE_1_KHZ,
}


def _imu_rate(hz: int):
    return _IMU_RATE.get(int(hz), OBGyroSampleRate.SAMPLE_RATE_200_HZ)


def _color_to_rgb(frame) -> np.ndarray:
    h = int(frame.get_height())
    w = int(frame.get_width())
    fmt = frame.get_format()
    raw = np.frombuffer(frame.get_data(), dtype=np.uint8)
    if fmt == OBFormat.RGB:
        return raw.reshape((h, w, 3)).copy()
    if fmt == OBFormat.BGR:
        bgr = raw.reshape((h, w, 3))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if fmt == OBFormat.MJPG:
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("MJPG decode failed")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if fmt in (OBFormat.YUYV, OBFormat.YUY2):
        yuv = raw.reshape((h, w, 2))
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_YUY2)
    raise RuntimeError(f"unsupported color format: {fmt}")


def _depth_to_mm(frame) -> np.ndarray:
    h = int(frame.get_height())
    w = int(frame.get_width())
    depth = np.frombuffer(frame.get_data(), dtype=np.uint16).reshape((h, w)).copy()
    scale = float(frame.get_depth_scale())
    if scale not in (0.0, 1.0):
        depth = np.clip(depth.astype(np.float32) * scale, 0, 65535).astype(np.uint16)
    return depth


class Gemini336LScanner:
    """
    给 InputAdapter.get_rgb_and_depth() 用的相机。

    返回字典字段：
    frame_id, timestamp（微秒）, color_rgb（RGB uint8）, depth（uint16 毫米）,
    final_mask, raw_depth, imu, imu_samples, frame_info

    imu_samples 是上一帧彩色/深度时间戳之后、本帧之前的机内加速度计和陀螺仪，
    轴与相机一致（X 右、Y 下、Z 前），供视觉配准做初始位姿。
    """

    def __init__(
        self,
        width=1280,
        height=800,
        fps=None,
        # 2026-11-16：彩色默认 30fps。实测 60fps 时 1280x800 RGB 约 184MB/s，
        # 加上深度后 USB3 实际带宽不够，驱动把整条 pipeline 降到 10~15fps；
        # OrbbecViewer 用 30fps 彩色时能跑满 30fps。
        color_fps=30,
        depth_fps=30,
        imu_hz=200,
        align="hw",
        min_depth_mm=170,
        max_depth_mm=20000,
        depth_preset: str | None = "High Accuracy",
    ):
        self.req_width = int(width)
        self.req_height = int(height)
        # 彩色 60、深度 30。单个 fps 不再把两路收成同一个帧率。
        if fps is not None:
            print(
                f"[Gemini336L] ignore shared fps={fps}; "
                f"color={int(color_fps)} depth={int(depth_fps)}",
                flush=True,
            )
        self.color_fps = int(color_fps)
        self.depth_fps = int(depth_fps)
        self.imu_hz = int(imu_hz)
        self.align = str(align).strip().lower()
        self.min_depth_mm = int(min_depth_mm)
        self.max_depth_mm = int(max_depth_mm)
        self.depth_preset = depth_preset

        self.pipeline = None
        self.align_filter = None
        self.initialized = False

        self.fx = 0.0
        self.fy = 0.0
        self.cx = 0.0
        self.cy = 0.0
        self.width = self.req_width
        self.height = self.req_height

        self._lock = threading.Lock()
        self._latest = None
        self._last_served_id = None
        self._prev_frame_ts_us = None
        self._imu = deque(maxlen=400)
        self._imu_log = deque(maxlen=8000)
        self._imu_clock_offset_us = None
        self._last_error = None
        # 2026-11-16 诊断：回调入口时间戳（看 SDK 回调频率）
        self._cb_ts = deque(maxlen=4000)

        # ---------- IMU 诊断（只观测，不改数据路径） ----------
        # 目的：定位"运行中机内 IMU 突然归零"到底是
        #   a) 回调里根本没拿到 accel/gyro 帧（imu_now 为空）；
        #   b) 帧拿到了，但 _imu_clock_offset_us 使纠正后时间戳整体跳出窗口；
        #   c) _imu_log 被 keep_us 裁剪吃掉（窗口裁剪不可逆）。
        # 三条都会让 gyro_samples 归零，但日志特征完全不同，必须分开看。
        # 开关：ARREALM_IMU_DIAG=0 关闭；ARREALM_IMU_DIAG_INTERVAL 控制常规打印间隔。
        self.imu_diag_enable = str(os.environ.get("ARREALM_IMU_DIAG", "1")).strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        try:
            self.imu_diag_interval = max(1, int(os.environ.get("ARREALM_IMU_DIAG_INTERVAL", "30")))
        except Exception:
            self.imu_diag_interval = 30
        self._imu_diag_count = 0
        self._imu_now_kinds = "none"
        self._imu_diag_last_offset = None
        self._imu_last_diag = {}

    def _pick_video_profile(self, sensor_type, formats, fps):
        profiles = self.pipeline.get_stream_profile_list(sensor_type)
        for fmt in formats:
            try:
                return profiles.get_video_stream_profile(
                    self.req_width, self.req_height, fmt, int(fps)
                )
            except Exception:
                continue
        try:
            return profiles.get_video_stream_profile(
                self.req_width, self.req_height, OBFormat.UNKNOWN_FORMAT, int(fps)
            )
        except Exception:
            return profiles.get_default_video_stream_profile()

    def _read_intrinsics(self):
        param = self.pipeline.get_camera_param()
        intr = param.rgb_intrinsic
        self.fx = float(intr.fx)
        self.fy = float(intr.fy)
        self.cx = float(intr.cx)
        self.cy = float(intr.cy)
        self.width = int(intr.width) or self.req_width
        self.height = int(intr.height) or self.req_height

    def _on_frames(self, frames):
        self._cb_ts.append(time.perf_counter())
        if frames is None:
            return
        try:
            # 先读 IMU 和彩色时间戳。SW 对齐会生成只有彩色/深度的新帧集。
            imu_now, imu_events = self._read_imu(frames, None)

            aligned = frames
            if self.align_filter is not None:
                processed = self.align_filter.process(frames)
                if processed is None:
                    self._store_imu(imu_now, imu_events)
                    return
                aligned = processed.as_frame_set()

            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()

            packet = None
            if color is not None and depth is not None:
                rgb = _color_to_rgb(color)
                depth_mm = _depth_to_mm(depth)
                if depth_mm.shape[:2] != rgb.shape[:2]:
                    depth_mm = cv2.resize(
                        depth_mm,
                        (rgb.shape[1], rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                mask = (
                    (depth_mm >= self.min_depth_mm) & (depth_mm <= self.max_depth_mm)
                ).astype(np.uint8)
                depth_mm = depth_mm.copy()
                depth_mm[mask == 0] = 0
                packet = {
                    "frame_id": int(color.get_index()),
                    "timestamp": int(color.get_timestamp_us()),
                    "color_rgb": rgb,
                    "depth": depth_mm,
                    "raw_depth": depth_mm,
                    "final_mask": mask,
                    "frame_info": {
                        "width": int(rgb.shape[1]),
                        "height": int(rgb.shape[0]),
                        "fx": self.fx,
                        "fy": self.fy,
                        "cx": self.cx,
                        "cy": self.cy,
                    },
                }

            if packet is not None:
                for event in imu_events:
                    self._note_imu_clock(event["t_us"], packet["timestamp"])
            latest_imu = self._store_imu(imu_now, imu_events)
            if packet is not None:
                packet["imu"] = latest_imu
                with self._lock:
                    self._latest = packet
        except Exception as exc:
            self._last_error = repr(exc)

    def _start(self, align_mode):
        config = Config()
        color_profile = self._pick_video_profile(
            OBSensorType.COLOR_SENSOR,
            (OBFormat.RGB, OBFormat.MJPG, OBFormat.YUYV, OBFormat.BGR),
            self.color_fps,
        )
        depth_profile = self._pick_video_profile(
            OBSensorType.DEPTH_SENSOR,
            (OBFormat.Y16,),
            self.depth_fps,
        )
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
        rate = _imu_rate(self.imu_hz)
        config.enable_accel_stream(OBAccelFullScaleRange.ACCEL_FS_4g, rate)
        config.enable_gyro_stream(OBGyroFullScaleRange.FS_1000dps, rate)
        config.set_align_mode(align_mode)
        # 2026-12-07 实测：FULL_FRAME_REQUIRE 会把「只有 IMU 的帧集」压住，
        # 等彩色+深度凑齐才回调一次 —— IMU 于是只剩视频帧率（26.2/s），
        # 200Hz 的采样被合成「每帧一个样本」。ANY_SITUATION 让 IMU 帧集单独回调：
        # 回调 26.2/s -> 192.9/s，accel/gyro 26.2/s -> 192.4/s，video(both) 仍是 26.2/s。
        # 这不是 SDK 限制，是聚合模式选错了。
        config.set_frame_aggregate_output_mode(
            OBFrameAggregateOutputMode.ANY_SITUATION
        )
        self.pipeline.enable_frame_sync()
        if align_mode == OBAlignMode.SW_MODE:
            self.align_filter = AlignFilter(OBStreamType.COLOR_STREAM)
        else:
            self.align_filter = None
        self.pipeline.start(config, self._on_frames)
        self._read_intrinsics()

    def _apply_color_tuning(self) -> None:
        """把相机色彩参数调到「适合重建贴图」的档位。

        2026-12-07 实测：出厂默认 SATURATION=64/100、CONTRAST=50、SHARPNESS=50，
        导致相机原始彩色图 **54.7% 像素纯灰**（饱和度 < 0.02）、饱和度均值仅 0.032。
        融合进 TSDF 后模型 61.3% 顶点偏灰 —— 颜色链路是对的，灰是相机出来的就灰。

        这里只动色彩，不碰曝光/白平衡（保持自动，场景亮度变化时更稳）。
        每一项独立 try：某项不被支持不影响其它项，绝不让取帧失败。
        """
        try:
            from pyorbbecsdk import OBPropertyID as _P
        except Exception:  # noqa: BLE001
            return
        try:
            dev = self.pipeline.get_device()
        except Exception:  # noqa: BLE001
            return
        # (属性名, 目标值, 出厂值, 范围)
        plan = (
            ("OB_PROP_COLOR_SATURATION_INT", 100, 64, (0, 100)),
            ("OB_PROP_COLOR_CONTRAST_INT", 68, 50, (0, 100)),
            ("OB_PROP_COLOR_SHARPNESS_INT", 60, 50, (0, 100)),
            ("OB_PROP_COLOR_GAMMA_INT", 280, 300, (100, 500)),
        )
        applied = []
        for name, target, _factory, (lo, hi) in plan:
            try:
                pid = getattr(_P, name)
                rng = dev.get_int_property_range(pid)
                # 目标值必须夹在设备实际支持的范围内，否则 set 会抛异常
                val = int(min(max(target, int(rng.min)), int(rng.max)))
                dev.set_int_property(pid, val)
                got = dev.get_int_property(pid)
                applied.append(f"{name.replace('OB_PROP_COLOR_', '').replace('_INT', '')}={got}")
            except Exception:  # noqa: BLE001
                continue
        if applied:
            print(f"[Gemini336L] color tuning: {', '.join(applied)}", flush=True)

    def init(self) -> bool:
        self.close()
        self.pipeline = Pipeline()
        # 相机端深度预设（High Accuracy 实测显著降低波纹/噪声；Default 不做）
        try:
            pr = self.depth_preset
            if pr and str(pr).strip().lower() not in ("", "none", "default"):
                dev = self.pipeline.get_device()
                dev.load_preset(str(pr))
                print(f"[Gemini336L] depth preset loaded: {pr}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[Gemini336L] depth preset failed ({self.depth_preset}): {exc!r}", flush=True)
        self._apply_color_tuning()
        order = []
        if self.align == "sw":
            order = [OBAlignMode.SW_MODE]
        elif self.align == "off":
            order = [OBAlignMode.DISABLE]
        else:
            order = [OBAlignMode.HW_MODE, OBAlignMode.SW_MODE]

        last = None
        for mode in order:
            try:
                self._start(mode)
                self.initialized = True
                print(
                    f"[Gemini336L] started align={mode} "
                    f"{self.width}x{self.height} "
                    f"color={self.color_fps}fps depth={self.depth_fps}fps "
                    f"range={self.min_depth_mm / 1000:.2f}-{self.max_depth_mm / 1000:.1f}m "
                    f"fx={self.fx:.2f} fy={self.fy:.2f} "
                    f"cx={self.cx:.2f} cy={self.cy:.2f} imu={self.imu_hz}Hz",
                    flush=True,
                )
                return True
            except Exception as exc:
                last = exc
                try:
                    self.pipeline.stop()
                except Exception:
                    pass
                self.pipeline = Pipeline()
        self._last_error = repr(last)
        print(f"[Gemini336L] init failed: {last}", flush=True)
        self.initialized = False
        return False

    def close(self):
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        self.pipeline = None
        self.initialized = False
        self._prev_frame_ts_us = None
        self._imu_clock_offset_us = None
        with self._lock:
            self._latest = None
            self._last_served_id = None
            self._imu.clear()
            self._imu_log.clear()

    def _note_imu_clock(self, imu_t_us, color_t_us):
        """机内 IMU 与彩色不在同一时间基时，把陀螺/加速度平移到彩色时钟。"""
        if imu_t_us is None or color_t_us is None:
            return
        delta = int(imu_t_us) - int(color_t_us)
        if abs(delta) < 500_000:
            if self._imu_clock_offset_us is None:
                self._imu_clock_offset_us = 0
            return
        if self._imu_clock_offset_us is None:
            self._imu_clock_offset_us = int(delta)

    def _corrected_imu_t_us(self, t_us: int) -> int:
        return int(t_us) - int(self._imu_clock_offset_us or 0)

    def _read_imu(self, frames, color_ts_us):
        """从原始帧集读 IMU。必须在 AlignFilter 之前，软件对齐会丢掉陀螺帧。"""
        imu_now = {}
        imu_events = []
        accel = frames.get_accel_frame()
        gyro = frames.get_gyro_frame()
        if accel is not None:
            ax, ay, az = float(accel.get_x()), float(accel.get_y()), float(accel.get_z())
            at_us = int(accel.get_timestamp_us())
            self._note_imu_clock(at_us, color_ts_us)
            imu_now["accel"] = {
                "x": ax,
                "y": ay,
                "z": az,
                "timestamp_us": at_us,
                "temperature": float(accel.get_temperature()),
            }
            imu_events.append({
                "kind": "accel",
                "t_us": at_us,
                "xyz": (ax, ay, az),
            })
        if gyro is not None:
            gx, gy, gz = float(gyro.get_x()), float(gyro.get_y()), float(gyro.get_z())
            gt_us = int(gyro.get_timestamp_us())
            self._note_imu_clock(gt_us, color_ts_us)
            imu_now["gyro"] = {
                "x": gx,
                "y": gy,
                "z": gz,
                "timestamp_us": gt_us,
                "temperature": float(gyro.get_temperature()),
            }
            imu_events.append({
                "kind": "gyro",
                "t_us": gt_us,
                "xyz": (gx, gy, gz),
            })
        # 诊断用：记录本次回调到底拿到了哪几路 IMU（空串位 = 该路这一帧没出样本）。
        self._imu_now_kinds = "+".join(sorted(imu_now.keys())) if imu_now else "none"
        return imu_now, imu_events

    def _store_imu(self, imu_now, imu_events):
        with self._lock:
            if imu_events:
                self._imu_log.extend(imu_events)
            if imu_now:
                self._imu.append(imu_now)
            return imu_now or (self._imu[-1] if self._imu else None)

    def _imu_window(self, frame_ts_us: int, frame_id=None):
        """
        拷贝最近一段机内 IMU，而不是只留“上一张已取出图像”之后的样本。

        跟踪线程会丢掉中间帧。被丢掉的帧如果把样本消费掉，后面的配准就看不到
        这段陀螺，积分结果会一直是 0。这里保留约 2 秒，跟踪再按上一帧成功
        时间戳截取 (t_prev, t_curr]。
        """
        frame_ts_us = int(frame_ts_us)
        keep_us = 2_000_000
        earliest = frame_ts_us - keep_us
        window = []
        kept = deque(maxlen=self._imu_log.maxlen)
        diag = bool(self.imu_diag_enable)
        log_n = len(self._imu_log)
        raw_max = None
        corr_min = None
        corr_max = None
        # 2026-11-16：倒序遍历并提前 break，只处理窗口内样本。原来每帧遍历
        # 全部 _imu_log，IMU 样本多时是每帧固定开销。
        for sample in reversed(self._imu_log):
            raw_t = int(sample["t_us"])
            t_us = self._corrected_imu_t_us(raw_t)
            if t_us < earliest - keep_us:
                break
            if diag:
                raw_max = raw_t if raw_max is None else max(raw_max, raw_t)
                corr_min = t_us if corr_min is None else min(corr_min, t_us)
                corr_max = t_us if corr_max is None else max(corr_max, t_us)
            kept.appendleft(sample)
            if earliest < t_us <= frame_ts_us:
                xyz = sample["xyz"]
                window.append({
                    "kind": sample["kind"],
                    "t_us": int(t_us),
                    "xyz": (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                })
        window.reverse()
        self._imu_log = kept
        self._prev_frame_ts_us = frame_ts_us
        if diag:
            self._maybe_print_imu_diag(
                frame_id=frame_id,
                frame_ts_us=frame_ts_us,
                window=window,
                log_n=log_n,
                kept_n=len(kept),
                raw_max=raw_max,
                corr_min=corr_min,
                corr_max=corr_max,
            )
        return window

    def _maybe_print_imu_diag(
        self,
        frame_id,
        frame_ts_us,
        window,
        log_n,
        kept_n,
        raw_max,
        corr_min,
        corr_max,
    ):
        """
        机内 IMU 归零的分诊打印。

        三种归零原因在日志上互不相同，直接对照即可定位：
          imu_now=none            -> 回调这一帧没出 accel/gyro 帧（驱动/流被停）；
          win=0 且 log 很大        -> 样本在，但纠正后时间戳整体落在窗口外（时钟偏移错误）；
          dropped 快速增大         -> _imu_log 正在被 keep_us 不可逆裁剪（时间戳跳变后自毁）。
        """
        if not self.imu_diag_enable:
            return
        win_gyro = 0
        for sample in window:
            if sample.get("kind") == "gyro":
                win_gyro += 1
        offset_us = self._imu_clock_offset_us
        offset_changed = offset_us != self._imu_diag_last_offset

        self._imu_diag_count += 1
        # 异常（窗口里一个陀螺都没有）与时钟偏移变化必须立刻打，否则会漏掉跳变的第一帧。
        alert = (win_gyro <= 0) or offset_changed

        raw_lag_ms = (frame_ts_us - int(raw_max)) / 1000.0 if raw_max is not None else float("nan")
        corr_lag_ms = (frame_ts_us - int(corr_max)) / 1000.0 if corr_max is not None else float("nan")
        corr_span_ms = (
            (int(corr_max) - int(corr_min)) / 1000.0
            if (corr_max is not None and corr_min is not None)
            else float("nan")
        )

        # 摘要每帧都刷新，打印仍然限流：tracker 的 [ODOM]/[TRACKING] 分诊行要的是
        # "当前这一帧的 IMU 状况"，滞后一个打印间隔的值会把因果对上不。
        self._imu_last_diag = {
            "frame_id": frame_id,
            "frame_ts_us": int(frame_ts_us),
            "offset_us": None if offset_us is None else int(offset_us),
            "offset_changed": bool(offset_changed),
            "imu_now": self._imu_now_kinds,
            "imu_log_n": int(log_n),
            "imu_log_kept": int(kept_n),
            "imu_log_dropped": int(max(0, log_n - kept_n)),
            "imu_window_n": int(len(window)),
            "imu_window_gyro": int(win_gyro),
            "raw_lag_ms": float(raw_lag_ms),
            "corr_lag_ms": float(corr_lag_ms),
            "corr_span_ms": float(corr_span_ms),
            "alert": bool(alert),
        }

        if not alert and (self._imu_diag_count % self.imu_diag_interval) != 0:
            return

        self._imu_diag_last_offset = offset_us
        print(
            f"[IMU][DIAG] frame={frame_id} frame_ts_us={frame_ts_us} "
            f"offset_us={offset_us} offset_chg={offset_changed} "
            f"imu_now={self._imu_now_kinds} "
            f"log={log_n} kept={kept_n} dropped={max(0, log_n - kept_n)} "
            f"win={len(window)} win_gyro={win_gyro} "
            f"raw_lag_ms={raw_lag_ms:.1f} corr_lag_ms={corr_lag_ms:.1f} "
            f"corr_span_ms={corr_span_ms:.1f}"
            f"{' ALERT' if alert else ''}",
            flush=True,
        )


    def get_calibration(self):
        if self.fx <= 0:
            return None
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "depth_scale": 1000.0,
        }

    def get_rgb_and_depth(self):
        deadline = time.perf_counter() + 1.0
        while time.perf_counter() < deadline:
            with self._lock:
                packet = self._latest
                if packet is not None and packet["frame_id"] != self._last_served_id:
                    self._last_served_id = packet["frame_id"]
                    out = dict(packet)
                    out["imu_samples"] = self._imu_window(
                        int(packet["timestamp"]), frame_id=int(packet["frame_id"])
                    )
                    # 诊断摘要一并透传，供 tracker 的 [ODOM] / lost 分诊行区分
                    # "回调没出帧" / "时钟偏移把样本推出窗口" / "被裁剪吃掉"。
                    out["imu_diag"] = dict(self._imu_last_diag)
                    return out
            time.sleep(0.003)
        if self._last_error:
            print(f"[Gemini336L] frame error: {self._last_error}", flush=True)
            self._last_error = None
        return None

    def get_frame(self):
        return self.get_rgb_and_depth()


