"""第二步点云转模型：核心流程。

数据流：
    相机（640x400 HW）
      -> 第一步深度清洗（模板 + 低通 + PCAC 链，可关）
      -> RGBDFrame
      -> Tracker（cpu_rgbd + 多尺度 ICP，工作区新版）
      -> Mapper（VBG/CUDA TSDF 融合，voxel 0.02）
      -> 最新网格（Y-up 白模）

接口：
    builder = ModelBuilder()
    stats = builder.run(seconds=20)          # 或 max_frames=200
    builder.export_mesh("out/white.ply")
    mesh = builder.get_mesh()
    builder.close()
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Pointcloud2mesh.common.types import MapPacket, RGBDFrame  # noqa: E402
from Pointcloud2mesh.pipeline_api import build_mapper, build_tracker  # noqa: E402

from config import make_config  # noqa: E402


class ModelBuilder:
    """点云 -> TSDF 融合 -> 白模。"""

    def __init__(
        self,
        cfg=None,
        clean_depth: bool = True,
        use_template: bool = True,
        lowpass_sigma: float = 10.0,
        align: str = "hw",
    ):
        from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

        self.cfg = cfg or make_config()
        self.scanner = Gemini336LScanner(width=640, height=400, align=align)
        if not self.scanner.init():
            raise RuntimeError("相机初始化失败（被占用？关闭实时窗口/OrbbecViewer）")
        self.cal = self.scanner.get_calibration()

        # TSDF 设备：默认 CPU（CUDA VBG + 相机 SDK 同进程会偶发崩溃）
        if getattr(self.cfg, "use_cpu_tsdf", True):
            import open3d as _o3d
            from Pointcloud2mesh.mapping import mapper as _mapper_mod
            _mapper_mod._RESOLVED_VOLUME_DEVICE = _o3d.core.Device("CPU:0")
            print("[p2m] TSDF device = CPU:0 (stable with camera)", flush=True)

        self.tracker = build_tracker(self.cfg)
        self.mapper = build_mapper(self.cfg)

        # 第一步的深度清洗器（模板 + 低通 + PCAC 链）
        self.cleaner = None
        if clean_depth:
            from pointcloud import PointcloudProcessor

            cal = self.cal

            class _Src:
                def get_calibration(self):
                    return cal

                def close(self):
                    pass

            self.cleaner = PointcloudProcessor(
                _Src(),
                template_path=("auto" if use_template else None),
                dynamic_template=True,
                lowpass_sigma=float(lowpass_sigma),
                process_scale=1.0,
                use_kalman=False,
                use_median_residual=False,
                refly_after_fill=False,
            )
            print("[p2m] depth cleaner: template=", self.cleaner._wave_template is not None,
                  "lowpass=", lowpass_sigma, flush=True)

        self.processed = 0
        self.failed = 0
        self.track_ms = []
        self.map_ms = []
        self.clean_ms = []
        self._t0 = 0.0

    def _make_frame(self, pkt):
        raw_depth = pkt["depth"].astype(np.float32)
        if self.cleaner is not None:
            depth, _mask = self.cleaner.process_depth(raw_depth)
        else:
            depth = raw_depth
        mask = ((depth >= 170) & (depth <= self.cfg.input.depth_trunc * 1000.0)
                & (depth > 0)).astype(np.uint8)
        # VBG integrate 只支持 (uint16, uint8) 或 (float, float)；这里统一成 uint16 毫米
        depth = np.clip(np.round(depth), 0, 65535).astype(np.uint16)
        color = pkt.get("color_rgb")
        if color is None:
            color = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
        return RGBDFrame(
            frame_id=int(pkt["frame_id"]),
            device_timestamp=float(pkt["timestamp"]) / 1e6,
            host_timestamp=None,
            color=color,
            depth=depth,
            mask=mask,
            extras={"imu_samples": pkt.get("imu_samples") or []},
        )

    def step(self) -> bool:
        pkt = self.scanner.get_rgb_and_depth()
        if pkt is None:
            return True  # 没取到帧，继续
        t0 = time.perf_counter()
        frame = self._make_frame(pkt)
        self.clean_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        try:
            tracking = self.tracker.track(frame)
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            self.processed += 1
            print(f"[p2m] track failed: {exc!r}", flush=True)
            return True
        self.track_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        try:
            self.mapper.update(MapPacket(frame, tracking))
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            self.processed += 1
            print(f"[p2m] map failed: {exc!r}", flush=True)
            return True
        self.map_ms.append((time.perf_counter() - t0) * 1000.0)
        self.processed += 1
        return True

    def run(self, seconds: float | None = None, max_frames: int | None = None) -> dict:
        self._t0 = time.perf_counter()
        while True:
            if seconds is not None and time.perf_counter() - self._t0 >= seconds:
                break
            if max_frames is not None and self.processed >= max_frames:
                break
            if not self.step():
                break
        wall = time.perf_counter() - self._t0
        mesh = self.get_mesh()
        stats = {
            "processed_frames": self.processed,
            "failed_frames": self.failed,
            "wall_s": round(wall, 2),
            "fps": round(self.processed / max(wall, 1e-9), 2),
            "clean_ms_p50": round(float(np.percentile(self.clean_ms, 50)), 2) if self.clean_ms else 0.0,
            "track_ms_p50": round(float(np.percentile(self.track_ms, 50)), 2) if self.track_ms else 0.0,
            "map_ms_p50": round(float(np.percentile(self.map_ms, 50)), 2) if self.map_ms else 0.0,
            "mesh_vertices": 0 if mesh is None else len(mesh.vertices),
            "mesh_triangles": 0 if mesh is None else len(mesh.triangles),
        }
        return stats

    def get_mesh(self):
        try:
            mesh = self.mapper.get_latest_mesh()
        except Exception:
            mesh = None
        if mesh is None:
            try:
                mesh = self.mapper._extract_legacy_mesh()
                mesh = self.mapper._apply_output_axis_transform(mesh)
            except Exception:
                mesh = None
        return mesh

    def export_mesh(self, path: str | Path) -> dict:
        import open3d as o3d

        mesh = self.get_mesh()
        if mesh is None or len(mesh.triangles) == 0:
            return {"ok": False, "reason": "no mesh"}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh.compute_vertex_normals()
        ok = o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_normals=True)
        return {"ok": bool(ok), "path": str(path),
                "vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    def close(self) -> None:
        try:
            self.scanner.close()
        except Exception:
            pass


