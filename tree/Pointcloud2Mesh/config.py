"""第二步点云转模型：配置（按实测情况调整）。

基于工作区新版 `ALL/Pointcloud2mesh` 的 PipelineConfig（多尺度 ICP + VBG/CUDA TSDF），
覆盖为实测参数：
- 相机内参：640x400 HW（fx=304.95, fy=305.06, cx=323.66, cy=200.79）
- 跟踪内参：320x200（fx=fy=152.475, cx=161.83, cy=100.395）
- 深度截断：20m（相机上限，用户要求）
- TSDF：voxel 0.02m、sdf_trunc 0.05m
- 跟踪后端：cpu_rgbd（gpu_icp 本机会崩）
- 输出：PLY 白模（Y-up）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _workspace_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "ALL").is_dir() and (p / "temp").is_dir():
            return p
    return Path(__file__).resolve().parents[2]


ROOT = _workspace_root()
for _p in (str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig  # noqa: E402

# 实测相机（Gemini 336L，640x400 硬件对齐）
CAM_W, CAM_H = 640, 400
CAM_FX, CAM_FY = 304.95, 305.06
CAM_CX, CAM_CY = 323.66, 200.79
DEPTH_TRUNC_M = 20.0  # 用户要求：20m（相机上限）


def make_config(depth_trunc: float = DEPTH_TRUNC_M, use_cpu_tsdf: bool = True) -> PipelineConfig:
    """build PipelineConfig。

    use_cpu_tsdf=True（默认）：TSDF 用 CPU VBG。实测 CUDA VBG + pyorbbecsdk 相机
    同进程会偶发 0xC0000409 崩溃；CPU 稳定且只慢 ~20%（8.5 -> 6.9 fps）。
    """
    cfg = PipelineConfig()
    # 自定义开关（dataclass 动态字段，供 pipeline 读取）
    cfg.use_cpu_tsdf = bool(use_cpu_tsdf)

    # ---- 相机内参（三套全部按 640x400 重算）----
    cfg.input_camera = CameraIntrinsics(CAM_W, CAM_H, CAM_FX, CAM_FY, CAM_CX, CAM_CY)
    cfg.mapping_camera = CameraIntrinsics(CAM_W, CAM_H, CAM_FX, CAM_FY, CAM_CX, CAM_CY)
    cfg.tracking_camera = CameraIntrinsics(
        CAM_W // 2, CAM_H // 2,
        CAM_FX / 2.0, CAM_FY / 2.0, CAM_CX / 2.0, CAM_CY / 2.0,
    )

    # ---- 输入 ----
    cfg.input.depth_trunc = float(depth_trunc)
    cfg.input.input_color_is_bgr = False
    cfg.input.depth_scale = None  # 自动（mm 图 → 1000）

    # ---- 跟踪（工作区新版已含多尺度 ICP / 运动自适应）----
    cfg.tracking.tracking_backend = "cpu_rgbd"  # gpu_icp 本机崩溃
    # 实测快速运动：放宽单帧门限（与第一步运动自适应配合）
    cfg.tracking.max_rotation_deg_per_frame = 20.0
    cfg.tracking.max_translation_per_frame = 0.12

    # ---- 建图（TSDF）----
    cfg.mapping.voxel_length = 0.02
    cfg.mapping.sdf_trunc = 0.05
    cfg.mapping.mesh_update_interval = 8
    cfg.mapping.apply_output_axis_transform = True  # 输出 Y-up

    # ---- 渲染/日志 ----
    cfg.render.enabled = False  # 本模块自己管可视化
    cfg.logging.enable_console = False
    cfg.logging.save_log = False

    # 白模模式：关闭纹理集成（快很多）
    os.environ.setdefault("CENTER_TEXTURE_ENABLE", "0")
    return cfg


def model_dir() -> Path:
    d = ROOT / "tree" / "Pointcloud2Mesh" / "output"
    d.mkdir(parents=True, exist_ok=True)
    return d

