"""Oasis 配置（默认参数，按实测调过）。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNK_DIR = ROOT / "tree" / "Oasis" / "chunks"
DEFAULT_OUT_DIR = ROOT / "tree" / "Oasis" / "output"

# 采集/清洗
CAMERA = dict(width=640, height=400, align="hw", depth_preset="High Accuracy")
CLEAN = dict(template_path="auto", dynamic_template=False, lowpass_sigma=0.0,
             process_scale=1.0, use_kalman=False, use_median_residual=False,
             refly_after_fill=False, max_hole_px=0, gf_radius=1)

# 球压平 + 棱线锐化（点云处理链）
PRESS = dict(ball_mm=20.0, max_delta_mm=4.0, strength=0.5,
             color_edge=8.0, protect_edge_px=3)
SHARPEN = dict(strength=1.0, max_mm=5.0)

# 位姿（点云 ICP）
ICP = dict(stages=((0.30, 8), (0.12, 10)), voxel=0.04)
ICP_STRIDE = 4

# 快速轨（织布）
FAST = dict(stride=4, depth_diff_mm=35.0, voxel=0.015, refresh_every=10)

# 持久轨（分块 TSDF）
PERSIST = dict(voxel=0.03, sdf_trunc=0.06, block_res=16,
               fuse_every=10, mc_every=20, pack_every=60)

# 渲染/导出
RENDER = dict(width=1280, height=720)
