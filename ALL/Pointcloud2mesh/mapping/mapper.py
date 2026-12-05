import os
import shutil
import time
import threading
import copy
from datetime import datetime

import numpy as np
import open3d as o3d

from ..common.types import MapPacket, MapSnapshot
from ..input.rgbd_preprocessor import RGBDPreprocessor
from .block_registry import BlockKey, KeyframeRecord, BlockRegistry
from .gap_resolver import NORMAL, GapResolver
from .incremental_mesher import IncrementalMesher
from .reversible_integrator import ReversibleIntegrator
from .texture_tile_grid import TextureTileGrid

_RESOLVED_VOLUME_DEVICE = None


def _cuda_runtime_available() -> bool:
    cuda = getattr(o3d.core, "cuda", None)
    is_available = getattr(cuda, "is_available", None) if cuda is not None else None
    if not callable(is_available):
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _probe_cuda_voxel_block_grid(device) -> None:
    """在正式体积之外做一次很小的分配和融合。失败就抛出，由调用方退回 CPU。"""
    volume = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
        ),
        attr_channels=(
            o3d.core.SizeVector([1]),
            o3d.core.SizeVector([1]),
            o3d.core.SizeVector([3]),
        ),
        voxel_size=0.02,
        block_resolution=16,
        block_count=128,
        device=device,
    )
    depth_np = np.full((48, 64), 1000, dtype=np.uint16)
    color_np = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(depth_np), device=device))
    color = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(color_np), device=device))
    intrinsic = o3d.core.Tensor(
        [[80.0, 0.0, 32.0], [0.0, 80.0, 24.0], [0.0, 0.0, 1.0]],
        dtype=o3d.core.Dtype.Float64,
    )
    extrinsic = o3d.core.Tensor(np.eye(4, dtype=np.float64), dtype=o3d.core.Dtype.Float64)
    blocks = volume.compute_unique_block_coordinates(
        depth, intrinsic, extrinsic, 1000.0, 6.0, 2.5
    )
    if int(blocks.shape[0]) > 0:
        volume.integrate(
            blocks, depth, color, intrinsic, intrinsic, extrinsic, 1000.0, 6.0, 2.5
        )
    volume.attribute("weight").cpu()


def resolve_volume_device():
    """优先 CUDA:0。设备或融合探测抛错时退回 CPU:0，并只打印一行。"""
    global _RESOLVED_VOLUME_DEVICE
    if _RESOLVED_VOLUME_DEVICE is not None:
        return _RESOLVED_VOLUME_DEVICE
    cpu = o3d.core.Device("CPU:0")
    if not _cuda_runtime_available():
        print("[mapper] VoxelBlockGrid device=CPU:0 (CUDA not available)")
        _RESOLVED_VOLUME_DEVICE = cpu
        return cpu
    try:
        cuda = o3d.core.Device("CUDA:0")
        _probe_cuda_voxel_block_grid(cuda)
    except Exception as exc:
        print(f"[mapper] CUDA VoxelBlockGrid probe failed, falling back to CPU:0: {exc}")
        _RESOLVED_VOLUME_DEVICE = cpu
        return cpu
    print("[mapper] VoxelBlockGrid device=CUDA:0")
    _RESOLVED_VOLUME_DEVICE = cuda
    return cuda


class Mapper:
    """
    TSDF 建图模块。
    体积优先放在 CUDA:0。CUDA 设备或融合探测失败时退回 CPU:0。
    不启用 tensor ICP。
    使用 TrackingResult 中的 T_wc
    直接作为 Open3D integrate 的 extrinsic，不取逆。
    """

    # voxel 0.02、block 16 → 块边长 0.32 m。8192 块，CPU 和 CUDA 用同一上限。
    _VBG_BLOCK_RESOLUTION = 16
    _VBG_BLOCK_COUNT = 8192
    # 单次融合的 weight 不超过 1；网格提取只保留被 >=2 帧确认的表面，
    # 否则只被 1 帧看到的深度边缘飞点会被提取成碎片/毛刺。
    _MESH_WEIGHT_THRESHOLD = 2.0

    def __init__(
        self,
        voxel_length=0.01,
        sdf_trunc=0.05,
        color_type=None,

        width=640,
        height=480,
        fx=525.0,
        fy=525.0,
        cx=319.5,
        cy=239.5,
        input_color_is_bgr=False,
        depth_scale=None,
        depth_trunc=2.0,

        integrate_only_when_motion=False,
        min_integrate_rot_deg=0.30,
        max_integrate_rot_deg=8.0,
        min_integrate_trans_m=0.0015,

        mesh_update_interval=10,
        mesh_min_vertices_to_show=10,
        # 回退开关。False = 老的全量 Marching Cubes：每次把整个 TSDF 体积一次抽完、
        # 整片替换渲染网格，块与块天然融合。True = 块级增量抽取（块间不融合、
        # 顶点数逐帧爬升、画面一块块长出来），仅作对照保留。
        use_incremental_mesh=False,
        # 保留参数，预览不再按这个毫秒节流。窗口按 mesh_update_interval
        # 个已融合帧抽一次整张网格。
        mesh_full_interval_ms=1200.0,

        model_dir="model",

        mapping_lost_print_interval=30,
        max_mapping_pose_jump_trans=0.08,
        max_mapping_pose_jump_rot_deg=12.0,
        max_gap_frames=30,
        max_gap_seconds=3.0,
        gap_resume_trans_m=0.02,
        gap_resume_rot_deg=2.0,
        max_dirty_blocks=4096,
        mesh_preview_voxel=0.02,
        texture_tile_res=4,
        texture_tile_px=64,
        # 2026-11-16：纹理集成开关。关闭后不建 TextureTileGrid、不积分纹理、
        # 网格只保留几何（白模），用来测纹理集成占 integrate 多少开销。
        # 由环境变量 CENTER_TEXTURE_ENABLE=0/1 控制（默认开）。
        texture_enable=True,
        keyframe_lru=32,
        keyframe_ring=256,
        local_map_frame_pcd_voxel_size=0.03,
        local_map_frame_pcd_stride=4,
        apply_output_axis_transform=False,
        R_output_from_reconstruction=None,
        auto_align_output_yaw=False,
        auto_align_min_vertices=500,
        auto_align_min_angle_deg=2.0,
        output_translate_to_positive=False,

        local_map=None,
        logger=None,
    ):
        del color_type
        self.voxel_length = float(voxel_length)
        self.sdf_trunc = float(sdf_trunc)
        self.trunc_voxel_multiplier = self.sdf_trunc / self.voxel_length
        self.volume = self._make_voxel_block_grid()

        self.preprocessor = RGBDPreprocessor(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            input_color_is_bgr=input_color_is_bgr,
            depth_scale=depth_scale,
            depth_trunc=depth_trunc,
        )

        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.depth_scale = depth_scale
        self.depth_trunc = depth_trunc
        self.local_map = local_map
        self._lock = threading.RLock()

        self.integrate_only_when_motion = integrate_only_when_motion
        self.min_integrate_rot_deg = min_integrate_rot_deg
        self.max_integrate_rot_deg = max_integrate_rot_deg
        self.min_integrate_trans_m = min_integrate_trans_m

        self.mesh_update_interval = mesh_update_interval
        self.mesh_min_vertices_to_show = mesh_min_vertices_to_show

        # 增量 mesher 只做脏块记账。预览窗口始终是整张 legacy mesh。
        self.use_incremental_mesh = bool(use_incremental_mesh)
        self._block_mesher_enabled = True
        self.mesh_full_interval_s = max(0.05, float(mesh_full_interval_ms) / 1000.0)
        self._last_full_mesh_t = 0.0
        self._full_mesh_count = 0
        self._full_mesh_dt_ms = 0.0
        # 有新的几何写进 TSDF 后置 True，全量模式据此决定要不要重抽一次。
        self._mesh_dirty = True

        self.local_map_frame_pcd_voxel_size = float(local_map_frame_pcd_voxel_size)
        self.local_map_frame_pcd_stride = max(1, int(local_map_frame_pcd_stride))
        self.apply_output_axis_transform = bool(apply_output_axis_transform)
        self.R_output_from_reconstruction = self.normalize_rotation(
            np.eye(3, dtype=np.float64)
            if R_output_from_reconstruction is None
            else np.asarray(R_output_from_reconstruction, dtype=np.float64)
        )
        self.auto_align_output_yaw = bool(auto_align_output_yaw)
        self.auto_align_min_vertices = max(3, int(auto_align_min_vertices))
        self.auto_align_min_angle_deg = float(auto_align_min_angle_deg)
        self.output_translate_to_positive = bool(output_translate_to_positive)

        self.total_packets = 0
        self.integrated_frames = 0
        self.last_mesh = None
        self.last_mesh_vertex_count = 0

        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

        self.logger = logger
        self.last_profile = {}

        self.mapping_paused_by_tracking_lost = False
        self.mapping_lost_print_interval = max(1, int(mapping_lost_print_interval))

        # VO 降级冻结：tracker 在视觉连续失败后进入降级态，位姿链只剩旋转、
        # 没有可信平移。该期间的帧一律不写 TSDF，否则错误几何无法回滚。
        self.mapping_paused_by_vo_degraded = False

        # last_integrated_T_wc 只表示上一次真正写入 TSDF 的位姿。
        # 相对它超出跳变门限的包直接跳过，锚点不动。后面的包继续和这个锚点比，
        # 直到有一包重新落回门限内。中间帧必须由队列按顺序送进来，不能在这里跨洞重锚。
        self.last_integrated_T_wc = None
        self.last_received_T_wc = None

        # 这里的 T_wc 实际是 world -> camera。
        self.max_mapping_pose_jump_trans = float(max_mapping_pose_jump_trans)
        self.max_mapping_pose_jump_rot_deg = float(max_mapping_pose_jump_rot_deg)

        self.mapping_pose_reject_count = 0
        self.MAX_GAP_FRAMES = int(max_gap_frames)
        self.MAX_GAP_SECONDS = float(max_gap_seconds)
        self.MAX_DIRTY_BLOCKS = int(max_dirty_blocks)
        self.mesh_preview_voxel = float(mesh_preview_voxel)
        # 已经发布出去的 mesh 版本号。mesher 没有产出新几何时直接复用上一帧结果，
        # 不再做一次全量拼接与纹理重贴。
        self._published_mesh_version = -1
        self._published_texture_version = -1
        # 原子发布：队列未排空时沿用上一版完整网格，连续跳过的次数记在这里。
        # 上限用于兜底——新块源源不断时队列可能永远不空，不能把画面冻死。
        self._pending_publish_skips = 0
        self.max_pending_publish_skips = 6
        self._next_kf_id = 0
        # 回环位姿修正的消费游标：同一 seq 只刷一次体素，避免重复重放。
        self._last_loop_seq = 0
        # 一次修正最多刷多少个关键帧。每次都要清零重放，不能无上限。
        self.MAX_LOOP_CORRECTION_KEYFRAMES = 128
        self.registry = BlockRegistry(
            storage_dir=os.path.join(self.model_dir, "keyframes"),
            lru_size=int(keyframe_lru),
            ring_size=int(keyframe_ring),
        )
        self.gap_resolver = GapResolver(
            jump_trans=self.max_mapping_pose_jump_trans,
            jump_rot_deg=self.max_mapping_pose_jump_rot_deg,
            resume_trans=float(gap_resume_trans_m),
            resume_rot_deg=float(gap_resume_rot_deg),
            max_gap_frames=self.MAX_GAP_FRAMES,
            max_gap_seconds=self.MAX_GAP_SECONDS,
        )
        self.mesher = IncrementalMesher(
            voxel_size=self.voxel_length,
            block_res=self._VBG_BLOCK_RESOLUTION,
            preview_voxel=self.mesh_preview_voxel,
        )
        self.texture_enable = bool(texture_enable)
        self.texture = (
            TextureTileGrid(
                voxel_size=self.voxel_length,
                block_res=self._VBG_BLOCK_RESOLUTION,
                tile_res=int(texture_tile_res),
                tile_px=int(texture_tile_px),
                fx=self.fx,
                fy=self.fy,
                cx=self.cx,
                cy=self.cy,
                depth_scale=float(depth_scale or 1000.0),
                depth_max=float(depth_trunc),
            )
            if self.texture_enable
            else None
        )
        self.reversible = ReversibleIntegrator(
            registry=self.registry,
            volume=self.volume,
            mesher=self.mesher,
            trunc_voxel_multiplier=self.trunc_voxel_multiplier,
            max_dirty_blocks=self.MAX_DIRTY_BLOCKS,
            logger=logger,
        )

    def _new_voxel_block_grid(self, device):
        return o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(
                o3d.core.Dtype.Float32,
                o3d.core.Dtype.Float32,
                o3d.core.Dtype.Float32,
            ),
            attr_channels=(
                o3d.core.SizeVector([1]),
                o3d.core.SizeVector([1]),
                o3d.core.SizeVector([3]),
            ),
            voxel_size=self.voxel_length,
            block_resolution=self._VBG_BLOCK_RESOLUTION,
            block_count=self._VBG_BLOCK_COUNT,
            device=device,
        )

    def _make_voxel_block_grid(self):
        # CUDA 可用且探测通过时用 CUDA:0。正式体积构造抛错才退回 CPU:0。
        # tensor ICP 仍然关闭。构造成功不要再改回 CPU。
        global _RESOLVED_VOLUME_DEVICE
        device = resolve_volume_device()
        try:
            return self._new_voxel_block_grid(device)
        except Exception as exc:
            if "CUDA" not in str(device).upper():
                raise
            print(
                f"[mapper] VoxelBlockGrid CUDA:0 construction failed, fallback CPU:0: {exc}",
                flush=True,
            )
            _RESOLVED_VOLUME_DEVICE = o3d.core.Device("CPU:0")
            return self._new_voxel_block_grid(_RESOLVED_VOLUME_DEVICE)

    def _tensor_intrinsic(self):
        return o3d.core.Tensor(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=o3d.core.Dtype.Float64,
        )

    def _integrate_vbg(self, extrinsic):
        """
        extrinsic 是 world -> camera，与原先 ScalableTSDFVolume.integrate 相同。
        深度用预处理后的原始单位，depth_scale / depth_trunc 不改。
        """
        color_np = self.preprocessor.last_color_u8
        depth_np = self.preprocessor.last_depth_raw
        if color_np is None or depth_np is None:
            raise RuntimeError("preprocessed color/depth missing before VBG integrate")

        depth_scale = float(self.preprocessor.depth_scale)
        depth_max = float(self.depth_trunc)
        trunc = float(self.trunc_voxel_multiplier)
        depth = self._image_on_volume(depth_np)
        color = self._image_on_volume(color_np)
        intrinsic = self._tensor_intrinsic()
        extrinsic_t = o3d.core.Tensor(
            np.asarray(extrinsic, dtype=np.float64),
            dtype=o3d.core.Dtype.Float64,
        )
        blocks = self.volume.compute_unique_block_coordinates(
            depth,
            intrinsic,
            extrinsic_t,
            depth_scale,
            depth_max,
            trunc,
        )
        if int(blocks.shape[0]) == 0:
            return np.zeros((0, 3), dtype=np.int32)
        self.volume.integrate(
            blocks,
            depth,
            color,
            intrinsic,
            intrinsic,
            extrinsic_t,
            depth_scale,
            depth_max,
            trunc,
        )
        return np.asarray(self._tensor_numpy(blocks), dtype=np.int32)

    def _volume_device(self):
        return self.volume.hashmap().device

    def _image_on_volume(self, array):
        contiguous = np.ascontiguousarray(array)
        device = self._volume_device()
        if str(device).upper().startswith("CPU"):
            return o3d.t.geometry.Image(contiguous)
        return o3d.t.geometry.Image(o3d.core.Tensor(contiguous, device=device))

    @staticmethod
    def _tensor_numpy(tensor):
        if hasattr(tensor, "is_cpu") and not bool(tensor.is_cpu):
            tensor = tensor.cpu()
        return tensor.numpy()

    def _extract_legacy_mesh(self):
        tensor_mesh = self.volume.extract_triangle_mesh(self._MESH_WEIGHT_THRESHOLD)
        positions = getattr(getattr(tensor_mesh, "vertex", None), "positions", None)
        if positions is not None and hasattr(positions, "is_cpu") and not bool(positions.is_cpu):
            tensor_mesh = tensor_mesh.cpu()
        return tensor_mesh.to_legacy()

    def _auto_align_yaw(self, mesh):
        if not self.auto_align_output_yaw or len(mesh.vertices) < self.auto_align_min_vertices:
            return mesh

        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        xz = vertices[:, [0, 2]]
        xz = xz - np.mean(xz, axis=0, keepdims=True)

        cov = xz.T @ xz / max(1, xz.shape[0] - 1)
        vals, vecs = np.linalg.eigh(cov)
        if not np.all(np.isfinite(vals)) or vals[-1] <= 1e-12:
            return mesh

        principal = vecs[:, int(np.argmax(vals))]
        angle = float(np.arctan2(principal[1], principal[0]))

        # PCA direction is signless; choose the nearest equivalent angle.
        while angle > np.pi / 2:
            angle -= np.pi
        while angle < -np.pi / 2:
            angle += np.pi

        angle_deg = abs(float(np.degrees(angle)))
        if angle_deg < self.auto_align_min_angle_deg:
            return mesh

        c = float(np.cos(-angle))
        s = float(np.sin(-angle))
        R_y = np.asarray(
            [
                [c, 0.0, s],
                [0.0, 1.0, 0.0],
                [-s, 0.0, c],
            ],
            dtype=np.float64,
        )

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_y
        center = mesh.get_center()
        mesh.translate(-center)
        mesh.transform(T)
        mesh.translate(center)

        if self.logger is not None:
            self.logger.pose(
                f"output yaw auto-aligned: angle_deg={np.degrees(-angle):.3f}",
                force=True,
            )

        return mesh

    def _apply_output_axis_transform(self, mesh):
        # 传进来的网格都是本次 extract_triangle_mesh 刚生成的新对象，没有其它持有者，
        # 可以就地变换。原实现用 copy.deepcopy 会把十几 MB 的纹理图集连带深拷一遍。
        out = mesh

        if self.apply_output_axis_transform:
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = self.R_output_from_reconstruction
            out.transform(T)

        out = self._auto_align_yaw(out)

        if self.output_translate_to_positive and len(out.vertices) > 0:
            min_bound = out.get_min_bound()
            out.translate(-min_bound)

        return out

    def extract_output_mesh(self):
        with self._lock:
            mesh = self._extract_legacy_mesh()
            if len(mesh.vertices) > 0:
                mesh = self._apply_output_axis_transform(mesh)
                mesh.compute_vertex_normals()
            return mesh

    @staticmethod
    def normalize_rotation(Rm):
        U, _, Vt = np.linalg.svd(Rm)
        Rn = U @ Vt
        if np.linalg.det(Rn) < 0:
            U[:, -1] *= -1
            Rn = U @ Vt
        return Rn

    @staticmethod
    def rot_deg(Rm):
        trace = np.trace(Rm)
        trace = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
        return float(np.degrees(np.arccos(trace)))

    def _print_profile(
        self,
        frame_id,
        preprocess_ms,
        gate_ms,
        integrate_ms,
        extract_mesh_ms,
        normal_ms,
        total_ms,
        do_integrate,
        mesh_updated,
        mesh_vertices,
        reason=None,
    ):
        if self.logger is None:
            return

        reason_str = "" if reason is None else f" reason={reason}"
        _bd = getattr(self, "last_integrate_breakdown", None) or {}
        bd_str = ""
        if _bd:
            bd_str = (
                f" | vbg={_bd.get('vbg_ms', 0.0):.1f}"
                f" kf={_bd.get('kf_ms', 0.0):.1f}"
                f" reg={_bd.get('reg_ms', 0.0):.1f}"
                f" tex={_bd.get('tex_ms', 0.0):.1f}"
                f" lm={_bd.get('local_map_ms', 0.0):.1f}"
                f" nblk={_bd.get('n_blocks', 0)}"
            )

        self.logger.profile(
            f"frame={frame_id} "
            f"preprocess={preprocess_ms:.2f}ms "
            f"gate={gate_ms:.2f}ms "
            f"integrate={integrate_ms:.2f}ms "
            f"extract_mesh={extract_mesh_ms:.2f}ms "
            f"normal={normal_ms:.2f}ms "
            f"total={total_ms:.2f}ms "
            f"do_integrate={do_integrate} "
            f"mesh_updated={mesh_updated} "
            f"mesh_vertices={mesh_vertices} "
            f"integrated_frames={self.integrated_frames} "
            f"total_packets={self.total_packets}"
            f"{reason_str}{bd_str}",
            frame_id=frame_id,
            force=mesh_updated,
        )

    def _guess_depth_scale_for_local_map(self, depth_np):
        """
        local_map 点云生成用的 depth_scale。

        注意：
        - 如果 config 里显式传了 depth_scale，就用 config 的。
        - 如果没有，就根据 depth dtype 和数值范围粗略判断。
        """
        if self.depth_scale is not None:
            return float(self.depth_scale)

        if depth_np is None:
            return 1000.0

        if np.issubdtype(depth_np.dtype, np.integer):
            return 1000.0

        # float depth:
        # 如果 p95 很大，通常说明是毫米。
        # 如果 p95 小于几十，通常说明已经是米。
        valid = depth_np[np.isfinite(depth_np)]
        valid = valid[valid > 0]
        if valid.size == 0:
            return 1000.0

        p95 = float(np.percentile(valid, 95))
        if p95 > 20.0:
            return 1000.0

        return 1.0

    def _create_frame_pcd_for_local_map(self, frame):
        """
        根据当前原始 depth 生成一个 camera 坐标系下的 tensor 点云。
        注意：这里只做轻量点云，用于 local map tracking，不是最终 mesh。
        """
        depth_np = frame.depth
        if depth_np is None:
            return None

        depth = depth_np
        if depth.dtype != np.float32:
            depth = depth.astype(np.float32)

        depth_img = o3d.t.geometry.Image(depth)

        intrinsic = o3d.core.Tensor(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=o3d.core.Dtype.Float64,
        )

        depth_scale = self._guess_depth_scale_for_local_map(depth_np)

        try:
            pcd = o3d.t.geometry.PointCloud.create_from_depth_image(
                depth_img,
                intrinsic,
                o3d.core.Tensor.eye(4, o3d.core.Dtype.Float64),
                depth_scale=float(depth_scale),
                depth_max=float(self.depth_trunc),
                stride=self.local_map_frame_pcd_stride,
                with_normals=False,
            )
        except TypeError:
            # 兼容部分 Open3D 版本参数名差异
            pcd = o3d.t.geometry.PointCloud.create_from_depth_image(
                depth_img,
                intrinsic,
                o3d.core.Tensor.eye(4, o3d.core.Dtype.Float64),
                depth_scale=float(depth_scale),
                depth_max=float(self.depth_trunc),
                stride=self.local_map_frame_pcd_stride,
            )

        if pcd is None or pcd.is_empty():
            return None

        try:
            pcd = pcd.voxel_down_sample(self.local_map_frame_pcd_voxel_size)
        except Exception:
            pass

        return pcd

    def _apply_loop_delta(self, tracking) -> int:
        """把回环下发的一次性位姿修正刷到所有历史关键帧，并置脏。

        背景：回环原先只改跟踪位姿，已经写进 TSDF 的体素不会自己跟着动，
        所以"离开再回来"叠上去的那一层永远去不掉，表现为顽固分层。
        这里按 T_kf' = delta @ T_kf 施加世界系左乘（delta = T_new @ inv(T_old)），
        历史关键帧整体刚性跟随、相互位置关系不变，当前帧恰好落到修正后的位姿；
        触达的块全部置脏，由 rebuild_dirty 清零后按新位姿重放。
        """
        extras = tracking.extras or {}
        seq_raw = extras.get("loop_correction_seq")
        delta_raw = extras.get("loop_delta_4x4")
        if seq_raw is None or delta_raw is None:
            return 0
        try:
            seq = int(seq_raw)
        except (TypeError, ValueError):
            return 0
        if seq <= self._last_loop_seq:
            return 0
        try:
            delta = np.asarray(delta_raw, dtype=np.float64).reshape(4, 4)
        except (TypeError, ValueError):
            return 0
        if not np.all(np.isfinite(delta)):
            return 0

        self._last_loop_seq = seq
        kf_ids = self.registry.keyframe_ids(newest_first=True)[
            : self.MAX_LOOP_CORRECTION_KEYFRAMES
        ]
        dirty_total = 0
        corrected = 0
        for kf_id in kf_ids:
            T_old = self.registry.pose_of(kf_id)
            if T_old is None:
                continue
            dirty_total += self.reversible.on_pose_updated(int(kf_id), delta @ T_old)
            corrected += 1
        if corrected > 0:
            # 体素被清零重写，上一版网格已经对不上，必须重抽。
            self._mesh_dirty = True
        if self.logger is not None:
            self.logger.warning(
                f"loop correction -> TSDF: seq={seq} keyframes={corrected} "
                f"dirty_blocks={dirty_total} "
                f"trans={float(np.linalg.norm(delta[:3, 3])):.4f}m "
                f"rot={self.rot_deg(self.normalize_rotation(delta[:3, :3])):.2f}deg",
                force=True,
            )
        return corrected

    def _should_integrate(self, packet: MapPacket) -> bool:
        tracking = packet.tracking

        if not tracking.success:
            return False

        # Bootstrap must run until the first mesh is actually extracted.
        # Otherwise a stationary start can integrate a few frames, stop on the
        # motion gate, and never reach mesh_update_interval.
        if self.last_mesh is None:
            return True

        if not self.integrate_only_when_motion:
            return True

        extras = tracking.extras if tracking.extras is not None else {}

        # pose_rot_deg 是真正写进位姿链的转角。陀螺桥接帧不能拿被拒绝的视觉大转角来卡融合。
        rot_used = float(extras.get("pose_rot_deg", extras.get("vo_rot_deg", 0.0)))
        trans_used = float(extras.get("translation_norm", 0.0))

        moving = (
            (trans_used >= self.min_integrate_trans_m)
            or (rot_used >= self.min_integrate_rot_deg)
        )
        rot_too_fast = (rot_used > self.max_integrate_rot_deg)

        return moving and (not rot_too_fast)

    def _remember_received_pose(self, T_wc):
        """记下本包收到的位姿，只作诊断。不能用它授权跨过融合锚点去融合。"""
        if T_wc is None:
            return
        self.last_received_T_wc = np.array(T_wc, dtype=np.float64, copy=True)

    def _pose_delta(self, T_new, T_old):
        """T_wc 为 world -> camera。返回 (平移米, 旋转度)。"""
        delta = np.asarray(T_new, dtype=np.float64) @ np.linalg.inv(
            np.asarray(T_old, dtype=np.float64)
        )
        rotation = self.normalize_rotation(delta[:3, :3])
        rot_deg = self.rot_deg(rotation)
        trans = float(np.linalg.norm(delta[:3, 3]))
        return trans, rot_deg

    def _check_mapping_pose_jump(self, T_wc, frame_id=None, tracking_success=True):
        """
        只和上一次写入 TSDF 的位姿比。

        超出 max_mapping_pose_jump_* 就拒绝，锚点保持不动。
        相对「上一包」步长很小也不能当作重锚理由：那会把远离模型的几何融进去。
        中间位姿要由队列逐帧送进来，让每一帧都落在锚点附近。
        tracking_success 只保留给调用方；失败帧同样不能跨洞融合。
        """
        del tracking_success
        if self.last_integrated_T_wc is None:
            return True, {
                "reason": "first_integrated_pose",
                "trans": 0.0,
                "rot_deg": 0.0,
            }

        try:
            trans, rot_deg = self._pose_delta(T_wc, self.last_integrated_T_wc)

            within_jump = (
                trans <= self.max_mapping_pose_jump_trans
                and rot_deg <= self.max_mapping_pose_jump_rot_deg
            )
            if within_jump:
                return True, {
                    "reason": "ok",
                    "trans": trans,
                    "rot_deg": rot_deg,
                    "max_trans": self.max_mapping_pose_jump_trans,
                    "max_rot_deg": self.max_mapping_pose_jump_rot_deg,
                }

            self.mapping_pose_reject_count += 1
            if self.logger is not None:
                self.logger.warning(
                    f"pose jump reject: frame={frame_id} "
                    f"trans={trans:.4f}m>{self.max_mapping_pose_jump_trans:.4f}m "
                    f"rot={rot_deg:.2f}deg>{self.max_mapping_pose_jump_rot_deg:.2f}deg "
                    f"reject_count={self.mapping_pose_reject_count}. "
                    f"Skip this pose and keep the last integrated anchor. "
                    f"Later packets stay skipped until one is inside the jump gate.",
                    frame_id=frame_id,
                )

            return False, {
                "reason": "mapping_pose_jump",
                "trans": trans,
                "rot_deg": rot_deg,
                "max_trans": self.max_mapping_pose_jump_trans,
                "max_rot_deg": self.max_mapping_pose_jump_rot_deg,
            }

        except Exception as e:
            if self.logger is not None:
                self.logger.warning(
                    f"pose jump check failed: frame={frame_id} error={repr(e)}",
                    frame_id=frame_id,
                )
            return False, {
                "reason": "pose_jump_check_failed",
                "error": repr(e),
            }

    def update(self, packet: MapPacket) -> MapSnapshot:
        with self._lock:
            return self._update_impl(packet)

    def _update_impl(self, packet: MapPacket) -> MapSnapshot:
        t0 = time.perf_counter()

        self.total_packets += 1

        frame = packet.frame
        tracking = packet.tracking

        # 回环修正必须先于本帧融合：历史体素被清零重放后，本帧才叠在正确的几何上。
        loop_corrected = 0
        if tracking.success:
            try:
                loop_corrected = self._apply_loop_delta(tracking)
            except Exception as exc:
                loop_corrected = 0
                if self.logger is not None:
                    self.logger.warning(
                        f"loop correction apply failed: {repr(exc)}",
                        frame_id=frame.frame_id,
                        force=True,
                    )

        if not tracking.success:
            reason = "tracking_lost"
            if tracking.extras is not None:
                reason = tracking.extras.get("reason", reason)

            lost_count = 0
            tracking_mode = "unknown"
            local_map_status = None
            if tracking.extras is not None:
                lost_count = int(tracking.extras.get("lost_count", 0))
                tracking_mode = tracking.extras.get("tracking_mode", "unknown")
                local_map_status = tracking.extras.get("local_map_status", None)

            # 第一次暂停时打印，之后每隔一段打印
            if (
                not self.mapping_paused_by_tracking_lost
                or frame.frame_id % self.mapping_lost_print_interval == 0
            ):
                if self.logger is not None:
                    self.logger.mapping_state(
                        f"mapping paused: frame={frame.frame_id} "
                        f"reason={reason} "
                        f"tracking_mode={tracking_mode} "
                        f"lost_count={lost_count} "
                        f"local_map_status={local_map_status}. "
                        f"Model integration is paused. Move camera back to mapped area.",
                        frame_id=frame.frame_id,
                        force=not self.mapping_paused_by_tracking_lost,
                    )

            self.mapping_paused_by_tracking_lost = True

            t_end = time.perf_counter()
            total_ms = (t_end - t0) * 1000.0

            self.last_profile = {
                "preprocess_ms": 0.0,
                "gate_ms": 0.0,
                "integrate_ms": 0.0,
                "extract_mesh_ms": 0.0,
                "normal_ms": 0.0,
                "total_ms": total_ms,
                "do_integrate": False,
                "mesh_updated": False,
                "mesh_vertices": self.last_mesh_vertex_count,
                "reason": reason,
                "tracking_lost": True,
            }

            return MapSnapshot(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                map_data={
                    "integrated": False,
                    "reason": reason,
                    "tracking_lost": True,
                    "message": "Tracking lost. Move camera slowly back to a previously mapped area.",
                    "integrated_frames": self.integrated_frames,
                    "profile": self.last_profile,
                },
                extras={
                    "mesh": self.last_mesh,
                    "profile": self.last_profile,
                    "delta_pcd_world": None,
                },
            )
        
        if self.mapping_paused_by_tracking_lost:
            if self.logger is not None:
                self.logger.mapping_state(
                    f"mapping resumed: frame={frame.frame_id}. "
                    f"Tracking recovered. Integrate only if this pose is near the last TSDF anchor.",
                    frame_id=frame.frame_id,
                    force=True,
                )
            self.mapping_paused_by_tracking_lost = False
            # 不把锚点搬到恢复后的位姿。离上次写入太远的帧继续被跳变门拒绝，
            # 直到相机回到上次积分位置附近。宁可留空，也不把走开的那段融进去。

        # ------------------------------------------------------------
        # 0. VO 降级冻结
        # ------------------------------------------------------------
        # 视觉连续失败后平移不可信。这一期间不写 TSDF。
        # 恢复后不搬锚点，交给后面的跳变门：离上次积分位置远就继续跳过。
        tracking_extras = tracking.extras if tracking.extras is not None else {}
        vo_degraded = bool(tracking_extras.get("vo_degraded", False))
        vo_recovered = bool(tracking_extras.get("vo_recovered", False))

        if vo_degraded and not vo_recovered:
            if not self.mapping_paused_by_vo_degraded:
                self.mapping_paused_by_vo_degraded = True
                if self.logger is not None:
                    self.logger.mapping_state(
                        f"mapping frozen: frame={frame.frame_id} "
                        f"reason=vo_degraded. Pose chain has no reliable "
                        f"translation; TSDF integration is suspended.",
                        frame_id=frame.frame_id,
                        force=True,
                    )
            frozen_reason = "vo_degraded_frozen"

            self._remember_received_pose(tracking.T_wc)

            t_end = time.perf_counter()
            total_ms = (t_end - t0) * 1000.0

            self.last_profile = {
                "preprocess_ms": 0.0,
                "gate_ms": 0.0,
                "integrate_ms": 0.0,
                "extract_mesh_ms": 0.0,
                "normal_ms": 0.0,
                "total_ms": total_ms,
                "do_integrate": False,
                "mesh_updated": False,
                "mesh_vertices": self.last_mesh_vertex_count,
                "reason": frozen_reason,
                "vo_degraded": True,
                "frozen": True,
            }

            return MapSnapshot(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                map_data={
                    "integrated": False,
                    "reason": frozen_reason,
                    "vo_degraded": True,
                    "frozen": True,
                    "integrated_frames": self.integrated_frames,
                    "profile": self.last_profile,
                },
                extras={
                    "mesh": self.last_mesh,
                    "profile": self.last_profile,
                    "delta_pcd_world": None,
                },
            )

        # 未处于降级态：清掉冻结期间的一次性打印标志
        self.mapping_paused_by_vo_degraded = False

        if bool(tracking_extras.get("imu_residual_skip", False)):
            # 视觉转角和机内陀螺对不上。位姿链已经停在上一帧，这里也不写 TSDF。
            # 陀螺桥接帧不会带这个标记。
            self._remember_received_pose(tracking.T_wc)
            t_end = time.perf_counter()
            total_ms = (t_end - t0) * 1000.0
            self.last_profile = {
                "preprocess_ms": 0.0,
                "gate_ms": 0.0,
                "integrate_ms": 0.0,
                "extract_mesh_ms": 0.0,
                "normal_ms": 0.0,
                "total_ms": total_ms,
                "do_integrate": False,
                "mesh_updated": False,
                "mesh_vertices": self.last_mesh_vertex_count,
                "reason": "imu_residual_skip",
            }
            return MapSnapshot(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                map_data={
                    "integrated": False,
                    "reason": "imu_residual_skip",
                    "integrated_frames": self.integrated_frames,
                    "pose_gate_info": {"reason": "imu_residual_skip"},
                    "profile": self.last_profile,
                },
                extras={
                    "mesh": self.last_mesh,
                    "profile": self.last_profile,
                    "delta_pcd_world": None,
                },
            )

        # ------------------------------------------------------------
        # 1. RGBD preprocess
        # ------------------------------------------------------------
        t_pre0 = time.perf_counter()
        current_rgbd, rgbd_info = self.preprocessor.preprocess(frame.color, frame.depth)
        t_pre1 = time.perf_counter()

        preprocess_ms = (t_pre1 - t_pre0) * 1000.0

        if current_rgbd is None:
            # 预处理失败也是一包收到的位姿，否则下一包会拿更旧的基准。
            self._remember_received_pose(tracking.T_wc)
            t_end = time.perf_counter()
            total_ms = (t_end - t0) * 1000.0

            self.last_profile = {
                "preprocess_ms": preprocess_ms,
                "gate_ms": 0.0,
                "integrate_ms": 0.0,
                "extract_mesh_ms": 0.0,
                "normal_ms": 0.0,
                "total_ms": total_ms,
                "do_integrate": False,
                "mesh_updated": False,
                "mesh_vertices": self.last_mesh_vertex_count,
                "reason": "rgbd_preprocess_failed",
            }

            self._print_profile(
                frame_id=frame.frame_id,
                preprocess_ms=preprocess_ms,
                gate_ms=0.0,
                integrate_ms=0.0,
                extract_mesh_ms=0.0,
                normal_ms=0.0,
                total_ms=total_ms,
                do_integrate=False,
                mesh_updated=False,
                mesh_vertices=self.last_mesh_vertex_count,
                reason="rgbd_preprocess_failed",
            )

            return MapSnapshot(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                map_data={
                    "integrated": False,
                    "reason": "rgbd_preprocess_failed",
                    "rgbd_info": rgbd_info,
                    "integrated_frames": self.integrated_frames,
                    "profile": self.last_profile,
                },
            )

        # ------------------------------------------------------------
        # 2. integrate gate
        # ------------------------------------------------------------
        t_gate0 = time.perf_counter()
        do_integrate = self._should_integrate(packet)
        t_gate1 = time.perf_counter()

        gate_ms = (t_gate1 - t_gate0) * 1000.0

        # ------------------------------------------------------------
        # 3. TSDF integrate + local map update
        # ------------------------------------------------------------
        integrate_ms = 0.0
        self.last_integrate_breakdown = {}
        delta_pcd_world = None
        pose_gate_info = None

        # 跟踪丢失和 VO 恢复都不会走到这里改锚点。
        # 缺口期间连“步长很小”的帧也不写，直到回到上次融合位姿的 0.02m / 2° 内。
        consider_gap = do_integrate or self.gap_resolver.state != NORMAL
        if consider_gap:
            extrinsic = np.array(tracking.T_wc, dtype=np.float64, copy=True)
            kf_id = self._kf_id_from(tracking)
            decision = self.gap_resolver.step(
                extrinsic,
                float(frame.device_timestamp),
                frame.frame_id,
                kf_id,
                self.last_integrated_T_wc,
                self._pose_delta,
            )
            pose_gate_info = decision.as_dict()
            pose_gate_info["max_trans"] = self.max_mapping_pose_jump_trans
            pose_gate_info["max_rot_deg"] = self.max_mapping_pose_jump_rot_deg
            if decision.release_ids:
                self.registry.drop_keyframes(decision.release_ids)
            if not decision.integrate:
                do_integrate = False
                if decision.reason in ("mapping_pose_jump", "gap_abandoned"):
                    self.mapping_pose_reject_count += 1
                    self._log_pose_gap(frame.frame_id, decision)
                if decision.abandoned:
                    # 2026-11-16 修复"实时跑一会就特别慢/地图停止更新"：
                    # GapResolver 超时 ABANDONED 后状态回到 NORMAL，但融合锚点
                    # last_integrated_T_wc 仍停在缺口前的旧位姿。下一帧相对旧锚点
                    # 仍然是 30° 级跳变 -> 又进 PENDING_GAP -> 3s 后再次放弃，无限循环，
                    # 地图从此不再融合（实测日志 rot 恒 30°、reject_count 1->60）。
                    # 缺口被放弃 = 旧段对不上，直接把锚点重置为当前位姿，让融合从当前位置继续。
                    self.last_integrated_T_wc = np.array(
                        tracking.T_wc, dtype=np.float64, copy=True
                    )
                    self.last_received_T_wc = self.last_integrated_T_wc.copy()
                    if self.logger is not None:
                        self.logger.warning(
                            f"gap abandoned -> re-anchor at current pose, "
                            f"frame={frame.frame_id}, resume integrating",
                            frame_id=frame.frame_id,
                            force=True,
                        )
                else:
                    extras = dict(tracking.extras or {})
                    extras["pose_suspect"] = True
                    extras["kf_id"] = kf_id
                    tracking.extras = extras
                    self._remember_frame(tracking, frame, suspect=True)
            else:
                if decision.large_gap:
                    suspect_ids = [item.kf_id for item in decision.suspect if item.kf_id is not None]
                    for item in decision.suspect:
                        record = self.registry.get(item.kf_id) if item.kf_id is not None else None
                        if record is not None:
                            record.suspect = True
                    if not self.reversible.try_frame_to_model(
                        suspect_ids[0] if suspect_ids else None,
                        suspect_ids,
                    ):
                        if self.logger is not None:
                            self.logger.warning(
                                f"gap frame-to-model unavailable on CPU VoxelBlockGrid; "
                                f"abandon {len(suspect_ids)} suspect frames and do not write them. "
                                f"frame={frame.frame_id}",
                                frame_id=frame.frame_id,
                                force=True,
                            )
                do_integrate = True

        if do_integrate:
            # tracking.T_wc 就是 world -> camera，不取逆。
            extrinsic = np.array(tracking.T_wc, dtype=np.float64, copy=True)
            t_int0 = time.perf_counter()
            touched = self._integrate_vbg(extrinsic)
            t_vbg1 = time.perf_counter()
            kf_id = self._remember_frame(tracking, frame, suspect=False)
            t_kf1 = time.perf_counter()
            _reg_ms = 0.0
            _tex_ms = 0.0
            if touched is not None and len(touched) > 0:
                _t_reg = time.perf_counter()
                self.registry.on_integrate(touched, kf_id)
                _reg_ms = (time.perf_counter() - _t_reg) * 1000.0
                if self.use_incremental_mesh:
                    self.mesher.notify(
                        [BlockKey(int(row[0]), int(row[1]), int(row[2])) for row in touched]
                    )
                # 有新几何进了 TSDF，全量模式下标记待重抽。
                self._mesh_dirty = True
                _t_tex = time.perf_counter()
                if self.texture is not None:
                    self.texture.integrate(
                        self.preprocessor.last_color_u8,
                        self.preprocessor.last_depth_raw,
                        self._current_intrinsic(),
                        extrinsic,
                        touched,
                        max_blocks=32,
                    )
                _tex_ms = (time.perf_counter() - _t_tex) * 1000.0
            if self.local_map is not None:
                try:
                    pcd_cam = self._create_frame_pcd_for_local_map(frame)
                    if pcd_cam is not None and not pcd_cam.is_empty():
                        T_w_c = np.linalg.inv(extrinsic)
                        delta_pcd_world = self.local_map.integrate_frame_pcd(
                            pcd_cam,
                            T_w_c,
                        )
                except Exception as e:
                    if self.logger is not None:
                        self.logger.warning(
                            f"local_map update failed: {repr(e)}",
                            frame_id=frame.frame_id,
                        )
            t_int1 = time.perf_counter()
            integrate_ms = (t_int1 - t_int0) * 1000.0
            self.last_integrate_breakdown = {
                "vbg_ms": (t_vbg1 - t_int0) * 1000.0,
                "kf_ms": (t_kf1 - t_vbg1) * 1000.0,
                "reg_ms": _reg_ms,
                "tex_ms": _tex_ms,
                "local_map_ms": max(
                    0.0,
                    integrate_ms
                    - (t_vbg1 - t_int0) * 1000.0
                    - (t_kf1 - t_vbg1) * 1000.0
                    - _reg_ms
                    - _tex_ms,
                ),
                "n_blocks": int(0 if touched is None else len(touched)),
            }
            self.integrated_frames += 1
            self.last_integrated_T_wc = extrinsic.copy()

        # ------------------------------------------------------------
        # 4. 运行时网格发布。
        #    窗口只看整张 extract_triangle_mesh().to_legacy()。
        #    增量 mesher 按块抽面会留下约 32cm 的方片，不再写入 last_mesh。
        #    节拍与旧流程一致：每 mesh_update_interval 个已融合帧抽一次。
        # ------------------------------------------------------------
        extract_mesh_ms = 0.0
        normal_ms = 0.0
        mesh_updated = False
        extracted_vertices = 0
        # 脏块重放不能只在增量模式下跑。回环修正位姿后，被修正关键帧触达的体素
        # 必须清零再按新位姿重写，全量 MC 才会抽出纠正后的几何；否则修正只改了
        # 跟踪位姿，画面上的分层原样留着。
        rebuild_ms = 0.0
        if self.registry.dirty_count() > 0:
            rebuild_started = time.perf_counter()
            if self.use_incremental_mesh:
                self.reversible.rebuild_dirty(budget_blocks=64, time_budget_ms=40.0)
            else:
                self.reversible.rebuild_dirty(budget_blocks=128, time_budget_ms=60.0)
            rebuild_ms = (time.perf_counter() - rebuild_started) * 1000.0
            self._mesh_dirty = True
        if self.use_incremental_mesh and self._block_mesher_enabled:
            try:
                self.mesher.update(
                    self.volume,
                    limit_blocks=64,
                    time_budget_ms=30.0,
                )
            except Exception as exc:
                self._block_mesher_enabled = False
                print(
                    "[mapper] incremental block mesh skipped, preview uses full extract: "
                    f"{exc}"
                )
        interval = max(1, int(self.mesh_update_interval))
        on_cadence = (
            bool(do_integrate)
            and self.integrated_frames > 0
            and (self.integrated_frames % interval) == 0
        )
        if on_cadence and (self._mesh_dirty or self.last_mesh is None):
            self._last_full_mesh_t = time.perf_counter()
            mesh_updated, extract_mesh_ms, normal_ms, extracted_vertices = self._publish_full_mesh()

        # ------------------------------------------------------------
        # 5. total
        # ------------------------------------------------------------
        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000.0

        self.last_profile = {
            "preprocess_ms": preprocess_ms,
            "gate_ms": gate_ms,
            "integrate_ms": integrate_ms,
            "integrate_breakdown": getattr(self, "last_integrate_breakdown", {}),
            "extract_mesh_ms": extract_mesh_ms,
            "normal_ms": normal_ms,
            "total_ms": total_ms,
            "do_integrate": do_integrate,
            "mesh_updated": mesh_updated,
            "mesh_vertices": self.last_mesh_vertex_count,
            "extracted_vertices": extracted_vertices,
            "mesh_mode": "full",
            "mesh_full_ms": self._full_mesh_dt_ms,
            "mesh_full_count": self._full_mesh_count,
            "rebuild_ms": rebuild_ms,
            "loop_corrected_kf": loop_corrected,
            "dirty_blocks": self.registry.dirty_count(),
            "integrated_frames": self.integrated_frames,
            "total_packets": self.total_packets,
            "pose_gate_info": pose_gate_info,
        }

        # 诊断用。跳变拒绝不会因为「相对上一包步长很小」而改写融合锚点。
        self._remember_received_pose(tracking.T_wc)

        self._print_profile(
            frame_id=frame.frame_id,
            preprocess_ms=preprocess_ms,
            gate_ms=gate_ms,
            integrate_ms=integrate_ms,
            extract_mesh_ms=extract_mesh_ms,
            normal_ms=normal_ms,
            total_ms=total_ms,
            do_integrate=do_integrate,
            mesh_updated=mesh_updated,
            mesh_vertices=self.last_mesh_vertex_count,
        )

        map_data = {
            "integrated": do_integrate,
            "integrated_frames": self.integrated_frames,
            "total_packets": self.total_packets,
            "last_frame_id": frame.frame_id,
            "mesh_vertex_count": self.last_mesh_vertex_count,
            "mesh_updated": mesh_updated,
            "pose_gate_info": pose_gate_info,
            "gap_state": None if not pose_gate_info else pose_gate_info.get("gap_state"),
            "profile": self.last_profile,
        }

        return MapSnapshot(
            frame_id=frame.frame_id,
            timestamp=frame.device_timestamp,
            map_data=map_data,
            extras={
                "mesh": self.last_mesh,
                "rgbd_info": rgbd_info,
                "profile": self.last_profile,
                "delta_pcd_world": delta_pcd_world,
            },
        )

    def _current_intrinsic(self):
        return np.asarray(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def _kf_id_from(self, tracking) -> int:
        extras = dict(tracking.extras or {})
        if extras.get("kf_id") is None:
            self._next_kf_id += 1
            extras["kf_id"] = self._next_kf_id
        else:
            self._next_kf_id = max(self._next_kf_id, int(extras["kf_id"]))
        tracking.extras = extras
        return int(extras["kf_id"])

    def _remember_frame(self, tracking, frame, suspect: bool) -> int:
        kf_id = self._kf_id_from(tracking)
        depth = self.preprocessor.last_depth_raw
        color = self.preprocessor.last_color_u8
        if depth is None or color is None:
            return kf_id
        scale = self.preprocessor.depth_scale
        if scale is None:
            scale = self.depth_scale if self.depth_scale is not None else 1000.0
        self.registry.remember(
            KeyframeRecord(
                kf_id=kf_id,
                T_wc=np.array(tracking.T_wc, dtype=np.float64, copy=True),
                intrinsic=self._current_intrinsic(),
                depth_scale=float(scale),
                depth_max=float(self.depth_trunc),
                depth_u16=np.array(depth, copy=True),
                color_u8=np.array(color, copy=True),
                suspect=bool(suspect),
                frame_id=int(frame.frame_id),
            )
        )
        return kf_id

    def _log_pose_gap(self, frame_id, decision) -> None:
        if self.logger is None:
            return
        if decision.reason == "gap_abandoned":
            self.logger.warning(
                f"gap abandoned: frame={frame_id} "
                f"frames>{self.MAX_GAP_FRAMES} or seconds>{self.MAX_GAP_SECONDS}. "
                f"Drop this stretch and do not write TSDF. "
                f"reject_count={self.mapping_pose_reject_count}.",
                frame_id=frame_id,
                force=True,
            )
            return
        outside = (
            decision.trans > self.max_mapping_pose_jump_trans
            or decision.rot_deg > self.max_mapping_pose_jump_rot_deg
        )
        if outside:
            detail = (
                f"pose jump reject: frame={frame_id} "
                f"trans={decision.trans:.4f}m>{self.max_mapping_pose_jump_trans:.4f}m "
                f"rot={decision.rot_deg:.2f}deg>{self.max_mapping_pose_jump_rot_deg:.2f}deg "
            )
        else:
            detail = (
                f"pose gap hold: frame={frame_id} "
                f"trans={decision.trans:.4f}m rot={decision.rot_deg:.2f}deg "
            )
        self.logger.warning(
            detail
            + f"gap_state={decision.state} reject_count={self.mapping_pose_reject_count}. "
            f"PENDING_GAP writes nothing until the pose is within "
            f"{self.gap_resolver.resume_trans:.3f}m / {self.gap_resolver.resume_rot_deg:.1f}deg "
            f"of the last integrated anchor.",
            frame_id=frame_id,
        )

    def _triangle_blocks_from_mesh(self, mesh):
        """按三角形质心反算它落在哪个体素块里，供全量网格贴图定位。

        返回 (n_tri, 3) 的 int64 块坐标；网格为空或拿不到顶点时返回 None。
        """
        try:
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            tris = np.asarray(mesh.triangles)
        except Exception:
            return None
        if verts.size == 0 or tris.ndim != 2 or tris.shape[0] == 0:
            return None
        extent = np.float32(float(self._VBG_BLOCK_RESOLUTION) * float(self.voxel_length))
        if extent <= 0:
            return None
        # 质心用 float32 累加即可：块边长 0.32 m，float32 相对误差 1e-7，远小于体素尺度。
        centroid = verts[tris].mean(axis=1)
        return np.floor(centroid / extent).astype(np.int64)

    def _publish_full_mesh(self):
        """全量 Marching Cubes：整个体积一次抽完，整片替换渲染网格。

        块与块之间由同一次等值面反解生成，天然融合，不会出现逐块拼凑的碎片。
        返回 (mesh_updated, extract_mesh_ms, normal_ms, vertex_count)。
        """
        t0 = time.perf_counter()
        mesh = self._extract_legacy_mesh()
        t1 = time.perf_counter()
        extract_ms = (t1 - t0) * 1000.0
        n_vert = 0 if mesh is None else int(len(mesh.vertices))
        self._full_mesh_count += 1
        self._full_mesh_dt_ms = extract_ms
        # 这一版几何已经把当前体积算进去了，脏标记清掉。
        self._mesh_dirty = False

        if mesh is None or n_vert < self.mesh_min_vertices_to_show:
            return False, extract_ms, 0.0, n_vert

        normal_ms = 0.0
        if self.texture is not None and (
            self.texture.last_atlas is not None or self.texture._color
        ):
            # 全量抽取不带 per-triangle 块归属，按三角形质心反算块坐标后批量写 UV，
            # 这样纹理仍按块正确落位，且不用逐三角形走 Python 循环。
            tri_blocks = self._triangle_blocks_from_mesh(mesh)
            if tri_blocks is not None:
                mesh = self.texture.apply_to_mesh_by_blocks(mesh, tri_blocks)
            else:
                mesh = self.texture.apply_to_mesh(mesh)
        mesh = self._apply_output_axis_transform(mesh)
        t2 = time.perf_counter()
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        normal_ms = (time.perf_counter() - t2) * 1000.0

        self.last_mesh = mesh
        self.last_mesh_vertex_count = n_vert
        return True, extract_ms, normal_ms, n_vert

    def _publish_incremental_mesh(self) -> bool:
        """块级方片不再写入 last_mesh / get_latest_mesh。窗口只用整张抽取。"""
        return False

    def on_keyframe_pose_updated(self, kf_id: int, T_wc_new: np.ndarray) -> int:
        """显式修正一个关键帧并标记脏块。现有 CPU 回环不会调用这里。"""
        with self._lock:
            return self.reversible.on_pose_updated(int(kf_id), np.asarray(T_wc_new, dtype=np.float64))

    def get_latest_mesh(self):
        with self._lock:
            return self.last_mesh

    def save_final_mesh(self, prefix="imu_fusion_model_final"):
        with self._lock:
            final_mesh = self._extract_legacy_mesh()
            if len(final_mesh.vertices) == 0:
                if self.logger is not None:
                    self.logger.save("没有有效模型数据可保存")
                return False, None, None

            final_mesh = self._apply_output_axis_transform(final_mesh)
            if not final_mesh.has_vertex_normals():
                final_mesh.compute_vertex_normals()
            if self.texture is not None and (
                self.texture.last_atlas is not None or self.texture._color
            ):
                # 保存是一次性动作，图集必须是最新的，不能吃运行时那份节流缓存。
                self.texture._pack_atlas(force=True)
                tri_blocks = self._triangle_blocks_from_mesh(final_mesh)
                if tri_blocks is not None:
                    final_mesh = self.texture.apply_to_mesh_by_blocks(final_mesh, tri_blocks)
                else:
                    final_mesh = self.texture.apply_to_mesh(final_mesh)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            hist_path = os.path.join(self.model_dir, f"{prefix}_{ts}.obj")
            latest_path = os.path.join(self.model_dir, f"{prefix}.obj")

            ok_hist = o3d.io.write_triangle_mesh(
                hist_path,
                final_mesh,
                write_vertex_normals=True,
            )

            if ok_hist:
                if self.texture is not None:
                    atlas_path = os.path.join(self.model_dir, f"{prefix}_{ts}_atlas.png")
                    self.texture.save_atlas(atlas_path)
                shutil.copyfile(hist_path, latest_path)
                if self.logger is not None:
                    self.logger.save(f"模型历史版: {hist_path}")
                    self.logger.save(f"模型最新版: {latest_path}")
                return True, hist_path, latest_path

            if self.logger is not None:
                self.logger.save("历史版模型保存失败")
            return False, None, None
