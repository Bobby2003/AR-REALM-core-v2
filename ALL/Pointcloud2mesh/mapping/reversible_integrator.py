"""块级清零后按关键帧重放。不做逐体素减权重。"""

from __future__ import annotations

import time

import numpy as np
import open3d as o3d

from .block_registry import BlockKey, BlockRegistry


def _cpu_numpy(tensor):
    if hasattr(tensor, "is_cpu") and not bool(tensor.is_cpu):
        tensor = tensor.cpu()
    return tensor.numpy()


def _image_for_volume(volume, array: np.ndarray) -> o3d.t.geometry.Image:
    contiguous = np.ascontiguousarray(array)
    device = volume.hashmap().device
    if str(device).upper().startswith("CPU"):
        return o3d.t.geometry.Image(contiguous)
    return o3d.t.geometry.Image(o3d.core.Tensor(contiguous, device=device))


def _blocks_tensor(volume, coords: np.ndarray) -> o3d.core.Tensor:
    return o3d.core.Tensor(np.ascontiguousarray(coords), device=volume.hashmap().device)


def _pose_tensor(T_wc: np.ndarray) -> o3d.core.Tensor:
    return o3d.core.Tensor(np.asarray(T_wc, dtype=np.float64), dtype=o3d.core.Dtype.Float64)


def _intrinsic_tensor(intrinsic: np.ndarray) -> o3d.core.Tensor:
    return o3d.core.Tensor(np.asarray(intrinsic, dtype=np.float64), dtype=o3d.core.Dtype.Float64)


def clear_blocks(volume, block_coords: np.ndarray) -> int:
    """把哈希表里这些块的 tsdf / weight / color 写成 0。返回实际清掉的块数。"""
    coords = np.asarray(block_coords, dtype=np.int32)
    if coords.size == 0:
        return 0
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"block_coords must be (N,3), got {coords.shape}")
    device = volume.hashmap().device
    found, mask = volume.hashmap().find(
        o3d.core.Tensor(np.ascontiguousarray(coords), device=device)
    )
    slots = np.asarray(_cpu_numpy(found), dtype=np.int64)
    valid = np.asarray(_cpu_numpy(mask), dtype=bool)
    slots = slots[valid]
    if slots.size == 0:
        return 0
    for name in ("tsdf", "weight", "color"):
        attr = volume.attribute(name)
        if hasattr(attr, "is_cpu") and not bool(attr.is_cpu):
            index = o3d.core.Tensor(
                np.ascontiguousarray(slots.astype(np.int64, copy=False)),
                dtype=o3d.core.Dtype.Int64,
                device=attr.device,
            )
            attr[index] = 0
        else:
            attr.numpy()[slots] = 0
    return int(slots.size)


class ReversibleIntegrator:
    def __init__(
        self,
        registry: BlockRegistry,
        volume,
        mesher,
        trunc_voxel_multiplier: float,
        max_dirty_blocks: int = 4096,
        logger=None,
    ):
        self.registry = registry
        self.volume = volume
        self.mesher = mesher
        self.trunc_voxel_multiplier = float(trunc_voxel_multiplier)
        self.max_dirty_blocks = int(max_dirty_blocks)
        self.logger = logger
        self.frame_to_model_available = False

    def on_pose_updated(self, kf_id: int, T_wc_new: np.ndarray) -> int:
        """关键帧位姿被修正后调用。返回置脏块数。

        现有 CPU 回环不会调用这里。回环只改跟踪位姿，不回头改已经写入的体素。
        """
        blocks = self.registry.blocks_of(int(kf_id))
        self.registry.update_pose(int(kf_id), T_wc_new)
        if len(blocks) > self.max_dirty_blocks:
            self._reintegrate_whole_frame(int(kf_id), blocks)
            return len(blocks)
        self.registry.mark_dirty(blocks, "pose_update")
        return len(blocks)

    def try_frame_to_model(self, anchor_kf_id: int | None, suspect_ids: list[int]) -> bool:
        """局部重定位需要 tensor ICP 或体积 raycast 配准。这条机器上两者都不能开。"""
        del anchor_kf_id, suspect_ids
        return False

    def rebuild_dirty(self, budget_blocks: int = 64, time_budget_ms: float = 40.0) -> int:
        """清零脏块，再用仍关联的关键帧重积分。"""
        dirty = self.registry.pop_dirty(int(budget_blocks))
        if not dirty:
            return 0
        return self.rebuild_blocks(dirty, time_budget_ms=time_budget_ms)

    def rebuild_blocks(
        self,
        blocks: list[BlockKey],
        time_budget_ms: float = 40.0,
    ) -> int:
        if not blocks:
            return 0
        started = time.perf_counter()
        contributors: set[int] = set()
        for block in blocks:
            contributors.update(self.registry.keyframes_of(block))
        self.registry.unlink_blocks(blocks)
        coords = np.asarray([(b.x, b.y, b.z) for b in blocks], dtype=np.int32)
        clear_blocks(self.volume, coords)
        return self._rebuild_known(blocks, contributors, started, time_budget_ms)

    def _rebuild_known(self, dirty, contributors, started, time_budget_ms) -> int:
        # rebuild_dirty 的收集必须发生在 unlink 之前。这里只服务 rebuild_blocks。
        ordered = sorted(contributors)
        dirty_set = set(dirty)
        replayed = 0
        for kf_id in ordered:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if elapsed_ms > float(time_budget_ms):
                self.registry.mark_dirty(dirty_set, "rebuild_budget")
                break
            wrote = self._replay_keyframe(kf_id, dirty_set)
            replayed += wrote
        if self.mesher is not None:
            # 先排队再丢缓存：块已经被清零重写，旧的三角形和当前体素对不上，
            # 不清掉会一直沿用旧几何。丢掉后由下一次 update 重新抽取。
            self.mesher.notify(dirty)
            self.mesher.discard(dirty)
        self.registry._release_unreferenced()
        return len(dirty)

    def _replay_keyframe(self, kf_id: int, dirty_set: set[BlockKey]) -> int:
        record = self.registry.get(kf_id)
        if record is None or record.depth_u16 is None:
            return 0
        depth = _image_for_volume(self.volume, record.depth_u16)
        intrinsic = _intrinsic_tensor(record.intrinsic)
        extrinsic = _pose_tensor(record.T_wc)
        frame_blocks = self.volume.compute_unique_block_coordinates(
            depth,
            intrinsic,
            extrinsic,
            float(record.depth_scale),
            float(record.depth_max),
            self.trunc_voxel_multiplier,
        )
        frame_np = np.asarray(_cpu_numpy(frame_blocks), dtype=np.int32)
        if frame_np.size == 0:
            return 0
        chosen = [
            row
            for row in frame_np
            if BlockKey(int(row[0]), int(row[1]), int(row[2])) in dirty_set
        ]
        if not chosen:
            return 0
        chosen_np = np.asarray(chosen, dtype=np.int32)
        color_np = record.color_u8
        if color_np is None:
            color_np = np.zeros((*record.depth_u16.shape, 3), dtype=np.uint8)
        self.volume.integrate(
            _blocks_tensor(self.volume, chosen_np),
            depth,
            _image_for_volume(self.volume, color_np),
            intrinsic,
            intrinsic,
            extrinsic,
            float(record.depth_scale),
            float(record.depth_max),
            self.trunc_voxel_multiplier,
        )
        self.registry.on_integrate(chosen_np, kf_id)
        return int(chosen_np.shape[0])

    def _reintegrate_whole_frame(self, kf_id: int, blocks: list[BlockKey]) -> None:
        if self.logger is not None:
            self.logger.warning(
                f"dirty blocks {len(blocks)} exceed MAX_DIRTY_BLOCKS="
                f"{self.max_dirty_blocks}. Drop per-block replay and reintegrate "
                f"keyframe {kf_id} as one frame.",
                force=True,
            )
        self.registry.unlink_blocks(blocks)
        coords = np.asarray([(b.x, b.y, b.z) for b in blocks], dtype=np.int32)
        clear_blocks(self.volume, coords)
        record = self.registry.get(kf_id)
        if record is None or record.depth_u16 is None:
            return
        depth = _image_for_volume(self.volume, record.depth_u16)
        intrinsic = _intrinsic_tensor(record.intrinsic)
        extrinsic = _pose_tensor(record.T_wc)
        frame_blocks = self.volume.compute_unique_block_coordinates(
            depth,
            intrinsic,
            extrinsic,
            float(record.depth_scale),
            float(record.depth_max),
            self.trunc_voxel_multiplier,
        )
        frame_np = np.asarray(_cpu_numpy(frame_blocks), dtype=np.int32)
        if frame_np.size == 0:
            return
        color_np = record.color_u8
        if color_np is None:
            color_np = np.zeros((*record.depth_u16.shape, 3), dtype=np.uint8)
        self.volume.integrate(
            frame_blocks,
            depth,
            _image_for_volume(self.volume, color_np),
            intrinsic,
            intrinsic,
            extrinsic,
            float(record.depth_scale),
            float(record.depth_max),
            self.trunc_voxel_multiplier,
        )
        self.registry.on_integrate(frame_np, kf_id)
        if self.mesher is not None:
            self.mesher.notify(block_keys_safe(frame_np))
        self.registry._release_unreferenced()


def block_keys_safe(blocks: np.ndarray) -> list[BlockKey]:
    arr = np.asarray(blocks, dtype=np.int32)
    if arr.size == 0:
        return []
    return [BlockKey(int(r[0]), int(r[1]), int(r[2])) for r in arr]
