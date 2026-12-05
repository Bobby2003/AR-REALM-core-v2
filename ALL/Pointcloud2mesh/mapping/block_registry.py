"""块坐标与关键帧的反向索引。

只保存仍被块引用的关键帧图像。内存里最多留一份 LRU，其余深度用 16 位 PNG 落盘。
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class BlockKey:
    x: int
    y: int
    z: int


@dataclass
class KeyframeRecord:
    kf_id: int
    T_wc: np.ndarray
    intrinsic: np.ndarray
    depth_scale: float
    depth_max: float
    depth_u16: np.ndarray | None = None
    color_u8: np.ndarray | None = None
    suspect: bool = False
    frame_id: int | None = None
    depth_path: str | None = None
    color_path: str | None = None


def block_keys_from_array(blocks: np.ndarray) -> list[BlockKey]:
    arr = np.asarray(blocks, dtype=np.int32)
    if arr.size == 0:
        return []
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"blocks must be (N,3), got {arr.shape}")
    return [BlockKey(int(x), int(y), int(z)) for x, y, z in arr]


class BlockRegistry:
    """双向索引：block -> 贡献它的关键帧；keyframe -> 它触碰的 block。"""

    def __init__(
        self,
        storage_dir: str | Path,
        lru_size: int = 32,
        ring_size: int = 256,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.lru_size = max(1, int(lru_size))
        self.ring_size = max(1, int(ring_size))

        self._kf_to_blocks: dict[int, set[BlockKey]] = {}
        self._block_to_kf: dict[BlockKey, set[int]] = {}
        self._records: dict[int, KeyframeRecord] = {}
        self._ring: list[int] = []
        self._memory: OrderedDict[int, None] = OrderedDict()

        self._dirty: dict[BlockKey, float] = {}
        self._observed_at: dict[BlockKey, float] = {}

    def remember(self, record: KeyframeRecord) -> None:
        record.T_wc = np.array(record.T_wc, dtype=np.float64, copy=True)
        record.intrinsic = np.array(record.intrinsic, dtype=np.float64, copy=True)
        if record.depth_u16 is not None:
            record.depth_u16 = np.ascontiguousarray(record.depth_u16)
        if record.color_u8 is not None:
            record.color_u8 = np.ascontiguousarray(record.color_u8)
        self._records[int(record.kf_id)] = record
        if record.kf_id not in self._kf_to_blocks:
            self._kf_to_blocks[int(record.kf_id)] = set()
        self._touch_memory(int(record.kf_id))
        if record.kf_id not in self._ring:
            self._ring.append(int(record.kf_id))
        self._evict_ring()

    def on_integrate(self, blocks: np.ndarray, kf_id: int) -> None:
        """融合成功后登记。blocks 为 (N,3) int32 块坐标。"""
        kf_id = int(kf_id)
        now = time.monotonic()
        keys = block_keys_from_array(blocks)
        owned = self._kf_to_blocks.setdefault(kf_id, set())
        for key in keys:
            owned.add(key)
            self._block_to_kf.setdefault(key, set()).add(kf_id)
            self._observed_at[key] = now
        self._release_unreferenced()

    def blocks_of(self, kf_id: int) -> list[BlockKey]:
        return list(self._kf_to_blocks.get(int(kf_id), ()))

    def keyframe_ids(self, newest_first: bool = True) -> list[int]:
        """当前仍持有记录的关键帧 id。回环修正要把同一修正量刷到所有历史帧上。"""
        ids = [kf_id for kf_id in self._ring if kf_id in self._records]
        if newest_first:
            ids.reverse()
        return ids

    def keyframes_of(self, block: BlockKey) -> set[int]:
        return set(self._block_to_kf.get(block, ()))

    def update_pose(self, kf_id: int, T_wc_new: np.ndarray) -> None:
        record = self._records.get(int(kf_id))
        if record is None:
            return
        record.T_wc = np.array(T_wc_new, dtype=np.float64, copy=True)

    def pose_of(self, kf_id: int) -> np.ndarray | None:
        """只读位姿，不碰 LRU、不触发磁盘回载。回环修正要扫全部关键帧。"""
        record = self._records.get(int(kf_id))
        if record is None:
            return None
        return np.array(record.T_wc, dtype=np.float64, copy=True)

    def mark_dirty(self, blocks: Iterable[BlockKey], reason: str) -> None:
        """置脏。500ms 内重复标记同一块只保留一次。"""
        del reason
        now = time.monotonic()
        for block in blocks:
            previous = self._dirty.get(block)
            if previous is not None and (now - previous) < 0.5:
                self._observed_at[block] = now
                continue
            self._dirty[block] = now
            self._observed_at[block] = now

    def pop_dirty(self, budget: int) -> list[BlockKey]:
        """按最近被观察优先取出脏块。"""
        if budget <= 0 or not self._dirty:
            return []
        ordered = sorted(
            self._dirty.keys(),
            key=lambda key: self._observed_at.get(key, 0.0),
            reverse=True,
        )
        chosen = ordered[: int(budget)]
        for key in chosen:
            self._dirty.pop(key, None)
        return chosen

    def dirty_count(self) -> int:
        return len(self._dirty)

    def get(self, kf_id: int) -> KeyframeRecord | None:
        record = self._records.get(int(kf_id))
        if record is None:
            return None
        self._load_images(record)
        self._touch_memory(int(kf_id))
        return record

    def drop_keyframes(self, kf_ids: Iterable[int]) -> None:
        for kf_id in list(kf_ids):
            self._drop_keyframe(int(kf_id))

    def unlink_blocks(self, blocks: Iterable[BlockKey]) -> None:
        for block in blocks:
            for kf_id in list(self._block_to_kf.get(block, ())):
                owned = self._kf_to_blocks.get(kf_id)
                if owned is not None:
                    owned.discard(block)
            self._block_to_kf.pop(block, None)

    def _touch_memory(self, kf_id: int) -> None:
        if kf_id in self._memory:
            self._memory.move_to_end(kf_id)
        else:
            self._memory[kf_id] = None
        while len(self._memory) > self.lru_size:
            old_id, _ = self._memory.popitem(last=False)
            self._spill(old_id)

    def _spill(self, kf_id: int) -> None:
        record = self._records.get(kf_id)
        if record is None:
            return
        if record.depth_u16 is not None:
            depth_path = self.storage_dir / f"{kf_id}_depth.png"
            cv2.imwrite(str(depth_path), np.asarray(record.depth_u16))
            record.depth_path = str(depth_path)
            record.depth_u16 = None
        if record.color_u8 is not None:
            color_path = self.storage_dir / f"{kf_id}_color.png"
            cv2.imwrite(str(color_path), np.asarray(record.color_u8))
            record.color_path = str(color_path)
            record.color_u8 = None
        meta_path = self.storage_dir / f"{kf_id}.json"
        meta_path.write_text(
            json.dumps(
                {
                    "kf_id": record.kf_id,
                    "frame_id": record.frame_id,
                    "suspect": record.suspect,
                    "depth_scale": record.depth_scale,
                    "depth_max": record.depth_max,
                    "T_wc": record.T_wc.tolist(),
                    "intrinsic": record.intrinsic.tolist(),
                }
            ),
            encoding="utf-8",
        )

    def _load_images(self, record: KeyframeRecord) -> None:
        if record.depth_u16 is None and record.depth_path:
            loaded = cv2.imread(record.depth_path, cv2.IMREAD_UNCHANGED)
            if loaded is not None:
                record.depth_u16 = np.ascontiguousarray(loaded)
        if record.color_u8 is None and record.color_path:
            loaded = cv2.imread(record.color_path, cv2.IMREAD_COLOR)
            if loaded is not None:
                record.color_u8 = np.ascontiguousarray(loaded)

    def _evict_ring(self) -> None:
        while len(self._ring) > self.ring_size:
            oldest = self._ring.pop(0)
            self._drop_keyframe(oldest)

    def _drop_keyframe(self, kf_id: int) -> None:
        blocks = self._kf_to_blocks.pop(kf_id, set())
        for block in blocks:
            owners = self._block_to_kf.get(block)
            if owners is None:
                continue
            owners.discard(kf_id)
            if not owners:
                self._block_to_kf.pop(block, None)
        record = self._records.pop(kf_id, None)
        self._memory.pop(kf_id, None)
        if kf_id in self._ring:
            self._ring.remove(kf_id)
        if record is not None:
            for path in (record.depth_path, record.color_path):
                if path:
                    Path(path).unlink(missing_ok=True)
            meta = self.storage_dir / f"{kf_id}.json"
            meta.unlink(missing_ok=True)

    def _release_unreferenced(self) -> None:
        """没有任何存活块再引用的关键帧可以释放。"""
        for kf_id in list(self._records):
            if self._kf_to_blocks.get(kf_id):
                continue
            record = self._records.get(kf_id)
            if record is not None and record.suspect:
                continue
            if kf_id in self._kf_to_blocks and not self._kf_to_blocks[kf_id]:
                self._drop_keyframe(kf_id)
