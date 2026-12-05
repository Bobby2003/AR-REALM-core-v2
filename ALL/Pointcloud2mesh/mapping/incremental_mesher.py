"""脏块 marching cubes，只给可撤销融合做块级记账。

实时预览不走这里。窗口上的网格由 Mapper 对整个体积做
extract_triangle_mesh 再 to_legacy()，避免每块单独抽成约 32cm 的方片。

本版针对「mesh 一块一块 + 明显变慢」做了四处结构性修正：

1. ``_faces_with_weight`` 全向量化。原实现是「面 -> 顶点 -> 8 邻位」三层 Python
   循环，单块 100~600 ms，而 mapper 单帧只给 30 ms 预算，队列永远追不上，于是
   只有少数块被抽过，表现为一块一块。
2. 顶点去重改为增量缓存：全局 key -> 索引字典 + 可增长顶点数组 + 引用计数。
   只有本次真正新出现的块顶点才走 Python 循环；``_delta`` 退化为纯 numpy 拼接。
   原实现每帧两次全量 ``np.vectorize(remap.get)``，耗时随已抽块数线性恶化。
3. 队列换 ``collections.deque``，``pop(0)`` 的 O(n) 变 ``popleft()`` 的 O(1)。
4. 属性在 ``update`` 里拷到 CPU 再 ``numpy()``，块循环内复用。CUDA 体积不能直接当 CPU 读。

另外修掉降采样与块 core 边界的错位：只有当 halo 是 stride 的整数倍时，各块的
采样格点才落在同一张全局偶数格点上，块与块之间才能接上；否则必出块缝台阶。
"""

from __future__ import annotations

import time
import warnings
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from skimage.measure import marching_cubes

from .block_registry import BlockKey


def _cpu_numpy(tensor):
    if hasattr(tensor, "is_cpu") and not bool(tensor.is_cpu):
        tensor = tensor.cpu()
    return tensor.numpy()


def _hashmap_find(volume, coord_np):
    device = volume.hashmap().device
    key = o3d.core.Tensor(np.ascontiguousarray(coord_np), device=device)
    return volume.hashmap().find(key)

# 立方体 8 个角在 (x, y, z) 上的偏移。与 _faces_with_weight 的向量化版本共用。
_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int64,
)

# 向量化权重检查的分片大小，控制 (M, 3, 8, 3) 中间数组的峰值内存。
_FACE_CHUNK = 4096


@dataclass
class MeshDelta:
    replaced: list[BlockKey]
    vertices: np.ndarray
    triangles: np.ndarray
    vertex_colors: np.ndarray | None
    vertex_normals: np.ndarray | None = None


@dataclass
class _BlockSlice:
    keys: list[tuple]
    positions: np.ndarray
    normals: np.ndarray
    colors: np.ndarray
    triangles: np.ndarray
    # 局部顶点 -> 全局顶点索引。由 IncrementalMesher._store 填。
    remap: np.ndarray | None = field(default=None)


class IncrementalMesher:
    def __init__(
        self,
        voxel_size: float,
        block_res: int = 16,
        level: float = 0.0,
        halo: int = 1,
        preview_voxel: float | None = None,
    ):
        self.voxel_size = float(voxel_size)
        self.block_res = int(block_res)
        self.level = float(level)
        preview = float(preview_voxel) if preview_voxel else self.voxel_size
        ratio = preview / self.voxel_size
        self.stride = max(1, int(round(ratio))) if ratio >= 1.5 else 1
        # 降采样时 halo 必须是 stride 的整数倍，否则块 core 边界不落在采样格点上，
        # 相邻块各插各的，接缝处直接出台阶。
        if self.stride > 1:
            halo = int(np.ceil(float(halo) / self.stride)) * self.stride
        self.halo = int(halo)

        self._queue: deque[BlockKey] = deque()
        self._queued: set[BlockKey] = set()
        self._slices: dict[BlockKey, _BlockSlice | None] = {}
        self.triangle_blocks: list[BlockKey] = []

        # ---- 增量顶点池 ----
        self._vkeys: dict[tuple, int] = {}
        cap = 8192
        self._vpos = np.zeros((cap, 3), dtype=np.float64)
        self._vnrm = np.zeros((cap, 3), dtype=np.float64)
        self._vcol = np.zeros((cap, 3), dtype=np.float64)
        self._vref = np.zeros(cap, dtype=np.int32)
        self._vcount = 0
        # 每个块已映射到全局索引的三角形，避免每帧重算。
        self._tri_cache: dict[BlockKey, np.ndarray] = {}

        # ---- 拼接缓存 ----
        self._asm_cache: MeshDelta | None = None
        self._asm_dirty = True
        self.version = 0

    # ------------------------------------------------------------------
    # 入队 / 出队
    # ------------------------------------------------------------------
    def notify(self, blocks) -> None:
        for block in blocks:
            if not isinstance(block, BlockKey):
                block = BlockKey(int(block[0]), int(block[1]), int(block[2]))
            if block in self._queued:
                continue
            self._queued.add(block)
            self._queue.append(block)

    def discard(self, blocks) -> None:
        """丢掉这些块的几何缓存并释放其顶点引用。

        脏块重放会把块清零再重写，旧的三角形已经和体素对不上。清掉后由下一次
        ``update`` 重新抽取；不清理的话会一直沿用清零前的旧几何。
        """
        for block in blocks:
            if not isinstance(block, BlockKey):
                block = BlockKey(int(block[0]), int(block[1]), int(block[2]))
            old = self._slices.pop(block, None)
            self._tri_cache.pop(block, None)
            if old is not None and old.remap is not None:
                self._vref[old.remap] -= 1
            self._asm_dirty = True

    def update(self, volume, limit_blocks: int = 64, time_budget_ms: float = 30.0) -> MeshDelta:
        started = time.perf_counter()
        replaced: list[BlockKey] = []
        budget = max(0, int(limit_blocks))
        attrs = self._volume_arrays(volume)
        if attrs is None:
            # CUDA 属性读不回 CPU 时不做逐块预览，调用方只用整张抽取。
            return self._delta([])
        while self._queue and len(replaced) < budget:
            # 至少处理一块再谈预算，否则预算为 0 时队列永远不动。
            if replaced and (time.perf_counter() - started) * 1000.0 > float(time_budget_ms):
                break
            block = self._queue.popleft()
            self._queued.discard(block)
            self._store(block, self._mesh_block(volume, block, attrs))
            replaced.append(block)
        if replaced:
            self._maybe_compact()
        return self._delta(replaced)

    def as_legacy_mesh(self) -> o3d.geometry.TriangleMesh | None:
        delta = self._delta([])
        if delta.vertices.size == 0:
            return None
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(delta.vertices)
        mesh.triangles = o3d.utility.Vector3iVector(delta.triangles)
        if delta.vertex_normals is not None and len(delta.vertex_normals) == len(delta.vertices):
            mesh.vertex_normals = o3d.utility.Vector3dVector(delta.vertex_normals)
        if delta.vertex_colors is not None and len(delta.vertex_colors) == len(delta.vertices):
            mesh.vertex_colors = o3d.utility.Vector3dVector(delta.vertex_colors)
        return mesh

    # ------------------------------------------------------------------
    # 顶点池
    # ------------------------------------------------------------------
    def _volume_arrays(self, volume):
        try:
            return (
                _cpu_numpy(volume.attribute("tsdf")),
                _cpu_numpy(volume.attribute("weight")),
                _cpu_numpy(volume.attribute("color")),
            )
        except Exception:
            return None

    def _grow(self, need: int) -> None:
        cap = int(self._vpos.shape[0])
        if need <= cap:
            return
        new_cap = max(int(need), int(cap * 1.5) + 64)

        def _pad(arr):
            out = np.zeros((new_cap,) + arr.shape[1:], dtype=arr.dtype)
            out[: arr.shape[0]] = arr
            return out

        self._vpos = _pad(self._vpos)
        self._vnrm = _pad(self._vnrm)
        self._vcol = _pad(self._vcol)
        self._vref = _pad(self._vref)

    def _intern(self, keys, positions, normals, colors) -> np.ndarray:
        """把块内顶点并进全局池，返回局部 -> 全局索引。"""
        vkeys = self._vkeys
        count = self._vcount
        remap = np.empty(len(keys), dtype=np.int32)
        new_pos: list[np.ndarray] = []
        new_nrm: list[np.ndarray] = []
        new_col: list[np.ndarray] = []
        for i, key in enumerate(keys):
            idx = vkeys.get(key)
            if idx is None:
                idx = count + len(new_pos)
                vkeys[key] = idx
                new_pos.append(positions[i])
                new_nrm.append(normals[i])
                new_col.append(colors[i])
            remap[i] = idx
        fresh = len(new_pos)
        if fresh:
            self._grow(count + fresh)
            c = count
            self._vpos[c : c + fresh] = np.asarray(new_pos, dtype=np.float64)
            self._vnrm[c : c + fresh] = np.asarray(new_nrm, dtype=np.float64)
            self._vcol[c : c + fresh] = np.asarray(new_col, dtype=np.float64)
            self._vcount = c + fresh
        return remap

    def _store(self, block: BlockKey, slc: _BlockSlice | None) -> None:
        old = self._slices.get(block)
        if old is not None and old.remap is not None:
            self._vref[old.remap] -= 1
        self._tri_cache.pop(block, None)
        if slc is None:
            self._slices[block] = None
            self._asm_dirty = True
            return
        remap = self._intern(slc.keys, slc.positions, slc.normals, slc.colors)
        slc.remap = remap
        self._slices[block] = slc
        self._tri_cache[block] = remap[slc.triangles]
        self._vref[remap] += 1
        self._asm_dirty = True

    def _maybe_compact(self) -> None:
        """失效顶点占比过高时收缩顶点池，防止长时间运行后拼接越拖越慢。"""
        count = self._vcount
        if count <= 0:
            return
        active = self._vref[:count] > 0
        n_active = int(np.count_nonzero(active))
        if count <= 2 * n_active + 20000:
            return
        newidx = np.full(count, -1, dtype=np.int32)
        newidx[active] = np.arange(n_active, dtype=np.int32)
        self._vpos = self._vpos[:count][active].copy()
        self._vnrm = self._vnrm[:count][active].copy()
        self._vcol = self._vcol[:count][active].copy()
        self._vref = np.ones(n_active, dtype=np.int32)
        self._vcount = n_active
        rebuilt: dict[tuple, int] = {}
        for key, old_idx in self._vkeys.items():
            if 0 <= old_idx < count:
                ni = int(newidx[old_idx])
                if ni >= 0:
                    rebuilt[key] = ni
        self._vkeys = rebuilt
        for block, slc in self._slices.items():
            if slc is None:
                continue
            tri = self._tri_cache.get(block)
            if tri is not None and tri.size:
                self._tri_cache[block] = newidx[tri]
            if slc.remap is not None:
                slc.remap = newidx[slc.remap]
        self._asm_dirty = True

    # ------------------------------------------------------------------
    # 拼接
    # ------------------------------------------------------------------
    def _delta(self, replaced: list[BlockKey]) -> MeshDelta:
        if not self._asm_dirty and self._asm_cache is not None:
            cached = self._asm_cache
            return MeshDelta(
                list(replaced),
                cached.vertices,
                cached.triangles,
                cached.vertex_colors,
                cached.vertex_normals,
            )

        count = self._vcount
        active = self._vref[:count] > 0 if count > 0 else np.zeros(0, dtype=bool)
        n_active = int(np.count_nonzero(active))

        if n_active == 0:
            self.triangle_blocks = []
            empty = np.zeros((0, 3), dtype=np.float64)
            delta = MeshDelta(
                list(replaced), empty, np.zeros((0, 3), dtype=np.int32), None, empty
            )
            self._asm_cache = delta
            self._asm_dirty = False
            self.version += 1
            return delta

        if n_active == count:
            newidx = None
            verts = self._vpos[:count]
            norms = self._vnrm[:count]
            cols = self._vcol[:count]
        else:
            newidx = np.full(count, -1, dtype=np.int32)
            newidx[active] = np.arange(n_active, dtype=np.int32)
            verts = self._vpos[:count][active]
            norms = self._vnrm[:count][active]
            cols = self._vcol[:count][active]

        parts: list[np.ndarray] = []
        tri_blocks: list[BlockKey] = []
        for block, slc in self._slices.items():
            if slc is None:
                continue
            tri = self._tri_cache.get(block)
            if tri is None or tri.shape[0] == 0:
                continue
            parts.append(tri if newidx is None else newidx[tri])
            tri_blocks.extend([block] * int(tri.shape[0]))
        self.triangle_blocks = tri_blocks

        if parts:
            tris = np.vstack(parts).astype(np.int32, copy=False)
        else:
            tris = np.zeros((0, 3), dtype=np.int32)

        delta = MeshDelta(
            list(replaced),
            np.asarray(verts, dtype=np.float64),
            tris,
            np.asarray(cols, dtype=np.float64),
            np.asarray(norms, dtype=np.float64),
        )
        self._asm_cache = delta
        self._asm_dirty = False
        self.version += 1
        return delta

    # ------------------------------------------------------------------
    # 单块抽取
    # ------------------------------------------------------------------
    def _mesh_block(self, volume, block: BlockKey, attrs=None) -> _BlockSlice | None:
        tsdf, color, weight = self._local_volume(volume, block, attrs)
        if tsdf is None:
            return None
        field = np.where(weight > 0.0, tsdf, 1.0).astype(np.float32)
        if not (np.any(field > self.level) and np.any(field < self.level)):
            return None
        spacing = self.voxel_size * self.stride
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                verts, faces, normals, _ = marching_cubes(
                    field,
                    level=self.level,
                    spacing=(spacing, spacing, spacing),
                )
            except (ValueError, RuntimeError):
                return None
        if faces.size == 0:
            return None
        origin = (
            np.asarray([block.x, block.y, block.z], dtype=np.float64) * self.block_res
            - self.halo
        ) * self.voxel_size
        world = origin + np.asarray(verts, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int32)
        normals = np.asarray(normals, dtype=np.float64)
        index = np.asarray(verts, dtype=np.float64) / spacing
        faces = self._faces_with_weight(faces, index, weight)
        if faces.size == 0:
            return None
        core_min = (
            np.asarray([block.x, block.y, block.z], dtype=np.float64)
            * self.block_res
            * self.voxel_size
        )
        core_max = core_min + self.block_res * self.voxel_size
        centroids = world[faces].mean(axis=1)
        inside = np.all(centroids >= core_min, axis=1) & np.all(centroids < core_max, axis=1)
        faces = faces[inside]
        if faces.shape[0] < 2:
            return None
        # np.unique(return_inverse=True) 直接给出局部重编号，不再用 vectorize 逐元素查字典。
        used, local_faces = np.unique(faces.reshape(-1), return_inverse=True)
        local_faces = local_faces.reshape(faces.shape).astype(np.int32)
        positions = world[used]
        normals = normals[used]
        colors = self._colors_for(positions, origin, color, spacing)
        scale = self.voxel_size / 4.0
        keys = [tuple(np.round(pos / scale).astype(np.int64)) for pos in positions]
        return _BlockSlice(keys, positions, normals, colors, local_faces)

    @staticmethod
    def _faces_with_weight(faces: np.ndarray, index: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """零交叉两侧都有观测才保留。空体素的 0 不能当成表面。

        全向量化：一次算出所有面所有顶点所有 8 邻位的坐标，再一次性判越界与权重。
        """
        if faces.size == 0:
            return faces
        shape = np.asarray(weight.shape[:3], dtype=np.int64)
        limit = shape - 1
        out: list[np.ndarray] = []
        for start in range(0, faces.shape[0], _FACE_CHUNK):
            chunk = faces[start : start + _FACE_CHUNK]
            # (M, 3 顶点, 3 坐标)
            base = np.floor(index[chunk]).astype(np.int64)
            # (M, 3, 8, 3)
            coord = base[:, :, None, :] + _CORNERS[None, None, :, :]
            inside = np.all((coord >= 0) & (coord <= limit), axis=-1)  # (M, 3, 8)
            safe = np.clip(coord, 0, limit)
            w = weight[safe[..., 0], safe[..., 1], safe[..., 2]]  # (M, 3, 8)
            keep = np.all(inside & (w > 0.0), axis=(1, 2))
            out.append(chunk[keep])
        if not out:
            return faces[:0]
        return np.concatenate(out, axis=0) if len(out) > 1 else out[0]

    def _colors_for(self, positions, origin, color, spacing) -> np.ndarray:
        if color is None:
            return np.full((len(positions), 3), 0.7, dtype=np.float64)
        idx = np.rint((positions - origin) / spacing).astype(np.int32)
        idx = np.clip(idx, 0, np.array(color.shape[:3]) - 1)
        sampled = color[idx[:, 0], idx[:, 1], idx[:, 2]]
        return np.clip(sampled / 255.0, 0.0, 1.0)

    def _local_volume(self, volume, block: BlockKey, attrs=None):
        br = self.block_res
        full = br + 2 * self.halo
        tsdf = np.ones((full, full, full), dtype=np.float32)
        weight = np.zeros((full, full, full), dtype=np.float32)
        color = np.zeros((full, full, full, 3), dtype=np.float32)
        coords = []
        # halo 大于一块时可以扩到更远，当前 block_res=16、halo<=4，±1 足够。
        reach = 1 + (self.halo - 1) // br
        for dz in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                for dx in range(-reach, reach + 1):
                    coords.append((block.x + dx, block.y + dy, block.z + dz))
        coord_np = np.asarray(coords, dtype=np.int32)
        found, mask = _hashmap_find(volume, coord_np)
        slots = np.asarray(_cpu_numpy(found), dtype=np.int64)
        valid = np.asarray(_cpu_numpy(mask), dtype=bool)
        if not np.any(valid):
            return None, None, None
        if attrs is not None:
            tsdf_all, weight_all, color_all = attrs
        else:
            tsdf_all = _cpu_numpy(volume.attribute("tsdf"))
            weight_all = _cpu_numpy(volume.attribute("weight"))
            color_all = _cpu_numpy(volume.attribute("color"))
        origin = np.asarray([block.x, block.y, block.z], dtype=np.int32) * br - self.halo
        for i, present in enumerate(valid):
            if not present:
                continue
            slot = int(slots[i])
            base = coord_np[i] * br
            dest = base - origin
            # VoxelBlockGrid 的块内数组是 (z, y, x)。先转成 (x, y, z) 再做 marching cubes。
            block_tsdf = np.transpose(tsdf_all[slot, ..., 0], (2, 1, 0))
            block_weight = np.transpose(weight_all[slot, ..., 0], (2, 1, 0))
            block_color = np.transpose(color_all[slot], (2, 1, 0, 3))
            self._paste(block_tsdf, tsdf, dest)
            self._paste(block_weight, weight, dest)
            self._paste(block_color, color, dest)
        if self.stride > 1:
            tsdf = tsdf[:: self.stride, :: self.stride, :: self.stride]
            weight = weight[:: self.stride, :: self.stride, :: self.stride]
            color = color[:: self.stride, :: self.stride, :: self.stride]
        return tsdf, color, weight

    @staticmethod
    def _paste(src: np.ndarray, dst: np.ndarray, dest_origin: np.ndarray) -> None:
        starts_src = []
        starts_dst = []
        lengths = []
        for axis in range(3):
            dst_start = int(dest_origin[axis])
            src_start = 0
            if dst_start < 0:
                src_start = -dst_start
                dst_start = 0
            length = min(src.shape[axis] - src_start, dst.shape[axis] - dst_start)
            if length <= 0:
                return
            starts_src.append(src_start)
            starts_dst.append(dst_start)
            lengths.append(length)
        sx, sy, sz = starts_src
        dx, dy, dz = starts_dst
        lx, ly, lz = lengths
        dst[dx : dx + lx, dy : dy + ly, dz : dz + lz] = src[
            sx : sx + lx, sy : sy + ly, sz : sz + lz
        ]
