"""独立纹理 tile。几何仍由 TSDF 决定，这里只按块槽位做视角加权平均。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .block_registry import BlockKey


class TextureTileGrid:
    def __init__(
        self,
        voxel_size: float,
        block_res: int = 16,
        tile_res: int = 4,
        tile_px: int = 64,
        fx: float = 0.0,
        fy: float = 0.0,
        cx: float = 0.0,
        cy: float = 0.0,
        depth_scale: float = 1000.0,
        depth_max: float = 6.0,
        max_blocks: int = 512,
        min_atlas_interval_ms: float = 600.0,
    ):
        self.voxel_size = float(voxel_size)
        self.block_res = int(block_res)
        self.tile_res = int(tile_res)
        self.tile_px = int(tile_px)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.depth_scale = float(depth_scale)
        self.depth_max = float(depth_max)
        self.max_blocks = int(max_blocks)
        self._color: dict[BlockKey, np.ndarray] = {}
        self._weight: dict[BlockKey, np.ndarray] = {}
        self._order: list[BlockKey] = []
        self.last_atlas: np.ndarray | None = None
        # 纹理内容版本号：每次真的采到新像素就 +1，供发布侧判断要不要重贴 UV。
        self.version = 0
        # 每帧采样块的游标：块数超过每帧上限时轮转推进，保证所有块最终都被采到。
        self._cursor = 0
        # 每块合成后的 tile 缓存。_compose_tile 单块约 4 ms，全量重拼几十块就是
        # 一两百毫秒；而一帧只会写入少数块，没必要把没变的块重算一遍。
        self._tile_cache: dict[BlockKey, np.ndarray] = {}
        self._tile_dirty: set[BlockKey] = set()
        # 双线性重采样权重矩阵按 (side, tr) 复用，避免每块重算。
        self._up_weight_cache: dict[tuple[int, int], np.ndarray] = {}
        # 图集刷新节流：几何可以 300 ms 一版，图集不必跟着重拼。
        self.min_atlas_interval_s = float(min_atlas_interval_ms) / 1000.0
        self._atlas_keys: list[BlockKey] = []
        self._atlas_slots: dict[BlockKey, tuple[int, int]] | None = None
        self._atlas_t = 0.0
        self._atlas_image_cache: tuple[np.ndarray, int, object] | None = None
        # 图集改成持久画布：块进来只往自己的槽位里贴一小块，不再每次 np.zeros
        # 重铺整张。槽位一旦分配就固定，块被逐出时才回收，这样 UV 不会因为
        # 重排而整片失效。_atlas_version 每贴一次 +1，供 Image 缓存判定。
        self._atlas_cols = 0
        self._atlas_rows = 0
        self._atlas_version = 0

    def integrate(self, frame_rgb, depth, intrinsic, T_wc, tsdf_blocks, max_blocks: int = 8) -> None:
        """每个可见块按 4×4 子块采样，用正对程度和距离做加权平均。"""
        if frame_rgb is None or depth is None:
            return
        rgb = np.asarray(frame_rgb)
        depth_np = np.asarray(depth)
        if rgb.ndim != 3 or depth_np.ndim != 2:
            return
        K = np.asarray(intrinsic, dtype=np.float64)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        T = np.asarray(T_wc, dtype=np.float64)
        blocks = np.asarray(tsdf_blocks, dtype=np.int32)
        if blocks.size == 0:
            return
        if blocks.ndim != 2:
            return
        total = int(blocks.shape[0])
        limit = min(int(max_blocks), total)
        if limit <= 0:
            return
        if total > limit:
            idx = (np.arange(limit, dtype=np.int64) + self._cursor) % total
            picked = blocks[idx]
            self._cursor = int((self._cursor + limit) % total)
        else:
            picked = blocks[:limit]
            self._cursor = 0
        height, width = depth_np.shape
        scale = self.depth_scale if self.depth_scale else 1.0
        touched = 0
        for row in picked:
            key = BlockKey(int(row[0]), int(row[1]), int(row[2]))
            color, weight = self._tile_buffers(key)
            before = touched
            for ty in range(self.tile_res):
                for tx in range(self.tile_res):
                    sample = self._sample_cell(
                        key, tx, ty, rgb, depth_np, T, fx, fy, cx, cy, scale, width, height
                    )
                    if sample is None:
                        continue
                    rgb_s, w = sample
                    y0 = ty * self.tile_px
                    x0 = tx * self.tile_px
                    y1 = y0 + self.tile_px
                    x1 = x0 + self.tile_px
                    old_w = weight[y0:y1, x0:x1]
                    old_c = color[y0:y1, x0:x1]
                    new_w = old_w + w
                    blended = (old_c * old_w[..., None] + rgb_s * w) / new_w[..., None]
                    color[y0:y1, x0:x1] = blended
                    weight[y0:y1, x0:x1] = new_w
                    touched += 1
            # 这一块确实写进了新像素，合成缓存作废。
            if touched > before:
                self._tile_dirty.add(key)
        if touched:
            self.version += 1

    def apply_to_mesh(self, mesh, triangle_blocks=None):
        """按块槽位写 UV 和图集。不做网格参数化，也不做实时 PBR。"""
        legacy, was_tensor = self._as_legacy(mesh)
        if legacy is None or len(legacy.triangles) == 0 or not self._color:
            return mesh
        atlas, slots = self._pack_atlas()
        self.last_atlas = atlas
        if triangle_blocks is None or len(triangle_blocks) != len(legacy.triangles):
            legacy.textures = [self._atlas_image(atlas)]
            return self._restore(legacy, was_tensor)
        uvs = np.zeros((len(legacy.triangles) * 3, 2), dtype=np.float64)
        verts = np.asarray(legacy.vertices)
        tris = np.asarray(legacy.triangles)
        tile_w = self.tile_res * self.tile_px
        atlas_h, atlas_w = atlas.shape[:2]
        for ti, block in enumerate(triangle_blocks):
            slot = slots.get(block)
            if slot is None:
                continue
            sx, sy = slot
            tri = verts[tris[ti]]
            local = self._block_uv(block, tri)
            px = sx + local[:, 0] * tile_w
            py = sy + local[:, 1] * tile_w
            uvs[ti * 3 : ti * 3 + 3, 0] = px / max(atlas_w, 1)
            uvs[ti * 3 : ti * 3 + 3, 1] = 1.0 - py / max(atlas_h, 1)
        legacy.triangle_uvs = o3d.utility.Vector2dVector(uvs)
        legacy.triangle_material_ids = o3d.utility.IntVector([0] * len(legacy.triangles))
        legacy.textures = [self._atlas_image(atlas)]
        return self._restore(legacy, was_tensor)

    def apply_to_mesh_by_blocks(self, mesh, blocks_xyz):
        """全量网格专用：按每个三角形所属块的坐标批量写 UV。

        全量 extract_triangle_mesh 不带 per-triangle 块归属，所以由调用方按质心
        反算好块坐标传进来。这里全程向量化，11538 个三角形约 1 ms，比原来的
        逐三角形 Python 循环（约 25 ms）快一个量级。
        """
        legacy, was_tensor = self._as_legacy(mesh)
        if legacy is None or len(legacy.triangles) == 0 or not self._color:
            return mesh
        blocks_xyz = np.asarray(blocks_xyz, dtype=np.int64)
        atlas, slots = self._pack_atlas()
        self.last_atlas = atlas
        n_tri = len(legacy.triangles)
        if blocks_xyz.ndim != 2 or blocks_xyz.shape[0] != n_tri or blocks_xyz.shape[1] != 3:
            legacy.textures = [self._atlas_image(atlas)]
            return self._restore(legacy, was_tensor)
        tile_w = self.tile_res * self.tile_px
        atlas_h, atlas_w = atlas.shape[:2]
        sx, sy, hit = self._lookup_slots(slots, blocks_xyz)
        # 用 float32 走局部坐标：4 万三角形时 float64 的 fancy-index 与四则运算
        # 要多花一倍内存和近一倍时间，UV 精度 float32 完全够用。
        verts = np.asarray(legacy.vertices, dtype=np.float32)
        tris = np.asarray(legacy.triangles)
        extent = np.float32(float(self.block_res) * float(self.voxel_size))
        origin = blocks_xyz.astype(np.float32) * extent
        local = (verts[tris] - origin[:, None, :]) / extent
        np.clip(local, 0.0, 1.0, out=local)
        px = local[..., 0] * np.float32(tile_w) + sx[:, None].astype(np.float32)
        py = local[..., 1] * np.float32(tile_w) + sy[:, None].astype(np.float32)
        uvs = np.empty((n_tri * 3, 2), dtype=np.float64)
        uvs[:, 0] = (px / np.float32(max(atlas_w, 1))).reshape(-1)
        uvs[:, 1] = (1.0 - py / np.float32(max(atlas_h, 1))).reshape(-1)
        if not hit.all():
            uvs = uvs.reshape(n_tri, 3, 2)
            uvs[~hit] = 0.0
            uvs = uvs.reshape(n_tri * 3, 2)
        legacy.triangle_uvs = o3d.utility.Vector2dVector(uvs)
        legacy.triangle_material_ids = o3d.utility.IntVector(np.zeros(n_tri, dtype=np.int32))
        legacy.textures = [self._atlas_image(atlas)]
        return self._restore(legacy, was_tensor)

    def _atlas_image(self, atlas: np.ndarray):
        """复用上次的 Image 包装。图集没重贴时省掉一次十几 MB 的拷贝。"""
        cached = self._atlas_image_cache
        if cached is not None and cached[0] is atlas and cached[1] == self._atlas_version:
            return cached[2]
        img = o3d.geometry.Image(np.ascontiguousarray(atlas))
        self._atlas_image_cache = (atlas, self._atlas_version, img)
        return img

    @staticmethod
    def _encode_blocks(blocks_xyz: np.ndarray) -> np.ndarray:
        """块坐标编码成 int64 单一键，便于 searchsorted 批量查槽位。"""
        off = 1 << 20
        b = np.asarray(blocks_xyz, dtype=np.int64) + off
        return (b[:, 0] << 42) | (b[:, 1] << 21) | b[:, 2]

    def _lookup_slots(self, slots, blocks_xyz: np.ndarray):
        """批量把块坐标映射到图集槽位左上角；命中标志为 bool 数组。"""
        if not slots:
            z = np.zeros(len(blocks_xyz), dtype=np.float64)
            return z, z.copy(), np.zeros(len(blocks_xyz), dtype=bool)
        keys = list(slots.keys())
        coords = np.array([(int(k.x), int(k.y), int(k.z)) for k in keys], dtype=np.int64)
        slot_xy = np.array([slots[k] for k in keys], dtype=np.float64)
        order = np.argsort(self._encode_blocks(coords), kind="stable")
        sorted_code = self._encode_blocks(coords)[order]
        pos = np.searchsorted(sorted_code, self._encode_blocks(blocks_xyz))
        pos = np.clip(pos, 0, max(len(sorted_code) - 1, 0))
        hit = sorted_code[pos] == self._encode_blocks(blocks_xyz)
        table = slot_xy[order]
        sx = np.where(hit, table[pos, 0], 0.0)
        sy = np.where(hit, table[pos, 1], 0.0)
        return sx, sy, hit

    def save_atlas(self, path: str | Path) -> str | None:
        if self.last_atlas is None:
            return None
        import cv2

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.last_atlas)
        return str(path)

    def _tile_buffers(self, key: BlockKey):
        if key not in self._color:
            if len(self._order) >= self.max_blocks:
                old = self._order.pop(0)
                self._color.pop(old, None)
                self._weight.pop(old, None)
                self._tile_cache.pop(old, None)
                self._tile_dirty.discard(old)
                # 槽位随之回收，给后进来的块复用，图集不需要重排。
                if self._atlas_slots is not None:
                    self._atlas_slots.pop(old, None)
            side = self.tile_res * self.tile_px
            self._color[key] = np.zeros((side, side, 3), dtype=np.float32)
            self._weight[key] = np.zeros((side, side), dtype=np.float32)
            self._order.append(key)
        return self._color[key], self._weight[key]

    def _sample_cell(self, key, tx, ty, rgb, depth_np, T, fx, fy, cx, cy, scale, width, height):
        cell = self.block_res / self.tile_res
        local_x = (tx + 0.5) * cell
        local_y = (ty + 0.5) * cell
        local_z = self.block_res * 0.5
        world = (np.asarray([key.x, key.y, key.z], dtype=np.float64) * self.block_res + np.array([local_x, local_y, local_z])) * self.voxel_size
        cam = T[:3, :3] @ world + T[:3, 3]
        if cam[2] <= 1e-4 or cam[2] > self.depth_max:
            return None
        u = int(round(fx * cam[0] / cam[2] + cx))
        v = int(round(fy * cam[1] / cam[2] + cy))
        if u < 1 or v < 1 or u >= width - 1 or v >= height - 1:
            return None
        z_meas = float(depth_np[v, u]) / scale
        if not np.isfinite(z_meas) or z_meas <= 0.0:
            return None
        if abs(z_meas - float(cam[2])) > max(0.05, 4.0 * self.voxel_size):
            return None
        normal = self._image_normal(depth_np, u, v, fx, fy, scale)
        view = cam / max(np.linalg.norm(cam), 1e-8)
        frontal = abs(float(np.dot(normal, view)))
        if frontal <= 0.05:
            return None
        weight = frontal / max(float(cam[2]) ** 2, 1e-4)
        rgb_s = rgb[v, u].astype(np.float32)
        if rgb_s.shape[0] == 3 and rgb.dtype != np.uint8:
            pass
        return rgb_s, weight

    @staticmethod
    def _image_normal(depth_np, u, v, fx, fy, scale) -> np.ndarray:
        z = float(depth_np[v, u]) / scale
        zx = float(depth_np[v, u + 1]) / scale
        zy = float(depth_np[v + 1, u]) / scale
        if min(z, zx, zy) <= 0:
            return np.array([0.0, 0.0, -1.0], dtype=np.float64)
        p = np.array([(u) * z / fx, v * z / fy, z])
        px = np.array([(u + 1) * zx / fx, v * zx / fy, zx])
        py = np.array([u * zy / fx, (v + 1) * zy / fy, zy])
        normal = np.cross(px - p, py - p)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            return np.array([0.0, 0.0, -1.0], dtype=np.float64)
        normal = normal / norm
        if normal[2] > 0:
            normal = -normal
        return normal

    def _block_uv(self, block: BlockKey, triangle: np.ndarray) -> np.ndarray:
        origin = np.asarray([block.x, block.y, block.z], dtype=np.float64) * self.block_res * self.voxel_size
        extent = self.block_res * self.voxel_size
        local = (triangle - origin) / extent
        uv = np.zeros((3, 2), dtype=np.float64)
        uv[:, 0] = np.clip(local[:, 0], 0.0, 1.0)
        uv[:, 1] = np.clip(local[:, 1], 0.0, 1.0)
        return uv

    def _pack_atlas(self, force: bool = False):
        keys = [key for key in self._order if key in self._color]
        now = time.perf_counter()
        canvas = self.last_atlas
        slots = self._atlas_slots if self._atlas_slots is not None else {}
        # 图集刷新与几何发布解耦：几何 300 ms 一版，但贴一次图集 + 重建 Image
        # （十几 MB 上传）要十几到几十毫秒。间隔没到就直接交回手上这张图集，
        # 脏块留到下一个周期一起补，颜色略旧但 UV 指向的槽位完全不变。
        if (
            not force
            and canvas is not None
            and self._atlas_slots is not None
            and (now - self._atlas_t) < self.min_atlas_interval_s
        ):
            return canvas, self._atlas_slots
        side = self.tile_res * self.tile_px
        # 图集改成持久画布：块进来只往自己的槽位里贴一小块，不再每次 np.zeros
        # 重铺整张再把所有块 paste 一遍。槽位一旦分配就固定，块被逐出时才回收，
        # 这样 UV 不会因为重排而整片失效。
        live = [key for key in keys if key in slots]
        newcomers = [key for key in keys if key not in slots]
        need_tiles = len(live) + len(newcomers)
        if canvas is None:
            cols = rows = max(1, int(np.ceil(np.sqrt(max(1, need_tiles)))))
            canvas = np.zeros((rows * side, cols * side, 3), dtype=np.uint8)
            self._atlas_cols, self._atlas_rows = cols, rows
            slots = {}
            self._tile_dirty = set(self._color.keys())
            self._atlas_image_cache = None
        elif need_tiles > self._atlas_cols * self._atlas_rows:
            # 扩容只按需长一点，并且把旧画布左上角原样搬过去——槽位坐标不变，
            # 已贴在画布上的颜色不用重算。原来直接翻倍（49 格 → 196 格）会让
            # 一张 2800² 的画布瞬间变 3600²，光分配加 Image 上传就吃掉几十毫秒。
            grow = max(1, int(np.ceil(np.sqrt(need_tiles * 1.15))))
            cols = rows = max(self._atlas_cols + 1, grow)
            wide = np.zeros((rows * side, cols * side, 3), dtype=np.uint8)
            wide[: canvas.shape[0], : canvas.shape[1]] = canvas
            canvas = wide
            self._atlas_cols, self._atlas_rows = cols, rows
            self._atlas_image_cache = None
        if newcomers:
            taken = {slot for slot in slots.values()}
            # 左上角第一格永远空着，留给「这个块还没有贴图」的三角形兜底：
            # 未命中的 UV 默认落在 (0,0)，那里恒为黑色，不会采到别的块的颜色。
            taken.add((0, 0))
            free = [
                (c * side, r * side)
                for r in range(self._atlas_rows)
                for c in range(self._atlas_cols)
                if (c * side, r * side) not in taken
            ]
            for key, slot in zip(newcomers, free):
                slots[key] = slot
        dirty = [key for key in keys if key in slots and (force or key in self._tile_dirty)]
        for key in dirty:
            x0, y0 = slots[key]
            canvas[y0 : y0 + side, x0 : x0 + side] = self._tile_or_compose(key)
        if dirty:
            self._atlas_version += 1
        self._atlas_keys = keys
        self._atlas_slots = slots
        self._atlas_t = now
        return canvas, slots

    def _tile_or_compose(self, key: BlockKey) -> np.ndarray:
        """取块的合成结果：脏块或没缓存过才算，其余直接复用。"""
        cached = self._tile_cache.get(key)
        if cached is None or key in self._tile_dirty:
            cached = self._compose_tile(key)
            self._tile_cache[key] = cached
            self._tile_dirty.discard(key)
        return cached

    def _compose_tile(self, key: BlockKey) -> np.ndarray:
        """把块内 tile_res×tile_res 的采样格还原成连续纹理。

        采样阶段每个格是 tile_px×tile_px 的纯色方块，直接上屏就是规则棋盘。
        这里先按格求均值、补掉没采到的空格，再双线性放大回整块尺寸，
        让颜色在格与格之间连续过渡。
        """
        side = self.tile_res * self.tile_px
        color = np.asarray(self._color[key], dtype=np.float32)
        weight = np.asarray(self._weight[key], dtype=np.float32)
        tr = self.tile_res
        step = max(1, int(self.tile_px))
        cells = np.zeros((tr, tr, 3), dtype=np.float32)
        valid = np.zeros((tr, tr), dtype=bool)
        if color.shape[0] == tr * step and color.shape[1] == tr * step:
            # integrate 每次都是整格整格地写同一个值（blended 在格内每像素恒等），
            # 所以格内取中心一个像素和求整格均值完全等价，但省掉 19 万次 float
            # 累加——单块合成从 ~1.4 ms 降到几十微秒。
            half = step // 2
            cells = np.ascontiguousarray(color[half::step, half::step][:tr, :tr])
            valid = np.ascontiguousarray(weight[half::step, half::step][:tr, :tr]) > 0.0
            cells = np.where(valid[..., None], cells, 0.0)
        else:
            for ty in range(tr):
                y0, y1 = ty * step, min((ty + 1) * step, color.shape[0])
                for tx in range(tr):
                    x0, x1 = tx * step, min((tx + 1) * step, color.shape[1])
                    if y1 <= y0 or x1 <= x0:
                        continue
                    if float(weight[y0:y1, x0:x1].max()) > 0.0:
                        cells[ty, tx] = color[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
                        valid[ty, tx] = True
        if not valid.any():
            return np.zeros((side, side, 3), dtype=np.uint8)
        filled = self._fill_empty_cells(cells, valid)
        up = self._bilinear_up(filled, side)
        return np.clip(up, 0, 255).astype(np.uint8)

    @staticmethod
    def _fill_empty_cells(cells: np.ndarray, valid: np.ndarray, rounds: int = 6) -> np.ndarray:
        """用已有邻格的颜色扩散填空格，避免插值把空洞拉成黑边。"""
        out = cells.copy()
        mask = valid.copy()
        tr = cells.shape[0]
        # 用 pad 出来的视图做 8 邻域平移：原来每次 np.roll 都要整块拷贝，
        # 6 轮 × 8 方向就是近百次小数组分配，单块合成里占了可观一块。
        for _ in range(rounds):
            if bool(mask.all()):
                break
            mf = mask.astype(np.float32)
            p_out = np.pad(out, ((1, 1), (1, 1), (0, 0)))
            p_mf = np.pad(mf, ((1, 1), (1, 1)))
            acc = np.zeros_like(out)
            cnt = np.zeros(mask.shape, dtype=np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb = p_mf[1 + dy : 1 + dy + tr, 1 + dx : 1 + dx + tr]
                    acc += p_out[1 + dy : 1 + dy + tr, 1 + dx : 1 + dx + tr] * nb[..., None]
                    cnt += nb
            grow = (~mask) & (cnt > 0)
            if not bool(grow.any()):
                break
            out[grow] = acc[grow] / cnt[grow][..., None]
            mask |= grow
        return out

    def _bilinear_up(self, cells: np.ndarray, side: int) -> np.ndarray:
        """把 tr×tr 的格心数组双线性放大到 side×side。"""
        tr = cells.shape[0]
        if tr == side:
            return cells
        # OpenCV 的 resize 用同一套「半像素对齐」坐标（src = (dst+0.5)*scale-0.5），
        # 与下面自建权重矩阵的结果一致，但走的是 C 层单次遍历，快一个量级。
        try:
            import cv2

            return cv2.resize(
                np.ascontiguousarray(cells, dtype=np.float32),
                (side, side),
                interpolation=cv2.INTER_LINEAR,
            )
        except Exception:
            pass
        W = self._up_weight(side, tr)
        # 可分离重采样：先横向再纵向，等价于原来的四次 fancy-index 组合，
        # 但只产生两份中间数组，实测 3.7 ms → 0.8 ms。
        tmp = np.einsum("si,ijc->sjc", W, cells, optimize=True)
        return np.einsum("tj,sjc->stc", W, tmp, optimize=True)

    def _up_weight(self, side: int, tr: int) -> np.ndarray:
        """(side, tr) 的双线性重采样权重矩阵，按 (side, tr) 缓存。"""
        cached = self._up_weight_cache.get((side, tr))
        if cached is not None:
            return cached
        coord = (np.arange(side, dtype=np.float32) + 0.5) * (tr / float(side)) - 0.5
        coord = np.clip(coord, 0.0, tr - 1.0)
        idx0 = np.floor(coord).astype(np.int32)
        idx1 = np.minimum(idx0 + 1, tr - 1)
        w = (coord - idx0).astype(np.float32)
        W = np.zeros((side, tr), dtype=np.float32)
        rows = np.arange(side)
        W[rows, idx0] += 1.0 - w
        W[rows, idx1] += w
        self._up_weight_cache[(side, tr)] = W
        return W

    @staticmethod
    def _as_legacy(mesh):
        if mesh is None:
            return None, False
        if isinstance(mesh, o3d.t.geometry.TriangleMesh):
            return mesh.to_legacy(), True
        return mesh, False

    @staticmethod
    def _restore(legacy, was_tensor):
        if was_tensor:
            return o3d.t.geometry.TriangleMesh.from_legacy(legacy)
        return legacy
