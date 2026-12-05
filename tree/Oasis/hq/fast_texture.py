"""numba JIT 加速的纹理集成（替代 TextureTileGrid.integrate 的 Python 循环）。

原理：原实现每帧对 max_blocks × tile_res² 次 Python 调用 _sample_cell（~128 次/帧，19.9ms）；
numba 批量采样（一次 JIT 循环扫完所有 cell）→ ~3-5 倍加速。

用法（Oasis 层）：
    from fast_texture import patch_texture_grid, fast_texture_integrate
    patch_texture_grid()   # monkey-patch TextureTileGrid.integrate
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:  # noqa: BLE001
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def deco(f):
            return f

        return deco


@njit(cache=True, fastmath=True)
def _sample_cells_batch(blocks, R, t, fx, fy, cx, cy, depth, rgb,
                        tile_res, block_res, voxel_size, depth_max, scale,
                        width, height, out_rgb, out_w):
    """批量采样：blocks (N,3) int32；out_rgb (N,tile_res²,3) float32；out_w (N,tile_res²) float32。"""
    n = blocks.shape[0]
    cells = tile_res * tile_res
    cell = block_res / tile_res
    half = block_res * 0.5
    for bi in range(n):
        bx = blocks[bi, 0]
        by = blocks[bi, 1]
        bz = blocks[bi, 2]
        for ty in range(tile_res):
            for tx in range(tile_res):
                ci = ty * tile_res + tx
                out_w[bi, ci] = 0.0
                lx = (tx + 0.5) * cell
                ly = (ty + 0.5) * cell
                lz = half
                wx = (bx * block_res + lx) * voxel_size
                wy = (by * block_res + ly) * voxel_size
                wz = (bz * block_res + lz) * voxel_size
                px = R[0, 0] * wx + R[0, 1] * wy + R[0, 2] * wz + t[0]
                py = R[1, 0] * wx + R[1, 1] * wy + R[1, 2] * wz + t[1]
                pz = R[2, 0] * wx + R[2, 1] * wy + R[2, 2] * wz + t[2]
                if pz <= 1e-4 or pz > depth_max:
                    continue
                u = fx * px / pz + cx
                v = fy * py / pz + cy
                if u < 1 or v < 1 or u >= width - 1 or v >= height - 1:
                    continue
                ui = int(round(u))
                vi = int(round(v))
                if ui < 1 or vi < 1 or ui >= width - 1 or vi >= height - 1:
                    continue
                zm = depth[vi, ui] / scale
                if not np.isfinite(zm) or zm <= 0.0:
                    continue
                if abs(zm - pz) > max(0.05, 4.0 * voxel_size):
                    continue
                # 图像法线（与 _image_normal 同逻辑）
                z0 = depth[vi, ui] / scale
                zx = depth[vi, ui + 1] / scale
                zy = depth[vi + 1, ui] / scale
                if z0 <= 0.0 or zx <= 0.0 or zy <= 0.0:
                    continue
                # p = (u*z/fx, v*z/fy, z)（注意原实现 p 用 u*z/fx 无 -cx/y 偏移，保持一致）
                n0x = (ui + 1) * zx / fx - ui * z0 / fx
                n0y = vi * zx / fy - vi * z0 / fy
                n0z = zx - z0
                n1x = ui * zy / fx - ui * z0 / fx
                n1y = (vi + 1) * zy / fy - vi * z0 / fy
                n1z = zy - z0
                # cross(p0, p1)
                nx = n0y * n1z - n0z * n1y
                ny = n0z * n1x - n0x * n1z
                nz = n0x * n1y - n0y * n1x
                norm = np.sqrt(nx * nx + ny * ny + nz * nz)
                if norm < 1e-8:
                    continue
                nx /= norm
                ny /= norm
                nz /= norm
                if nz > 0.0:
                    nx, ny, nz = -nx, -ny, -nz
                vx = px / max(np.sqrt(px * px + py * py + pz * pz), 1e-8)
                vy = py / max(np.sqrt(px * px + py * py + pz * pz), 1e-8)
                vz = pz / max(np.sqrt(px * px + py * py + pz * pz), 1e-8)
                frontal = abs(nx * vx + ny * vy + nz * vz)
                if frontal <= 0.05:
                    continue
                w = frontal / max(pz * pz, 1e-4)
                out_rgb[bi, ci, 0] = rgb[vi, ui, 0]
                out_rgb[bi, ci, 1] = rgb[vi, ui, 1]
                out_rgb[bi, ci, 2] = rgb[vi, ui, 2]
                out_w[bi, ci] = w


def fast_texture_integrate(self, frame_rgb, depth, intrinsic, T_wc, tsdf_blocks, max_blocks: int = 8) -> None:
    """替代 TextureTileGrid.integrate（签名一致）。"""
    from Pointcloud2mesh.mapping.texture_tile_grid import BlockKey
    if frame_rgb is None or depth is None:
        return
    rgb = np.asarray(frame_rgb)
    depth_np = np.asarray(depth)
    if rgb.ndim != 3 or depth_np.ndim != 2:
        return
    K = np.asarray(intrinsic, dtype=np.float64)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    T = np.asarray(T_wc, dtype=np.float64)
    R = np.ascontiguousarray(T[:3, :3])
    t = np.ascontiguousarray(T[:3, 3])
    blocks = np.asarray(tsdf_blocks, dtype=np.int32)
    if blocks.size == 0 or blocks.ndim != 2:
        return
    total = int(blocks.shape[0])
    limit = min(int(max_blocks), total)
    if limit <= 0:
        return
    if total > limit:
        idx = (np.arange(limit, dtype=np.int64) + self._cursor) % total
        picked = np.ascontiguousarray(blocks[idx])
        self._cursor = int((self._cursor + limit) % total)
    else:
        picked = np.ascontiguousarray(blocks[:limit])
        self._cursor = 0
    height, width = depth_np.shape
    scale = self.depth_scale if self.depth_scale else 1.0
    tr = int(self.tile_res)
    depth_f = np.ascontiguousarray(depth_np, dtype=np.float32)
    rgb_f = np.ascontiguousarray(rgb, dtype=np.float32)
    out_rgb = np.zeros((picked.shape[0], tr * tr, 3), dtype=np.float32)
    out_w = np.zeros((picked.shape[0], tr * tr), dtype=np.float32)
    _sample_cells_batch(picked, R, t, fx, fy, cx, cy, depth_f, rgb_f,
                        tr, float(self.block_res), float(self.voxel_size),
                        float(self.depth_max), float(scale), int(width), int(height),
                        out_rgb, out_w)
    touched = 0
    for bi in range(picked.shape[0]):
        row = picked[bi]
        key = BlockKey(int(row[0]), int(row[1]), int(row[2]))
        color, weight = self._tile_buffers(key)
        before = touched
        for ci in range(tr * tr):
            w = float(out_w[bi, ci])
            if w <= 0.0:
                continue
            ty = ci // tr
            tx = ci % tr
            rgb_s = out_rgb[bi, ci]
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
        if touched > before:
            self._tile_dirty.add(key)
    if touched:
        self._tile_dirty.add(type(self._color_key)(0, 0, 0)) if False else None


def patch_texture_grid():
    """monkey-patch TextureTileGrid.integrate -> numba 快速版。"""
    from Pointcloud2mesh.mapping.texture_tile_grid import TextureTileGrid

    if not _HAS_NUMBA:
        print("[fast_tex] numba 不可用，跳过 patch", flush=True)
        return False
    TextureTileGrid.integrate = fast_texture_integrate
    # 记录 key 类型（BlockKey）供快速版构造
    try:
        from Pointcloud2mesh.mapping.texture_tile_grid import BlockKey
        TextureTileGrid._color_key = BlockKey
    except Exception:
        pass
    print("[fast_tex] TextureTileGrid.integrate patched (numba)", flush=True)
    return True
