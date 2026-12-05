"""稀疏块级 TSDF（点基更新）+ 增量 Marching Cubes（CPU）。

设计（对应"八叉树空间组织 + 叶子存 TSDF + 增量 MC"的落地版）：
- 空间组织：dict[block_key] -> 16^3 的 tsdf/weight 数组（只分配有观测的块）；
- 融合：点基 TSDF 更新——对每个采样点，在其 3x3x3 邻域体素上用
  signed distance = dot(体素中心 - 点, 法线) 做加权融合（避免 ray-cast 的慢）；
- 提取：只对"脏块"做块级 Marching Cubes（skimage），结果按块缓存；
- 合并：显示/导出时合并块 mesh + 顶点焊接（去块间接缝），输出 Y-up。

优点：内存/提取开销只与"有表面/脏块"相关，不随场景规模线性增长（户外长时间友好）。
"""
from __future__ import annotations

import time

import numpy as np

OFFSETS = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.int64,
)


class SparseTSDFMap:
    def __init__(self, voxel_size: float = 0.02, block_res: int = 16,
                 sdf_trunc: float = 0.05, weight_thresh: float = 0.5,
                 max_weight: float = 100.0):
        self.voxel = float(voxel_size)
        self.R = int(block_res)
        self.btrunc = float(sdf_trunc)
        self.wthr = float(weight_thresh)
        self.max_w = float(max_weight)
        self.tsdf: dict[tuple[int, int, int], np.ndarray] = {}
        self.weight: dict[tuple[int, int, int], np.ndarray] = {}
        self.dirty: set[tuple[int, int, int]] = set()
        self.block_mesh: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.integrate_ms = 0.0
        self.extract_ms = 0.0
        self.extract_blocks = 0
        self.integrated_frames = 0
        self._merged_dirty = True
        self._merged_cache = None

    # ---------------- 融合 ----------------
    def integrate(self, pts_world: np.ndarray, normals_world: np.ndarray) -> None:
        if pts_world is None or len(pts_world) == 0:
            return
        t0 = time.perf_counter()
        vs = self.voxel
        tr = self.btrunc
        R = self.R
        pts = pts_world.astype(np.float64)
        nrm = normals_world.astype(np.float64)
        v0 = np.floor(pts / vs).astype(np.int64)  # (N,3) 点所在体素
        # 27 邻域偏移：批量计算 sdf/权重，再按块分组更新
        v_all = (v0[:, None, :] + OFFSETS[None, :, :]).reshape(-1, 3)  # (N*27,3)
        p_rep = np.repeat(pts, len(OFFSETS), axis=0)
        n_rep = np.repeat(nrm, len(OFFSETS), axis=0)
        center = (v_all.astype(np.float64) + 0.5) * vs
        diff = center - p_rep
        sdf = np.sum(diff * n_rep, axis=1)
        inside = np.abs(sdf) < tr
        if not inside.any():
            self.integrate_ms = (time.perf_counter() - t0) * 1000.0
            return
        v_all = v_all[inside]
        sdf = np.clip(sdf[inside], -tr, tr).astype(np.float32)
        w_upd = np.ones_like(sdf, dtype=np.float32)
        block = np.floor_divide(v_all, R)  # (M,3)
        local = v_all - block * R  # (M,3) 0..R-1
        # 块 key -> 分组更新
        bkey = block[:, 0] * 1000003 + block[:, 1] * 10007 + block[:, 2]
        order = np.argsort(bkey, kind="stable")
        bkey_s = bkey[order]
        uniq, starts = np.unique(bkey_s, return_index=True)
        starts = np.append(starts, len(bkey_s))
        for gi in range(len(uniq)):
            sel = order[starts[gi]:starts[gi + 1]]
            b = (int(block[sel[0], 0]), int(block[sel[0], 1]), int(block[sel[0], 2]))
            if b not in self.tsdf:
                self.tsdf[b] = np.zeros((R, R, R), dtype=np.float32)
                self.weight[b] = np.zeros((R, R, R), dtype=np.float32)
                self.dirty.add(b)
            ts = self.tsdf[b]
            wd = self.weight[b]
            idx = (local[sel, 0], local[sel, 1], local[sel, 2])
            w_old = wd[idx]
            w_new = w_upd[sel]
            w_sum = w_old + w_new
            ts[idx] = (ts[idx] * w_old + sdf[sel] * w_new) / np.maximum(w_sum, 1e-9)
            wd[idx] = np.minimum(w_sum, self.max_w)
        self.integrated_frames += 1
        self.integrate_ms = (time.perf_counter() - t0) * 1000.0

    # ---------------- 增量 MC ----------------
    def extract_dirty(self, max_blocks: int = 128) -> int:
        from skimage import measure

        t0 = time.perf_counter()
        if not self.dirty:
            self.extract_ms = (time.perf_counter() - t0) * 1000.0
            return 0
        todo = list(self.dirty)[:max_blocks]
        done = 0
        for key in todo:
            ts = self.tsdf.get(key)
            wd = self.weight.get(key)
            if ts is None:
                self.dirty.discard(key)
                continue
            sdf = np.where(wd < self.wthr, self.btrunc, ts).astype(np.float32)
            if float(sdf.min()) > 0.0 or float(sdf.max()) < 0.0:
                self.block_mesh.pop(key, None)
                self.dirty.discard(key)
                done += 1
                continue
            try:
                verts, faces, _n, _v = measure.marching_cubes(
                    sdf, level=0.0, spacing=(self.voxel, self.voxel, self.voxel)
                )
            except Exception:
                self.dirty.discard(key)
                continue
            origin = np.asarray(key, dtype=np.float64) * (self.R * self.voxel)
            if len(verts) > 0 and len(faces) > 0:
                self.block_mesh[key] = (verts.astype(np.float32) + origin, faces.astype(np.int32))
            else:
                self.block_mesh.pop(key, None)
            self.dirty.discard(key)
            done += 1
        self.extract_blocks = done
        self.extract_ms = (time.perf_counter() - t0) * 1000.0
        if done > 0:
            self._merged_dirty = True
        return done

    def merged_mesh(self, merge_tol: float = 0.006):
        import open3d as o3d

        if not self._merged_dirty and self._merged_cache is not None:
            return self._merged_cache
        items = list(self.block_mesh.items())
        if not items:
            return None
        verts_all, tris_all = [], []
        off = 0
        for _k, (v, f) in items:
            verts_all.append(v)
            tris_all.append(f + off)
            off += len(v)
        vertices = np.vstack(verts_all).astype(np.float64)
        triangles = np.vstack(tris_all).astype(np.int32)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        try:
            mesh = mesh.merge_close_vertices(merge_tol)
        except Exception:
            pass
        try:
            mesh.compute_vertex_normals()
        except Exception:
            pass
        mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                dtype=np.float64))
        self._merged_cache = mesh
        self._merged_dirty = False
        return mesh

    def stats(self) -> dict:
        nv = sum(len(v) for v, _f in self.block_mesh.values())
        return {
            "blocks": len(self.tsdf),
            "dirty": len(self.dirty),
            "integrate_ms_last": round(float(self.integrate_ms), 2),
            "extract_ms_last": round(float(self.extract_ms), 2),
            "extract_blocks_last": int(self.extract_blocks),
            "mesh_blocks": len(self.block_mesh),
            "mesh_vertices": int(nv),
            "frames": int(self.integrated_frames),
        }
