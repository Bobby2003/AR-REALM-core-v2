"""增量 Marching Cubes（基于 Open3D VBG 块级数据）。

目标：户外长时间扫描时，网格提取开销只与"本帧/本轮脏块数"相关，
不随地图总块数线性增长。

流程：
1. 每帧 integrate 后，用与本帧相同的 depth/K/extrinsic 计算涉及块坐标
   (vbg.compute_unique_block_coordinates) -> 标记为脏块；
2. 周期性提取：只对脏块读取 VBG 的 tsdf/weight 块数据，做 16^3 块级
   Marching Cubes（skimage），结果按块 key 缓存；
3. 显示/导出时只合并块 mesh（内存拷贝）+ 顶点焊接，不再全量 MC。

注意：
- 未观测体素（weight < 阈值）视作外部（sdf=+trunc），避免空块产生假面；
- 块边界顶点在块间重复，合并后做 merge_close_vertices 焊接。
"""
from __future__ import annotations

import time

import numpy as np


class IncrementalMC:
    def __init__(self, vbg, voxel_length: float, block_res: int = 16,
                 weight_thresh: float = 1.0, sdf_trunc: float = 0.05):
        self.vbg = vbg
        self.voxel = float(voxel_length)
        self.R = int(block_res)
        self.block_size = self.voxel * self.R
        self.weight_thresh = float(weight_thresh)
        self.sdf_trunc = float(sdf_trunc)
        self.dirty: set[tuple[int, int, int]] = set()
        # block key -> (verts (N,3) world, tris (M,3))
        self.block_mesh: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.extract_ms = 0.0
        self.extract_blocks = 0
        self.extract_calls = 0
        self._merged_cache = None
        self._merged_dirty = True

    # ---- 脏块标记 ----
    def mark_from_depth(self, depth_u16: np.ndarray, K: np.ndarray, T_wc: np.ndarray,
                        depth_scale: float = 1000.0, depth_trunc: float = 20.0) -> int:
        """用本帧深度计算涉及的块坐标并标记脏块（与 mapper integrate 同参数）。"""
        import open3d as o3d

        dev = self.vbg.device if hasattr(self.vbg, "device") else o3d.core.Device("CPU:0")
        try:
            d_t = o3d.t.geometry.Image(
                o3d.core.Tensor(np.ascontiguousarray(depth_u16[:, :, None]).astype(np.uint16), device=dev)
            )
            K_t = o3d.core.Tensor(np.asarray(K, dtype=np.float64), device=dev)
            extr = o3d.core.Tensor(np.asarray(T_wc, dtype=np.float64), device=dev)
            bc = self.vbg.compute_unique_block_coordinates(d_t, K_t, extr, depth_scale, depth_trunc)
            coords = bc.cpu().numpy()
        except Exception:
            return 0
        n = 0
        for c in coords:
            self.dirty.add((int(c[0]), int(c[1]), int(c[2])))
            n += 1
        return n

    # ---- 脏块提取 ----
    def extract_dirty(self, max_blocks: int = 128) -> int:
        """对脏块做块级 MC（每轮最多 max_blocks 个），返回本轮提取块数。"""
        import open3d as o3d
        from skimage import measure

        t0 = time.perf_counter()
        if not self.dirty:
            self.extract_ms = (time.perf_counter() - t0) * 1000.0
            return 0
        try:
            blocks = self.vbg.block_coordinates.cpu().numpy()  # (N,3)
            tsdf_t = self.vbg.attribute("tsdf")
            weight_t = self.vbg.attribute("weight")
            if tsdf_t is None or weight_t is None:
                return 0
            tsdf = tsdf_t.cpu().numpy().reshape(len(blocks), self.R, self.R, self.R)
            weight = weight_t.cpu().numpy().reshape(len(blocks), self.R, self.R, self.R)
        except Exception:
            return 0
        idx = {tuple(int(v) for v in b): i for i, b in enumerate(blocks)}
        todo = [k for k in self.dirty if k in idx][:max_blocks]
        done = 0
        for key in todo:
            i = idx[key]
            sdf = tsdf[i].astype(np.float32)
            w = weight[i]
            sdf = np.where(w < self.weight_thresh, self.sdf_trunc, sdf)
            # 无表面（全在外部或全在内部）
            if float(sdf.min()) > 0.0 or float(sdf.max()) < 0.0:
                self.block_mesh.pop(key, None)
                self.dirty.discard(key)
                done += 1
                continue
            try:
                verts, faces, _norm, _vals = measure.marching_cubes(
                    sdf, level=0.0, spacing=(self.voxel, self.voxel, self.voxel)
                )
            except Exception:
                self.dirty.discard(key)
                continue
            origin = np.asarray(key, dtype=np.float64) * self.block_size
            if len(verts) == 0 or len(faces) == 0:
                self.block_mesh.pop(key, None)
            else:
                self.block_mesh[key] = (verts.astype(np.float32) + origin, faces.astype(np.int32))
            self.dirty.discard(key)
            done += 1
        self.extract_calls += 1
        self.extract_blocks = done
        self.extract_ms = (time.perf_counter() - t0) * 1000.0
        if done > 0:
            self._merged_dirty = True
        return done

    # ---- 合并输出 ----
    def merged_mesh(self, merge_tol: float = 0.006, max_blocks: int | None = None):
        """合并所有块 mesh -> Open3D TriangleMesh（Y-up 输出系）。"""
        import open3d as o3d

        if not self._merged_dirty and self._merged_cache is not None:
            return self._merged_cache
        items = list(self.block_mesh.items())
        if max_blocks is not None:
            items = items[:max_blocks]
        if not items:
            return None
        verts_all, tris_all = [], []
        off = 0
        for _key, (v, f) in items:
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
        # 输出系：Y-up（与现有白模一致）
        mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                dtype=np.float64))
        self._merged_cache = mesh
        self._merged_dirty = False
        return mesh

    def stats(self) -> dict:
        verts = sum(len(v) for v, _f in self.block_mesh.values())
        return {
            "inc_blocks": len(self.block_mesh),
            "inc_dirty": len(self.dirty),
            "inc_extract_ms_last": round(float(self.extract_ms), 2),
            "inc_extract_blocks_last": int(self.extract_blocks),
            "inc_extract_calls": int(self.extract_calls),
            "inc_vertices": int(verts),
        }
