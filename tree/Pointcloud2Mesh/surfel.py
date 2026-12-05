"""Surfel Fusion（CPU）：体素化 surfel 图元实时融合（numpy 批量 + int 哈希）。

原理（简化 ElasticFusion）：
- 每帧清洗后的深度反投影成点云 + 法线（相机系），位姿变换到世界系；
- 按 voxel_size 分组（线性化 int64 key + unique + bincount 均值）作为观测 surfel；
- 与地图中同体素 surfel（dict[int_key] -> index）加权融合；
- 数据结构：numpy 数组（容量翻倍增长）+ dict 哈希索引；
- 输出：surfel 点云（实时）+ Poisson 网格（离线）。
"""
from __future__ import annotations

import time

import numpy as np

_SHIFT = 21
_MASK = (1 << _SHIFT) - 1


def _voxel_key(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> np.ndarray:
    """体素坐标 -> int64 key（每轴 21 位，范围 ±1e6, 8192m 足够）。"""
    return (vx.astype(np.int64) << (2 * _SHIFT)) + ((vy.astype(np.int64) & _MASK) << _SHIFT) + (vz.astype(np.int64) & _MASK)


def _decode_key(key: int):
    vx = key >> (2 * _SHIFT)
    vy = (key >> _SHIFT) & _MASK
    vz = key & _MASK
    return int(vx), int(vy), int(vz)


class VoxelSurfelMap:
    def __init__(self, voxel_size: float = 0.012, max_weight: float = 100.0):
        self.voxel_size = float(voxel_size)
        self.max_weight = float(max_weight)
        self._cap = 200000
        self._n = 0
        self.pos = np.zeros((self._cap, 3), dtype=np.float32)
        self.nrm = np.zeros((self._cap, 3), dtype=np.float32)
        self.col = np.zeros((self._cap, 3), dtype=np.float32)
        self.w = np.zeros((self._cap,), dtype=np.float32)
        self.index: dict[int, int] = {}
        self.integrated_frames = 0
        self.integrate_ms = 0.0

    def __len__(self):
        return self._n

    def _grow(self, need: int) -> None:
        if self._n + need <= self._cap:
            return
        cap = self._cap
        while self._n + need > cap:
            cap *= 2
        self.pos = np.vstack([self.pos, np.zeros((cap - self._cap, 3), dtype=np.float32)])
        self.nrm = np.vstack([self.nrm, np.zeros((cap - self._cap, 3), dtype=np.float32)])
        self.col = np.vstack([self.col, np.zeros((cap - self._cap, 3), dtype=np.float32)])
        self.w = np.concatenate([self.w, np.zeros((cap - self._cap,), dtype=np.float32)])
        self._cap = cap

    def integrate(self, pts_cam: np.ndarray, normals_cam: np.ndarray,
                  colors: np.ndarray, T_wc: np.ndarray) -> None:
        if pts_cam is None or len(pts_cam) == 0:
            return
        t0 = time.perf_counter()
        vs = self.voxel_size
        T_cw = np.linalg.inv(np.asarray(T_wc, dtype=np.float64))
        R = T_cw[:3, :3].astype(np.float32)
        t = T_cw[:3, 3].astype(np.float32)
        pts_w = pts_cam.astype(np.float32) @ R.T + t
        normals_w = normals_cam.astype(np.float32) @ R.T

        vox = np.floor(pts_w / vs).astype(np.int64)
        vkey = _voxel_key(vox[:, 0], vox[:, 1], vox[:, 2])
        uniq, inv = np.unique(vkey, return_inverse=True)
        n_u = len(uniq)
        if n_u == 0:
            return
        cnt = np.bincount(inv, minlength=n_u).astype(np.float64)
        p_mean = np.empty((n_u, 3), dtype=np.float64)
        n_mean = np.empty((n_u, 3), dtype=np.float64)
        c_mean = np.empty((n_u, 3), dtype=np.float64)
        for k in range(3):
            p_mean[:, k] = np.bincount(inv, weights=pts_w[:, k], minlength=n_u) / cnt
            n_mean[:, k] = np.bincount(inv, weights=normals_w[:, k], minlength=n_u) / cnt
            c_mean[:, k] = np.bincount(inv, weights=colors[:, k], minlength=n_u) / cnt
        nl = np.linalg.norm(n_mean, axis=1)
        n_mean = n_mean / np.maximum(nl[:, None], 1e-9)

        idx_map = self.index
        keys = uniq.tolist()  # 一次转 Python int（避免循环内 int() 开销）
        idx_old = np.full(n_u, -1, dtype=np.int64)
        new_keys, new_slots = [], []
        for j in range(n_u):
            i = idx_map.get(keys[j])
            if i is None:
                new_keys.append(keys[j])
                new_slots.append(j)
            else:
                idx_old[j] = i

        n_new = len(new_keys)
        if n_new > 0:
            self._grow(n_new)
            slots = np.asarray(new_slots, dtype=np.int64)
            start = self._n
            self.pos[start:start + n_new] = p_mean[slots].astype(np.float32)
            self.nrm[start:start + n_new] = n_mean[slots].astype(np.float32)
            self.col[start:start + n_new] = c_mean[slots].astype(np.float32)
            self.w[start:start + n_new] = cnt[slots].astype(np.float32)
            for k, key in enumerate(new_keys):
                idx_map[key] = start + k
            self._n += n_new

        old = idx_old >= 0
        if old.any():
            j_old = np.nonzero(old)[0]
            i_old = idx_old[old]
            w_old = self.w[i_old].astype(np.float64)
            w_new = cnt[j_old]
            w_sum = w_old + w_new
            self.pos[i_old] = ((self.pos[i_old].astype(np.float64) * w_old[:, None]
                                + p_mean[j_old] * w_new[:, None]) / w_sum[:, None]).astype(np.float32)
            n_new_w = ((self.nrm[i_old].astype(np.float64) * w_old[:, None]
                        + n_mean[j_old] * w_new[:, None]) / w_sum[:, None])
            nn = np.linalg.norm(n_new_w, axis=1)
            self.nrm[i_old] = (n_new_w / np.maximum(nn[:, None], 1e-9)).astype(np.float32)
            self.col[i_old] = ((self.col[i_old].astype(np.float64) * w_old[:, None]
                                + c_mean[j_old] * w_new[:, None]) / w_sum[:, None]).astype(np.float32)
            self.w[i_old] = np.minimum(w_sum, self.max_weight).astype(np.float32)

        self.integrated_frames += 1
        self.integrate_ms = (time.perf_counter() - t0) * 1000.0

    def get_arrays(self):
        n = self._n
        return (self.pos[:n].copy(), self.nrm[:n].copy(),
                self.col[:n].copy(), self.w[:n].copy())

    def to_point_cloud(self):
        import open3d as o3d

        pts, nrm, col, _w = self.get_arrays()
        pcd = o3d.geometry.PointCloud()
        if len(pts) > 0:
            pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
            pcd.normals = o3d.utility.Vector3dVector(nrm.astype(np.float64))
            pcd.colors = o3d.utility.Vector3dVector(np.clip(col, 0.0, 1.0).astype(np.float64))
        return pcd

    def to_mesh(self, poisson_depth: int = 9):
        import open3d as o3d

        pcd = self.to_point_cloud()
        if len(pcd.points) < 1000:
            return None
        pcd = pcd.voxel_down_sample(max(self.voxel_size, 0.01))
        if len(pcd.points) < 500:
            return None
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
        mesh, _dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=poisson_depth
        )
        mesh.compute_vertex_normals()
        mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                dtype=np.float64))
        return mesh

    def stats(self) -> dict:
        w = self.w[:self._n]
        return {
            "surfels": int(self._n),
            "frames": int(self.integrated_frames),
            "integrate_ms_last": round(float(self.integrate_ms), 2),
            "weight_mean": round(float(w.mean()), 2) if len(w) else 0.0,
            "weight_max": round(float(w.max()), 2) if len(w) else 0.0,
        }

