"""深度图行/列连边网格化（四边形面片版）+ 多帧增量拼接。

与三角版区别：
- 每个 2x2 像素块输出一个 **四边形面**（4 顶点），不再拆成 2 个三角面；
- 面数减半、拓扑规整（织布感）；
- 显示时拆三角（Open3D 限制），导出可写 **OBJ 四边形**（保留 quad）；
- 多帧增量：quad 级冻结（每个 quad 中心体素只织一次）+ 顶点体素去重。

后续（第二步）：平面区域合并成大多边形（混合：平面大面片 + 曲面小 quad）。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class DepthMeshAccumulator:
    def __init__(self, voxel: float = 0.015, max_vert_weight: float = 50.0):
        self.voxel = float(voxel)
        self.max_vert_weight = float(max_vert_weight)
        # 顶点：体素 key -> [idx, weight]
        self.vmap: dict[tuple[int, int, int], list] = {}
        self.verts = np.zeros((200000, 3), dtype=np.float64)
        self.vw = np.zeros((200000,), dtype=np.float64)
        self.vcol = np.zeros((200000, 3), dtype=np.float64)  # M3: 顶点色（多帧加权）
        self._n = 0
        # quad：每个面 4 个全局顶点索引
        self.quads: list[tuple[int, int, int, int]] = []
        # quad 级冻结：quad 中心体素只织一次
        self.woven_quads: set[tuple[int, int, int]] = set()
        self.add_frame_ms = 0.0
        self.added_verts_total = 0
        self.added_faces_total = 0

    def _grow(self, need: int) -> None:
        if self._n + need <= len(self.verts):
            return
        cap = len(self.verts)
        while self._n + need > cap:
            cap *= 2
        self.verts = np.vstack([self.verts, np.zeros((cap - len(self.verts), 3))])
        self.vw = np.concatenate([self.vw, np.zeros((cap - len(self.vw)))])
        self.vcol = np.vstack([self.vcol, np.zeros((cap - len(self.vcol), 3))])

    def add_frame(self, verts_world: np.ndarray, quads: np.ndarray,
                  colors: np.ndarray | None = None) -> tuple[int, int]:
        """加入一帧网格（verts (4Q,3) 世界系, quads (Q,4) 索引）。返回 (新增顶点, 新增quad)。"""
        t0 = time.perf_counter()
        if verts_world is None or len(verts_world) == 0 or quads is None or len(quads) == 0:
            self.add_frame_ms = (time.perf_counter() - t0) * 1000.0
            return 0, 0
        vs = self.voxel
        if len(verts_world) != 4 * len(quads):
            self.add_frame_ms = (time.perf_counter() - t0) * 1000.0
            return 0, 0
        qverts = verts_world.reshape(-1, 4, 3)
        # quad 级冻结：中心体素已织过则跳过
        centers = qverts.mean(axis=1)
        ckeys = np.floor(centers / vs).astype(np.int64)
        woven = self.woven_quads
        keep = np.zeros(len(qverts), dtype=bool)
        for i in range(len(qverts)):
            ck = (int(ckeys[i, 0]), int(ckeys[i, 1]), int(ckeys[i, 2]))
            if ck in woven:
                continue
            keep[i] = True
            woven.add(ck)
        if int(keep.sum()) == 0:
            self.add_frame_ms = (time.perf_counter() - t0) * 1000.0
            return 0, 0
        qverts = qverts[keep]
        cols = None
        if colors is not None:
            try:
                c_arr = np.asarray(colors, dtype=np.float64).reshape(-1, 4, 3)
                if len(c_arr) == len(keep):
                    cols = c_arr[keep].reshape(-1, 3)
            except Exception:
                cols = None
        verts = qverts.reshape(-1, 3)
        # 顶点体素合并（每帧内 + 全局）
        vk = np.floor(verts / vs).astype(np.int64)
        uniq, inv = np.unique(vk, axis=0, return_inverse=True)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        sums = np.zeros((len(uniq), 3))
        np.add.at(sums, inv, verts)
        mean = sums / cnt[:, None]
        keys = [tuple(int(x) for x in k) for k in uniq]
        gidx = np.empty(len(uniq), dtype=np.int64)
        new_verts = 0
        self._grow(len(uniq))
        for i, key in enumerate(keys):
            rec = self.vmap.get(key)
            if rec is None:
                idx = self._n
                self.verts[idx] = mean[i]
                self.vw[idx] = 1.0
                if cols is not None:
                    # 该体素内角点颜色均值
                    sel_i = np.nonzero(inv == i)[0]
                    self.vcol[idx] = cols[sel_i].mean(axis=0)
                self.vmap[key] = [idx, 1.0]
                self._n += 1
                gidx[i] = idx
                new_verts += 1
            else:
                idx, w = rec[0], rec[1]
                w2 = min(w + 1.0, self.max_vert_weight)
                self.verts[idx] = (self.verts[idx] * w + mean[i]) / (w + 1.0)
                if cols is not None:
                    sel_i = np.nonzero(inv == i)[0]
                    c_new = cols[sel_i].mean(axis=0)
                    self.vcol[idx] = (self.vcol[idx] * w + c_new) / (w + 1.0)
                self.vw[idx] = w2
                rec[1] = w2
                gidx[i] = idx
        # quad 转全局索引（每 quad 4 个顶点）
        gq = gidx[inv.reshape(-1, 4)]
        # 去退化（任两顶点相同则丢弃）
        valid = np.ones(len(gq), dtype=bool)
        for a in range(4):
            for b in range(a + 1, 4):
                valid &= gq[:, a] != gq[:, b]
        gq = gq[valid]
        new_quads = len(gq)
        if new_quads:
            self.quads.extend(map(tuple, gq.tolist()))
        self.added_verts_total += new_verts
        self.added_faces_total += new_quads
        self.add_frame_ms = (time.perf_counter() - t0) * 1000.0
        return new_verts, new_quads

    def _quads_to_tris(self):
        """quad -> 2 三角面（显示用）。"""
        if not self.quads:
            return None
        q = np.asarray(self.quads, dtype=np.int32)
        tris = np.concatenate([
            q[:, [0, 1, 2]],
            q[:, [0, 2, 3]],
        ], axis=0)
        return tris

    def merged_mesh(self, dedupe_faces: bool = True, merge_tol: float = 0.02):
        """三角化显示用网格。"""
        import open3d as o3d

        if self._n == 0 or not self.quads:
            return None
        tris = self._quads_to_tris()
        if dedupe_faces and tris is not None and len(tris):
            try:
                _, keep = np.unique(np.sort(tris, axis=1), axis=0, return_index=True)
                tris = tris[np.sort(keep)]
            except Exception:
                pass
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(self.verts[:self._n])
        if self._n > 0 and np.any(self.vcol[:self._n] > 0):
            # M3: 顶点色（多帧加权平均）
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(self.vcol[:self._n], 0.0, 1.0))
        mesh.triangles = o3d.utility.Vector3iVector(tris)
        try:
            mesh = mesh.remove_duplicated_vertices()
            mesh = mesh.remove_degenerate_triangles()
            if dedupe_faces and len(mesh.triangles) > 0:
                mesh = mesh.merge_close_vertices(merge_tol)
        except Exception:
            pass
        try:
            mesh.compute_vertex_normals()
        except Exception:
            pass
        mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                dtype=np.float64))
        return mesh

    def merged_quads(self):
        """返回 (verts (N,3), quads (M,4)) 世界系原始数据（导出 OBJ 用）。"""
        if self._n == 0 or not self.quads:
            return None, None
        return self.verts[:self._n], np.asarray(self.quads, dtype=np.int32)

    def export_quad_obj(self, path: str | Path) -> dict:
        """写 OBJ（保留四边形面：f a b c d）。"""
        import open3d as o3d

        verts, quads = self.merged_quads()
        if verts is None or quads is None or len(quads) == 0:
            return {"ok": False, "reason": "no mesh"}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 输出系 Y-up
        R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        v = verts @ R.T
        try:
            with path.open("w", encoding="utf-8") as fh:
                fh.write("# quad mesh (4-vertex faces)\n")
                for p in v:
                    fh.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
                for q in quads:
                    fh.write(f"f {int(q[0]) + 1} {int(q[1]) + 1} {int(q[2]) + 1} {int(q[3]) + 1}\n")
            return {"ok": True, "path": str(path),
                    "vertices": int(len(v)), "quads": int(len(quads))}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": repr(exc)}

    def fused_mesh(self, poisson_depth: int = 8, voxel: float = 0.01,
                   density_percentile: float = 5.0):
        """重叠区域多帧融合单层化（Poisson，三角输出）。"""
        import open3d as o3d

        mesh = self.merged_mesh(dedupe_faces=True, merge_tol=0.02)
        if mesh is None or len(mesh.triangles) == 0:
            return None
        pcd = o3d.geometry.PointCloud()
        pcd.points = mesh.vertices
        pcd = pcd.voxel_down_sample(float(voxel))
        if len(pcd.points) < 500:
            return None
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
        try:
            fmesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=int(poisson_depth)
            )
        except Exception:
            return mesh
        fmesh.compute_vertex_normals()
        try:
            d = np.asarray(density)
            if len(d):
                thr = np.percentile(d, float(density_percentile))
                fmesh.remove_vertices_by_mask(d < thr)
        except Exception:
            pass
        fmesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                 dtype=np.float64))
        return fmesh

    def stats(self) -> dict:
        return {
            "verts": int(self._n),
            "quads": int(len(self.quads)),
            "tris_equiv": int(2 * len(self.quads)),
            "add_frame_ms_last": round(float(self.add_frame_ms), 2),
            "added_verts_total": int(self.added_verts_total),
            "added_faces_total": int(self.added_faces_total),
        }
