"""深度图"织布"管线（原型）：相机 -> 清洗 -> 位姿 -> 行/列连边网格 -> 多帧拼接。

每帧：
1. 深度反投影成全图 3D 点（相机系，stride 采样）；
2. 行/列连边：相邻点深度差 < depth_diff_mm 才连（否则断边 = 布片边界）；
3. 每个 2x2 有效 quad -> 2 三角面 -> 位姿变换到世界系；
4. 交给 DepthMeshAccumulator 做体素去重 + 多帧拼接。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config import make_config  # noqa: E402
from depth_mesh import DepthMeshAccumulator  # noqa: E402
from pc_tracker import PointCloudTracker  # noqa: E402
from surfel_pipeline import normals_at_samples  # noqa: E402


def backproject_full(depth_mm: np.ndarray, fx: float, fy: float, cx: float, cy: float):
    H, W = depth_mm.shape
    vv, uu = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32),
                         indexing="ij")
    z = depth_mm.astype(np.float32) / 1000.0
    x = (uu - cx) * z / fx
    y = -(vv - cy) * z / fy
    return np.stack([x, y, z], axis=-1)  # (H,W,3)


def build_frame_mesh(depth_mm: np.ndarray, pts_cam: np.ndarray, T_cw: np.ndarray,
                     depth_diff_mm: float = 35.0, stride: int = 2,
                     color: np.ndarray | None = None):
    """行/列连边 -> 每帧网格（世界系）。返回 (verts, quads, colors)。"""
    if stride > 1:
        depth = depth_mm[::stride, ::stride]
        pts = pts_cam[::stride, ::stride]
        color_s = color[::stride, ::stride] if color is not None else None
    else:
        depth = depth_mm
        pts = pts_cam
        color_s = color
    H, W = depth.shape
    valid = depth > 0
    if int(valid.sum()) < 100:
        return None, None
    d = depth.astype(np.float32)
    with np.errstate(invalid="ignore"):
        row_ok = np.abs(d[:, :-1] - d[:, 1:]) < depth_diff_mm
        col_ok = np.abs(d[:-1, :] - d[1:, :]) < depth_diff_mm
    row_ok &= valid[:, :-1] & valid[:, 1:]
    col_ok &= valid[:-1, :] & valid[1:, :]
    # 2x2 quad 的四条边都连通
    if H < 2 or W < 2:
        return None, None, None, None
    quad = (row_ok[:-1, :] & row_ok[1:, :] & col_ok[:, :-1] & col_ok[:, 1:]
            & valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:])
    iy, ix = np.nonzero(quad)
    if len(iy) == 0:
        return None, None, None, None
    # 4 个角点（相机系）
    p00 = pts[iy, ix]
    p10 = pts[iy, ix + 1]
    p01 = pts[iy + 1, ix]
    p11 = pts[iy + 1, ix + 1]
    corners = np.stack([p00, p10, p11, p01], axis=1)  # (Q,4,3) 环绕顺序
    R = T_cw[:3, :3]
    t = T_cw[:3, 3]
    corners_w = corners.reshape(-1, 3) @ R.T + t
    corners_w = corners_w.reshape(len(iy), 4, 3)
    nq = len(iy)
    # 四边形面片：每 quad 4 个顶点，面 = (0,1,3,2)（保持绕序）
    quads = np.arange(nq * 4, dtype=np.int32).reshape(nq, 4)
    q_uv = np.stack([iy, ix], axis=1)  # 每个 quad 的像素坐标（供局部简化分组用）
    verts = corners_w.reshape(-1, 3)
    # 顶点颜色：从相机 RGB 采样 quad 四角像素（p00,p10,p11,p01 与 corners 顺序一致）
    colors = None
    if color_s is not None:
        c00 = color_s[iy, ix]
        c10 = color_s[iy, ix + 1]
        c11 = color_s[iy + 1, ix + 1]
        c01 = color_s[iy + 1, ix]
        colors = np.stack([c00, c10, c11, c01], axis=1).reshape(-1, 3).astype(np.float64) / 255.0
    return verts, quads, colors, q_uv


class DepthMeshBuilder:
    def __init__(self, stride: int = 4, depth_diff_mm: float = 35.0,
                 voxel: float = 0.015, clean_depth: bool = True,
                 depth_trunc_m: float = 20.0, align: str = "hw"):
        from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

        self.cfg = make_config(depth_trunc=depth_trunc_m)
        self.scanner = Gemini336LScanner(width=640, height=400, align=align)
        if not self.scanner.init():
            raise RuntimeError("相机初始化失败（被占用？）")
        self.cal = self.scanner.get_calibration()
        self.fx, self.fy = self.cal["fx"], self.cal["fy"]
        self.cx, self.cy = self.cal["cx"], self.cal["cy"]
        self.depth_trunc_mm = depth_trunc_m * 1000.0
        self.clean_depth = clean_depth
        self.stride = max(1, int(stride))
        self.depth_diff_mm = float(depth_diff_mm)
        self.tracker = PointCloudTracker()
        self.acc = DepthMeshAccumulator(voxel=voxel)
        self.processed = 0
        self.failed = 0
        self.clean_ms = []
        self.track_ms = []
        self.mesh_ms = []

    def _clean(self, depth: np.ndarray) -> np.ndarray:
        d = depth.astype(np.float32)
        d[(d < 170) | (d > self.depth_trunc_mm)] = 0.0
        if not self.clean_depth:
            return d
        import cv2
        dx = np.abs(np.diff(d, axis=1, append=0))
        dy = np.abs(np.diff(d, axis=0, append=0))
        bad = ((dx > 100.0) | (dy > 100.0)).astype(np.uint8)
        bad = cv2.dilate(bad, np.ones((3, 3), np.uint8))
        d[bad > 0] = 0.0
        return d

    def step(self) -> bool:
        pkt = self.scanner.get_rgb_and_depth()
        if pkt is None:
            return True
        t0 = time.perf_counter()
        depth = self._clean(pkt["depth"])
        pts_cam = backproject_full(depth, self.fx, self.fy, self.cx, self.cy)
        # ICP 输入：全图有效像素的点与法线（pc_tracker 内部再降采样到 ~3-5k 点）
        all_sel = depth > 0
        pts_s, n_s = normals_at_samples(depth, all_sel, self.fx, self.fy, self.cx, self.cy)
        self.clean_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        tr = self.tracker.track(pts_s, n_s, int(pkt["frame_id"]), float(pkt["timestamp"]) / 1e6)
        self.track_ms.append((time.perf_counter() - t0) * 1000.0)
        if not getattr(tr, "success", True):
            self.failed += 1
            self.processed += 1
            return True
        T_cw = np.linalg.inv(tr.T_wc)
        t0 = time.perf_counter()
        verts, quads, _cols, _quv = build_frame_mesh(depth, pts_cam, T_cw, self.depth_diff_mm, self.stride)
        if verts is not None:
            self.acc.add_frame(verts, quads)
        self.mesh_ms.append((time.perf_counter() - t0) * 1000.0)
        self.processed += 1
        return True

    def run(self, seconds: float | None = None, max_frames: int | None = None) -> dict:
        t0 = time.perf_counter()
        while True:
            if seconds is not None and time.perf_counter() - t0 >= seconds:
                break
            if max_frames is not None and self.processed >= max_frames:
                break
            if not self.step():
                break
        wall = time.perf_counter() - t0
        ms = lambda v: round(float(np.percentile(v, 50)), 2) if v else 0.0
        return {
            "processed_frames": self.processed,
            "failed_frames": self.failed,
            "wall_s": round(wall, 2),
            "fps": round(self.processed / max(wall, 1e-9), 2),
            "clean_ms_p50": ms(self.clean_ms),
            "track_ms_p50": ms(self.track_ms),
            "mesh_ms_p50": ms(self.mesh_ms),
            **self.acc.stats(),
        }

    def export_mesh(self, path: str | Path, fuse: bool = True, planar: bool = True) -> dict:
        import open3d as o3d

        from planar_merge import merge_planar_quads, export_polygon_obj, polygons_to_tris

        path = Path(path)
        verts, quads = self.acc.merged_quads()
        if planar and verts is not None and quads is not None and len(quads) > 0:
            polys, kept, _nrm = merge_planar_quads(verts, quads)
            n_poly_verts = sum(len(p) for p in polys)
            n_kept = int(len(kept))
            if path.suffix.lower() == ".obj":
                return export_polygon_obj(path, polys, kept, verts)
            # PLY：多边形三角化 + 保留 quad 三角化
            pv, pt = polygons_to_tris(polys)
            kv = verts[kept].reshape(-1, 3) if n_kept else np.zeros((0, 3))
            kt = (np.arange(n_kept * 4, dtype=np.int32).reshape(n_kept, 4))
            kt = np.concatenate([kt[:, [0, 1, 3]], kt[:, [0, 3, 2]]], axis=0) + len(pv) if n_kept else np.zeros((0, 3), dtype=np.int32)
            all_v = np.vstack([pv, kv]) if n_kept else pv
            all_t = np.vstack([pt, kt]) if n_kept and len(kt) else pt
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(all_v)
            mesh.triangles = o3d.utility.Vector3iVector(all_t.astype(np.int32))
            try:
                mesh.compute_vertex_normals()
            except Exception:
                pass
            mesh.transform(np.array([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]], dtype=np.float64))
            path.parent.mkdir(parents=True, exist_ok=True)
            ok = o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_normals=True)
            return {"ok": bool(ok), "path": str(path), "vertices": int(len(all_v)),
                    "triangles": int(len(all_t)), "polygons": len(polys), "kept_quads": n_kept}
        if path.suffix.lower() == ".obj":
            return self.acc.export_quad_obj(path)
        mesh = self.acc.fused_mesh() if fuse else self.acc.merged_mesh()
        if mesh is None:
            mesh = self.acc.merged_mesh()
        if mesh is None or len(mesh.triangles) == 0:
            return {"ok": False, "reason": "no mesh"}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = o3d.io.write_triangle_mesh(str(path), mesh, write_vertex_normals=True)
        return {"ok": bool(ok), "path": str(path),
                "vertices": len(mesh.vertices), "triangles": len(mesh.triangles)}

    def close(self) -> None:
        try:
            self.scanner.close()
        except Exception:
            pass

