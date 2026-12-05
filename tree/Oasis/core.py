"""双轨核心：采集/清洗/位姿/快速轨（织布）/持久轨（分块 TSDF）。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from oasis_config import CLEAN, CAMERA, FAST, ICP, ICP_STRIDE, PERSIST, PRESS, SHARPEN  # noqa: E402


class FrameSource:
    """相机 + 清洗 + 球压平/锐化。"""

    def __init__(self):
        from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
        from pointcloud import PointcloudProcessor

        self.scanner = Gemini336LScanner(width=CAMERA["width"], height=CAMERA["height"],
                                         align=CAMERA["align"],
                                         depth_preset=CAMERA["depth_preset"])
        if not self.scanner.init():
            raise RuntimeError("相机初始化失败（被占用？）")
        self.cal = self.scanner.get_calibration()
        self.fx, self.fy = self.cal["fx"], self.cal["fy"]
        self.cx, self.cy = self.cal["cx"], self.cal["cy"]

        class Src:
            def get_calibration(_self):
                return self.cal

        self.proc = PointcloudProcessor(Src(), **CLEAN)
        self.press = PRESS
        self.sharpen = SHARPEN
        self.raw_frames = 0

    def get(self):
        pkt = self.scanner.get_rgb_and_depth()
        if pkt is None:
            return None
        depth, _m = self.proc.process_depth(pkt["depth"].astype(np.float32))
        try:
            from ball_press import ball_press_plane, edge_sharpen
            if self.press.get("ball_mm", 0) > 0:
                depth = ball_press_plane(depth, self.press["ball_mm"], self.fx,
                                         max_delta_mm=self.press["max_delta_mm"],
                                         strength=self.press["strength"],
                                         protect_edge_px=self.press.get("protect_edge_px", 3),
                                         color=pkt.get("color_rgb"),
                                         color_edge_thresh=self.press.get("color_edge", 8.0))
            if self.sharpen.get("strength", 0) > 0:
                depth = edge_sharpen(depth, self.sharpen["strength"], self.sharpen["max_mm"])
        except Exception as exc:  # noqa: BLE001
            print(f"[oasis] press/sharpen skipped: {exc!r}", flush=True)
        self.raw_frames += 1
        return dict(depth=depth, color=pkt.get("color_rgb"), raw=pkt["depth"],
                    frame_id=int(pkt["frame_id"]), ts=float(pkt["timestamp"]) / 1e6,
                    imu=pkt.get("imu_samples") or [])

    def close(self):
        try:
            self.scanner.close()
        except Exception:
            pass


class PoseEstimator:
    """点云 ICP 位姿（相机系 -> 世界系 T_wc）。"""

    def __init__(self):
        from pc_tracker import PointCloudTracker

        self.tracker = PointCloudTracker(stages=ICP["stages"])

    def track(self, depth, fx, fy, cx, cy, frame_id, ts):
        from surfel_pipeline import normals_at_samples

        H, W = depth.shape
        sel = depth > 0
        if ICP_STRIDE > 1:
            sel = sel.copy()
            sel[1::ICP_STRIDE, :] = False
            sel[:, 1::ICP_STRIDE] = False
        pts, nrm = normals_at_samples(depth, sel, fx, fy, cx, cy)
        return self.tracker.track(pts, nrm, frame_id, ts)


class FastTrack:
    """快速轨：单帧织布 -> 世界系 -> 增量冻结累积。"""

    def __init__(self):
        from depth_mesh import DepthMeshAccumulator

        self.acc = DepthMeshAccumulator(voxel=FAST["voxel"])
        self.frames = 0

    def add(self, depth, T_wc, fx, fy, cx, cy, color=None):
        from depthmesh_pipeline import backproject_full, build_frame_mesh

        stride = FAST["stride"]
        depth_ss = depth[::stride, ::stride]
        pts = backproject_full(depth_ss, fx / stride, fy / stride, cx / stride, cy / stride)
        verts, quads, colors, q_uv = build_frame_mesh(
            depth_ss, pts, np.eye(4), depth_diff_mm=FAST["depth_diff_mm"], stride=1, color=color)
        if verts is None or quads is None or len(quads) == 0:
            return
        T_cw = np.linalg.inv(T_wc)
        R = T_cw[:3, :3]
        t = T_cw[:3, 3]
        self.acc.add_frame(verts @ R.T + t, quads, colors=colors)
        self.frames += 1

    def mesh(self):
        return self.acc.merged_mesh()


class PersistentTrack:
    """持久轨：分块 TSDF 融合 + 增量 MC。"""

    def __init__(self):
        from sparse_tsdf import SparseTSDFMap

        self.map = SparseTSDFMap(voxel_size=PERSIST["voxel"],
                                 block_res=PERSIST["block_res"],
                                 sdf_trunc=PERSIST["sdf_trunc"])
        self.frames = 0
        self.mc_runs = 0
        self.keyframes = []  # M3: 关键帧（pose/color/depth），扫描后投影到 mesh 顶点

    def add(self, depth, T_wc, fx, fy, cx, cy, frame_id, ts, color=None):
        # 记录关键帧（M3 纹理投影用）
        if self.frames % PERSIST.get("kf_every", 10) == 0 and color is not None:
            self.keyframes.append(dict(pose=np.asarray(T_wc, dtype=np.float64).copy(),
                                       color=np.asarray(color, dtype=np.uint8).copy(),
                                       depth=np.asarray(depth, dtype=np.float32).copy()))
            if len(self.keyframes) > 200:
                self.keyframes.pop(0)
        if self.frames % PERSIST["fuse_every"] != 0:
            self.frames += 1
            return
        from surfel_pipeline import normals_at_samples

        H, W = depth.shape
        sel = depth > 0
        sel = sel.copy()
        sel[1::2, :] = False
        sel[:, 1::2] = False
        pts, nrm = normals_at_samples(depth, sel, fx, fy, cx, cy)
        T_cw = np.linalg.inv(T_wc)
        R = T_cw[:3, :3]
        t = T_cw[:3, 3]
        pts_w = pts @ R.T + t
        n_w = nrm @ R.T
        # 法线朝向相机
        cam_center = -R.T @ t
        view = cam_center[None, :] - pts_w
        flip = np.sign(np.sum(n_w * view, axis=1))
        n_w = n_w * flip[:, None]
        self.map.integrate(pts_w, n_w)
        self.frames += 1

    def extract(self):
        if self.frames % PERSIST["mc_every"] == 0:
            n = self.map.extract_dirty(max_blocks=128)
            if n:
                self.mc_runs += 1
            return n
        return 0

    def mesh(self):
        return self.map.merged_mesh()

    def texture_mesh(self, mesh, fx, fy, cx, cy):
        """M3：把关键帧 RGB 投影到 mesh 顶点，得到顶点色（Y-up 输出）。"""
        if mesh is None or len(mesh.vertices) == 0 or not self.keyframes:
            return mesh
        verts = np.asarray(mesh.vertices)
        vw = verts * np.array([1.0, -1.0, -1.0])  # Y-up -> 世界系
        acc = np.zeros_like(vw, dtype=np.float64)
        wsum = np.zeros(len(vw), dtype=np.float64)
        for kf in self.keyframes:
            pose = kf["pose"]
            R = pose[:3, :3]
            t = pose[:3, 3]
            pc = vw @ R.T + t
            z = pc[:, 2]
            ok = z > 0.2
            if not ok.any():
                continue
            u = pc[:, 0] * fx / z + cx
            v = -pc[:, 1] * fy / z + cy
            H, W = kf["depth"].shape
            inb = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not inb.any():
                continue
            ui = np.clip(u[inb].astype(np.int32), 0, W - 1)
            vi = np.clip(v[inb].astype(np.int32), 0, H - 1)
            d = kf["depth"][vi, ui]
            ok2 = d > 0
            if not ok2.any():
                continue
            sel = np.nonzero(inb)[0][ok2]
            zz = z[sel] * 1000.0
            vis = np.abs(zz - d[ok2]) < 80.0  # 可见性/遮挡（80mm）
            if not vis.any():
                continue
            sel = sel[vis]
            ui2 = np.clip(u[sel].astype(np.int32), 0, W - 1)
            vi2 = np.clip(v[sel].astype(np.int32), 0, H - 1)
            rgb = kf["color"][vi2, ui2].astype(np.float64) / 255.0
            acc[sel] += rgb
            wsum[sel] += 1.0
        if wsum.max() < 1:
            return mesh
        cols = acc / np.maximum(wsum[:, None], 1.0)
        mesh.vertex_colors = __import__("open3d").utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
        return mesh

    def stats(self):
        return self.map.stats()

    def save_chunks(self, chunk_dir):
        from store import ChunkStore

        return ChunkStore.save(self.map, chunk_dir)

    def load_chunks(self, chunk_dir):
        from store import ChunkStore

        return ChunkStore.load(self.map, chunk_dir)
