"""Depth-aware novel views for the TUM room. Source colours come from the training split."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class DetailRenderer:
    def __init__(self, renderer, model_dir):
        self.renderer = renderer
        self.device = renderer.device
        root = Path(model_dir)
        with np.load(root / "train_cache.npz") as train:
            indices = self.indices = train["idx"]
            self.views = train["viewmats"]
            self.poses = np.linalg.inv(self.views)
            self.rgb = torch.from_numpy(train["rgb"]).to(self.device)
            self.fx, self.fy, self.cx, self.cy = train["K"].tolist()
        with np.load(root.parent / "recon" / "diag.npz") as diag:
            self.sharpness = (diag["sharp_lap"][indices] / 2400).clip(0.65, 1.7)
        with np.load(root.parent / "fr1_room_52full.npz") as scene:
            depth = scene["depth"][indices]
        self.depth = torch.from_numpy(depth.astype(np.int16)).to(self.device)
        self.rays = {}
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.lighting = None

    def path_json(self):
        """Smooth handheld jitter, preserving the spacing of the recorded camera path."""
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial.transform import Rotation, Slerp

        frames = np.arange(self.indices[0], self.indices[-1] + 1)
        positions = np.column_stack([np.interp(frames, self.indices, axis)
                                     for axis in self.poses[:, :3, 3].T])
        rotations = Rotation.from_matrix(self.poses[:, :3, :3])
        quats = Slerp(self.indices, rotations)(frames).as_quat()
        # q and -q are the same orientation. Keep signs continuous before smoothing.
        adjacent = (quats[1:] * quats[:-1]).sum(axis=1)
        quats[1:] *= np.cumprod(np.where(adjacent < 0, -1, 1))[:, None]
        samples = gaussian_filter1d(np.column_stack((positions, quats)), 4, axis=0)
        samples[:, 3:] /= np.linalg.norm(samples[:, 3:], axis=1, keepdims=True)
        return json.dumps(dict(start=int(frames[0]), poses=samples.round(7).tolist())).encode()

    def camera_rays(self, width, height, K):
        key = (width, height)
        if key not in self.rays:
            y, x = torch.meshgrid(torch.arange(height, device=self.device),
                                  torch.arange(width, device=self.device), indexing="ij")
            self.rays[key] = torch.stack(((x - K[0, 2]) / K[0, 0],
                                          (y - K[1, 2]) / K[1, 1], torch.ones_like(x)), -1)
        return self.rays[key]

    @torch.inference_mode()
    def render(self, pose, bg=0.5, preview=False, lighting='', power=1.0):
        r = self.renderer
        width, height = (640, 480) if preview else (r.W, r.H)
        K = r.K.clone()
        if preview:
            K[0, 0], K[1, 1], K[0, 2], K[1, 2] = self.fx, self.fy, self.cx, self.cy
        pose = np.asarray(pose, np.float32)
        view = torch.as_tensor(np.linalg.inv(pose), device=self.device)
        result, alpha, _ = r.gsplat.rasterization(
            means=r.means, quats=r.quats, scales=r.scales, opacities=r.opacities,
            colors=r.colors, viewmats=view[None], Ks=K[None], width=width, height=height,
            sh_degree=r.sh_degree, packed=True, near_plane=0.05, far_plane=80.0,
            render_mode="RGB+ED")
        base = (result[0, ..., :3] + (1 - alpha[0]) * bg).clamp(0, 1)
        rgb, semantics = self.fuse(pose, base, result[0, ..., 3:], alpha[0], K, lighting == 'remat')
        if lighting in ('r', 'remat'):
            if self.lighting is None:
                from room_light import RoomLight
                self.lighting = RoomLight(self.device)
            rgb = self.lighting.shade(rgb, result[0, ..., 3:], self.camera_rays(width, height, K),
                                      pose, semantics, power)
        return (rgb * 255 + 0.5).clamp_(0, 255).byte().cpu().numpy()

    def align_pair(self, grid, src, blend):
        """Correct residual pose and rolling-shutter error after geometric warping."""
        low_grid = F.interpolate(grid[:2].permute(0, 3, 1, 2), (240, 320),
                                 mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        pair = F.grid_sample(src[:2], low_grid, padding_mode="border", align_corners=False)
        gray = (pair.mean(1) * 255).byte().cpu().numpy()
        flow = self.flow.calc(gray[0], gray[1], None)
        flow = cv2.GaussianBlur(flow, (0, 0), 2.5)
        flow = np.clip(flow, -5, 5) / np.array([160, 120], np.float32)
        offset = torch.as_tensor(flow, device=self.device).permute(2, 0, 1)[None]
        offset = F.interpolate(offset, grid.shape[1:3], mode="bilinear", align_corners=False)
        offset = offset[0].permute(1, 2, 0)
        grid[0] -= offset * blend
        grid[1] += offset * (1 - blend)

    def fuse(self, pose, base, depth, alpha, K, need_labels):
        # Cameras with similar centres minimize parallax at uncertain depth edges.
        distance = np.linalg.norm(self.poses[:, :3, 3] - pose[:3, 3], axis=1)
        direction = np.linalg.norm(self.poses[:, :3, 2] - pose[:3, 2], axis=1)
        score = distance + 0.24 * direction
        ranked = score.argsort()[:5]
        ids = ranked[:4]
        if score[ids[0]] > 0.55:
            return base, None
        h, w = depth.shape[:2]
        xyz = self.camera_rays(w, h, K) * depth
        transforms = torch.as_tensor(self.views[ids] @ pose, device=self.device)
        local = xyz.reshape(-1, 3) @ transforms[:, :3, :3].transpose(1, 2)
        local = (local + transforms[:, None, :3, 3]).reshape(len(ids), h, w, 3)
        z = local[..., 2:].clamp_min(0.01)
        grid = local[..., :2] / z
        grid[..., 0] = grid[..., 0] * (self.fx / 320) + (self.cx + 0.5) / 320 - 1
        grid[..., 1] = grid[..., 1] * (self.fy / 240) + (self.cy + 0.5) / 240 - 1
        index = torch.as_tensor(ids, device=self.device)
        src = self.rgb[index].permute(0, 3, 1, 2).float() / 255
        delta = score[ids] - score[ids[0]]
        fade = (1 - delta / max(score[ranked[-1]] - score[ids[0]], 1e-6)).clip(0, 1)
        weights_cpu = np.exp(-delta / 0.012) * fade * self.sharpness[ids]
        if score[ids[1]] < 0.10 and weights_cpu[1] > 0.05:
            self.align_pair(grid, src, float(weights_cpu[1] / weights_cpu[:2].sum()))
        color = F.grid_sample(src, grid, padding_mode="border", align_corners=False).permute(0, 2, 3, 1)
        measured = F.grid_sample(self.depth[index, None].float(), grid, mode="nearest",
                                 align_corners=False).permute(0, 2, 3, 1) * 0.001
        # Suppress disocclusions and give invalid sensor depth a softer colour-only test.
        edge = ((1 - grid.abs().amax(dim=-1, keepdim=True)) * 10).clamp(0, 1)
        edge = edge.square() * (3 - 2 * edge)
        dz = (measured - z).abs() / (0.06 + 0.045 * z)
        visibility = torch.where(measured > 0, 1 / (1 + dz.square()), 0.6)
        # Small translations cause negligible parallax even with noisy RGB-D edges.
        near = torch.as_tensor(np.exp(-(distance[ids] / 0.024) ** 2), device=self.device)
        visibility = torch.lerp(visibility, torch.ones_like(visibility), near[:, None, None, None])
        residual = (color - base).abs().mean(-1, keepdim=True)
        consistency = 1 / (1 + (residual / 0.35).square())
        # Fade the last candidate before it leaves the neighbourhood during motion.
        prior = torch.as_tensor(weights_cpu, device=self.device)
        weights = edge * visibility * consistency * prior[:, None, None, None]
        support = weights.sum(0)
        estimate = (weights * color).sum(0) / support.clamp_min(1e-6)
        confidence = support / (support + 0.045)
        confidence *= alpha * float(np.exp(-(score[ids[0]] / 0.115) ** 2))
        labels = None
        if need_labels:
            if not hasattr(self, 'labels'):
                with np.load(Path(__file__).parent/'out/training_labels.npz') as data:
                    if not np.array_equal(data['ids'], self.indices):
                        raise ValueError("Rebuild labels for current training views")
                    self.labels = torch.as_tensor(data['labels'], device=self.device)
            source = self.labels[index]
            channels = torch.stack([source == k for k in (1,2,5)],dim=1).float()
            prob = F.grid_sample(channels, grid, align_corners=False).permute(0,2,3,1)
            labels = (prob * weights).sum(0) / support.clamp_min(1e-5)
        return torch.lerp(base, estimate, confidence), labels
