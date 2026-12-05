"""实时累积高斯泼溅：相机每帧 -> 点云 -> 世界系累积 -> 高斯 -> 实时渲染（全程无训练）。

与 single_frame_splat 的区别：点云按 tracker 位姿累积到世界系（地图实时增长），
渲染从当前相机视角看累积地图（第一人称沉浸 + 3D 感），完全实时（无需离线训练）。

用法：python live_splat.py [--seconds 30] [--no-window]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "Oasis"),
           str(ROOT / "tree" / "Oasis" / "csrc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--merge-every", type=int, default=40)
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--save-scan", default=None, help="保存扫描数据（dataset 格式，供 3DGS 精修）")
    ap.add_argument("--online-opt", type=int, default=1, help="在线增量优化开关（1=开）")
    ap.add_argument("--opt-steps", type=int, default=5, help="每个关键帧优化步数")
    ap.add_argument("--opt-every", type=int, default=60, help="每 N 帧做一次在线优化")
    ap.add_argument("--window", type=int, default=40, help="滚动窗口帧数（地图只保留最近 N 帧）")
    ap.add_argument("--render-res", type=int, default=480, help="渲染宽度（像素，越小越快）")
    args = ap.parse_args()

    import cv2
    import torch
    import open3d as o3d
    from gsplat import rasterization
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from Pointcloud2mesh.common.types import RGBDFrame
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_tracker

    # 相机
    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[live] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    # tracker（工作区，C++ 加速点云）
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.tracking_camera = CameraIntrinsics(W // 8, H // 8, fx / 8, fy / 8, cx / 8, cy // 8)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = False
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    tracker = build_tracker(cfg)
    tracker.loop_closure = None
    try:
        import oasis_fast
        import numpy as _np
        from Pointcloud2mesh.tracking.tracker import Tracker as _TrackerCls

        def _fast_make_depth_pcd(self, rgbd, frame_id=None):
            depth = _np.asarray(rgbd.depth)
            K = self.preprocessor.get_intrinsic()
            k = _np.asarray(K.intrinsic_matrix)
            fxx, fyy = float(k[0][0]), float(k[1][1])
            cxx, cyy = float(k[0][2]), float(k[1][2])
            dmax = float(_np.max(depth)) if depth.size else 0.0
            scale = 1000.0 if dmax > 20.0 else 1.0
            trunc = float(self.preprocessor.depth_trunc)
            pts, nrm = oasis_fast.depth_to_points(
                _np.ascontiguousarray(depth, dtype=_np.float32), fxx, fyy, cxx, cyy,
                scale, trunc, 2, True)
            if len(pts) == 0:
                return None, {"reason": "cpp_empty"}
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(_np.float64))
            pcd.normals = o3d.utility.Vector3dVector(nrm.astype(_np.float64))
            return pcd, {"reason": "ok_cpp"}

        _TrackerCls._make_depth_pcd = _fast_make_depth_pcd
        print("[live] C++ 加速已启用", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[live] C++ 加速不可用: {exc!r}", flush=True)

    dev = "cuda"
    # 渲染分辨率（降分辨率渲染 -> 放大显示，大幅提 fps）
    RW = max(160, int(args.render_res))
    RH = max(100, int(RW * H / W))
    rsx, rsy = RW / W, RH / H
    Ks = torch.tensor([[fx * rsx, 0, cx * rsx], [0, fy * rsy, cy * rsy],
                       [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    win = "Oasis LIVE accumulate splat (color | map)  [ESC quit]"
    cur_pts_world = None
    opt_quality = []   # 在线优化后的渲染误差记录
    map_quats_np = None   # 缓存：扁高斯朝向（表面法线）
    map_scales_np = None  # 缓存：扁高斯尺度
    opt_every_dyn = max(2, args.opt_every)  # 自适应优化频率
    print("[live] 实时累积高斯渲染启动（ESC 退出）", flush=True)

    acc_pts, acc_cols = [], []
    win_pts, win_cols = [], []   # 滚动窗口（最近 --window 帧）
    map_pcd = None
    n = 0
    # 保存扫描（实时 -> 离线精修用）
    save_dir = None
    traj_out = []
    if args.save_scan:
        save_dir = Path(args.save_scan)
        (save_dir / "color").mkdir(parents=True, exist_ok=True)
        (save_dir / "depth").mkdir(parents=True, exist_ok=True)
        meta = dict(intrinsics=dict(width=W, height=H, fx=fx, fy=fy, cx=cx, cy=cy),
                    camera=dict(backend="gemini336l", width=W, height=H, align="hw"))
        (save_dir / "meta.json").write_text(__import__("json").dumps(meta, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        print(f"[live] 扫描数据将保存到 {save_dir}", flush=True)
    t0 = time.perf_counter()
    last = t0
    render_every = 6
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            # tracker 位姿
            frame = RGBDFrame(frame_id=int(pkt["frame_id"]),
                              device_timestamp=float(pkt["timestamp"]) / 1e6,
                              host_timestamp=None, color=pkt.get("color_rgb"),
                              depth=np.asarray(pkt["depth"]).astype(np.uint16),
                              mask=(np.asarray(pkt["depth"]) > 0).astype(np.uint8), extras={"imu_samples": pkt.get("imu_samples") or []})
            try:
                tracking = tracker.track(frame)
            except Exception:
                vo_fail += 1
                if vo_fail >= 10:
                    try:
                        tracker.reset()
                        print("[live] VO 丢失 -> tracker.reset() 重新初始化", flush=True)
                    except Exception:
                        pass
                    vo_fail = 0
                continue
            if getattr(tracking, "mode", "ok") == "lost":
                vo_fail += 1
                if vo_fail >= 10:
                    try:
                        tracker.reset()
                        print("[live] VO 丢失 -> tracker.reset() 重新初始化", flush=True)
                    except Exception:
                        pass
                    vo_fail = 0
                continue
            vo_fail = 0
            # 注意：tracker 的 T_wc 实为 world->camera（w2c）
            T_w2c = np.asarray(tracking.T_wc, dtype=np.float64)
            T_c2w = np.linalg.inv(T_w2c)
            depth = np.asarray(pkt["depth"], dtype=np.float32) / 1000.0
            color = np.asarray(pkt.get("color_rgb"))
            if color is None:
                continue
            # 点云（相机系 -> 世界系）
            stride = 5
            d = depth[::stride, ::stride]
            yy, xx = np.mgrid[0:H:stride, 0:W:stride]
            mask = (d > 0.15) & (d < 4.0)
            dh = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
            dw = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
            bad = (dh > 0.05) | (dw > 0.05) | (np.roll(dh, -1, 0) > 0.05) | (np.roll(dw, -1, 1) > 0.05)
            mask = mask & ~bad
            if mask.any():
                z = d[mask]
                X = (xx[mask].astype(np.float32) - cx) * z / fx
                Y = (yy[mask].astype(np.float32) - cy) * z / fy
                pc = np.stack([X, Y, z], axis=1).astype(np.float64)
                pw = pc @ T_c2w[:3, :3].T + T_c2w[:3, 3]
                acc_pts.append(pw)
                acc_cols.append(color[::stride, ::stride][mask].astype(np.float64) / 255.0)
                win_pts.append(pw)
                win_cols.append(color[::stride, ::stride][mask].astype(np.float64) / 255.0)
                if len(win_pts) > int(args.window):
                    win_pts.pop(0)
                    win_cols.pop(0)
                cur_pts_world = pw
            if save_dir is not None:
                try:
                    import cv2 as _cv2
                    _cv2.imencode(".jpg", _cv2.cvtColor(color, _cv2.COLOR_RGB2BGR),
                                  [_cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
                        str(save_dir / "color" / f"{n:05d}.jpg"))
                    _cv2.imencode(".png", np.asarray(pkt["depth"]).astype(np.uint16))[1].tofile(
                        str(save_dir / "depth" / f"{n:05d}.png"))
                    traj_out.append({"index": n, "T_wc": T_c2w.tolist()})
                except Exception:
                    pass
            n += 1
            # 累积合并（体素去重）
            if n % args.merge_every == 0 and acc_pts:
                if win_pts:
                    pts = np.vstack(win_pts)
                    cols = np.vstack(win_cols)
                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts)
                    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
                    pcd = pcd.voxel_down_sample(args.voxel)
                    try:
                        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=12))
                        pcd.orient_normals_towards_camera_location(np.zeros(3))
                    except Exception:
                        pass
                    map_pcd = pcd
                    map_quats_np = None
                acc_pts, acc_cols = [], []
            # ---- 在线增量细化（RTG-SLAM 式滑窗局部优化：只优化当前可见子集的颜色/透明度）----
            if (args.online_opt and map_pcd is not None and cur_pts_world is not None
                    and n % max(2, int(opt_every_dyn)) == 0 and len(map_pcd.points) > 1000):
                try:
                    import torch.nn.functional as _F
                    mpts_ = np.asarray(map_pcd.points, dtype=np.float32)
                    mcols_ = np.asarray(map_pcd.colors, dtype=np.float32)
                    lo = cur_pts_world.min(axis=0) - 0.6
                    hi = cur_pts_world.max(axis=0) + 0.6
                    sel = np.all((mpts_ >= lo) & (mpts_ <= hi), axis=1)
                    # 视锥剔除：只保留当前相机可见的候选（投影在画面内 & 前方）
                    T_cw_f = T_w2c
                    pm = mpts_[sel].astype(np.float64) @ T_cw_f[:3, :3].T + T_cw_f[:3, 3]
                    uu = pm[:, 0] * fx / np.maximum(pm[:, 2], 1e-6) + cx
                    vv = pm[:, 1] * fy / np.maximum(pm[:, 2], 1e-6) + cy
                    vis = (pm[:, 2] > 0.2) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                    if vis.sum() > 200:
                        sel_idx = np.nonzero(sel)[0][vis]
                        sel[:] = False
                        sel[sel_idx] = True
                    if int(sel.sum()) > 20000:
                        idx_sel = np.nonzero(sel)[0][:20000]
                        sel[:] = False
                        sel[idx_sel] = True
                    if int(sel.sum()) > 500:
                        sub_m = torch.from_numpy(mpts_[sel]).to(dev)
                        nsub = len(sub_m)
                        sub_c = torch.tensor(mcols_[sel], device=dev)
                        sub_c.requires_grad_(True)
                        sub_o = torch.full((nsub,), 2.0, device=dev, requires_grad=True)
                        sub_s = torch.full((nsub, 3), float(args.voxel) * 1.5, device=dev)
                        sub_q = torch.tensor(np.tile(np.array([1.0, 0, 0, 0], np.float32), (nsub, 1)),
                                             device=dev)
                        opt_res = 3
                        Ks2 = torch.tensor([[fx / opt_res, 0, cx / opt_res],
                                            [0, fy / opt_res, cy / opt_res],
                                            [0, 0, 1]], device=dev, dtype=torch.float32)[None]
                        tgt2 = cv2.resize(color, (W // opt_res, H // opt_res),
                                          interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                        tgt2_t = torch.from_numpy(tgt2).to(dev)  # (H2,W2,3)
                        vm2 = torch.tensor(T_w2c.astype(np.float32), device=dev)[None]
                        C0_ = 0.28209479177387814
                        dep2 = cv2.resize(depth, (W // opt_res, H // opt_res),
                                          interpolation=cv2.INTER_NEAREST)
                        dep2_t = torch.from_numpy(dep2.astype(np.float32)).to(dev)
                        op = torch.optim.Adam([sub_c, sub_o], lr=0.05)
                        for _ in range(int(args.opt_steps)):
                            sh_ = ((sub_c - 0.5) / C0_)[:, None, :]
                            rgb_, alpha_, _ = rasterization(
                                sub_m, sub_q, sub_s, torch.sigmoid(sub_o), sh_, vm2, Ks2,
                                W // opt_res, H // opt_res, sh_degree=0,
                                near_plane=0.1, far_plane=6.0, render_mode="RGB+ED")
                            rgb_ = rgb_[0]
                            loss_ = _F.l1_loss(rgb_[..., :3], tgt2_t)
                            # 深度项（几何约束，边缘掩码）
                            dpr = rgb_[..., 3].clamp(0.0, 10.0)
                            dgt = dep2_t.clamp(0.1, 5.0)
                            ddx = torch.abs(dgt[:, 1:] - dgt[:, :-1])
                            ddy = torch.abs(dgt[1:, :] - dgt[:-1, :])
                            edge = torch.zeros_like(dgt, dtype=torch.bool)
                            edge[:, 1:] |= ddx > 0.05
                            edge[1:, :] |= ddy > 0.05
                            vld = (dgt > 0.1) & (~edge)
                            if vld.any() and dpr.sum() > 0:
                                dd = torch.clamp(torch.abs(dpr[vld] - dgt[vld]), max=0.2)
                                loss_ = loss_ + 0.1 * dd.mean()
                            op.zero_grad()
                            loss_.backward()
                            op.step()
                        with torch.no_grad():
                            mcols_[sel] = sub_c.detach().cpu().numpy().clip(0, 1)
                        map_pcd.colors = o3d.utility.Vector3dVector(np.clip(mcols_, 0, 1))
                        try:
                            opt_quality.append(float(loss_.item()))
                            if len(opt_quality) > 20:
                                opt_quality.pop(0)
                            # 自适应：最近误差变化很小（饱和）则降低优化频率
                            if len(opt_quality) >= 8:
                                recent = np.array(opt_quality[-8:])
                                if np.abs(np.diff(recent)).mean() < 0.002:
                                    opt_every_dyn = min(120, int(opt_every_dyn * 1.5))
                                else:
                                    opt_every_dyn = max(8, int(opt_every_dyn * 0.9))
                        except Exception:
                            pass
                except Exception:
                    pass
            # 渲染累积地图（当前相机视角）
            if map_pcd is not None and len(map_pcd.points) > 500 and n % render_every == 0:
                mpts = np.asarray(map_pcd.points, dtype=np.float32)
                mcols = np.asarray(map_pcd.colors, dtype=np.float32)
                m_means = torch.from_numpy(mpts).to(dev)
                cam = mpts.astype(np.float64) @ T_w2c[:3, :3].T + T_w2c[:3, 3]
                zc = np.clip(cam[:, 2], 0.2, 6.0)
                s_attr = (args.voxel * 1.6 * np.clip(zc / 1.5, 0.75, 2.2)).astype(np.float32)
                # 扁高斯：表面法线（缓存）+ 切向大、法向薄
                if map_quats_np is None or len(map_quats_np) != len(mpts):
                    try:
                        nn = np.asarray(map_pcd.normals, dtype=np.float64)
                        if nn.shape != mpts.shape or not np.isfinite(nn).all():
                            nn = np.tile(np.array([0.0, 0.0, 1.0]), (len(mpts), 1))
                    except Exception:
                        nn = np.tile(np.array([0.0, 0.0, 1.0]), (len(mpts), 1))
                    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-8)
                    z_axis = np.array([0.0, 0.0, 1.0])
                    axis = np.cross(np.broadcast_to(z_axis, nn.shape), nn)
                    snorm = np.linalg.norm(axis, axis=1)
                    ang = np.arctan2(snorm, nn[:, 2])
                    half = ang / 2
                    axis_n = axis / np.maximum(snorm[:, None], 1e-8)
                    q = np.concatenate([np.cos(half)[:, None],
                                        axis_n * np.sin(half)[:, None]], axis=1).astype(np.float32)
                    deg = snorm < 1e-8
                    if deg.any():
                        q[deg & (nn[:, 2] > 0)] = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
                        q[deg & (nn[:, 2] <= 0)] = np.array([0.0, 1.0, 0.0, 0.0], np.float32)
                    map_quats_np = q
                m_scales = np.stack([s_attr, s_attr, s_attr * 0.08], axis=1).astype(np.float32)
                m_scales = torch.from_numpy(m_scales).to(dev)
                m_quats = torch.from_numpy(map_quats_np).to(dev)
                m_opac = torch.full((len(mpts),), 0.95, device=dev)
                C0 = 0.28209479177387814
                m_sh = torch.from_numpy(((mcols - 0.5) / C0)[:, None, :]).to(dev)
                vm = torch.tensor(T_w2c.astype(np.float32), device=dev)[None]
                with torch.no_grad():
                    rgb, alpha, _ = rasterization(m_means, m_quats, m_scales, m_opac, m_sh,
                                                  vm, Ks, RW, RH, sh_degree=0,
                                                  near_plane=0.1, far_plane=6.0)
                a = alpha[0].clamp(0, 1).cpu().numpy()
                if a.ndim == 2:
                    a = a[..., None]
                ren = (rgb[0].clamp(0, 1).cpu().numpy()[..., :3] * a
                       + (1 - a) * np.array([0.10, 0.10, 0.12]))
                ren_bgr = cv2.cvtColor((ren * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                if (RW, RH) != (W, H):
                    ren_bgr = cv2.resize(ren_bgr, (W, H), interpolation=cv2.INTER_LINEAR)
                # 多帧颜色平滑（观感稳定）
                ren_bgr = cv2.GaussianBlur(ren_bgr, (3, 3), 0.6)
                orig_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
                now = time.perf_counter()
                fps = n / max(now - t0, 1e-9)
                if not args.no_window and n % 3 == 0:
                    canvas = np.hstack([orig_bgr, ren_bgr])
                    canvas = cv2.resize(canvas, (960, 300), interpolation=cv2.INTER_AREA)
                    cv2.putText(canvas, f"frames={n} fps={fps:.1f} map_pts={len(mpts)}",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow(win, canvas)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        break
                if now - last >= 2.0:
                    last = now
                    print(f"  {fps:.1f} fps | map_pts={len(mpts)}", flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[live] 异常: {exc!r}", flush=True)
        traceback.print_exc()
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            sc.close()
        except Exception:
            pass
        if save_dir is not None and traj_out:
            import json as _json
            _json.dump(traj_out, (save_dir / "traj.json").open("w", encoding="utf-8"))
            frames = [{"index": t["index"], "frame_id": t["index"]} for t in traj_out]
            _json.dump(frames, (save_dir / "frames.json").open("w", encoding="utf-8"))
            print(f"[live] 扫描已保存：{save_dir}（{len(traj_out)} 帧）", flush=True)
        print(f"[live] 结束：{n} 帧", flush=True)
        sys.stdout.flush()
        import os
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
