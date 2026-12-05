"""实时单帧高斯泼溅：相机每帧 -> 深度点云 -> 高斯 -> gsplat 渲染 -> 实时显示。

不需要多帧、不需要位姿、不需要训练：
  每帧深度图 -> 相机系点云 -> 每个点一个 3D 高斯（scale 按深度像素投影）
  -> gsplat 光栅化渲染当前视角（或微移视角）-> OpenCV 实时显示（原图 | 渲染）。

用途：验证"单帧 -> 高斯 -> 实时沉浸显示"的可行性与观感。
"""
from __future__ import annotations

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
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0, help="运行秒数（0=直到 ESC）")
    ap.add_argument("--no-window", action="store_true", help="不显示窗口（测 fps）")
    args, _ = ap.parse_known_args()
    import cv2
    import torch
    from gsplat import rasterization
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[splat] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    dev = "cuda"
    Ks = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], device=dev, dtype=torch.float32)[None]
    # 相机系=世界系（viewmat 单位阵）
    eye = torch.eye(4, device=dev, dtype=torch.float32)[None]
    win = "Oasis Live Splat (color | gaussian render)  [ESC to quit]"
    print("[splat] 实时单帧高斯渲染启动（ESC 退出）", flush=True)

    t0 = time.perf_counter()
    n = 0
    last = t0
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = np.asarray(pkt["depth"], dtype=np.float32) / 1000.0  # 米
            color = np.asarray(pkt.get("color_rgb"))
            if color is None:
                color = np.zeros((H, W, 3), dtype=np.uint8)
            # 点云（相机系，stride 3）
            stride = 3
            d = depth[::stride, ::stride]
            yy, xx = np.mgrid[0:H:stride, 0:W:stride]
            mask = (d > 0.15) & (d < 4.0)
            if not mask.any():
                continue
            # 深度边缘过滤
            dh = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
            dw = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
            bad = (dh > 0.05) | (dw > 0.05) | (np.roll(dh, -1, 0) > 0.05) | (np.roll(dw, -1, 1) > 0.05)
            mask = mask & ~bad
            if not mask.any():
                continue
            z = d[mask]
            px = (xx[mask].astype(np.float32) - cx) * z / fx
            py = (yy[mask].astype(np.float32) - cy) * z / fy
            pts = np.stack([px, py, z], axis=1).astype(np.float32)
            cols = color[::stride, ::stride][mask].astype(np.float32) / 255.0
            # 高斯：scale 按深度（1.5 像素大小）、各向同性、opacity 0.9
            s = (z * 1.6 / fx).astype(np.float32)
            scales = np.stack([s, s, s], axis=1)
            quats = np.tile(np.array([1.0, 0, 0, 0], np.float32), (len(pts), 1))
            opac = np.full(len(pts), 0.9, np.float32)
            C0 = 0.28209479177387814
            sh = ((cols - 0.5) / C0).astype(np.float32)[:, None, :]

            means_t = torch.from_numpy(pts).to(dev)
            quats_t = torch.from_numpy(quats).to(dev)
            scales_t = torch.from_numpy(scales).to(dev)
            opac_t = torch.from_numpy(opac).to(dev)
            sh_t = torch.from_numpy(sh).to(dev)
            with torch.no_grad():
                rgb, alpha, _ = rasterization(means_t, quats_t, scales_t, opac_t, sh_t,
                                              eye, Ks, W, H, sh_degree=0,
                                              near_plane=0.1, far_plane=5.0)
            a = alpha[0].clamp(0, 1).cpu().numpy()
            if a.ndim == 2:
                a = a[..., None]
            ren = (rgb[0].clamp(0, 1).cpu().numpy()[..., :3] * a + (1 - a) * np.array([0.1, 0.1, 0.12])).clip(0, 1)
            ren_bgr = cv2.cvtColor((ren * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            orig_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            n += 1
            now = time.perf_counter()
            fps = n / max(now - t0, 1e-9)
            if not args.no_window:
                canvas = np.hstack([orig_bgr, ren_bgr])
                cv2.putText(canvas, f"frames={n} fps={fps:.1f} pts={len(pts)}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow(win, canvas)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
            if now - last >= 2.0:
                last = now
                print(f"  {fps:.1f} fps | pts={len(pts)} | gaussians={len(pts)}", flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[splat] 运行异常: {exc!r}", flush=True)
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
        print(f"[splat] 结束：{n} 帧", flush=True)
        sys.stdout.flush()
        import os
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
