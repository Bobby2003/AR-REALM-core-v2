"""RealtimePointcloud 入口：点云实时处理（第一步，只做点云；处理链参考 ALL/PCAC）。

可视化 / 非可视化两套接口：

  非可视化（headless，无窗口，适合脚本/服务器/批量验证）：
    python tree\\RealtimePointcloud\\main.py --mode headless --source dataset ^
        --dataset temp\\research_data\\dataset_20261116_195550 ^
        --max-frames 100 --out temp\\research_data\\rp_out --save-last

  可视化（Open3D 窗口实时显示点云）：
    python tree\\RealtimePointcloud\\main.py --mode vis --source camera --seconds 60

参数：
  --edge-filter / --no-edge-filter    去飞点（相邻深度差 > 阈值），默认开
  --min-depth / --max-depth           深度范围 mm（默认 170 / 6000）
  --max-hole-px                       小洞填充的最大面积（像素，默认 100）
  --gf-radius / --gf-eps              引导滤波窗口/正则（默认 4 / 50）
  --ema-alpha                         EMA 时间平滑系数（默认 0.5；1=不平滑）
  --voxel-size                        体素降采样（0=不降采样）
  --normals                           估计法线
  --realtime                          数据集按真实时间戳节奏播放（默认全速）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pointcloud import CameraSource, DatasetSource, PointcloudProcessor  # noqa: E402


def build_source(args):
    if args.source == "camera":
        return CameraSource(width=args.camera_width, height=args.camera_height, align=args.align)
    if not args.dataset:
        raise SystemExit("--source dataset 需要 --dataset <数据集目录>")
    return DatasetSource(args.dataset, realtime=args.realtime)


def build_processor(args, source, on_points=None, on_status=None):
    return PointcloudProcessor(
        source,
        on_points=on_points,
        on_status=on_status,
        min_depth_mm=args.min_depth,
        max_depth_mm=args.max_depth,
        edge_filter=args.edge_filter,
        edge_threshold_mm=args.edge_threshold_mm,
        erode_px=args.erode_px,
        max_hole_px=args.max_hole_px,
        gf_radius=args.gf_radius,
        gf_eps=args.gf_eps,
        ema_alpha=args.ema_alpha,
        ema_hold_frames=(0 if args.pcac_original else args.ema_hold_frames),
        use_kalman=args.kf,
        kf_q_pos=args.kf_q_pos,
        kf_q_vel=args.kf_q_vel,
        kf_r=args.kf_r,
        template_path=args.template_path,
        dynamic_template=args.dynamic_template,
        lowpass_sigma=args.lowpass_sigma,
        use_median_residual=(False if (args.template_path is not None and args.template_fast)
                             else (not args.pcac_original)),
        refly_after_fill=(False if (args.template_path is not None and args.template_fast)
                          else (not args.pcac_original)),
        voxel_size=args.voxel_size,
        estimate_normals=args.normals,
        process_scale=args.process_scale,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="RealtimePointcloud: 点云实时处理（只做点云）")
    ap.add_argument("--mode", choices=["vis", "headless"], default="headless")
    ap.add_argument("--source", choices=["camera", "dataset"], default="camera")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--align", default="hw")
    ap.add_argument("--camera-width", type=int, default=640)
    ap.add_argument("--camera-height", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "rp_out"))
    ap.add_argument("--save-last", action="store_true", help="headless 结束时保存最后一帧点云")
    ap.add_argument("--save-every", type=int, default=0, help="每 N 帧保存一帧点云（0=不保存）")
    ap.add_argument("--realtime", action="store_true", help="数据集按真实时间戳节奏播放")
    ap.add_argument("--min-depth", type=int, default=170)
    ap.add_argument("--max-depth", type=int, default=20000)
    ap.add_argument("--edge-filter", dest="edge_filter", action="store_true", default=True)
    ap.add_argument("--no-edge-filter", dest="edge_filter", action="store_false")
    ap.add_argument("--edge-threshold-mm", type=float, default=100.0)
    ap.add_argument("--erode-px", type=int, default=1)
    ap.add_argument("--max-hole-px", type=int, default=200, help="小洞填充最大面积 px（默认 200，白墙边缘更宽容）")
    ap.add_argument("--gf-radius", type=int, default=4)
    ap.add_argument("--gf-eps", type=float, default=50.0)
    ap.add_argument("--no-kf", dest="kf", action="store_false", default=True,
                    help="关闭贝叶斯滤波，回退 EMA")
    ap.add_argument("--kf-q-pos", type=float, default=0.05, help="卡尔曼位置过程噪声方差")
    ap.add_argument("--kf-q-vel", type=float, default=0.001, help="卡尔曼速度过程噪声方差")
    ap.add_argument("--kf-r", type=float, default=2.25, help="卡尔曼观测噪声方差 (mm^2)")
    ap.add_argument("--template-path", default=None,
                    help="空间驻波模板 npy 路径（相机模式默认自动找 wave_template_640x400.npy）")
    ap.add_argument("--no-template", action="store_true", help="关闭空间驻波模板校正")
    ap.add_argument("--template-fast", dest="template_fast", action="store_true", default=True,
                    help="模板模式下停掉 KF/中值残差/填洞复检（更快）")
    ap.add_argument("--no-template-fast", dest="template_fast", action="store_false")
    ap.add_argument("--no-dynamic-template", dest="dynamic_template", action="store_false",
                    default=True, help="关闭动态模板（静止滚动更新）")
    ap.add_argument("--lowpass-sigma", type=float, default=10.0,
                    help="每帧空间低通偏移的 sigma（px，0=关闭；模板模式下默认开）")
    ap.add_argument("--ema-alpha", type=float, default=0.5)
    ap.add_argument("--ema-hold-frames", type=int, default=5,
                    help="边缘抗闪烁：无效像素保留 EMA 的最大连续帧数")
    ap.add_argument("--pcac-original", action="store_true",
                    help="回归 PCAC 原版：erode_px=2 / max_hole_px=100 / 无中值残差 / 无填洞复检 / EMA 立即清零")
    ap.add_argument("--voxel-size", type=float, default=0.0)
    ap.add_argument("--normals", action="store_true")
    ap.add_argument("--process-scale", type=float, default=None,
                    help="PCAC 链处理分辨率缩放（None=相机 1.0 / 数据集 0.5）")
    args = ap.parse_args()
    if args.pcac_original:
        args.erode_px = 2
        args.max_hole_px = 100
    if args.process_scale is None:
        # 相机原生 640x400 全分辨率处理；数据集 1280x800 下采样到 640x400
        args.process_scale = 1.0 if args.source == "camera" else 0.5
    # 空间驻波模板：相机模式默认启用（自动找同目录 npy）；数据集模式默认不用
    if args.source == "camera" and not args.no_template and args.template_path is None:
        args.template_path = "auto"
    # 模板模式：停掉之前那些压波动算法（KF/中值残差/填洞复检），让处理链更快
    if args.template_path is not None and args.template_fast:
        args.kf = False
        print("[main] template-fast: KF / median-residual / refly disabled", flush=True)
    if args.seconds is None and args.max_frames is None:
        args.seconds = 30.0 if args.mode == "vis" else None
        if args.mode == "headless" and args.seconds is None:
            raise SystemExit("headless 模式请给 --seconds 或 --max-frames")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- 非可视化 ----------------
    if args.mode == "headless":
        import open3d as o3d

        source = build_source(args)
        saved = []

        def on_points(pcd, frame):
            if pcd is None:
                return
            if args.save_every > 0 and (frame.frame_id % args.save_every == 0):
                p = out / f"pcd_{frame.frame_id:06d}.ply"
                try:
                    if o3d.io.write_point_cloud(str(p), pcd):
                        saved.append(str(p))
                except Exception:
                    pass

        proc = build_processor(args, source, on_points=on_points)
        stats = proc.run(seconds=args.seconds, max_frames=args.max_frames)
        if args.save_last:
            proc.save_last(out / "pcd_last.ply")
        stats["out_dir"] = str(out)
        (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        proc.close()
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        print(f"output: {out}")
        return 0

    # ---------------- 可视化 ----------------
    from visualizer import PointcloudVisualizer

    source = build_source(args)
    vis = PointcloudVisualizer()
    state = {"fps": 0.0}

    def on_points(pcd, frame):
        if pcd is not None:
            vis.update(pcd, frame_no=frame.frame_id, fps=state["fps"])

    def on_status(s):
        if "fps" in s and not s.get("done"):
            state["fps"] = float(s["fps"])

    proc = build_processor(args, source, on_points=on_points, on_status=on_status)
    t0 = time.perf_counter()
    try:
        while True:
            if args.seconds is not None and time.perf_counter() - t0 >= args.seconds:
                break
            if args.max_frames is not None and proc.processed >= args.max_frames:
                break
            if not proc.step():
                break
            if proc.processed % 10 == 0:
                n_pts = len(proc.last_pcd.points) if proc.last_pcd is not None else 0
                print(
                    f"[vis] frame={proc.processed} pts={n_pts} fps={state['fps']:.1f} "
                    f"depth={proc.depth_ms:.1f}ms",
                    flush=True,
                )
            if not vis.poll():
                break
    finally:
        vis.close()
        proc.close()
    stats = {
        "processed_frames": proc.processed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "out_dir": str(out),
        "mode": "vis",
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())









