"""数据闭环（特斯拉式影子模式）：录制扫描包（深度+彩色+位姿）-> 回放调参。

用法:
  python rt3d_record.py --record --seconds 15     # 相机录制 -> output/rec_<ts>/
  python rt3d_record.py --replay output/rec_xxx   # 回放 -> 引擎处理 -> 统计 fps
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "RealTime3D"),
           str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def record(seconds: float):
    import cv2
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[rec] 相机初始化失败", flush=True)
        return 1
    cal = sc.get_calibration()
    out = ROOT / "tree" / "RealTime3D" / "output" / ("rec_" + time.strftime("%Y%m%d_%H%M%S"))
    (out / "depth").mkdir(parents=True)
    (out / "color").mkdir(parents=True)
    meta = dict(fx=cal["fx"], fy=cal["fy"], cx=cal["cx"], cy=cal["cy"], width=640, height=400)
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    frames = []
    t0 = time.perf_counter()
    n = 0
    print(f"[rec] 录制 {seconds}s -> {out}", flush=True)
    try:
        while time.perf_counter() - t0 < seconds:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = np.asarray(pkt["depth"], dtype=np.uint16)
            color = np.asarray(pkt.get("color_rgb"))
            idx = int(pkt["frame_id"])
            # 用 PIL 保存（避免 cv2.imencode + SDK 组合的堆损坏问题）
            from PIL import Image
            Image.fromarray(depth).save(str(out / "depth" / f"{n:05d}.png"))
            Image.fromarray(np.ascontiguousarray(color)).save(str(out / "color" / f"{n:05d}.jpg"), quality=92)
            frames.append(dict(i=n, ts=float(pkt["timestamp"]) / 1e6, frame_id=idx))
            n += 1
            if n % 60 == 0:
                print(f"  {n} 帧", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sc.close()
        except Exception:
            pass
    (out / "frames.json").write_text(json.dumps(frames), encoding="utf-8")
    print(f"[rec] 完成: {n} 帧 -> {out}", flush=True)
    return 0


def replay(rec_dir: str):
    import cv2
    import torch
    from rt3d_engine import RT3DEngine
    pack = Path(rec_dir)
    meta = json.loads((pack / "meta.json").read_text(encoding="utf-8"))
    frames = json.loads((pack / "frames.json").read_text(encoding="utf-8"))
    dep_files = sorted((pack / "depth").glob("*.png"))
    K = [meta["fx"], meta["fy"], meta["cx"], meta["cy"]]
    eng = RT3DEngine()
    T_c2w = np.eye(4)
    times = []
    t_start = time.perf_counter()
    for i, f in enumerate(frames[: len(dep_files)]):
        t0 = time.perf_counter()
        d = cv2.imdecode(np.fromfile(str(dep_files[i]), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        eng.depth_to_gpu(d)
        T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
        eng.integrate(T_w2c, K)
        if (i + 1) % 20 == 0:
            eng.extract_incremental(max_blocks=400)
        times.append((time.perf_counter() - t0) * 1000)
    total = time.perf_counter() - t_start
    print(f"[replay] {len(times)} 帧, {len(times)/total:.1f} fps", flush=True)
    print(f"[replay] 每帧 p50={np.median(times):.2f}ms p90={np.percentile(times,90):.2f}ms", flush=True)
    print(f"[replay] 引擎统计: {json.dumps(eng.stats())}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--replay", default=None)
    ap.add_argument("--seconds", type=float, default=15.0)
    args = ap.parse_args()
    if args.record:
        return record(args.seconds)
    if args.replay:
        return replay(args.replay)
    print("用法: --record --seconds 15 | --replay <rec_dir>", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
