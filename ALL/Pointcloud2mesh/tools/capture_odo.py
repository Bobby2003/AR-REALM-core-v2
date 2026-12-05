# -*- coding: utf-8 -*-
"""定长采集 VO/IMU 融合里程（odo_*.csv）—— 只采里程，不看渲染、不拼面片。

刻意关掉渲染（CENTER_RENDER=0）：本脚本的唯一目标是把每帧的 VO / IMU / 门控
判定落盘成 CSV，供 analyze_odo_log.py 离线出摘要与六联图。

用法：
    python Pointcloud2mesh\\tools\\capture_odo.py --seconds 60
        采集 60 秒，结束打印本次 CSV 绝对路径

    python Pointcloud2mesh\\tools\\capture_odo.py --print-latest [--max-age 600]
        只打印最新 odo_*.csv 的绝对路径（不启动管线）；--max-age 限定 N 秒内修改过，
        找不到时返回码 2、无输出

说明：
    1) 采集结束调用 stop_pipeline 时 Open3D CUDA 可能抛
       driver shutting down / 0xC0000409，进程退出码非 0 属已知现象，
       CSV 在逐帧 write 时已落盘，不受影响；
    2) 因此分析不要写在本脚本尾部，改由外部（bat）在进程退出后独立执行。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

DEFAULT_SECONDS = 60.0

TOOLS_DIR = Path(__file__).resolve().parent
ALL_DIR = TOOLS_DIR.parents[1]                 # tools -> Pointcloud2mesh -> ALL
LOG_DIR = ALL_DIR / "Pointcloud2mesh" / "log"


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def find_latest_odo(since_ts: float | None = None) -> Path | None:
    """返回 log 目录下最新的 odo_*.csv；since_ts 给定时只认 mtime >= 该时刻。"""
    if not LOG_DIR.is_dir():
        return None
    best: tuple[float, Path] | None = None
    for p in LOG_DIR.glob("odo_*.csv"):
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if since_ts is not None and mt < since_ts:
            continue
        if best is None or mt > best[0]:
            best = (mt, p)
    return None if best is None else best[1]


def count_lines(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return -1


def _banner(text: str) -> None:
    print("=" * 60, flush=True)
    print(text, flush=True)
    print("=" * 60, flush=True)


# --------------------------------------------------------------------------- #
# 采集
# --------------------------------------------------------------------------- #
def setup_env(tag: str) -> None:
    os.chdir(ALL_DIR)
    if str(ALL_DIR) not in sys.path:
        sys.path.insert(0, str(ALL_DIR))
    # 只采里程：外部已设的后端变量保留，渲染强制关闭
    os.environ.setdefault("CENTER_CAMERA_BACKEND", "gemini336l")
    os.environ.setdefault("CENTER_TRACKING_BACKEND", "cpu_rgbd")
    os.environ["CENTER_RENDER"] = "0"
    os.environ["CENTER_ODO_LOG"] = "1"
    os.environ.pop("CENTER_ODO_LOG_PATH", None)     # 走默认目录 + 时间戳文件名
    os.environ["CENTER_ODO_LOG_TAG"] = tag
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ["PYTHONIOENCODING"] = "utf-8"


def capture(seconds: float, tag: str) -> int:
    setup_env(tag)

    _banner(
        "AR-REALM-core-v2  里程采集\n"
        f"  工作目录 : {ALL_DIR}\n"
        f"  目标时长 : {seconds:.0f} s\n"
        f"  渲染     : 关闭（CENTER_RENDER=0）\n"
        f"  里程日志 : {LOG_DIR}"
    )

    t_start = time.time()
    started = False
    rc = 0
    try:
        try:
            import Center_pipeline as center
        except Exception as exc:                     # noqa: BLE001
            print(f"[ODO] 导入 Center_pipeline 失败: {type(exc).__name__}: {exc}", flush=True)
            return 3

        status = center.start_pipeline()
        started = bool(status.get("running"))
        print(f"[ODO] start_pipeline -> running={started} err={status.get('last_error')}", flush=True)
        if not started:
            print(f"[ODO] 启动失败，原始返回: {status}", flush=True)
            return 4
        print(f"[ODO] output_dirs: {status.get('output_dirs')}", flush=True)
        print("[ODO] 采集中：请手持相机缓慢平移 1~2 米，并转动约 90°；Ctrl+C 可提前结束", flush=True)
        print("-" * 60, flush=True)

        next_tip = 0.0
        while True:
            elapsed = time.time() - t_start
            if elapsed >= seconds:
                break
            time.sleep(min(1.0, max(0.05, seconds - elapsed)))
            snap = center.get_pipeline_status() or {}
            worker = snap.get("worker") or {}
            if not snap.get("running", True):
                print(f"[ODO] 管线已自行停止 @ {elapsed:.1f}s", flush=True)
                break
            if elapsed - next_tip >= 2.0:
                next_tip = elapsed
                csv_now = find_latest_odo(t_start)
                n = count_lines(csv_now) - 1 if csv_now else -1
                print(
                    f"[ODO] {elapsed:5.1f}s / {seconds:.0f}s  帧={n}  "
                    f"err={worker.get('last_error')}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n[ODO] 收到 Ctrl+C，提前结束", flush=True)
    finally:
        if started:
            try:
                stopped = center.stop_pipeline()
                print(f"[ODO] stop_pipeline -> err={stopped.get('last_error')}", flush=True)
            except Exception as exc:                 # noqa: BLE001
                print(f"[ODO] stop_pipeline 异常（CSV 已落盘，可忽略）: {type(exc).__name__}: {exc}",
                      flush=True)

        csv_path = find_latest_odo(t_start)
        if csv_path is None:
            print("[ODO] 未找到本次新生成的 odo_*.csv", flush=True)
            rc = 2
        else:
            print("[ODO] 本次里程 CSV:", flush=True)
            print(str(csv_path), flush=True)
            print(f"[ODO] 行数={count_lines(csv_path)}", flush=True)
    return rc


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="采集 VO/IMU 融合里程 CSV（关闭渲染）")
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="采集时长（秒），默认 60")
    ap.add_argument("--tag", default="cap", help="文件名标签，影响 odo_<时间戳>_<tag>.csv")
    ap.add_argument("--print-latest", action="store_true", help="只打印最新 CSV 绝对路径后退出")
    ap.add_argument("--max-age", type=float, default=None, help="配合 --print-latest，限定 N 秒内修改过")
    args = ap.parse_args()

    if args.print_latest:
        since = None if args.max_age is None else time.time() - args.max_age
        p = find_latest_odo(since)
        if p is None:
            return 2
        print(str(p))
        return 0

    return capture(max(1.0, float(args.seconds)), str(args.tag or "cap"))


if __name__ == "__main__":
    sys.exit(main())
