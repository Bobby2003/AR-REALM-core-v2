# -*- coding: utf-8 -*-
"""一键出里程报告 —— 找到最新的 odo_*.csv，调 analyze_odo_log.py 出摘要 + 六联图，并打开图。

单独成脚本的理由：采集进程在 stop_pipeline 阶段可能被 Open3D CUDA 直接带崩
（0xC0000409），无法在采集脚本尾部继续执行分析，所以分析必须是独立进程。

用法：
    python Pointcloud2mesh\\tools\\odo_report.py
    python Pointcloud2mesh\\tools\\odo_report.py --max-age 600 --open
    python Pointcloud2mesh\\tools\\odo_report.py --csv <某个 odo_*.csv 绝对路径> --open
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
LOG_DIR = TOOLS_DIR.parent / "log"
ANALYZE_PY = TOOLS_DIR / "analyze_odo_log.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from capture_odo import count_lines, find_latest_odo  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="分析最新 odo_*.csv 并出摘要与诊断图")
    ap.add_argument("--csv", default=None, help="指定 CSV；缺省取 log 目录最新一份")
    ap.add_argument("--max-age", type=float, default=None, help="缺省时只认 N 秒内修改过的 CSV")
    ap.add_argument("--out", default=None, help="报告输出目录，默认 <log>\\odo_report")
    ap.add_argument("--open", action="store_true", help="分析完自动打开诊断图")
    args = ap.parse_args()

    if not ANALYZE_PY.is_file():
        print(f"[REPORT] 缺少分析脚本: {ANALYZE_PY}")
        return 3

    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.is_absolute():
            csv_path = (Path.cwd() / csv_path).resolve()
    else:
        since = None if args.max_age is None else time.time() - args.max_age
        csv_path = find_latest_odo(since)

    if not csv_path or not Path(csv_path).is_file():
        print("[REPORT] 未找到 odo_*.csv。先跑一次采集，或去掉 --max-age 再试。")
        print(f"[REPORT] 查找目录: {LOG_DIR}")
        return 2

    out_dir = Path(args.out) if args.out else (LOG_DIR / "odo_report")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{Path(csv_path).stem}_report.png"

    print("=" * 60)
    print("AR-REALM-core-v2  里程报告")
    print(f"  CSV      : {csv_path}")
    print(f"  数据行数 : {max(0, count_lines(csv_path) - 1)}")
    print(f"  输出目录 : {out_dir}")
    print("=" * 60)
    sys.stdout.flush()

    rc = subprocess.call([sys.executable, str(ANALYZE_PY), str(csv_path), "--out", str(out_dir)])

    print("=" * 60)
    if png.is_file():
        print(f"[REPORT] 诊断图: {png}")
        if args.open:
            try:
                os.startfile(str(png))       # noqa: S606  (Windows 专用)
            except Exception as exc:         # noqa: BLE001
                print(f"[REPORT] 打开图失败: {exc}")
    else:
        print(f"[REPORT] 未生成诊断图: {png}")
    txt = out_dir / f"{Path(csv_path).stem}_summary.txt"
    if txt.is_file():
        print(f"[REPORT] 摘要文件: {txt}")
    print(f"[REPORT] 分析退出码: {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
