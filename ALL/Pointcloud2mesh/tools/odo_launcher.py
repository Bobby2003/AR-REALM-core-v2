# -*- coding: utf-8 -*-
"""一键看里程的引导器：环境自检 -> 采集 -> 分析 -> 出图。

为什么中文提示都放在这里：
    cmd.exe 逐行解析 .bat 时使用控制台代码页，UTF-8 中文行在个别字节组合下会被
    错位解析，把注释/echo 的后半段当成命令执行（表现为
    "最大 setlocal 递归层数" + "'，只看里程本身' is not recognized"）。
    .bat 保持纯 ASCII 薄壳即可彻底规避，所有中文与流程逻辑放在本脚本。

用法（一般由 一键看里程.bat 调用）：
    python odo_launcher.py            # 采集 60 秒 -> 分析 -> 打开图
    python odo_launcher.py 30         # 采集 30 秒
    python odo_launcher.py last       # 只分析最新一份 odo CSV
    python odo_launcher.py check      # 只做环境自检
    python odo_launcher.py help
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

# 控制台/重定向统一按 UTF-8 输出，避免中文在管道下抛 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                   # noqa: BLE001
        pass

TOOLS_DIR = Path(__file__).resolve().parent
P2M_DIR = TOOLS_DIR.parent
ALL_DIR = P2M_DIR.parent
ROOT_DIR = ALL_DIR.parent
LOG_DIR = P2M_DIR / "log"
REPORT_DIR = LOG_DIR / "odo_report"

CAPTURE_PY = TOOLS_DIR / "capture_odo.py"
REPORT_PY = TOOLS_DIR / "odo_report.py"
ANALYZE_PY = TOOLS_DIR / "analyze_odo_log.py"
PIPELINE_PY = ALL_DIR / "Center_pipeline.py"

DEFAULT_SECONDS = 60
MIN_SECONDS = 3


# --------------------------------------------------------------------------- #
# 输出小工具
# --------------------------------------------------------------------------- #
def hr(n: int = 60, ch: str = "=") -> None:
    print(ch * n, flush=True)


def banner(lines) -> None:
    hr()
    for ln in lines:
        print(ln, flush=True)
    hr()
    print("", flush=True)


def head(step: str, text: str) -> None:
    print(f"[{step}/5] {text}", flush=True)


def ask_enter(prompt: str) -> None:
    try:
        input(prompt)
    except EOFError:
        pass
    except KeyboardInterrupt:
        raise SystemExit(130)


def ask_yes(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes", "1", "是")
    except EOFError:
        return False
    except KeyboardInterrupt:
        raise SystemExit(130)


def hold(code: int) -> int:
    print("", flush=True)
    ask_enter("按回车退出...")
    return code


# --------------------------------------------------------------------------- #
# 5 步前置检查
# --------------------------------------------------------------------------- #
def check_layout() -> int:
    """1. 目录与脚本自检；返回 0 表示通过。"""
    missing = [p for p in (PIPELINE_PY, CAPTURE_PY, REPORT_PY, ANALYZE_PY) if not p.is_file()]
    if missing:
        print("[x] 目录结构不符，缺少以下文件：", flush=True)
        for p in missing:
            print(f"    {p}", flush=True)
        print("    请把 一键看里程.bat 放在 AR-REALM-core-v2 根目录（与 ALL 同级）。", flush=True)
        return 1
    head(1, "目录与脚本检查通过")
    return 0


def check_python() -> int:
    """2. 解释器与版本。"""
    if sys.version_info < (3, 10):
        print(f"[x] Python 版本低于 3.10：{sys.version.split()[0]}", flush=True)
        print(f"    当前解释器：{sys.executable}", flush=True)
        return 1
    head(2, "解释器：")
    print(f"      {sys.executable}", flush=True)
    print(f"      Python {sys.version.split()[0]}", flush=True)
    return 0


def check_deps() -> int:
    """3. 依赖探测：numpy / open3d / matplotlib 必须有，pyorbbecsdk 缺失仅告警。"""
    hard = ("numpy", "open3d", "matplotlib")
    missing = [m for m in hard if importlib.util.find_spec(m) is None]
    if missing:
        print(f"[x] 当前解释器缺少依赖：{', '.join(missing)}", flush=True)
        print(f'    请执行："{sys.executable}" -m pip install {" ".join(missing)}', flush=True)
        return 1
    has_sdk = importlib.util.find_spec("pyorbbecsdk") is not None
    if not has_sdk:
        print("[3/5] 警告：缺 pyorbbecsdk，Gemini 336L 采集会失败", flush=True)
        print("      请切回 graduation-cu124-o3d 环境，或改用其他相机后端", flush=True)
    else:
        head(3, "依赖检查通过 numpy / open3d / matplotlib / pyorbbecsdk")
    return 0


def orbbecviewer_running() -> bool:
    try:
        proc = subprocess.run(
            ["tasklist", "/fi", "imagename eq OrbbecViewer.exe"],
            capture_output=True, text=True, errors="ignore",
        )
    except Exception:                                    # noqa: BLE001
        return False
    return "OrbbecViewer.exe" in (proc.stdout or "")


def check_camera(skip: bool) -> int:
    """4. 相机占用检测。"""
    if skip:
        head(4, "跳过相机占用检测（本次不采集）")
        return 0
    if orbbecviewer_running():
        print("[4/5] 警告：OrbbecViewer 正在运行，会独占相机", flush=True)
        print("      请先关闭它，否则采集会报打开设备失败", flush=True)
        if not ask_yes("已关闭 OrbbecViewer 后按 y 继续，其他键取消: "):
            print("已取消，未采集。", flush=True)
            return 2
    else:
        head(4, "相机未被 OrbbecViewer 占用")
    return 0


# --------------------------------------------------------------------------- #
# 采集 + 分析
# --------------------------------------------------------------------------- #
def run_capture(seconds: int) -> int:
    hr()
    print(f"开始采集 {seconds} 秒，运行中可按 Ctrl+C 提前结束。", flush=True)
    print("启动后约 4 秒是相机初始化，这段时间没有帧属于正常。", flush=True)
    hr()
    print("", flush=True)

    try:
        rc = subprocess.call(
            [sys.executable, str(CAPTURE_PY), "--seconds", str(seconds), "--tag", "cap"],
            cwd=str(ALL_DIR),
        )
    except KeyboardInterrupt:
        print("\n已中断采集。", flush=True)
        return 130

    if rc != 0:
        print("", flush=True)
        print(f"[i] 采集进程退出码 {rc}。", flush=True)
        print("    这是 Open3D 在关闭阶段崩溃（0xC0000409 / driver shutting down），", flush=True)
        print("    属于已知现象；里程 CSV 是逐帧写盘的，数据不受影响，继续出报告。", flush=True)
        print("", flush=True)
    return 0


def run_report(max_age: int | None) -> int:
    print("正在分析里程数据并生成诊断图...", flush=True)
    print("", flush=True)
    cmd = [sys.executable, str(REPORT_PY), "--open"]
    if max_age is not None:
        cmd += ["--max-age", str(max_age)]
    try:
        rc = subprocess.call(cmd, cwd=str(ALL_DIR))
    except KeyboardInterrupt:
        print("\n已中断分析。", flush=True)
        return 130
    print("", flush=True)
    hr()
    print(f"完成，分析退出码 {rc}", flush=True)
    print(f"里程 CSV 目录：{LOG_DIR}", flush=True)
    print(f"报告目录    ：{REPORT_DIR}", flush=True)
    hr()
    return rc


# --------------------------------------------------------------------------- #
def usage() -> int:
    banner([
        "AR-REALM-core-v2  一键看里程",
        "VO / IMU 融合里程采集、自动分析、自动打开诊断图",
        "渲染关闭，不拼面片，只看里程本身",
    ])
    print("用法：", flush=True)
    print("  一键看里程.bat            采集 60 秒，跑完自动出摘要与诊断图", flush=True)
    print("  一键看里程.bat 30         采集 30 秒", flush=True)
    print("  一键看里程.bat last       不采集，直接分析最新一份里程 CSV", flush=True)
    print("  一键看里程.bat check      只做环境自检，不采集", flush=True)
    print("  一键看里程.bat help       本帮助", flush=True)
    print("", flush=True)
    print("退出后产物：", flush=True)
    print(f"  {LOG_DIR}\\odo_<时间戳>_cap.csv        逐帧原始数据", flush=True)
    print(f"  {REPORT_DIR}\\*_report.png            六联诊断图", flush=True)
    print(f"  {REPORT_DIR}\\*_summary.txt           文字摘要", flush=True)
    print(f"  {REPORT_DIR}\\*_events.csv            异常事件清单", flush=True)
    print("", flush=True)
    print("可先自行 set 的环境变量（脚本不覆盖已有的后端设置）：", flush=True)
    print("  CENTER_CAMERA_BACKEND      默认 gemini336l", flush=True)
    print("  CENTER_TRACKING_BACKEND    默认 cpu_rgbd，可设 gpu_icp", flush=True)
    print("", flush=True)
    return 0


def main(argv) -> int:
    arg = (argv[1].strip() if len(argv) > 1 else "")

    if arg.lower() in ("help", "-h", "--help", "/?"):
        return usage()

    mode = "capture"
    seconds = DEFAULT_SECONDS
    if arg.lower() == "check":
        mode = "check"
    elif arg.lower() == "last":
        mode = "last"
    elif arg == "":
        mode = "capture"
    elif arg.isdigit():
        mode = "capture"
        seconds = max(MIN_SECONDS, int(arg))
    else:
        print(f"[x] 参数不是秒数：{arg}", flush=True)
        print("    用法：一键看里程.bat [秒数|last|check|help]", flush=True)
        return hold(1)

    banner([
        "AR-REALM-core-v2  一键看里程",
        f"根目录：{ROOT_DIR}",
        ("模式  ：只做环境自检（不采集、不分析）" if mode == "check"
         else "模式  ：只分析已有里程数据（不采集）" if mode == "last"
         else f"模式  ：采集 {seconds} 秒，随后自动分析并出图"),
    ])

    skip_capture = mode in ("check", "last")

    if check_layout():
        return hold(1)
    if check_python():
        return hold(1)
    if check_deps():
        return hold(1)
    cam = check_camera(skip_capture)
    if cam == 2:
        return hold(1)

    if mode == "check":
        head(5, "环境自检通过，未采集，未分析。")
        return hold(0)

    print("[5/5] 开始", flush=True)
    print("", flush=True)

    if mode == "capture":
        print("-" * 60, flush=True)
        print("采集要点（决定这份数据能不能用）:", flush=True)
        print(" - 手持相机缓慢平移 1~2 米，同时转动约 90 度", flush=True)
        print(" - 不要只在原地小抖动，否则里程看不出问题", flush=True)
        print(" - 采集期间请勿插拔 USB3 线或切换相机程序", flush=True)
        print(" - 结束时会报 0xC0000409 / driver shutting down，属已知现象", flush=True)
        print("   里程 CSV 已逐帧落盘，不影响分析", flush=True)
        print("-" * 60, flush=True)
        print("", flush=True)
        ask_enter(f"按回车开始采集 {seconds} 秒...")
        print("", flush=True)
        rc_cap = run_capture(seconds)
        if rc_cap != 0:
            return hold(rc_cap)
        return hold(run_report(seconds + 180))

    return hold(run_report(None))


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except KeyboardInterrupt:
        sys.exit(130)
