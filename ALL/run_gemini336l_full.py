"""
Gemini 336L 一键入口。

相机帧进入 Center：点云跟踪（机内 IMU 只提供视觉 ICP 初值）→ TSDF
→ MeshFix 修网格 → 材质模型。不使用串口 IMU，也不启用 tensor ICP。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # setdefault：外部已显式指定时不覆盖，便于本地用 gpu_icp 做对照验收。
    # 默认值保持 cpu_rgbd 不动（tensor ICP 在本机历史上有 0xC000001D 崩溃）。
    os.environ.setdefault("CENTER_CAMERA_BACKEND", "gemini336l")
    os.environ.setdefault("CENTER_TRACKING_BACKEND", "cpu_rgbd")
    os.environ.setdefault("CENTER_RENDER", "1")
    print(f"[backend] tracking={os.environ['CENTER_TRACKING_BACKEND']} "
          f"camera={os.environ['CENTER_CAMERA_BACKEND']}")

    import Center_pipeline as center

    print("Gemini 336L 完整流程")
    print("1. 彩色/深度采集（硬件对齐，失败则软件对齐）")
    print("2. 点云配准：机内 IMU 帧间运动作为初值，视觉 ICP 给出位姿")
    print("3. TSDF 融合，MeshFix 修网格，材质分割生成模型")
    print("关闭预览窗口或按 Ctrl+C 会停止并保存。")
    print("请确认相机已用 USB3 接好，且没有被 Orbbec Viewer 占用。")

    started = False
    try:
        status = center.start_pipeline()
        started = bool(status.get("running"))
        if not started:
            print("启动失败")
            print(status)
            return 1
        dirs = status.get("output_dirs") or {}
        print("输出目录:")
        for name, path in dirs.items():
            print(f"  {name}: {path}")

        pipeline = center.get_service().pipeline
        if pipeline is not None and pipeline.cfg.render.enabled:
            while pipeline.is_running():
                if not pipeline.run_once():
                    break
        else:
            while center.get_service().is_running():
                time.sleep(2.0)
                snap = center.get_pipeline_status()
                worker = snap.get("worker") or {}
                print(
                    "running={running} worker_error={err}".format(
                        running=snap.get("running"),
                        err=worker.get("last_error"),
                    )
                )
    except KeyboardInterrupt:
        print("收到 Ctrl+C，正在停止并保存...")
    except Exception as exc:
        print(f"运行失败: {exc!r}")
        return 1
    finally:
        if started:
            try:
                stopped = center.stop_pipeline()
                print("已停止")
                last = stopped.get("last_stop_result")
                if last:
                    print(f"白模: {last.get('mesh_latest_path')}")
            except Exception as exc:
                print(f"停止时出错: {exc!r}")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
