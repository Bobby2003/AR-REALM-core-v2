"""一键全流程驱动：扫描 -> 语义 -> TripoSR 家具替换 -> 混合场景 STL。

用法:
  python run_full_pipeline.py                # 完整流程（相机扫描）
  python run_full_pipeline.py --skip-scan    # 用最近扫描包（不重新扫）
  python run_full_pipeline.py --pack <dir>   # 指定扫描包
"""
from __future__ import annotations
import argparse, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
OUTPUT = HERE / "output"


def run(cmd, cwd=HERE):
    print(f"\n[driver] >>> {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(cwd))
    print(f"[driver] <<< exit={r.returncode} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return r.returncode


def latest(glob_pat: str):
    cands = sorted(OUTPUT.glob(glob_pat), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-scan", action="store_true")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--max-objects", type=int, default=3)
    args = ap.parse_args()

    pack = Path(args.pack).resolve() if args.pack else None
    # ① 扫描
    if not args.skip_scan and pack is None:
        rc = run([PY, "rt3d_scan_loopa.py"])
        if rc != 0:
            print("[driver] 扫描失败", flush=True)
            return rc
        pack = latest("scan_loopba_*")
    if pack is None:
        pack = latest("scan_loopba_*")
    if pack is None:
        print("[driver] 没有扫描包（先扫描或 --skip-scan）", flush=True)
        return 1
    print(f"[driver] 扫描包: {pack}", flush=True)
    mesh = pack / "mesh_ba.stl"
    if not mesh.exists():
        print(f"[driver] 扫描包缺少 mesh_ba.stl（扫描时 BA 未完成？）：{mesh}", flush=True)
        return 1

    # ② 语义
    rc = run([PY, "geom_semantic.py", "--input", str(mesh)])
    if rc != 0:
        print("[driver] 语义失败", flush=True)
        return rc
    sem = latest("semantic_*")
    if sem is None:
        print("[driver] 没有语义输出", flush=True)
        return 1
    print(f"[driver] 语义: {sem}", flush=True)

    # ③ TripoSR 替换（混合场景）
    rc = run([PY, "rt3d_semantic_replace.py", "--pack", str(pack),
              "--semantic", str(sem / "semantic.json"), "--max-objects", str(args.max_objects)])
    if rc != 0:
        print("[driver] 替换失败", flush=True)
        return rc
    mixed = pack / "semantic_replace" / "mixed_scene.stl"
    print(f"\n[driver] 完成！混合场景: {mixed}", flush=True)

    # ④ 打开输出目录
    try:
        import os
        os.startfile(str(pack / "semantic_replace"))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
