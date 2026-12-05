"""CoarseFine 一键驱动：扫描 -> 回环+BA -> 粗模 -> 云端精化（子进程调用各脚本）。

用法:
  python run_coarse_fine.py                 # 扫描 + 粗模 + 精化
  python run_coarse_fine.py --skip-scan     # 用最近一次扫描包（不重新扫描）
  python run_coarse_fine.py --pack <dir>    # 指定扫描包
"""
from __future__ import annotations
import argparse, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd, cwd=HERE):
    print(f"\n[driver] >>> {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(cwd))
    print(f"[driver] <<< exit={r.returncode} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return r.returncode


def latest_pack() -> Path | None:
    cands = []
    # 扫描包可能在本目录 output/ 或 RealTime3D/output/
    for root in (HERE / "output", HERE.parent / "RealTime3D" / "output"):
        if root.exists():
            cands += [d for d in root.glob("scan_loopba_*") if d.is_dir()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-scan", action="store_true")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--voxel", type=float, default=0.01)
    args = ap.parse_args()

    pack = Path(args.pack) if args.pack else None
    if not args.skip_scan and pack is None:
        rc = run([PY, "scan_coarse_fine.py"])
        if rc != 0:
            print("[driver] 扫描失败", flush=True)
            return rc
        pack = latest_pack()
    if pack is None:
        pack = latest_pack()
    if pack is None:
        print("[driver] 找不到扫描包（先运行 scan_coarse_fine.py 或指定 --pack）", flush=True)
        return 1
    print(f"[driver] 扫描包: {pack}", flush=True)

    # ① 云端精化（1cm）
    rc = run([PY, "cloud_refine.py", "--pack", str(pack), "--voxel", str(args.voxel)])
    fine = pack / "cloud_fine" / "fine.stl"
    # ② 粗模（优先用精模点云；否则用 RealTime3D live 点云）
    if rc == 0 and fine.exists():
        run([PY, "geom_fit.py", "--input", str(fine)])
    else:
        run([PY, "geom_fit.py"])
    print(f"\n[driver] 完成。粗模: {HERE / 'output'}  精模: {pack / 'cloud_fine'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
