"""RT3D 常驻引擎（特斯拉式"光子直入 + 专用算子 + 常驻进程"）。

设计借鉴 Tesla FSD：
1. 光子直入：相机深度 -> pinned 内存 -> GPU（non_blocking，0.16ms vs 普通 1ms）
2. 专用算子：integrate + 增量 MC 全部 CUDA，引擎常驻（扩展只加载一次）
3. 减少中间环节：不做多余 Python 转换/同步，只在需要时 synchronize

用法:
  python rt3d_engine.py --seconds 15            # 实时相机扫描（无显示）
  python rt3d_engine.py --bench                 # 纯性能基准（无相机）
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
import torch
from rt3d_ext import load_rt3d_ext


class RT3DEngine:
    """常驻引擎：加载一次，处理任意帧。"""

    def __init__(self, voxel=0.02, trunc=0.06, grid=(10.08, 6.08, 6.08), origin=(-5.0, -3.0, 0.0)):
        self.voxel = voxel
        self.trunc = trunc
        self.nx = int(round(grid[0] / voxel / 8)) * 8
        self.ny = int(round(grid[1] / voxel / 8)) * 8
        self.nz = int(round(grid[2] / voxel / 8)) * 8
        self.ox, self.oy, self.oz = origin
        self.bs = 8
        self.bxb, self.byb, self.bzb = self.nx // self.bs, self.ny // self.bs, self.nz // self.bs
        self.tsdf_ext = load_rt3d_ext("rt3d_tsdf")
        self.mc_ext = load_rt3d_ext("rt3d_mc")
        # 预分配（光子直入：pinned 中转缓冲 + GPU 常驻）
        self.pinned = torch.empty(400, 640, dtype=torch.float32, pin_memory=True)
        self.depth_gpu = torch.empty(400, 640, dtype=torch.float32, device="cuda")
        self.tsdf = torch.zeros(self.nx * self.ny * self.nz, device="cuda")
        self.weight = torch.zeros(self.nx * self.ny * self.nz, device="cuda")
        self.dirty = torch.zeros(self.bxb * self.byb * self.bzb, dtype=torch.int32, device="cuda")
        self.Hb = torch.zeros(42, device="cuda")
        self.n_frames = 0
        self.t_integ = []
        self.t_copy = []

    def depth_to_gpu(self, depth: np.ndarray):
        """光子直入：uint16 mm 深度 -> pinned -> GPU（async）。"""
        t0 = time.perf_counter()
        d = depth.astype(np.float32)
        d *= 0.001  # mm -> m
        self.pinned.copy_(torch.from_numpy(d))
        self.depth_gpu.copy_(self.pinned, non_blocking=True)
        self.t_copy.append((time.perf_counter() - t0) * 1000)
        return self.depth_gpu

    def integrate(self, T_w2c: np.ndarray, K):
        t0 = time.perf_counter()
        self.tsdf_ext.integrate(self.depth_gpu, K, torch.from_numpy(T_w2c).cuda(),
                                self.tsdf, self.weight, [self.nx, self.ny, self.nz],
                                [self.ox, self.oy, self.oz], self.voxel, self.trunc, 4.0, self.dirty)
        self.t_integ.append((time.perf_counter() - t0) * 1000)
        self.n_frames += 1

    def process_frame(self, depth: np.ndarray, K, T_c2w: np.ndarray, do_mc: bool = False,
                      max_blocks: int = 400):
        """一次调用：光子直入 + 融合 +（可选）增量 MC。返回 (tris, t_ms)。"""
        t0 = time.perf_counter()
        self.depth_to_gpu(depth)
        T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
        self.integrate(T_w2c, K)
        tris = 0
        if do_mc:
            V, F, tris, _ = self.extract_incremental(max_blocks=max_blocks)
        return tris, (time.perf_counter() - t0) * 1000

    def extract_incremental(self, max_blocks=400, max_tris=2_000_000):
        """增量 MC：只处理 dirty 块（特斯拉式"只算变化的"）。返回 (verts, faces, tri_count, ms)。"""
        t0 = time.perf_counter()
        dirty_idx = torch.nonzero(self.dirty > 0).flatten().to(torch.int32)
        n_take = min(int(dirty_idx.numel()), max_blocks)
        if n_take == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64), 0, 0.0
        batch = dirty_idx[:n_take]
        out = self.mc_ext.mc_incremental(self.tsdf, self.weight, self.nx, self.ny, self.nz,
                                         self.voxel, self.ox, self.oy, self.oz, 0.0,
                                         batch, self.bxb, self.byb, self.bzb, self.bs, max_tris)
        torch.cuda.synchronize()
        self.dirty[batch] = 0
        tris = int(out[3].item())
        V = out[0][:tris * 3].cpu().numpy()
        F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
        return V, F, tris, (time.perf_counter() - t0) * 1000

    def extract(self, max_tris=8_000_000):
        """全量 MC：返回 (verts, faces, tri_count, ms)。"""
        t0 = time.perf_counter()
        w3 = self.weight.reshape(self.nx, self.ny, self.nz).reshape(
            self.bxb, self.bs, self.byb, self.bs, self.bzb, self.bs)
        blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
        out = self.mc_ext.mc_incremental(self.tsdf, self.weight, self.nx, self.ny, self.nz,
                                         self.voxel, self.ox, self.oy, self.oz, 0.0,
                                         blocks, self.bxb, self.byb, self.bzb, self.bs, max_tris)
        torch.cuda.synchronize()
        tris = int(out[3].item())
        V = out[0][:tris * 3].cpu().numpy()
        F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
        return V, F, tris, (time.perf_counter() - t0) * 1000

    def stats(self):
        return dict(frames=self.n_frames,
                    copy_ms=round(float(np.median(self.t_copy)), 3) if self.t_copy else 0,
                    integ_ms=round(float(np.median(self.t_integ)), 3) if self.t_integ else 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--mc-every", type=int, default=10)
    args = ap.parse_args()
    import torch

    eng = RT3DEngine()
    print(f"[engine] 网格 {eng.nx}x{eng.ny}x{eng.nz} = {eng.nx*eng.ny*eng.nz/1e6:.1f}M 体素", flush=True)

    if args.bench:
        # 纯基准：模拟帧处理
        depth = (np.random.rand(400, 640) * 2000).astype(np.uint16)
        K = [304.95, 305.06, 323.66, 200.79]
        T = np.eye(4, dtype=np.float32)
        frames = 100
        t0 = time.perf_counter()
        for i in range(frames):
            eng.depth_to_gpu(depth)
            eng.integrate(T, K)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / frames * 1000
        print(f"[bench] 每帧复制+融合: {dt:.3f}ms | copy {eng.stats()['copy_ms']}ms integ {eng.stats()['integ_ms']}ms", flush=True)
        V, F, tris, t_mc = eng.extract()
        print(f"[bench] 全量提取: {tris} 三角 {t_mc:.1f}ms", flush=True)
        # 增量 MC 基准（先标记 dirty，再分批处理）
        import torch as _t
        eng.dirty[:] = 1  # 全部标脏模拟
        t0 = time.perf_counter()
        tot = 0
        for _ in range(10):
            V2, F2, tr2, ms2 = eng.extract_incremental(max_blocks=400)
            tot += tr2
        dt_inc = (time.perf_counter() - t0) / 10 * 1000
        print(f"[bench] 增量 MC: {dt_inc:.2f}ms/批(400块, {tot//10} 三角/批)", flush=True)
        return 0

    # 实时相机
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[engine] 相机初始化失败", flush=True)
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    K = [fx, fy, cx, cy]
    T_c2w = np.eye(4)
    t_start = time.perf_counter()
    n = 0
    frames_ms = []
    try:
        while time.perf_counter() - t_start < args.seconds:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            tf = time.perf_counter()
            depth = np.asarray(pkt["depth"], dtype=np.float32)
            if depth.max() > 20.0:
                depth = depth / 1000.0
            if (depth > 0.15).mean() < 0.05:
                continue
            eng.depth_to_gpu(depth)
            T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
            eng.integrate(T_w2c, K)
            n += 1
            frames_ms.append((time.perf_counter() - tf) * 1000)
            if n % 30 == 0:
                print(f"  n={n} | copy {np.median(eng.t_copy[-30:]):.3f}ms "
                      f"integ {np.median(eng.t_integ[-30:]):.3f}ms "
                      f"| frame {np.median(frames_ms[-30:]):.2f}ms", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sc.close()
        except Exception:
            pass
    print(f"[engine] {n} 帧 | 统计: {json.dumps(eng.stats())}", flush=True)
    V, F, tris, t_mc = eng.extract()
    print(f"[engine] mesh: {tris} 三角 ({t_mc:.1f}ms)", flush=True)
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("engine_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if tris > 0:
        from pointcloud_to_mesh import _write_stl
        q = np.round(V * 10000).astype(np.int64)
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        _write_stl(out_dir / "mesh.stl", (uniq / 10000.0), inv.reshape(-1, 3).astype(np.int64))
        print(f"[engine] 导出: {out_dir / 'mesh.stl'}", flush=True)
    (out_dir / "stats.json").write_text(json.dumps(eng.stats()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
