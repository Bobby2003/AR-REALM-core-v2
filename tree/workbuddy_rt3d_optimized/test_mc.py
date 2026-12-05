import os, sys, time
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
import torch
from torch.utils.cpp_extension import load
ROOT = r"C:\Users\Bobby2003\Desktop\杂项文件夹\end\AR-REALM-core-v2 - 副本 - 副本"
src = os.path.join(ROOT, "tree", "RealTime3D", "csrc")
t0 = time.time()
tsdf_ext = load(name="rt3d_tsdf", sources=[os.path.join(src, "tsdf_kernels.cu")],
                extra_cuda_cflags=["-O3", "--use_fast_math"])
mc_ext = load(name="rt3d_mc", sources=[os.path.join(src, "mc_kernel.cu")],
              extra_cuda_cflags=["-O3", "--use_fast_math"])
print("compiled in %.1fs" % (time.time()-t0), flush=True)
dev = "cuda"
voxel, trunc, iso = 0.02, 0.06, 0.0
nx, ny, nz = int(8/voxel), int(4/voxel), int(4/voxel)
ox, oy, oz = -4.0, -2.0, 0.0
tsdf = torch.zeros(nx*ny*nz, device=dev)
weight = torch.zeros(nx*ny*nz, device=dev)
bs = 8
bxb, byb, bzb = (nx+bs-1)//bs, (ny+bs-1)//bs, (nz+bs-1)//bs
dirty = torch.zeros(bxb*byb*bzb, dtype=torch.int32, device=dev)
H, W = 400, 640
fx = fy = 305.0; cx, cy = 320.0, 200.0
depth = torch.full((H, W), 2.0, device=dev)
T = torch.eye(4, device=dev)
K = [fx, fy, cx, cy]
# integrate 30 帧（带相机移动模拟：沿 X 平移）
dirty.zero_()
t0 = time.perf_counter()
for i in range(30):
    T2 = torch.eye(4, device=dev); T2[0, 3] = -0.05*i  # 相机向 +X 移动 -> w2c 平移负
    tsdf_ext.integrate(depth, K, T2, tsdf, weight, [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
torch.cuda.synchronize()
t_integ = (time.perf_counter()-t0)/30*1000
print(f"[rt3d] integrate: {t_integ:.2f} ms/帧", flush=True)
n_dirty = int((dirty > 0).sum().item())
print(f"[rt3d] dirty blocks: {n_dirty}", flush=True)
dirty_idx = torch.nonzero(dirty > 0).flatten().to(torch.int32)
# 增量 MC 计时
max_tris = 2_000_000
for _ in range(3):
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                dirty_idx, bxb, byb, bzb, bs, max_tris)
    torch.cuda.synchronize()
t0 = time.perf_counter()
N = 10
for _ in range(N):
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                dirty_idx, bxb, byb, bzb, bs, max_tris)
    torch.cuda.synchronize()
dt = (time.perf_counter()-t0)/N*1000
tris = int(out[3].item())
print(f"[rt3d] 增量MC: {n_dirty} 脏块 x 512 立方体 = {n_dirty*512} 立方体 -> {dt:.2f} ms/帧", flush=True)
print(f"[rt3d] 输出三角形: {tris} (verts={tris*3})", flush=True)
v = out[0][:tris*3].cpu().numpy()
print(f"[rt3d] 顶点范围: x {v[:,0].min():.2f}..{v[:,0].max():.2f} y {v[:,1].min():.2f}..{v[:,1].max():.2f} z {v[:,2].min():.2f}..{v[:,2].max():.2f}", flush=True)
