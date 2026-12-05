import os, sys, time
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
import torch
from torch.utils.cpp_extension import load
ROOT = r"C:\Users\Bobby2003\Desktop\杂项文件夹\end\AR-REALM-core-v2 - 副本 - 副本"
src = os.path.join(ROOT, "tree", "RealTime3D", "csrc")
t0 = time.time()
ext = load(name="rt3d_tsdf", sources=[os.path.join(src, "tsdf_kernels.cu")],
           extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=True)
print("compiled in %.1fs" % (time.time()-t0), flush=True)
dev = "cuda"
# 网格: 8x4x4m @ 2cm
voxel, trunc = 0.02, 0.06
nx, ny, nz = int(8/voxel), int(4/voxel), int(4/voxel)
origin = [-4.0, -2.0, 0.0]
tsdf = torch.zeros(nx*ny*nz, device=dev)
weight = torch.zeros(nx*ny*nz, device=dev)
nblocks = ((nx+7)//8)*((ny+7)//8)*((nz+7)//8)
dirty = torch.zeros(nblocks, dtype=torch.int32, device=dev)
H, W = 400, 640
fx = fy = 305.0; cx, cy = 320.0, 200.0
# 合成深度: 前方 2m 平面（房间墙）
depth = torch.full((H, W), 2.0, device=dev)
T = torch.eye(4, device=dev)
K = [fx, fy, cx, cy]
# 预热
ext.integrate(depth, K, T, tsdf, weight, [nx, ny, nz], origin, voxel, trunc, 4.0, dirty)
torch.cuda.synchronize()
# 计时 30 帧
N = 30
t0 = time.perf_counter()
for _ in range(N):
    ext.integrate(depth, K, T, tsdf, weight, [nx, ny, nz], origin, voxel, trunc, 4.0, dirty)
torch.cuda.synchronize()
dt = (time.perf_counter()-t0)/N*1000
print(f"[rt3d] integrate 网格 {nx}x{ny}x{nz} = {nx*ny*nz/1e6:.1f}M 体素 -> {dt:.2f} ms/帧 (CUDA)", flush=True)
w_used = int((weight > 0).sum().item())
print(f"[rt3d] 有效体素: {w_used}  dirty blocks: {int((dirty>0).sum().item())}/{nblocks}", flush=True)
tsdf_np = tsdf.cpu().numpy()
print(f"[rt3d] tsdf range: {tsdf_np.min():.2f}..{tsdf_np.max():.2f}", flush=True)
