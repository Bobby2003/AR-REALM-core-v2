import os, time, json, math
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
import numpy as np, cv2
import torch
from torch.utils.cpp_extension import load
ROOT = r"C:\Users\Bobby2003\Desktop\杂项文件夹\end\AR-REALM-core-v2 - 副本 - 副本"
src = os.path.join(ROOT, "tree", "RealTime3D", "csrc")
ext = load(name="rt3d_pose2", sources=[os.path.join(src, "pose_kernel_v2.cu")],
           extra_cuda_cflags=["-O3", "--use_fast_math"])
DS = os.path.join(ROOT, "temp", "research_data", "dataset_20261116_195550")
META = json.loads(open(os.path.join(DS, "meta.json"), encoding="utf-8").read())
FX, FY, CX, CY = META["intrinsics"]["fx"], META["intrinsics"]["fy"], META["intrinsics"]["cx"], META["intrinsics"]["cy"]
W, H = int(META["intrinsics"]["width"]), int(META["intrinsics"]["height"])
FRAMES = json.loads(open(os.path.join(DS, "frames.json"), encoding="utf-8").read())
def load_depth(k):
    idx = FRAMES[k]["index"]
    d = cv2.imdecode(np.fromfile(os.path.join(DS, "depth", f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    d = d.astype(np.float32)
    if d.max() > 20.0: d /= 1000.0
    return d
def to_pts(depth, N=3000):
    valid = np.argwhere((depth > 0.2) & (depth < 4.0))
    sel = valid[::max(1, len(valid)//N)][:N]
    v, u = sel[:,0], sel[:,1]; z = depth[v,u]
    return np.stack([(u-CX)*z/FX, (v-CY)*z/FY, z], axis=1).astype(np.float32)
dev = "cuda"
depth = load_depth(0)
prev_d_gpu = torch.from_numpy(depth).cuda()
pts = to_pts(depth, 3000)
cur_pts = torch.from_numpy(pts).cuda()
T_rel = torch.eye(4, device=dev)
Hb = torch.zeros(42, device=dev)
# 预热
for _ in range(5):
    Hb.zero_(); ext.icp_v2(cur_pts, prev_d_gpu, T_rel, FX, FY, CX, CY, Hb)
torch.cuda.synchronize()
# 单次 kernel 耗时（纯 GPU 角度：只测 kernel 发送+执行，含同步）
N_ITER = 200
t0 = time.perf_counter()
for _ in range(N_ITER):
    Hb.zero_()
    ext.icp_v2(cur_pts, prev_d_gpu, T_rel, FX, FY, CX, CY, Hb)
torch.cuda.synchronize()
dt = (time.perf_counter()-t0)/N_ITER*1000
print(f"[kern] 纯 kernel 调用（含 zero_+同步/200次平均）: {dt:.3f} ms/迭代")
# 不含 python 零化的 kernel 时间
t0 = time.perf_counter()
for _ in range(N_ITER):
    ext.icp_v2(cur_pts, prev_d_gpu, T_rel, FX, FY, CX, CY, Hb)
torch.cuda.synchronize()
dt2 = (time.perf_counter()-t0)/N_ITER*1000
print(f"[kern] 纯 kernel（无 zero_）: {dt2:.3f} ms/迭代")
# 3 迭代 + CPU solve 估算
t0 = time.perf_counter()
for _ in range(50):
    T = np.eye(4, dtype=np.float32)
    for it in range(3):
        Hb.zero_()
        ext.icp_v2(cur_pts, prev_d_gpu, torch.from_numpy(T).cuda(), FX, FY, CX, CY, Hb)
        Hb_np = Hb.cpu().numpy()
        Hm = Hb_np[:36].reshape(6,6); b = Hb_np[36:42]
        try: dx = np.linalg.solve(Hm + np.eye(6)*1e-4, -b)
        except Exception: dx = np.zeros(6)
        dT = np.eye(4); dT[:3,:3] = np.eye(3) + np.array([[0,-dx[2],dx[1]],[dx[2],0,-dx[0]],[-dx[1],dx[0],0]])
        dT[:3,3] = dx[3:]
        T = (dT @ T).astype(np.float32)
torch.cuda.synchronize()
dt3 = (time.perf_counter()-t0)/50*1000
print(f"[kern] 3 迭代 + CPU solve + 同步: {dt3:.3f} ms/帧")
# 分项：深度加载 & 传输
t0 = time.perf_counter()
for _ in range(30): d = load_depth(0)
print(f"[kern] 深度加载(cv2 PNG+转换): {(time.perf_counter()-t0)/30*1000:.2f} ms")
t0 = time.perf_counter()
for _ in range(30):
    g = torch.from_numpy(d).cuda()
torch.cuda.synchronize()
print(f"[kern] 深度 CPU->GPU 传输: {(time.perf_counter()-t0)/30*1000:.2f} ms")
