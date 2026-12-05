import os, time, json, math
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
import numpy as np, cv2
import torch
from torch.utils.cpp_extension import load
ROOT = r"C:\Users\Bobby2003\Desktop\杂项文件夹\end\AR-REALM-core-v2 - 副本 - 副本"
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")
t0 = time.time()
ext = load(name="rt3d_pose2", sources=[os.path.join(src, "pose_kernel_v2.cu")],
           extra_cuda_cflags=["-O3", "--use_fast_math"])
print("compiled %.1fs" % (time.time()-t0), flush=True)
DS = os.path.join(ROOT, "temp", "research_data", "dataset_20261116_195550")
META = json.loads(open(os.path.join(DS, "meta.json"), encoding="utf-8").read())
FX, FY, CX, CY = META["intrinsics"]["fx"], META["intrinsics"]["fy"], META["intrinsics"]["cx"], META["intrinsics"]["cy"]
W, H = int(META["intrinsics"]["width"]), int(META["intrinsics"]["height"])
FRAMES = json.loads(open(os.path.join(DS, "frames.json"), encoding="utf-8").read())
TRAJ = json.loads(open(os.path.join(ROOT, "temp", "research_data", "bench_traj2", "traj.json"), encoding="utf-8").read())
POSES = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in TRAJ}
def load_depth(k):
    idx = FRAMES[k]["index"]
    d = cv2.imdecode(np.fromfile(os.path.join(DS, "depth", f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    d = d.astype(np.float32)
    if d.max() > 20.0: d /= 1000.0
    return d
def to_pts(depth, N=3000):
    valid = np.argwhere((depth > 0.2) & (depth < 4.0))
    if len(valid) == 0: return None
    sel = valid[::max(1, len(valid)//N)][:N]
    v, u = sel[:,0], sel[:,1]; z = depth[v,u]
    return np.stack([(u-CX)*z/FX, (v-CY)*z/FY, z], axis=1).astype(np.float32)
def so3exp(w):
    th = np.linalg.norm(w)
    if th < 1e-9: return np.eye(3)
    k = w/th; K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + math.sin(th)*K + (1-math.cos(th))*(K@K)
dev = "cuda"
prev_d_gpu = torch.zeros((H, W), device=dev)
Hb = torch.zeros(42, device=dev)
N = 3000
n_frames = 150
itr = 3
times = []
traj = [POSES[FRAMES[0]["index"]].copy()]
prev_depth = load_depth(0)
prev_d_gpu.copy_(torch.from_numpy(prev_depth))
prev_T = traj[0].copy()
for k in range(1, n_frames):
    t0f = time.perf_counter()
    depth = load_depth(k)
    pts = to_pts(depth, N)
    if pts is None: continue
    cur_pts = torch.from_numpy(pts).cuda()
    T_rel = np.eye(4, dtype=np.float32)
    for it in range(itr):
        Hb.zero_()
        ext.icp_v2(cur_pts, prev_d_gpu, torch.from_numpy(T_rel).cuda(), FX, FY, CX, CY, Hb)
        Hb_np = Hb.cpu().numpy()
        Hm = Hb_np[:36].reshape(6,6); b = Hb_np[36:42]
        try: dx = np.linalg.solve(Hm + np.eye(6)*1e-4, -b)
        except Exception: dx = np.zeros(6)
        dT = np.eye(4); dT[:3,:3] = so3exp(dx[:3]); dT[:3,3] = dx[3:]
        T_rel = (dT @ T_rel).astype(np.float32)
    T_c2w = prev_T @ np.linalg.inv(T_rel.astype(np.float64))
    times.append((time.perf_counter()-t0f)*1000)
    traj.append(T_c2w)
    prev_d_gpu.copy_(torch.from_numpy(depth))
    prev_T = T_c2w
traj = np.stack(traj); times = np.array(times)
print(f"[pose2] {len(times)} 帧, {itr} 迭代, N={N}")
print(f"[pose2] 耗时: p50={np.percentile(times,50):.2f}ms p90={np.percentile(times,90):.2f}ms mean={times.mean():.2f}ms")
gt = np.stack([POSES[FRAMES[k]["index"]] for k in range(len(traj))])
errs = np.array([np.linalg.norm(traj[k][:3,3]-gt[k][:3,3]) for k in range(len(traj))])
rel = np.array([np.linalg.norm((traj[k][:3,3]-traj[k-1][:3,3])-(gt[k][:3,3]-gt[k-1][:3,3])) for k in range(1,len(traj))])
print(f"[pose2] 位置误差: mean={errs.mean()*100:.1f}cm max={errs.max()*100:.1f}cm")
print(f"[pose2] 帧间位移误差: mean={rel.mean()*100:.2f}cm p90={np.percentile(rel,90)*100:.2f}cm")
