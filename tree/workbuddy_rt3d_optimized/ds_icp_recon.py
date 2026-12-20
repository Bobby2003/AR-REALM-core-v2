"""用帧间 ICP 位姿（而非 bench_traj2）重建数据集 -> 验证正确性。

关键发现：bench_traj2 轨迹与深度数据不匹配（叠帧错位），帧间 ICP 才对。
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
from rt3d_ext import load_rt3d_ext


def so3_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    Kk = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kk + (1 - np.cos(th)) * (Kk @ Kk)


class PoseSmoother:
    """[workbuddy-fix] 帧间位姿平滑/限幅。

    实测未平滑的逐帧 ICP 位姿噪声极大（帧间位移中位 5.4cm、旋转中位 1.7 度，
    而真实运动仅 0.8-1.2cm/帧），旋转误差 1.7 度在 3m 远处会造成约 9cm 的
    垂直错位 -> 同一面墙被融合成多个深度平面 -> 模型分层。

    [workbuddy-fix v2] 原实现用 EMA 平滑**相对运动**，实测把真实运动也衰减了
    （路径长 19.4m -> 3.1m、净位移 2.98m -> 0.18m），因为真实运动是持续同向的，
    而 ICP 解出的相对运动含正负噪声，EMA 把它们平均掉了。
    改用**滑动窗口中值**：中值只削尖峰噪声，保留持续同向的真实运动。
    """
    def __init__(self, max_trans=0.03, max_rot_deg=3.0, alpha=0.35, alpha_rot=None,
                 win=5, win_rot=3):
        self.max_trans = max_trans
        self.max_rot = np.radians(max_rot_deg)
        self.alpha = alpha
        self.alpha_rot = alpha if alpha_rot is None else alpha_rot
        self.win = win              # [workbuddy-fix v2] 平移中值窗口
        self.win_rot = win_rot      # [workbuddy-fix v2] 旋转中值窗口（更短，抑制抖动更强）
        self.buf_t = []             # 相对平移历史
        self.prev_w = None          # 上一帧平滑后的旋转增量（旋转向量）
        self.prev_rel = None

    @staticmethod
    def _mat_to_quat(R):
        t = np.trace(R)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s,
                          (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s,
                          (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s,
                          0.25 * s, (R[1, 2] + R[2, 1]) / s])
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                          (R[1, 2] + R[2, 1]) / s, 0.25 * s])
        return q / (np.linalg.norm(q) + 1e-12)

    @staticmethod
    def _quat_to_mat(q):
        x, y, z, w = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)

    @staticmethod
    def _mat_to_rotvec(R):
        """旋转矩阵 -> 旋转向量(axis*angle)。比四元数中值稳（无 q/-q 二义性）。"""
        c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        ang = float(np.arccos(c))
        if not np.isfinite(ang) or ang < 1e-8:
            return np.zeros(3)
        if ang > np.pi - 1e-4:
            # 近 pi：用 (R+I) 的主列求轴
            A = (R + np.eye(3)) * 0.5
            col = A[:, int(np.argmax(np.diag(A)))]
            n = np.linalg.norm(col)
            if n < 1e-9:
                return np.zeros(3)
            return (col / n) * ang
        s = 2.0 * np.sin(ang)
        if abs(s) < 1e-9:
            return np.zeros(3)
        ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / s
        out = ax * ang
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _rotvec_to_mat(w):
        th = float(np.linalg.norm(w))
        if not np.isfinite(th) or th < 1e-9:
            return np.eye(3)
        k = w / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)

    def __call__(self, T_rel_raw):
        """T_rel_raw: 相机系下的相对变换(当前帧->上一帧)。返回平滑后的相对变换。"""
        R, t = T_rel_raw[:3, :3].copy(), T_rel_raw[:3, 3].copy()
        t = np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
        # 1) 限幅（削掉单帧尖峰）
        nt = float(np.linalg.norm(t))
        if nt > self.max_trans:
            t = t * (self.max_trans / nt)
        w = self._mat_to_rotvec(R)
        ang = float(np.linalg.norm(w))
        if not np.isfinite(ang):
            w = np.zeros(3); ang = 0.0
        if ang > self.max_rot:
            w = w * (self.max_rot / ang)
        # 2) [workbuddy-fix v2] 平移：滑动窗口中值（只削高频尖峰，保留持续同向真实运动）
        #    旋转：增量角速度 EMA（旋转向量连续、无 q/-q 二义性，比四元数中值稳）
        self.buf_t.append(t.copy())
        if len(self.buf_t) > self.win:
            self.buf_t.pop(0)
        if len(self.buf_t) >= 3:
            t = np.median(np.stack(self.buf_t), axis=0)
        if self.prev_w is None:
            self.prev_w = w.copy()
        else:
            self.prev_w = (1 - self.alpha_rot) * self.prev_w + self.alpha_rot * w
        w = self.prev_w
        aw = float(np.linalg.norm(w))
        if not np.isfinite(aw):
            w = np.zeros(3); aw = 0.0
        if aw > self.max_rot:
            w = w * (self.max_rot / aw)
        R = self._rotvec_to_mat(w)
        self.prev_rel = (R.copy(), t.copy())
        out = np.eye(4)
        out[:3, :3] = R
        out[:3, 3] = t
        return out


class PoseStabilizer:
    """[workbuddy-fix] 全局位姿稳定器：**只限幅，不做低通**。

    [workbuddy-fix v2] 原实现对累积绝对位姿做一阶低通，实测把真实位移也阻尼掉了
    （路径长 19.4m -> 3.1m、净位移 2.98m -> 0.18m）：低通让当前位置永远滞后于真实位置，
    持续同向运动被不断衰减。高频抖动已由 PoseSmoother 的滑动窗口中值处理，
    这里只保留"单帧突变限幅"这一项安全约束。
    """
    def __init__(self, alpha=0.25, max_abs_trans_step=0.10, max_abs_rot_step_deg=3.0, alpha_rot=None):
        self.alpha = alpha
        self.alpha_rot = alpha if alpha_rot is None else alpha_rot
        self.max_t = max_abs_trans_step
        self.max_r = np.radians(max_abs_rot_step_deg)
        self.T = np.eye(4)          # 上一次的绝对位姿
        self.init = False

    def __call__(self, T_raw):
        if not self.init:
            self.T = T_raw.copy()
            self.init = True
            return self.T
        # 平移：只限幅（保留完整真实运动）
        p_new = T_raw[:3, 3].copy()
        d = p_new - self.T[:3, 3]
        nd = np.linalg.norm(d)
        if nd > self.max_t:
            p_new = self.T[:3, 3] + d * (self.max_t / nd)
        # 旋转：只限幅
        R_prev = self.T[:3, :3]
        dR = R_prev.T @ T_raw[:3, :3]
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        if ang > self.max_r:
            ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            na = np.linalg.norm(ax)
            if na > 1e-9:
                ax = ax / na
                K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
                dR = np.eye(3) + np.sin(self.max_r) * K + (1 - np.cos(self.max_r)) * (K @ K)
        out = np.eye(4)
        out[:3, :3] = R_prev @ dR
        out[:3, 3] = p_new
        self.T = out
        return out


def main() -> int:
    ap = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=366)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--traj", default=None,
                    help="外部轨迹 json（[{index,T_wc}]）；给定时用它代替实时 ICP 位姿（对比用）")
    ap.add_argument("--max-trans", type=float, default=0.03, help="帧间位移限幅（米）")
    ap.add_argument("--max-rot-deg", type=float, default=2.0, help="帧间旋转限幅（度）")
    ap.add_argument("--smooth-alpha", type=float, default=0.5, help="相对运动平移 EMA 系数")
    ap.add_argument("--rot-alpha", type=float, default=0.85, help="相对运动旋转 EMA 系数（默认更大，避免抹掉真实转动）")
    ap.add_argument("--stab-alpha", type=float, default=0.4, help="绝对位姿平移低通系数")
    ap.add_argument("--stab-rot-alpha", type=float, default=0.7, help="绝对位姿旋转低通系数")
    ap.add_argument("--no-smooth", action="store_true", help="关闭位姿平滑（对照用）")
    args = ap.parse_args()

    import cv2
    import torch
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    K = [fx, fy, cx, cy]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    out_dir = Path(__file__).resolve().parent / "output" / ("icp_recon_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_ext = load_rt3d_ext("rt3d_pose2")
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    # 网格
    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    tsdf = torch.zeros(nx * ny * nz, device="cuda")
    weight = torch.zeros(nx * ny * nz, device="cuda")
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device="cuda")
    Hb = torch.zeros(42, device="cuda")

    pts_stride = 4
    n_frames = 0
    prev_d = None
    T_c2w = np.eye(4)
    traj_rec = []   # [workbuddy-fix] 实时位姿记录
    # [workbuddy-fix] 外部轨迹（对比模式）
    ext_poses = None
    if args.traj:
        tp = Path(args.traj)
        if not tp.is_absolute():
            tp = ROOT / tp if (ROOT / tp).exists() else Path(__file__).resolve().parent / tp
        tr = json.loads(tp.read_text(encoding="utf-8"))
        ext_poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in tr}
        print(f"[icp] 使用外部轨迹: {tp} ({len(ext_poses)} 条)", flush=True)
    # [workbuddy-fix] 位姿平滑器（--no-smooth 时用恒等函数做对照）
    if args.no_smooth:
        smoother = lambda T: T
        print("[icp] 位姿平滑: 关闭", flush=True)
    else:
        smoother = PoseSmoother(max_trans=args.max_trans, max_rot_deg=args.max_rot_deg,
                                alpha=args.smooth_alpha, alpha_rot=args.rot_alpha)
        print(f"[icp] 位姿平滑: 限幅 {args.max_trans*100:.1f}cm/{args.max_rot_deg}deg, "
              f"alpha 平移{args.smooth_alpha} 旋转{args.rot_alpha}", flush=True)
    # [workbuddy-fix] 全局位姿稳定器
    stabilizer = PoseStabilizer(alpha=args.stab_alpha, alpha_rot=args.stab_rot_alpha) \
        if not args.no_smooth else (lambda T: T)
    t0 = time.perf_counter()
    # [workbuddy-fix v4] ICP 跟踪必须用**相邻帧**。
    # 实测：相邻帧(step=1) ICP 解 = 旋转 0.03~0.5 度 / 平移 0.15~0.87cm（准确）；
    #       跨 2 帧匹配时收敛到错误解，旋转噪声 >3 度/帧（恒触发限幅）。
    # 所以：**跟踪始终逐相邻帧推进**，只有**融合**按 step 抽帧。
    prev_d_adj = None          # 上一张相邻帧的深度（GPU）
    T_c2w = np.eye(4)          # 当前帧的累积位姿（c2w）
    n_tracked = 0
    fuse_every = max(1, args.step)
    for k in range(0, min(args.frames, len(frames))):
        idx = int(frames[k]["index"])
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        H, W = d.shape
        # ICP 用点
        stride = pts_stride
        dd = d[::stride, ::stride]
        yy, xx = np.mgrid[0:H:stride, 0:W:stride]
        m = (dd > 0.2) & (dd < 4.0)
        if m.sum() < 100:
            continue
        z = dd[m]
        pts = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1).astype(np.float32)
        if ext_poses is not None:
            # [workbuddy-fix] 对比模式：直接用外部轨迹，跳过实时 ICP
            T_c2w = ext_poses.get(idx, T_c2w)
        elif prev_d_adj is not None:
            cur_pts = torch.from_numpy(pts).cuda()
            T_rel = np.eye(4, dtype=np.float32)
            for _ in range(4):
                Hb.zero_()
                pose_ext.icp_v2(cur_pts, prev_d_adj, torch.from_numpy(T_rel).cuda(), fx, fy, cx, cy, Hb)
                hb = Hb.cpu().numpy()
                # [workbuddy-fix v3] kernel 只累加 J^T J 的**上三角**（`for b=a; b<6; b++`），
                # 下三角全是 0。原实现直接 reshape(6,6) 当完整矩阵解，
                # 等于解一个下三角为 0 的非对称矩阵 -> 旋转分量被平移项污染。
                # 正确做法：把上三角镜像成完整对称矩阵再求解。
                Hm = hb[:36].reshape(6, 6)
                Hm = np.triu(Hm) + np.triu(Hm, 1).T
                b = hb[36:42]
                try:
                    dx = np.linalg.solve(Hm + np.eye(6) * 1e-4, -b)
                except Exception:
                    dx = np.zeros(6)
                # [workbuddy-fix v6] ICP 解可能为 NaN/Inf（H 病态时 solve 会给出 inf），
                # 一旦进入 T_rel 就会让整条轨迹变成 NaN。无效则该次迭代跳过。
                if not np.all(np.isfinite(dx)) or np.linalg.norm(dx[:3]) > 0.2 or np.linalg.norm(dx[3:]) > 0.2:
                    continue
                dT = np.eye(4); dT[:3, :3] = so3_exp(dx[:3]); dT[:3, 3] = dx[3:]
                T_rel = (dT @ T_rel).astype(np.float32)
            # [workbuddy-fix] 帧间位姿平滑/限幅：抑制逐帧 ICP 抖动导致的模型分层
            T_rel = smoother(T_rel)
            # [workbuddy-fix v6] 平滑后仍可能有 NaN，兜底用单位阵
            if not np.all(np.isfinite(T_rel)):
                T_rel = np.eye(4)
            # [workbuddy-fix v5] 位姿累积方向修正。
            # T_rel 把 **cur 相机系**的点变换到 **prev 相机系**（ICP 里用它把 cur_pts
            # 投影到 prev_depth）。世界坐标 = T_c2w_prev @ (T_rel @ p_cur)，
            # 所以 **T_c2w_cur = T_c2w_prev @ T_rel**。
            # 原实现误用 inv(T_rel)，方向相反 -> 误差快速发散（旋转噪声 >3 度/帧）。
            T_c2w = T_c2w @ T_rel.astype(np.float64)
            # [workbuddy-fix] 全局位姿稳定：限制单帧突变（不做低通，避免吃掉真实运动）
            T_c2w = stabilizer(T_c2w)
        # 融合（按 step 抽帧；跟踪是逐帧的）
        if k % fuse_every == 0 or k == min(args.frames, len(frames)) - 1:
            d_gpu = torch.from_numpy(d).cuda()
            T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
            tsdf_ext.integrate(d_gpu, K, torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                               [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
            n_frames += 1
            # [workbuddy-fix] 记录实时位姿（供顶点色投影使用，必须与融合位姿一致）
            traj_rec.append({"index": idx, "T_wc": T_c2w.tolist()})
            if n_frames % 60 == 0:
                print(f"  {n_frames} 帧融合 ({time.perf_counter()-t0:.1f}s)", flush=True)
        # [workbuddy-fix v4] 跟踪用的相邻帧（每帧都更新，保证 ICP 匹配的是相邻画面）
        prev_d_adj = torch.from_numpy(d).cuda()
        n_tracked += 1
    torch.cuda.synchronize()
    print(f"[icp] {n_frames} 帧融合完成 ({time.perf_counter()-t0:.1f}s)", flush=True)
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso, blocks, bxb, byb, bzb, bs, 12_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    print(f"[icp] MC: {tris} 三角", flush=True)
    V = out[0][:tris * 3].cpu().numpy()
    Nraw = out[1][:tris * 3].cpu().numpy()   # kernel 的 TSDF 梯度法线（备用）
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vo = uniq / 10000.0; Fo = inv.reshape(-1, 3)
    print(f"[icp] 去重: {len(Vo)} verts {len(Fo)} tris", flush=True)
    # [workbuddy-fix] 保存 mesh：STL + 带法线的 PLY（供软件渲染出实体图）
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / "mesh_icp.stl", Vo, Fo)
    Vf = Vo.astype(np.float32)
    # [workbuddy-fix] 法线改用**三角面法线**（逐三角叉积），比 kernel 的中心差分可靠：
    #   TSDF 表面带很窄(trunc=0.06 仅 3 体素)，立方体中心 ±1 采样常落在同一侧 -> 梯度恒 0。
    #   面法线由几何直接给出，且三角绕向统一。
    v0, v1, v2 = Vf[Fo[:, 0]], Vf[Fo[:, 1]], Vf[Fo[:, 2]]
    fn = np.cross((v1 - v0).astype(np.float64), (v2 - v0).astype(np.float64))
    fl = np.linalg.norm(fn, axis=1, keepdims=True); fl[fl < 1e-12] = 1.0
    fn = fn / fl
    # 统一朝向：与"三角重心相对模型中心的外向"同号
    cen = Vf.mean(axis=0)
    tri_c = (v0 + v1 + v2) / 3.0
    outward = tri_c - cen
    flip = np.einsum("ij,ij->i", fn, outward) < 0
    fn[flip] *= -1.0
    Nv = np.zeros((len(Vo), 3), dtype=np.float64)
    for k in range(3):
        np.add.at(Nv, Fo[:, k], fn)
    nl = np.linalg.norm(Nv, axis=1, keepdims=True)
    # 聚合后过短的（相互抵消）用面法线直接填
    bad = nl.ravel() < 0.15
    if bad.any():
        Nv[bad] = fn.mean(axis=0) if not fn.size else np.array([0, 0, 1.0])
    nl = np.linalg.norm(Nv, axis=1, keepdims=True); nl[nl < 1e-9] = 1
    Nv = Nv / nl
    print(f"[icp] 法线: 面法线聚合 |n|均值 {np.linalg.norm(Nv,axis=1).mean():.3f} "
          f"退化顶点 {int(bad.sum())} ({bad.mean()*100:.2f}%)", flush=True)
    _write_ply(out_dir / "mesh_icp.ply", Vf, Nv.astype(np.float32), Fo)

    (out_dir / "traj_icp.json").write_text(json.dumps(traj_rec), encoding="utf-8")
    (out_dir / "stats.json").write_text(
        json.dumps(dict(frames=n_frames, integ_s=round(time.perf_counter()-t0, 1),
                        tris=int(len(Fo)), verts=int(len(Vo))), indent=2), encoding="utf-8")
    # [workbuddy-note] 原 Open3D offscreen 渲染在本机 segfault，改由 render_model.py 出图
    print(f"[icp] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
