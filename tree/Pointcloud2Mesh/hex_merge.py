"""局部平面简化（numpy 实时）：2x2 quad 块 -> 2 个合并 quad。

用户思路的 numpy 实现：
- 以"块"为单位（2x2 quad = 8 个三角，轮廓八边形），内部有 4 条共享折线；
- 计算 4 条折线的折角（相邻 quad 法线夹角），只在折角小（同一平面）时把
  8 个三角合并成 2 个大平面 quad（左右两半，各 4 个三角 -> 1 个 quad）；
- 折角大（边缘/台阶）的块保留原始 quad（8 三角不动）。

复杂度 O(Q)（Q=quad 数），全 numpy 向量化（无凸包/无图搜索/无 Python 逐块循环）。
输出：合并后的 quads（引用原顶点，不新增顶点）。
"""
from __future__ import annotations

import numpy as np


def merge_2x2(verts: np.ndarray, quads: np.ndarray, q_uv: np.ndarray,
               angle_deg: float = 20.0):
    """verts (4Q,3), quads (Q,4), q_uv (Q,2)=(iy,ix) -> (verts, quads_out)。"""
    if quads is None or len(quads) == 0 or q_uv is None or len(q_uv) == 0:
        return verts, quads
    Q = len(quads)
    v4 = verts[quads]  # (Q,4,3)
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    H = int(q_uv[:, 0].max()) + 1
    W = int(q_uv[:, 1].max()) + 1
    grid = np.full((H, W), -1, dtype=np.int64)
    grid[q_uv[:, 0], q_uv[:, 1]] = np.arange(Q)

    iy = q_uv[:, 0]
    ix = q_uv[:, 1]
    sel = np.nonzero((iy % 2 == 0) & (ix % 2 == 0) & (iy + 1 < H) & (ix + 1 < W))[0]
    if len(sel) == 0:
        return verts, quads
    A = grid[iy[sel], ix[sel]]
    B = grid[iy[sel], ix[sel] + 1]
    C = grid[iy[sel] + 1, ix[sel]]
    D = grid[iy[sel] + 1, ix[sel] + 1]
    ok = (A >= 0) & (B >= 0) & (C >= 0) & (D >= 0)
    sel = sel[ok]
    A, B, C, D = A[ok], B[ok], C[ok], D[ok]
    if len(sel) == 0:
        return verts, quads

    # 4 条内部折线折角（相邻 quad 法线夹角）
    cos_ab = (n[A] * n[B]).sum(axis=1)
    cos_cd = (n[C] * n[D]).sum(axis=1)
    cos_ac = (n[A] * n[C]).sum(axis=1)
    cos_bd = (n[B] * n[D]).sum(axis=1)
    max_cos = np.maximum(np.maximum(cos_ab, cos_cd), np.maximum(cos_ac, cos_bd))
    cos_thr = float(np.cos(np.radians(angle_deg)))
    flat = max_cos >= cos_thr  # 折角 < angle_deg -> 合并成 2 个平面 quad

    # 合并块：左半 = A+C（上下叠），右半 = B+D
    # 顶点索引：quad*4 + corner（corner 顺序 p00,p10,p11,p01）
    a0, a1 = A * 4 + 0, A * 4 + 1
    c2, c3 = C * 4 + 2, C * 4 + 3
    b0, b1 = B * 4 + 0, B * 4 + 1
    d2, d3 = D * 4 + 2, D * 4 + 3
    left = np.stack([a0, a1, c2, c3], axis=1)
    right = np.stack([b0, b1, d2, d3], axis=1)

    # 块内合并（flat） vs 保留原样（不 flat）
    used = np.zeros(Q, dtype=bool)
    used[A] = True
    used[B] = True
    used[C] = True
    used[D] = True
    out = []
    if flat.any():
        out.append(left[flat])
        out.append(right[flat])
    keep = ~flat
    if keep.any():
        out.append(quads[A[keep]])
        out.append(quads[B[keep]])
        out.append(quads[C[keep]])
        out.append(quads[D[keep]])
    # 未参与块的 quad（边界/不成块）原样保留
    isel = np.nonzero(~used)[0]
    if len(isel) > 0:
        out.append(quads[isel])
    if not out:
        return verts, quads
    out_q = np.vstack(out)
    return verts, out_q

def merge_4x4(verts: np.ndarray, quads: np.ndarray, q_uv: np.ndarray,
              angle_deg: float = 20.0, dist: float = 0.03):
    """4x4 quad 块（16 quad = 32 三角）整体近似平面 -> 合并成 1 个大 quad。

    返回 (verts, quads_out, rest_idx)：quads_out 为合并后的大 quad + 原样保留的 quad；
    rest_idx 是"未参与大块"的原始 quad 索引（可再交给 merge_2x2 做二级简化）。
    """
    if quads is None or len(quads) == 0 or q_uv is None:
        return verts, quads, None
    Q = len(quads)
    v4 = verts[quads]
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    H = int(q_uv[:, 0].max()) + 1
    W = int(q_uv[:, 1].max()) + 1
    grid = np.full((H, W), -1, dtype=np.int64)
    grid[q_uv[:, 0], q_uv[:, 1]] = np.arange(Q)
    iy = q_uv[:, 0]
    ix = q_uv[:, 1]
    sel = np.nonzero((iy % 4 == 0) & (ix % 4 == 0) & (iy + 3 < H) & (ix + 3 < W))[0]
    if len(sel) == 0:
        return verts, quads, None
    sy = iy[sel]
    sx = ix[sel]
    offs = [(dy, dx) for dy in range(4) for dx in range(4)]
    idxs = [grid[sy + dy, sx + dx] for dy, dx in offs]  # 16 个 (M,)
    idx_mat = np.stack(idxs, axis=0)  # (16, M)
    ok = (idx_mat >= 0).all(axis=0)
    if not ok.any():
        return verts, quads, None
    M = idx_mat.shape[1]
    # 法线一致性
    N = n[idx_mat]  # (16,M,3)
    n0 = N.mean(axis=0)
    n0 = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-12)
    cos_all = np.sum(N * n0[None, :, :], axis=2)  # (16,M)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    normal_ok = (cos_all >= cos_thr).all(axis=0)
    # 共面距离
    V = np.stack([quads[idx_mat[k]] for k in range(16)], axis=0)  # (16,M,4)
    pts = verts[V].reshape(16, M, 4, 3)  # (16,M,4,3)
    pts_flat = pts.transpose(1, 0, 2, 3).reshape(M, -1, 3)  # (M,64,3)
    c0 = pts_flat.mean(axis=1)  # (M,3)
    d = np.abs(np.einsum("mij,mj->mi", pts_flat - c0[:, None, :], n0))  # (M,64)
    dist_ok = d.max(axis=1) <= float(dist)
    flat = ok & normal_ok & dist_ok
    if not flat.any():
        return verts, quads, None
    # 合并块：1 个大 quad（4 外角）
    p00 = 4 * grid[sy, sx] + 0
    p10 = 4 * grid[sy, sx + 3] + 1
    p11 = 4 * grid[sy + 3, sx + 3] + 2
    p01 = 4 * grid[sy + 3, sx] + 3
    big = np.stack([p00, p10, p11, p01], axis=1)[flat]
    used = np.zeros(Q, dtype=bool)
    for k in range(16):
        used[idx_mat[k][flat]] = True
    rest = np.nonzero(~used)[0]
    # 只返回"合并后的 Big quad"；rest（未合并的原始 quad）交给下一级简化处理
    return verts, big, rest

def _merge_block(verts, quads, q_uv, s, angle_deg, dist):
    """s x s quad 块整体近似平面 -> 合并成 1 个大 quad。返回 (big, rest_idx)。"""
    Q = len(quads)
    if Q == 0:
        return np.zeros((0, 4), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    v4 = verts[quads]
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    c = v4.mean(axis=1)
    H = int(q_uv[:, 0].max()) + 1
    W = int(q_uv[:, 1].max()) + 1
    if s > H or s > W:
        return np.zeros((0, 4), dtype=np.int64), np.arange(Q)
    grid = np.full((H, W), -1, dtype=np.int64)
    grid[q_uv[:, 0], q_uv[:, 1]] = np.arange(Q)
    iy = q_uv[:, 0]
    ix = q_uv[:, 1]
    sel = np.nonzero((iy % s == 0) & (ix % s == 0) & (iy + s - 1 < H) & (ix + s - 1 < W))[0]
    if len(sel) == 0:
        return np.zeros((0, 4), dtype=np.int64), np.arange(Q)
    sy = iy[sel]
    sx = ix[sel]
    nM = len(sel)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    # 一次性查 s*s 个相邻 quad 索引（(s*s, nM)）
    offs = [(dy, dx) for dy in range(s) for dx in range(s)]
    idx_mat = np.stack([grid[sy + dy, sx + dx] for dy, dx in offs], axis=0)
    ok = (idx_mat >= 0).all(axis=0)
    if not ok.any():
        return np.zeros((0, 4), dtype=np.int64), np.arange(Q)
    # 法线一致性
    N = n[idx_mat]  # (s*s, nM, 3)
    n0 = N.mean(axis=0)
    n0 = n0 / np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-12)
    normal_ok = (np.sum(N * n0[None, :, :], axis=2) >= cos_thr).all(axis=0)
    # 共面（quad 中心到平面距离）
    C = c[idx_mat]  # (s*s, nM, 3)
    c0 = C.mean(axis=0)  # (nM,3)
    d = np.abs(np.sum((C - c0[None, :, :]) * n0[None, :, :], axis=2))  # (s*s,nM)
    dist_ok = d.max(axis=0) <= float(dist)
    flat = ok & normal_ok & dist_ok
    if not flat.any():
        return np.zeros((0, 4), dtype=np.int64), np.arange(Q)
    p00 = 4 * grid[sy, sx] + 0
    p10 = 4 * grid[sy, sx + s - 1] + 1
    p11 = 4 * grid[sy + s - 1, sx + s - 1] + 2
    p01 = 4 * grid[sy + s - 1, sx] + 3
    big = np.stack([p00, p10, p11, p01], axis=1)[flat]
    used = np.zeros(Q, dtype=bool)
    for k in range(s * s):
        used[idx_mat[k][flat]] = True
    rest = np.nonzero(~used)[0]
    return big, rest


def merge_multiscale(verts, quads, q_uv, sizes=(32, 16, 8, 4, 2),
                     angle_deg: float = 20.0, dist: float = 0.03):
    """多级平面简化：从最大块开始逐级合并（平面块 -> 1 quad），剩下的逐级降小。

    返回 (verts, quads_out, level_stats)
    """
    if quads is None or len(quads) == 0 or q_uv is None:
        return verts, quads, {}
    cur_q = np.asarray(quads, dtype=np.int64)
    cur_uv = np.asarray(q_uv, dtype=np.int64)
    bigs = []
    stats = {}
    for s in sizes:
        if len(cur_q) == 0:
            break
        big, rest = _merge_block(verts, cur_q, cur_uv, s, angle_deg, dist)
        if len(big):
            bigs.append(big)
            stats[s] = int(len(big))
        if len(rest) == 0:
            cur_q = cur_q[:0]
            cur_uv = cur_uv[:0]
            break
        cur_q = cur_q[rest]
        cur_uv = cur_uv[rest]
    if len(cur_q):
        bigs.append(cur_q)
    out = np.vstack(bigs) if bigs else np.zeros((0, 4), dtype=np.int64)
    return verts, out, stats

def merge_hex4(verts: np.ndarray, quads: np.ndarray, q_uv: np.ndarray):
    """六边形二分（用户思路）：4 个 quad 围绕一个像素顶点（8 三角）。

    - 4 条内部折线（相邻 quad 共享边）各有折角；
    - 找折角最大的一条（红线：两侧的三角 = 绿色三角）；
    - 沿红线把 8 三角二分，两侧各 2 quad 合并成 1 个平面 quad（用原顶点外角）；
    - 返回 (big_quads, rest_idx)：big 为合并后的 2x 个 quad，rest 为未参与组的原 quad。
    """
    if quads is None or len(quads) == 0 or q_uv is None:
        return np.zeros((0, 4), dtype=np.int64), np.arange(0)
    Q = len(quads)
    v4 = verts[quads]
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    H = int(q_uv[:, 0].max()) + 1
    W = int(q_uv[:, 1].max()) + 1
    if H < 2 or W < 2:
        return np.zeros((0, 4), dtype=np.int64), np.arange(Q)
    grid = np.full((H, W), -1, dtype=np.int64)
    grid[q_uv[:, 0], q_uv[:, 1]] = np.arange(Q)
    # 内部像素顶点 (i,j)，1<=i<H-1, 1<=j<W-1（围绕它的 4 个 quad：q00,q10,q01,q11）
    # 步进 2：组之间互不重叠（每个 quad 只属于一个 4-quad 环）
    ys, xs = np.meshgrid(np.arange(1, H - 1, 2), np.arange(1, W - 1, 2), indexing="ij")
    ys = ys.ravel()
    xs = xs.ravel()
    q00 = grid[ys - 1, xs - 1]
    q10 = grid[ys - 1, xs]
    q01 = grid[ys, xs - 1]
    q11 = grid[ys, xs]
    ok = (q00 >= 0) & (q10 >= 0) & (q01 >= 0) & (q11 >= 0)
    if not ok.any():
        return np.zeros((0, 4), dtype=np.int64), np.arange(Q)
    ys = ys[ok]
    xs = xs[ok]
    q00, q10, q01, q11 = q00[ok], q10[ok], q01[ok], q11[ok]
    # 4 条内部折线折角（dot 越大越平）
    d_up = (n[q00] * n[q10]).sum(axis=1)
    d_right = (n[q10] * n[q11]).sum(axis=1)
    d_down = (n[q01] * n[q11]).sum(axis=1)
    d_left = (n[q00] * n[q01]).sum(axis=1)
    # 折角最大 = dot 最小；选最小者的方向
    dots = np.stack([d_up, d_right, d_down, d_left], axis=1)  # (M,4)  up,right,down,left
    arg = dots.argmin(axis=1)
    # 每组的两个"半块"外角顶点索引（quad*4 + corner）
    # 上半（q00+q10）: [q00.p00, q10.p10, q10.p11, q00.p01]
    up_half = np.stack([q00 * 4 + 0, q10 * 4 + 1, q10 * 4 + 2, q00 * 4 + 3], axis=1)
    # 下半（q01+q11）: [q01.p00, q11.p10, q11.p11, q01.p01]
    down_half = np.stack([q01 * 4 + 0, q11 * 4 + 1, q11 * 4 + 2, q01 * 4 + 3], axis=1)
    # 左半（q00+q01）: [q00.p00, q00.p10, q01.p11, q01.p01]
    left_half = np.stack([q00 * 4 + 0, q00 * 4 + 1, q01 * 4 + 2, q01 * 4 + 3], axis=1)
    # 右半（q10+q11）: [q10.p00, q10.p10, q11.p11, q11.p01]
    right_half = np.stack([q10 * 4 + 0, q10 * 4 + 1, q11 * 4 + 2, q11 * 4 + 3], axis=1)
    # 沿最大折角线二分：up/down 线 -> 上/下半；left/right 线 -> 左/右半
    is_h = (arg == 0) | (arg == 2)  # up 或 down 线 -> 水平分
    out = []
    # 水平线：上/下半
    h_idx = np.nonzero(is_h)[0]
    if len(h_idx):
        out.append(up_half[h_idx])
        out.append(down_half[h_idx])
    v_idx = np.nonzero(~is_h)[0]
    if len(v_idx):
        out.append(left_half[v_idx])
        out.append(right_half[v_idx])
    big = np.vstack(out) if out else np.zeros((0, 4), dtype=np.int64)
    used = np.zeros(Q, dtype=bool)
    for arr in (q00, q10, q01, q11):
        used[arr] = True
    rest = np.nonzero(~used)[0]
    return big, rest, None


def project_hex4(verts, quads, q_uv, angle_deg: float = 0.0):
    """六边形二分 + 顶点投影到"绿色三角平面"（紧邻红线的三角平面）。

    返回 (verts_new, quads_new)：每个合并块输出 4 个新顶点（已投影到绿色平面）。
    """
    if quads is None or len(quads) == 0 or q_uv is None:
        return verts, quads
    Q = len(quads)
    v4 = verts[quads]  # (Q,4,3)
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    H = int(q_uv[:, 0].max()) + 1
    W = int(q_uv[:, 1].max()) + 1
    grid = np.full((H, W), -1, dtype=np.int64)
    grid[q_uv[:, 0], q_uv[:, 1]] = np.arange(Q)
    ys, xs = np.meshgrid(np.arange(1, H - 1, 2), np.arange(1, W - 1, 2), indexing="ij")
    ys = ys.ravel()
    xs = xs.ravel()
    q00 = grid[ys - 1, xs - 1]
    q10 = grid[ys - 1, xs]
    q01 = grid[ys, xs - 1]
    q11 = grid[ys, xs]
    ok = (q00 >= 0) & (q10 >= 0) & (q01 >= 0) & (q11 >= 0)
    ys = ys[ok]
    xs = xs[ok]
    q00, q10, q01, q11 = q00[ok], q10[ok], q01[ok], q11[ok]
    if len(ys) == 0:
        return verts, quads
    d_up = (n[q00] * n[q10]).sum(axis=1)
    d_right = (n[q10] * n[q11]).sum(axis=1)
    d_down = (n[q01] * n[q11]).sum(axis=1)
    d_left = (n[q00] * n[q01]).sum(axis=1)
    dots = np.stack([d_up, d_right, d_down, d_left], axis=1)
    arg = dots.argmin(axis=1)
    is_h = (arg == 0) | (arg == 2)  # 水平红线 -> 上/下半
    # 每半块的 4 个外角（原顶点索引）
    up_half = np.stack([q00 * 4 + 0, q10 * 4 + 1, q10 * 4 + 2, q00 * 4 + 3], axis=1)
    down_half = np.stack([q01 * 4 + 0, q11 * 4 + 1, q11 * 4 + 2, q01 * 4 + 3], axis=1)
    left_half = np.stack([q00 * 4 + 0, q00 * 4 + 1, q01 * 4 + 2, q01 * 4 + 3], axis=1)
    right_half = np.stack([q10 * 4 + 0, q10 * 4 + 1, q11 * 4 + 2, q11 * 4 + 3], axis=1)
    # 绿色三角平面：
    #   上半红线=上边(q00-q10)：绿 = q00 的三角1(p00,p10,p11) 与 q10 的三角2(p00,p01,p11)
    #   用两侧绿色三角的（平均）平面：法线 = 两三角法线平均；中心 = 绿色三角中心均值
    def tri_n(a, b, c):
        return np.cross(b - a, c - a)
    # 每半块取两个绿色三角（各 3 个顶点索引）
    def green_plane(quad, side):
        # side: 0=三角1(p00,p10,p11), 1=三角2(p00,p01,p11)
        if side == 0:
            idx = np.stack([quad * 4 + 0, quad * 4 + 1, quad * 4 + 2], axis=1)
        else:
            idx = np.stack([quad * 4 + 0, quad * 4 + 3, quad * 4 + 2], axis=1)
        pts = verts[idx]  # (M,3,3)
        return pts
    out_v = []
    out_q = []
    base = 0
    # 水平块：上半（q00 三角1 + q10 三角2）
    hidx = np.nonzero(is_h)[0]
    if len(hidx):
        qa = q00[hidx]
        qb = q10[hidx]
        pa = green_plane(qa, 0)
        pb = green_plane(qb, 1)
        corners = np.stack([up_half[hidx][:, 0], up_half[hidx][:, 1],
                            up_half[hidx][:, 2], up_half[hidx][:, 3]], axis=1)  # (m,4) 原索引
        corners_pts = verts[corners]  # (m,4,3)
        # 平面：用两个绿色三角的 6 点拟合（法线 = 两三角法线平均；中心 = 平均）
        na = tri_n(pa[:, 0], pa[:, 1], pa[:, 2])
        nb = tri_n(pb[:, 0], pb[:, 1], pb[:, 2])
        nn = na + nb
        nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        cen = (pa.mean(axis=1) + pb.mean(axis=1)) / 2.0
        d = np.sum((corners_pts - cen[:, None, :]) * nn[:, None, :], axis=2)
        proj = corners_pts - d[:, :, None] * nn[:, None, :]
        out_v.append(proj.reshape(-1, 3))
        out_q.append(np.arange(len(hidx) * 4, dtype=np.int64).reshape(-1, 4) + base)
        base += len(hidx) * 4
    # 下半（q01 三角1 + q11 三角2）
    didx = np.nonzero((~is_h) & (arg == 2))[0]
    if len(didx):
        pa = green_plane(q01[didx], 0)
        pb = green_plane(q11[didx], 1)
        corners = down_half[didx]
        corners_pts = verts[corners]
        na = tri_n(pa[:, 0], pa[:, 1], pa[:, 2])
        nb = tri_n(pb[:, 0], pb[:, 1], pb[:, 2])
        nn = na + nb
        nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        cen = (pa.mean(axis=1) + pb.mean(axis=1)) / 2.0
        d = np.sum((corners_pts - cen[:, None, :]) * nn[:, None, :], axis=2)
        proj = corners_pts - d[:, :, None] * nn[:, None, :]
        out_v.append(proj.reshape(-1, 3))
        out_q.append(np.arange(len(didx) * 4, dtype=np.int64).reshape(-1, 4) + base)
        base += len(didx) * 4
    # 左半（q00 三角1 + q01 三角2）
    lidx = np.nonzero((~is_h) & (arg == 1))[0]
    if len(lidx):
        pa = green_plane(q00[lidx], 0)
        pb = green_plane(q01[lidx], 1)
        corners = left_half[lidx]
        corners_pts = verts[corners]
        na = tri_n(pa[:, 0], pa[:, 1], pa[:, 2])
        nb = tri_n(pb[:, 0], pb[:, 1], pb[:, 2])
        nn = na + nb
        nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        cen = (pa.mean(axis=1) + pb.mean(axis=1)) / 2.0
        d = np.sum((corners_pts - cen[:, None, :]) * nn[:, None, :], axis=2)
        proj = corners_pts - d[:, :, None] * nn[:, None, :]
        out_v.append(proj.reshape(-1, 3))
        out_q.append(np.arange(len(lidx) * 4, dtype=np.int64).reshape(-1, 4) + base)
        base += len(lidx) * 4
    # 右半（q10 三角1 + q11 三角2）
    ridx = np.nonzero((~is_h) & (arg == 0))[0]
    if len(ridx):
        pa = green_plane(q10[ridx], 0)
        pb = green_plane(q11[ridx], 1)
        corners = right_half[ridx]
        corners_pts = verts[corners]
        na = tri_n(pa[:, 0], pa[:, 1], pa[:, 2])
        nb = tri_n(pb[:, 0], pb[:, 1], pb[:, 2])
        nn = na + nb
        nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
        cen = (pa.mean(axis=1) + pb.mean(axis=1)) / 2.0
        d = np.sum((corners_pts - cen[:, None, :]) * nn[:, None, :], axis=2)
        proj = corners_pts - d[:, :, None] * nn[:, None, :]
        out_v.append(proj.reshape(-1, 3))
        out_q.append(np.arange(len(ridx) * 4, dtype=np.int64).reshape(-1, 4) + base)
        base += len(ridx) * 4
    if not out_v:
        return verts, quads
    used = np.zeros(Q, dtype=bool)
    for arr in (q00, q10, q01, q11):
        used[arr] = True
    rest = np.nonzero(~used)[0]
    # 组装：合并块新顶点 + 未参与的原 quad（原顶点）
    verts_new = np.vstack(out_v)
    quads_new = np.vstack(out_q)
    if len(rest):
        rest_pts = verts[quads[rest]].reshape(-1, 3)
        rest_q = np.arange(len(rest) * 4, dtype=np.int64).reshape(-1, 4) + len(verts_new)
        verts_new = np.vstack([verts_new, rest_pts])
        quads_new = np.vstack([quads_new, rest_q])
    return verts_new, quads_new
