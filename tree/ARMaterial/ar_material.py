"""AR 材质替换（增强现实，不重建）：相机画面 -> 平面检测（墙/地/天花板）-> 材质/UV 替换。

思路（用户方向）：不重建 3D 场景、不生成 mesh；只做
  单帧深度 + 彩色 -> 按法线识别墙面/地面/天花板平面 -> 把新材质按平面坐标(UV)投影回去
  -> 实时 AR 画面（墙变壁纸、地变地板）。
几何完全不变（物体大小/相对关系不动），只换材质和 UV。

用法：python ar_material.py [--seconds 30] [--no-window]
键盘：1-5 切换材质，ESC 退出。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def make_textures() -> dict:
    """程序生成材质纹理（避免外部图片依赖）。"""
    import cv2

    tex = {}
    # 1) 砖墙
    brick = np.full((512, 512, 3), (180, 180, 185), np.uint8)
    bh, bw = 40, 80
    for row in range(0, 512, bh):
        off = (bw // 2) if (row // bh) % 2 else 0
        for col in range(-bw, 512 + bw, bw):
            x0, y0 = col + off, row
            cv2.rectangle(brick, (x0 + 2, y0 + 2), (x0 + bw - 4, y0 + bh - 4),
                          (110, 130, 160), -1)
            cv2.rectangle(brick, (x0 + 2, y0 + 2), (x0 + bw - 4, y0 + bh - 4),
                          (160, 170, 190), 1)
    tex["brick"] = brick
    # 2) 木纹地板
    wood = np.zeros((512, 512, 3), np.uint8)
    for i in range(512):
        shade = int(120 + 40 * np.sin(i * 0.05) + 15 * np.sin(i * 0.31))
        wood[i, :] = (shade // 2, shade // 3, shade // 6)
    for row in range(0, 512, 64):
        cv2.line(wood, (0, row), (512, row), (60, 40, 20), 2)
    tex["wood"] = wood
    # 3) 星空
    rng = np.random.default_rng(0)
    star = np.zeros((512, 512, 3), np.uint8)
    star[:] = (10, 8, 25)
    for _ in range(800):
        x, y = rng.integers(0, 512, 2)
        b = int(rng.integers(120, 255))
        star[y, x] = (b, b, b)
    tex["stars"] = star
    # 4) 棋盘
    chk = np.zeros((512, 512, 3), np.uint8)
    for y in range(0, 512, 64):
        for x in range(0, 512, 64):
            chk[y:y + 64, x:x + 64] = (235, 235, 235) if ((x // 64 + y // 64) % 2) else (60, 60, 60)
    tex["checker"] = chk
    # 5) 纯色（可换颜色）
    tex["flat"] = np.full((512, 512, 3), (40, 60, 90), np.uint8)
    return tex


def planarize(depth: np.ndarray, fx, fy, cx, cy, max_depth=4.0):
    """深度 -> 相机系点云 + 法线（相机系 X右/Y下/Z前）。"""
    import cv2
    H, W = depth.shape
    # 深度中值滤波（去噪，法线更稳）
    depth = depth.copy()
    try:
        valid0 = depth > 0
        d8 = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
        d8 = cv2.medianBlur(d8, 5).astype(np.float32) / 1000.0
        depth = np.where(valid0, d8, 0)
        # 中值滤波可能抹掉边缘，用原深度恢复边缘区（梯度大的地方）
        gx0 = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        edge = gx0 > 0.05
        depth[edge] = 0
    except Exception:
        pass
    yy, xx = np.mgrid[0:H, 0:W]
    valid = (depth > 0.15) & (depth <= max_depth)
    z = depth.copy()
    X = (xx - cx) * z / fx
    Y = (yy - cy) * z / fy
    pc = np.stack([X, Y, z], axis=-1).astype(np.float32)
    # 法线（深度一阶差分近似：叉积梯度）
    dzdx = np.gradient(depth, axis=1)
    dzdy = np.gradient(depth, axis=0)
    n = np.stack([-dzdx / fx * z * 0 + dzdx * 0 - (z / fx) * 0 - dzdx * 1.0 / 1.0,
                  np.zeros_like(z), np.ones_like(z)], axis=-1)
    # 简化：用 3D 梯度叉积（邻像素差分）
    gx = np.zeros_like(pc)
    gy = np.zeros_like(pc)
    gx[:, :-1] = pc[:, 1:] - pc[:, :-1]
    gy[:-1, :] = pc[1:, :] - pc[:-1, :]
    nrm = np.cross(gx, gy)
    norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = nrm / np.maximum(norm, 1e-8)
    # 朝向相机（相机在原点，法线应指向 -Z 侧）
    flip = nrm[..., 2] > 0
    nrm[flip] *= -1
    nrm[~valid] = 0
    return pc, nrm, valid


def detect_planes(pc, nrm, valid, cfg):
    """按法线分类：地面(朝上=相机系-Y)、天花板(朝下=+Y)、墙(水平法线)。返回 [{normal, d, mask}]。"""
    H, W = pc.shape[:2]
    planes = []
    # 地面/天花板：法线竖直 + 位置区分（相机系 Y 向下 -> 地面点 Y>0，天花板 Y<0）
    vertical = valid & (np.abs(nrm[..., 1]) > 0.6)
    masks = {}
    if vertical.any():
        ys = pc[..., 1][vertical]
        masks["floor"] = vertical & (pc[..., 1] > 0.0) & (np.abs(nrm[..., 1]) > 0.6) & (nrm[..., 1] > 0) \
            if False else (vertical & (pc[..., 1] > 0.0))
        masks["ceiling"] = vertical & (pc[..., 1] <= 0.0)
    masks["wall"] = valid & (np.abs(nrm[..., 1]) < 0.5)
    for name, m in masks.items():
        if int(m.sum()) < cfg["min_pixels"]:
            continue
        pts = pc[m]
        if len(pts) > 20000:
            idx = np.random.choice(len(pts), 20000, replace=False)
            pts_s = pts[idx]
        else:
            pts_s = pts
        # RANSAC（随机 3 点平面）
        best_n, best_d, best_cnt = None, None, -1
        rng = np.random.default_rng(12345)
        for _ in range(120):
            i3 = rng.integers(0, len(pts_s), 3)
            p0, p1, p2 = pts_s[i3]
            nvec = np.cross(p1 - p0, p2 - p0)
            nn = np.linalg.norm(nvec)
            if nn < 1e-6:
                continue
            nvec = nvec / nn
            dd = -float(nvec @ p0)
            cnt = int((np.abs(pts_s @ nvec + dd) < cfg["plane_thresh"]).sum())
            if cnt > best_cnt:
                best_cnt, best_n, best_d = cnt, nvec, dd
        if best_n is None:
            continue
        # 用内点做最小二乘精修
        n0, d0 = best_n, best_d
        for _ in range(3):
            dist = np.abs(pts @ n0 + d0)
            inl = dist < cfg["plane_thresh"]
            if int(inl.sum()) < 50:
                break
            mean = pts[inl].mean(axis=0)
            cov = (pts[inl] - mean).T @ (pts[inl] - mean) / inl.sum()
            try:
                evals, evecs = np.linalg.eigh(cov)
                n0 = evecs[:, 0]
            except Exception:
                break
            d0 = -float(mean @ n0)
        dist_all = np.abs(pc @ n0 + d0)
        m2 = valid & (dist_all < cfg["plane_thresh"] * 1.5)
        if int(m2.sum()) < cfg["min_pixels"]:
            continue
        planes.append(dict(name=name, normal=n0.astype(np.float32), d=float(d0),
                           mask=m2, count=int(m2.sum())))
    return planes


def apply_material(color, pc, planes, tex, mode_idx, light_adapt=True):
    """把材质投影到平面像素（平面坐标 -> UV -> 纹理采样）。"""
    import cv2

    out = color.copy()
    th, tw = tex.shape[:2]
    # 每个平面：构造平面基向量（e1,e2）
    for pl in planes:
        n = pl["normal"].astype(np.float64)
        # e1: 与法线正交且尽量水平（墙） / X 方向（地）
        if abs(n[1]) > 0.7:  # 地/天花板
            e1 = np.array([1.0, 0.0, 0.0])
        else:  # 墙
            e1 = np.array([0.0, 1.0, 0.0])
        e1 = e1 - n * float(np.dot(e1, n))
        e1 /= max(np.linalg.norm(e1), 1e-8)
        e2 = np.cross(n, e1)
        m = pl["mask"]
        pts = pc[m].astype(np.float64)
        u = pts @ e1
        v = pts @ e2
        # 贴图比例（1m 对应多少像素）
        scale = 256.0 / 1.0  # 每米 256 像素
        ui = (u * scale).astype(np.int32) % tw
        vi = (v * scale).astype(np.int32) % th
        sample = tex[vi, ui].astype(np.float32)
        if light_adapt:
            # 保留原图光照（亮度调制）：材质 × (原图亮度/局部平均亮度)
            orig = color[m].astype(np.float32)
            lum = orig.mean(axis=1, keepdims=True)
            avg = max(float(np.median(lum)), 1.0)
            factor = np.clip(lum / avg, 0.35, 1.6)
            sample = sample * factor
        out[m] = np.clip(sample, 0, 255).astype(np.uint8)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--tex", default="brick", help="初始材质: brick/wood/stars/checker/flat")
    ap.add_argument("--seg-every", type=int, default=2, help="每 N 帧做一次语义分割")
    args = ap.parse_args()

    import cv2
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[ar] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    # 语义分割（SegFormer ADE20K：wall/floor/ceiling）
    seg_model = None
    seg_proc = None
    seg_pred = None
    raw_mean = np.array([0.485, 0.456, 0.406], np.float32)
    raw_std = np.array([0.229, 0.224, 0.225], np.float32)
    SEG_CLASSES = {"wall": 0, "floor": 3, "ceiling": 5}

    def load_seg():
        nonlocal seg_model, seg_proc
        if seg_model is not None:
            return
        try:
            import torch
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
            try:
                seg_proc = SegformerImageProcessor.from_pretrained(
                    "nvidia/segformer-b0-finetuned-ade-512-512")
            except Exception:
                seg_proc = None
            seg_model = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/segformer-b0-finetuned-ade-512-512").to("cuda").eval()
            print("[ar] 语义分割模型已加载", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[ar] 语义分割不可用（回退几何平面）: {exc!r}", flush=True)
            seg_model = None

    def seg_infer(rgb):
        nonlocal seg_pred
        if seg_model is None:
            return None
        try:
            import torch
            img = cv2.resize(rgb, (512, 512)).astype(np.float32) / 255.0
            x = torch.from_numpy(((img - raw_mean) / raw_std).transpose(2, 0, 1)[None]).to("cuda")
            with torch.no_grad():
                out = seg_model(pixel_values=x)
                logits = torch.nn.functional.interpolate(out.logits, size=rgb.shape[:2],
                                                         mode="bilinear", align_corners=False)
                return logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        except Exception:
            return None

    texs = make_textures()
    names = list(texs.keys())
    cur = names.index(args.tex) if args.tex in names else 0
    cfg = dict(min_pixels=4000, plane_thresh=0.035)
    smooth = {}  # 平面参数时间平滑
    win = "Oasis AR Material (original | materialized)  [1-5 tex, ESC quit]"
    print(f"[ar] AR 材质替换启动（材质: {names[cur]}）", flush=True)
    # 预加载语义模型（首次 ~20 秒；之后缓存秒开）
    print("[ar] 加载语义分割模型...", flush=True)
    load_seg()

    t0 = time.perf_counter()
    n = 0
    frames = []
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = np.asarray(pkt["depth"], dtype=np.float32) / 1000.0
            color = np.asarray(pkt.get("color_rgb"))
            if color is None:
                continue
            pc, nrm, valid = planarize(depth, fx, fy, cx, cy)
            # 语义分割（隔帧推理，缓存）
            if n % max(1, args.seg_every) == 0:
                load_seg()
                sp = seg_infer(color)
                if sp is not None:
                    seg_pred = sp
            # 语义平面：对 wall/floor/ceiling 语义 mask 内点做平面拟合（几何精修）
            planes = []
            if seg_pred is not None:
                for name, cid in SEG_CLASSES.items():
                    m0 = (seg_pred == cid) & valid
                    if int(m0.sum()) < cfg["min_pixels"]:
                        continue
                    remaining = pc[m0].astype(np.float64)
                    rem_xy = np.argwhere(m0)  # 像素索引（用于 mask 回填）
                    for _plane_idx in range(3):
                        if len(remaining) < 2000:
                            break
                        pts = remaining
                    if len(pts) > 15000:
                        idx = np.random.choice(len(pts), 15000, replace=False)
                        pts_s = pts[idx]
                    else:
                        pts_s = pts
                    # RANSAC 主平面（多面墙时取最大面）
                    best_n, best_d, best_cnt = None, None, -1
                    rng = np.random.default_rng(42)
                    for _ in range(150):
                        i3 = rng.integers(0, len(pts_s), 3)
                        p0, p1, p2 = pts_s[i3]
                        nvec = np.cross(p1 - p0, p2 - p0)
                        nn = np.linalg.norm(nvec)
                        if nn < 1e-6:
                            continue
                        nvec = nvec / nn
                        dd = -float(nvec @ p0)
                        cnt = int((np.abs(pts_s @ nvec + dd) < cfg["plane_thresh"] * 2).sum())
                        if cnt > best_cnt:
                            best_cnt, best_n, best_d = cnt, nvec, dd
                    if best_n is None:
                        continue
                    n0, d0 = best_n, best_d
                    # 内点精修（3 轮）
                    for _ in range(3):
                        dist = np.abs(pts @ n0 + d0)
                        inl = dist < cfg["plane_thresh"] * 2
                        if int(inl.sum()) < 50:
                            break
                        mean = pts[inl].mean(axis=0)
                        cov = (pts[inl] - mean).T @ (pts[inl] - mean) / inl.sum()
                        try:
                            evals, evecs = np.linalg.eigh(cov)
                            n0 = evecs[:, 0]
                        except Exception:
                            break
                        d0 = -float(mean @ n0)
                        # 该平面的全图像素 mask（限本语义区域）
                        dist_m = np.abs(pc[m0].astype(np.float64) @ n0 + d0)
                        inl_idx = np.argwhere(m0)[dist_m < cfg["plane_thresh"] * 2]
                        m_plane = np.zeros_like(m0)
                        if len(inl_idx):
                            m_plane[inl_idx[:, 0], inl_idx[:, 1]] = True
                        if int(m_plane.sum()) < 2000:
                            break
                        planes.append(dict(name=name, normal=n0.astype(np.float32), d=float(d0),
                                           mask=m_plane, count=int(m_plane.sum())))
                        # 从剩余点中移除该平面内点（多点平面时更准）
                        rem_mask = dist_m >= cfg["plane_thresh"] * 2
                        remaining = pc[m0][rem_mask].astype(np.float64) if rem_mask.any() else np.zeros((0, 3))
            if not planes:
                planes = detect_planes(pc, nrm, valid, cfg)
            # ===== 深度约束（关键）：语义 mask 用深度几何一致性 + 深度边缘保护过滤 =====
            try:
                dgx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
                dgy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
                dgx2 = np.abs(np.diff(depth, axis=1, append=depth[:, -1:]))
                dgy2 = np.abs(np.diff(depth, axis=0, append=depth[-1:, :]))
                edge_mask = ((dgx > 0.04) | (dgy > 0.04) | (dgx2 > 0.04) | (dgy2 > 0.04))
                # 边缘保护：物体轮廓处不替换（材质不跨对象边界）
                for pl in planes:
                    nvec = pl["normal"].astype(np.float64)
                    dist_all = np.abs(pc.astype(np.float64) @ nvec + pl["d"])
                    # 深度一致性：像素 3D 点必须靠近拟合平面（挡住材质的物体深度不符 -> 排除）
                    pl["mask"] = (pl["mask"] & valid & (dist_all < max(0.08, cfg["plane_thresh"] * 3.0))
                                  & (~edge_mask))
            except Exception:
                pass
            # 几何扩张（可选）：语义漏检但几何吻合的像素也纳入（填补缝隙）
            if seg_pred is not None and planes:
                try:
                    sem_any = np.zeros((H, W), dtype=bool)
                    for cid in SEG_CLASSES.values():
                        sem_any |= (seg_pred == cid)
                    for pl in planes:
                        nvec = pl["normal"].astype(np.float64)
                        dist_all = np.abs(pc.astype(np.float64) @ nvec + pl["d"])
                        geo_ok = valid & (dist_all < cfg["plane_thresh"] * 2.0) & (~edge_mask)
                        pl["mask"] = pl["mask"] | (geo_ok & (~sem_any))
                except Exception:
                    pass
            # 时间平滑（平面法线/偏移 EMA，减少闪烁）
            for pl in planes:
                key = pl["name"]
                if key in smooth:
                    prev_n, prev_d = smooth[key]
                    if float(np.dot(prev_n, pl["normal"])) > 0.9:
                        pl["normal"] = (0.7 * prev_n + 0.3 * pl["normal"]).astype(np.float32)
                        pl["normal"] /= max(np.linalg.norm(pl["normal"]), 1e-8)
                        pl["d"] = 0.7 * prev_d + 0.3 * pl["d"]
                smooth[key] = (pl["normal"].copy(), float(pl["d"]))
            out = apply_material(color, pc, planes, texs[names[cur]], cur)
            # 叠加平面提示
            overlay = out.copy()
            for pl in planes:
                overlay[pl["mask"]] = (overlay[pl["mask"]].astype(np.float32) * 0.92).astype(np.uint8)
            out = overlay
            n += 1
            if n % 30 == 0:
                frames.append(out.copy())
            if not args.no_window:
                canvas = np.hstack([cv2.cvtColor(color, cv2.COLOR_RGB2BGR),
                                    cv2.cvtColor(out, cv2.COLOR_RGB2BGR)])
                canvas = cv2.resize(canvas, (1280, 400), interpolation=cv2.INTER_AREA)
                fps = n / max(time.perf_counter() - t0, 1e-9)
                cv2.putText(canvas, f"fps={fps:.1f} tex={names[cur]} planes={[p['name'] for p in planes]}",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(win, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    cur = min(key - ord("1"), len(names) - 1)
                    print(f"[ar] 切换材质: {names[cur]}", flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[ar] 异常: {exc!r}", flush=True)
        traceback.print_exc()
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            sc.close()
        except Exception:
            pass
        # 保存样例帧
        out_dir = ROOT / "tree" / "ARMaterial" / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(frames[:3]):
            cv2.imencode(".jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))[1].tofile(
                str(out_dir / f"materialized_{i}.jpg"))
        print(f"[ar] 结束：{n} 帧，样例保存到 {out_dir}", flush=True)
        sys.stdout.flush()
        import os
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
