# 多角度优化路线合成（Round 100）

来源：`opt_gpu.md` / `opt_algo.md` / `opt_lang.md`（三子 agent 独立实测）+ 领队基线（干净起步 23.7 fps；GPU 11%；相机上限 30 fps）。

## 结论：不整体换 Rust/汇编；走「GPU 化发布链 + 回环节流 + numba worker 内核 + 回退状态机」

| 优先 | 动作 | 依据（实测） | 预期 |
|---|---|---|---|
| P0-a | 主进程 GPU marching cubes（numba.cuda，修好 rt3d_mc 三 bug）+ GPU 顶点色 → 发布只传 V/F/C（~2 MB） | GPU MC 1.5 ms / 边界边 4、非流形 0；顶点色 0.23 ms vs numpy 195 ms；skimage 170–200 ms、子体积 .cpu()+pickle 20–44 MB | 发布 mesh 57–132 ms → ~3 ms；worker mc 200 ms → ~0；主循环省 ~5 ms/帧 |
| P0-b | 回环节流：worker 里发布优先；回环（match_pose/PoseGraph）预算 + 负缓存 + 拆独立进程 | 实测回环风暴 1934 拒 2 受 → worker 饿死 10.5 min、发布停摆 | 消除长扫描停摆/延迟尖峰 |
| P0-c | 里程计回退状态机：legacy 轻量（更小分辨率/更少迭代）、连续失败才回退、不可靠帧不融合 | legacy 使 track 8.8→59.6 ms、fps 24→13.6（今天重启也复现 fb=1.0、track 58 ms） | track 回到 ~9 ms |
| P0-d | worker numba 内核：classify 86→21 ms、三线性 30.5→0.2 ms、CSR 平滑 14→1.4 ms、PlaneTexturer.update 9.2→0.1 ms；export 改算法（跳 alpha=0 外推、少 blur） | opt_lang 实测 | worker 每 publish 省 ~100 ms+；exp 218→~20 ms |
| P0-e | fuse：颜色累积/TSDF 合并 kernel + pinned 异步拷贝 | fuse 8.1 ms；pinned D2H 9–12.5 GB/s | fuse → ~2 ms |
| P1 | 帧率余量：目标主循环 ≤33 ms（相机 30 fps）；必要时输出端插帧 | 相机上限 30 | ~28–30 fps |
| P1 | 质量（以假乱真）：r/t/v 窗/alpha mask/参数化几何/物理重光（见 acceptance_report8/final） | 验收 r/v/t ≈4.3/10 | 验收分数提升 |

## 不采用
- 全量 Rust/汇编重写（无工具链，收益低于 numba/CUDA；C DLL 留作兜底）。
- GPU AO（质量 corr 0.20–0.38 不佳）、Open3D CUDA odom（7.82 ms 无加速）、cuPy/cv2-CUDA（不可用）。
