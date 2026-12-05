# Oasis —— 双轨基础模型（M1+M2+M3+M4）

设计：[../docs/头号玩家大空间系统设计_v0.3_双轨.md](../docs/头号玩家大空间系统设计_v0.3_双轨.md)

## 结构

```
tree/Oasis/
  oasis_config.py   # 参数（相机/清洗/球压平/TSDF/分块/频率）
  core.py           # FrameSource(采集+清洗+球压平/锐化) / PoseEstimator(ICP) /
                    # FastTrack(织布+顶点色) / PersistentTrack(分块TSDF+增量MC+关键帧纹理)
  store.py          # 分块存储（chunks：tsdf/weight/mesh.ply(带色)/meta + manifest）
  main.py           # 双轨入口（vis / headless）
  renderer.py       # M4 漫游渲染器（加载双轨 mesh + 顶点色 + 简化 + fps）
  run_oasis.bat     # 一键：实时双轨（织布预览 + 持久轨融合）
  run_oasis_view.bat# 一键：漫游渲染（加载已导出模型）
  output/           # fast.ply / persist.ply / chunks/ / stats.json
```

## 已完成能力

| 里程碑 | 内容 | 状态 |
|---|---|---|
| M1 | 双轨骨架（采集/清洗/位姿 → 织布预览 + 分块 TSDF 融合） | ✅ |
| M2 | 分块持久化（chunk 存/读 + manifest） | ✅（读回验证通过） |
| M3 | 纹理（快速轨顶点色融合 + 持久轨关键帧投影） | ✅ |
| M4 | 渲染漫游（顶点色显示 + LOD 简化 + fps） | ✅（`run_oasis_view.bat`） |

## 用法

```bash
# 实时双轨（相机）：织布实时显示 + 持久轨后台融合；关窗自动导出+存盘
run_oasis.bat

# 无窗口跑 15 秒：导出 fast.ply / persist.ply + chunks
python main.py --mode headless --seconds 15 --out output --save-chunks output/chunks

# 漫游渲染（加载已导出模型，鼠标旋转/缩放/平移）
run_oasis_view.bat
# 或只看持久层：python renderer.py --persist-only
```

## 实测（100 帧）

| 项 | 结果 |
|---|---|
| 快速轨 | ~1.6 万顶点/7.9 万三角（带顶点色） |
| 持久轨 | ~7.3 万顶点/14.9 万三角（带顶点色），约 240 块 |
| 分块存储 | 约 240 chunk（tsdf/weight/mesh/meta）+ manifest，读回验证通过 |
| 融合耗时 | 点基 TSDF ~180ms/次（已降频：fuse_every=10） |

## 已知限制 / 下一步

- 持久轨融合较慢（点基 TSDF）→ 可换 VBG CPU 分块（14ms）；
- 纹理为顶点色（非图集/PBR）；
- 30fps 渲染需在真实窗口测（renderer 已加简化）；
- M5：MCU 采集端；M6：物理（Jolt）+ 放置。
