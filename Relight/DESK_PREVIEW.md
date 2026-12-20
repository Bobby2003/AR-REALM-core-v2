# 键盘桌面换材质与三件同屏

这是 [Issue #1](https://github.com/Bobby2003/AR-REALM-core-v2/issues/1) 的离线预览。目标为放白色键盘和黑色鼠标的右手桌面，保留邻接的笔记本桌、桌腿、支架和台面物件。默认读取 `chair_666` 片段的第 640–700 帧。

## 在仓库根目录运行

使用项目已有的 NumPy、OpenCV 和贴图。每次指定新目录。

```shell
python Relight/desk_preview.py --out Relight/outputs/desk_oak
python Relight/desk_preview.py --finish slate --out Relight/outputs/desk_slate
python Relight/desk_preview.py --finish slate --require-depth --out Relight/outputs/desk_strict
python Relight/desk_preview.py --scene --out Relight/outputs/desk_scene
```

- `oak` 从仓库木纹提取明暗细节，去掉橙色底色并压低拼缝对比度。`slate` 用固定种子的多尺度噪声合成灰石的云纹和矿物颗粒。两者沿桌面坐标采样，按原图匹配亮度、色偏、焦外模糊和噪点。
- `--scene` 同时调用转椅和杯子预览。三项分别从同一张原图定位，按桌面、椅子、杯子顺序叠加。适用于当前三个目标互不遮挡的片段，不能替代任意场景的联合深度合成。
- `--clip` 可传同一场景的其他连续 RGB-D 小包，格式见 `export_object_clip.py`。

每帧 `-compare.png` 左侧为原图，右侧为换装结果。`-mask.png` 始终只表示桌面的候选区。绿色为实测支持，蓝色为缺测或后缘深度错位推断，红色为测得更近的前景，黑色为其余区域。`review.json` 在叠加椅子、杯子前统计桌面改动。`inferred_changes` 包含缺测改动 `missing_depth_changes` 和后缘推断改动，`protected_changes` 应为零。椅子、杯子单独计数。

## 方法和复核

- 在 TUM 世界坐标中估计右桌平面和边界，射线交点决定纹理坐标。用桌面前缘空白区估计每帧深度偏差，补偿最多 2 cm。缺少足够实测支持时保留整张原图。
- 用键盘前缘的暗线修正近似共面的键盘轮廓，单独保留显示器下方纸张、便签和线缆。物件周围在桌面一侧叠加近似接触阴影。每个连通区域都须有实测支持。默认允许延伸到距实测像素约 70 px 以内的缺测区。后缘 RGB 和深度错位时，只在桌面边界内向较远的深度台阶延伸约 13 px，仍保留近处遮挡。
- 严格模式 `--require-depth` 只改绿色像素。为防止右侧大块留白，若全部候选缺测面积超过实测支持面积的 10%，或可延伸的缺测面积超过实测支持面积的 6%，整帧跳过桌面换装，仍输出掩码。公开片段中仅 679–689 连续 11 帧符合条件，其余 50 帧桌面保持原图。需要连续查看石纹时用普通 `--finish slate`。
- [v2 对照与记录](out/objects/desk_v2/)覆盖木纹、石纹、严格石纹和三件同屏。重点检查 640 的便签、鼠标和电线，650 的键盘边缘，666 的桌面交界，684 的石纹，690–700 的运动模糊。深度和 RGB 错位处仍可能出现窄白边、细线误染和后缘轻微偏移。严格模式进出有切换，不能代表完整连续效果。没有整桌移除、补洞或物理重光。
- 在 `Relight` 目录运行 `python -W error -m unittest test_desk_preview`。参照点和掩码外的逐像素检查不能证明整幅图分割正确。公开片段仅作开发验证。
