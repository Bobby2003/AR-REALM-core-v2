# 键盘桌面换材质与三件同屏

这是 [Issue #1](https://github.com/Bobby2003/AR-REALM-core-v2/issues/1) 的离线预览。目标为放白色键盘和黑色鼠标的右手桌面，保留邻接的笔记本桌、桌腿、支架和台面物件。默认读取 `chair_666` 片段的第 640–700 帧。

## 在仓库根目录运行

使用项目已有的 NumPy、OpenCV 和贴图。每次指定新目录。

```shell
python Relight/desk_preview.py --out Relight/outputs/desk_oak
python Relight/desk_preview.py --finish slate --require-depth --out Relight/outputs/desk_slate
python Relight/desk_preview.py --scene --out Relight/outputs/desk_scene
```

- `oak` 使用仓库木纹，减弱原始贴图里的地板拼缝。`slate` 用已有纹理的明暗细节调成冷灰石纹。
- `--scene` 同时调用转椅和杯子预览。三项分别从同一张原图定位，按桌面、椅子、杯子顺序叠加。适用于当前三个目标互不遮挡的片段，不能替代任意场景的联合深度合成。
- `--clip` 可传同一场景的其他连续 RGB-D 小包，格式见 `export_object_clip.py`。

每帧 `-compare.png` 左侧为原图，右侧为换装结果。`-mask.png` 始终只表示桌面。绿色为实测支持，蓝色为紧邻实测桌面的缺测推断，红色为测得更近的前景，黑色为其余区域。严格模式 `--require-depth` 保留缺测像素。查看 `review.json` 可核对逐帧桌面改动和可选的椅子、杯子改动数，重叠区域不能直接相加。

## 方法和复核

- 在 TUM 世界坐标中估计右桌平面和边界，射线交点决定纹理坐标。用桌面前缘空白区估计每帧深度偏差，补偿最多 2 cm。缺少足够实测支持时保留整张原图。
- 结合颜色、线状暗纹与离面距离筛选桌面，单独保留接近桌面高度的键盘区域。每块区域都须有实测支持。默认允许在相连区域内延伸到距实测像素约 70 px 以内的缺测区。沿用原图明暗，并在物件边缘近似接触暗化。
- 重点检查 640 的便签、鼠标和电线，650 的键盘边缘，666 的桌面交界、花盆和饮料罐，690–700 的运动模糊。饱和白色、细线、深度缺失和同色物件可能出现少量残边或误染，严格模式可能在传感器无深度的右缘留下白色。没有整桌移除、补洞或物理重光。
- 在 `Relight` 目录运行 `python -W error -m unittest test_desk_preview`。参照点和掩码外的逐像素检查不能证明整幅图分割正确。公开片段仅作开发验证。
