# 键盘桌整桌模型

[Issue #1](https://github.com/Bobby2003/AR-REALM-core-v2/issues/1) 的离线相机视角预览。保持键盘、鼠标、显示器等物件原来的支撑高度，给右手桌换上厚桌板、三抽柜、金属拉手、内收底座和另一端的落地侧板。原有[桌面材质与桌椅杯同屏](DESK_PREVIEW.md)可单独运行。

| 橡木与深绿柜身 | 灰石与炭灰柜身 |
|---|---|
| ![橡木整桌模型](out/objects/desk_model_v1/oak-model.png) | ![灰石整桌模型](out/objects/desk_model_v1/slate-model.png) |

上图为合成机位的几何检查图。真实相机片段只拍到部分桌体，先看 [640 柜体与地面](out/objects/desk_model_v1/oak-640.png)、[652 抽屉与侧边](out/objects/desk_model_v1/slate-652.png) 和 [666 靠近桌角](out/objects/desk_model_v1/oak-666.png)。左侧为原图，右侧为结果。

## 运行

在仓库根目录使用现有 NumPy 和 OpenCV。默认读取 `temp/tum/samples/chair_666/chair_clip_640_700.npz`。每次指定新目录。

```shell
python Relight/desk_model.py --out Relight/outputs/model_oak
python Relight/desk_model.py --finish slate --out Relight/outputs/model_slate
python Relight/desk_model.py --finish slate --require-depth --out Relight/outputs/model_strict
```

`--clip` 接受同一场景、同一坐标系的导出片段。`model.png` 显示孤立模型，`*-compare.png` 和 `*-mask.png` 对应相机帧。可在 `Relight` 下运行 `python -W error -m unittest test_desk_model`。

## 几何与遮挡

1. 复用桌面预览的世界平面、训练视角支持和物件掩码。取桌面投影在世界坐标中的 x、z 为横纵坐标，沿法向向下量高度。根据开发片段的前缘和地板深度估计桌高约 733 mm，模型桌板厚 55 mm。左侧抽柜向内退让，为插排和线缆留空间。
2. 对顶面之外的射线，求桌板侧边、柜体、三块抽屉面板、拉手、底座和右端侧板的最近交点。比模型近超过 2 cm 的实测物体优先保留。原桌沿可能挡住新的侧边，仅在已知前缘范围内、靠近支撑平面且未被桌面掩码标红时允许替换。此类像素单独标为 RGB (0,0,192)。用照片估计色偏并匹配柔焦与噪点。
3. 只在实测高度距地板不超过 32 mm 的暖色地面候选区加接触阴影。缺测处不加地面阴影。严格模式保留推断像素，当结构投影中缺测和旧边缘推断合计超过 4% 时整组跳过桌体，仍允许原有桌面独立通过检查。

## 复测与限制

在 `c7429af` 的桌面 v3 上复测 61 帧，详见[三份逐帧报告](out/objects/desk_model_v1/)。更换桌面渲染版本后，材质层的掩码和计数可能变化。

| 组合 | 有改动帧 | 含新桌体帧 | 改动像素 | 推断改动 | 保护区改动 |
|---|---:|---:|---:|---:|---:|
| 橡木、灰石各自 | 61 | 61 | 3,773,920 | 816,944 | 0 |
| 严格灰石 | 11 | 0 | 293,389 | 0 | 0 |

报告中的 `structure` 和 `shadow` 分别记录结构和地面阴影的合成范围。`old_edge` 统计结构中替换旧桌沿的推断像素。普通模式每种材质合计 669,695 个结构像素，其中 210,665 个属于旧桌沿推断。`changed` 统计包含桌面在内的最终 RGB 变化。`inferred_changes` 覆盖所有蓝色区域的改动。`protected_changes` 包含红色、黑色及严格模式下的蓝色区域，非零时程序报错。

**当前范围**　模型覆盖原桌在照片中的可见区域。没有从 3DGS 中删除旧桌、补出不可见背景或移动桌上物件。抽屉和支撑结构是新设计，右侧板在公开片段中基本出画，无法用这些照片验证全部支点。原桌面掩码比新桌板稍宽，前缘超出新几何轮廓的部分沿用原桌面换色，旧桌角仍可能露出窄边。柜体可能遮住后方插排，缺深度的细线也可能被盖住。严格模式仅 679–689 帧保留桌面换材质，不能用它展示完整桌体。公开片段用于开发，尚未独立评分。
