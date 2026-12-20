# 中间窗改装预览

这是 [Issue #1](https://github.com/Bobby2003/AR-REALM-core-v2/issues/1) 的离线几何验证。用一组固定在 TUM `fr1_room` 世界坐标中的实体框条覆盖原窗扇，保留开口里的原始百叶、玻璃和亮度。输入为相机照片，结果单独输出，不改动在线管线、3DGS 或原有评分。

## 直接用仓库样本

在仓库根目录运行，需要已有的 NumPy 和 OpenCV，不需要 GPU、模型或完整数据集。每次使用新输出目录。

```shell
python Relight/window_preview.py --out Relight/outputs/ivory
python Relight/window_preview.py --style transom --finish graphite --out Relight/outputs/graphite
```

`--style` 可选 `single`（无分格）、`cross`（十字，默认）或 `transom`（上亮窗）。`--finish` 可选 `ivory`（默认）或 `graphite`。

先看 `v22-1200-compare.png`，左侧是原图，右侧是改装预览。再对照 1203 的俯仰变化和 1000、1004 的斜视裁切。每帧还输出 `-rgb.png` 和 `-mask.png`，并打印各类像素数。

| 掩码颜色 | 判定 | 输出 |
|---|---|---|
| 黑 | 未命中框条 | 原图 |
| 红 | 实测深度比框条交点近超过 2 cm | 保留前景 |
| 绿 | 有深度，未检出更近的前景 | 显示框条 |
| 蓝 | 无深度或深度为零 | 默认显示框条，指定 `--require-depth` 时保留原图 |

v22 归档只有 JPEG 和拍摄参数，命中区全部标蓝。此时无法验证遮挡，例如斜视下框条会覆盖部分拉绳。使用 `--require-depth` 时这四张归档照片应逐像素不变。

## 导出和核对 RGB-D 片段

有原始数据的一方在本地运行以下命令。导出器读取 `temp/tum/fr1_room_52full.npz` 以及同目录下的 `splat/train_cache.npz`、`splat/test_cache.npz`。可以用 `--root` 指向其他位置的同一数据目录。

```shell
python Relight/export_object_clip.py --start 1170 --end 1230 --out Relight/outputs/window.npz
python Relight/window_preview.py --clip Relight/outputs/window.npz --out Relight/outputs/window
python Relight/window_preview.py --clip Relight/outputs/window.npz --require-depth --out Relight/outputs/strict
```

范围包含首尾，原始数组下标保存在 `idx`。文件包含 RGB 顺序的 `rgb`、毫米单位的 `depth`、相机到世界的 `poses`、`K=[fx,fy,cx,cy]` 和 `split`。导出器核对内参和逆位姿，按缓存实际索引区分 train、test、unused。读取时会分别解压整份 RGB 和深度数组，要预留内存。归档序号与数据下标不能直接互换，每组图使用自己的位姿。

请检查窗下沿和拉绳是否错位，记录蓝色缺测区与红色前景，比较连续帧中格条滑移。反馈时可只提供这些输出与问题帧号，不必上传整套数据。已用于开发的视角不能当独立盲评。

## 几何与限制

从 `out/stream/v22/1200.json` 取墙面法线与重力方向，按该帧外框四角约 (148,20)、(429,28)、(414,290)、(149,279) 反投影到墙面，近似得到 1.40 × 1.35 m 的矩形。脚本中 `CENTER` 和 `AXES` 固定这一近似标注。框条向室内凸出 55 mm。每个相机用自身内参和位姿求最近的射线与长方体交点，用相机 z 和同像素深度比较。倒角、局部亮度和模糊用于近似显示。

标注只适用于这一坐标系，旧框边缘可能露出。尚未做自动实例识别、完整旧物移除、背景补洞、物理重光或接触阴影。不得用这组图片替代实时验收。

在 `Relight` 目录运行测试。

```shell
python -W error -m unittest test_export_object_clip test_window_preview test_stream_room test_scan_or_replay
```
