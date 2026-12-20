# 中间窗改装预览

这是 [Issue #1](https://github.com/Bobby2003/AR-REALM-core-v2/issues/1) 的离线几何验证。用固定在 TUM `fr1_room` 世界坐标中的实体框条覆盖原窗扇，并改装中央窗两侧共用的木立柱。默认保留原玻璃和百叶，可单独为中央窗加装木百叶或布帘。相邻窗扇保持原样。输入为相机照片，结果单独输出，不改动在线管线、3DGS 或原有评分。

## 在仓库中复测 61 帧 RGB-D

在仓库根目录运行，需要已有的 NumPy 和 OpenCV，不需要 GPU、模型或完整数据集。每次使用新输出目录。

```shell
python Relight/calibrate_window.py
python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --out Relight/outputs/sample
python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --require-depth --out Relight/outputs/sample_strict
python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --style transom --finish graphite --out Relight/outputs/sample_graphite
```

标定脚本打印参数供复核，不会改写源码。预览使用固定参数，不需要逐帧标定。从 `1198-train-compare.png` 和 `1200-heldout-compare.png` 开始看，左侧是原图，右侧是改装预览。每帧还输出 `-rgb.png` 和 `-mask.png`。

公开样本的帧号和毫米深度来自 `frame_ids` 和 `depth_mm`。保留样本原始的 36 个 train 和 25 个 heldout 标签。此处 heldout 指训练集以外的所有帧，包含正式测试帧和未使用帧，不能将它们全部计入 3DGS 测试集。

## 可选的窗内百叶和布帘 v2

`--blind none` 为默认值，沿用 v3 的窗框预览。选 `walnut` 加装 18 片倾斜的胡桃木百叶和两条织带，选 `linen` 加装六折透光亚麻罗马帘。两者都使用窗扇的标定坐标，保留前方的窗框和分格。建议先用无分格窗检查帘面。

```shell
python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --style single --blind walnut --out Relight/outputs/walnut
python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --style single --finish graphite --blind linen --out Relight/outputs/linen
python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --style single --blind walnut --require-depth --out Relight/outputs/walnut_strict
```

普通换帘模式仍用 v3 的刚性框条和 128 mm 宽度。左右共用立柱各自拟合一条直边，顶部和底部只允许整条压条一起延长，避免逐行追随木色形成波浪。窗套压暗，左侧保留拉绳。通过整窗深度检查后，按完整的框条覆盖缺测区，包括 1200 顶部中央原先超过 84 像素限制的旧木横档。该补齐只用于普通换帘模式，计入缺测推断。

百叶用射线和斜面求交，模拟叶片暗边、受光面和织带投影，按像素覆盖面积估计缝隙透光。布帘按曲面起伏、织线粗细和照片亮度估计透光，压低了亮部和黄色。两者都覆盖旧百叶，没有重建透明玻璃、反射或窗外景物。缺测处可能遮挡细绳，实测近景和边缘噪声可能留下小亮点。

RGB-D 模式先检查窗框。开口内有实测深度的可见像素不足 10%，或入画面积不足完整开口的 30% 时，普通模式直接保留原图。框和帘同时切换，避免半透明重影，切换点仍可察觉。严格模式沿用 v3 窗框保护，开口缺测超过 2.5% 时独立跳过帘面，用于诊断。报告中的 `blind_weight` 为 0 或 1，`blind_changed`、`blind_inferred_changes` 分别为帘面改动和其中的缺测像素数，`blind_skip` 记录帘面覆盖不足。

在 61 帧开发样本上，普通模式两款均在 1182–1206 以完整权重显示，其余 36 帧逐像素保留原图。胡桃木和亚麻帘分别改动 1,036,122 和 1,036,284 个帘面像素，其中约一半依赖推断。严格模式只有 1191–1198 的窗框可用，**全部 61 帧都没有绘制帘面**。见 [胡桃木百叶 1198](out/objects/blinds_v1/walnut-1198.png)、[亚麻帘 1200](out/objects/blinds_v1/linen-1200.png)、[切换前的 1206](out/objects/blinds_v1/walnut-1206.png) 和 [三组报告](out/objects/blinds_v1)。

## 只用 v22 归档照片

```shell
python Relight/window_preview.py --out Relight/outputs/ivory
python Relight/window_preview.py --style transom --finish graphite --out Relight/outputs/graphite
```

`--style` 可选 `single`（无分格）、`cross`（十字，默认）或 `transom`（上亮窗）。`--finish` 可选 `ivory`（默认）或 `graphite`。

先看 `v22-1200-compare.png`，再对照 1203 的俯仰变化和 1000、1004 的斜视裁切。

## 掩码和检查报告

| 掩码颜色 | 判定 | 输出 |
|---|---|---|
| 黑 | 不在合成范围内 | 原图 |
| 红 | 实测深度比框条或帘面交点近超过 2 cm | 保留前景 |
| 绿 | 有深度的候选框条、帘面和通过深度检查的接触阴影 | 通过相应的覆盖检查后显示 |
| 蓝 | 无深度或深度为零 | 默认限制窗框推断距离并检查帘面覆盖比例，指定 `--require-depth` 时保留原图 |

v22 归档只有 JPEG 和拍摄参数，命中区全部标蓝。此时无法验证遮挡，例如斜视下框条会覆盖部分拉绳。使用 `--require-depth` 时这四张归档照片应逐像素不变。

`review.json` 记录选项和逐帧像素数。掩码记录候选区，即使跳过整帧也保留诊断信息。`changed` 和 `inferred_changes` 分别记录实际改动、缺测处改动。`skip` 给出跳过原因，`grille_omitted` 表示保留完整开口、未添加格条。若 `protected_changes` 非零，程序会返回错误。这项检查不能判断掩码本身是否正确。`render_ms` 仅计 CPU 渲染，不含解压和 PNG 编码。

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

第一版按墙面定位，转动时窗扇上沿比模型更靠前，旧木框被当作前景保留。现在只用训练帧 1191 和 1196 标出的木框边缘深度拟合窗扇平面，迭代剔除离群点，再把两组角点投到同一平面，取平均得到约 1.346 × 1.304 m 的矩形。坐标系与原始 TUM 导出一致。框条向室内凸出 55 mm，用射线与框条最近交点的相机 z 检查遮挡。前景保护阈值仍为 2 cm。倒角、压条内缘暗化、局部亮度和模糊用于近似显示。

### v3 的窗套和缺测保护

中央窗两侧增加压条，结合木色识别补齐原窗套边缘。用竖向亮线保护左侧拉绳，保留暗槽和局部明暗，向有实测深度的邻近中性表面加柔和接触阴影。使用近似屏幕空间阴影，没有做墙面光线追踪、完整旧物移除或背景补洞。

RGB-D 帧中，实测可见区不足投影 52% 或远端缺测区超过投影 3.5% 时保留原图。默认不绘制距实测可见区超过约 84 像素的缺测点。严格模式不改任何缺测像素，若窗套缺测超过 15% 则整帧保留原图，若格条缺测超过 2.5% 则整组省略格条，避免断开的十字。阈值按 640×480 开发片段设置。

这次 61 帧复测中，默认和石墨色上亮窗均在 1181–1212 连续改装。严格模式只有 1191–1198 的窗套可用，这八帧均省略分格。**严格模式仅用于核对实测覆盖，不能展示全程十字窗。** 切换时仍可能突现，细绳、外沿与旧色交界仍需目视复核。对照和报告见 [v3 归档](out/objects/window_v3)。

## 独立评审清单

固定目标和保留物，再锁定未参与开发的新视角与连续运动片段。公开的 61 帧只用于回归。对同一位姿检查关闭和开启改装的画面、原始彩色帧及掩码。逐项记录 0–2 分、问题帧和现象。

| 项目 | 核对内容 |
|---|---|
| 定位尺度 | 侧视和俯仰时窗扇是否贴合开口，有无浮动 |
| 旧物残留与背景 | 新框内缘有无旧木条，相邻窗是否保留，换帘时旧百叶是否穿透 |
| 前景遮挡 | 对照红色与蓝色区域，检查细绳、线缆和遮挡边缘 |
| 受光与接触 | 倒角亮暗、窗台接触和周围曝光是否协调 |
| 运动稳定 | 连续播放检查跳变、拉伸和突然恢复旧材质 |

每件物品单独合计，达到 8/10 才通过。技术检查不代替独立评分，在线 t、r、v、remat 仍分别验收。

在 `Relight` 目录运行测试。

```shell
python -W error -m unittest test_export_object_clip test_window_preview test_stream_room test_scan_or_replay
```
