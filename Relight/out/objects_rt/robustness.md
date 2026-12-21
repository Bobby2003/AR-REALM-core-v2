# 实时物体跨场景验证 · 输入对照

本轮先验证回放、深度投影和坐标比较。使用三段仓库样本与 TUM 另一条序列 `fr1_desk`，共 237 帧。未使用固定帧号、像素框、世界锚点或离线换装标定。当前 `method = semantic centroid control only` **不代表跟踪器验收**。真实物体会被遮挡，语义会误检，可见点的均值也会随视角移动。没有标注的片段不能由此推算准确率。

## 复跑

从仓库根目录运行。已有 `RealityEdit/indoor_ade512.onnx` 时可省略 `--onnx`。初次推理需要 CPU ONNX Runtime，读缓存只需 NumPy 与 OpenCV。

```sh
python Relight/verify_objects_rt.py --clip temp/tum/samples/chair_666/chair_clip_640_700.npz --onnx /path/to/model.onnx --expect desk --expect chair --out /tmp/rt666
python Relight/verify_objects_rt.py --clip temp/tum/samples/chair_666/chair_clip_640_700.npz --ade /tmp/rt666/ade.npy --out /tmp/rt666
cd Relight
python -W error -m unittest test_verify_objects_rt test_stream_room test_scan_or_replay
```

- 输入采用 `live_scan` 的 NPZ 结构，含 RGB、毫米深度 `depth` 或 `depth_mm`、内参 `K=[fx, fy, cx, cy]` 和相机到世界的 `poses`。输入顺序是唯一索引，报告以片段内从零开始的下标举例。
- 推理按 CPU 路径做 RGB 归一化、512 输入、150 类 argmax 和最近邻半分辨率采样。每帧只推一次。可加 `--semantics-only` 只生成原始类别统计与缓存。缓存须与原片段**同一顺序、同一裁剪**，只核对形状、类型和类别范围。
- 每个变体从空状态开始。检查正序、从 1/3 与 2/3 处冷启动、倒序、每三帧保留一帧并保留序号间隔、缩放到 75% 并同步修正像素中心和内参、独立 5 mm 标准差高斯噪声加 3% 深度孔洞。若有 `split` 则另跑 `test` 或 `heldout`。缩放沿用类别缓存，隔离几何误差。
- 刚体变换同时作用于相机位姿和重力方向。比较同一源图像的相机坐标，分别记录双方可见、仅基线可见、仅变体可见、匹配帧位置误差 P95 和最大值。无匹配记为 `null`。末尾追加无重置空输入，记录是否还有可见目标，`blank_after_present` 表示末帧是否有目标。
- `robustness.json` 写完后，若基线完全空白、指定的 `--expect` 类无支持、刚体变换增减可见目标或最大偏差超过 10 mm、空输入仍有输出，则退出码为 1。10 mm 是排查坐标错误的脚本阈值。其余压力测试保留原始指标供审阅。计时只包含每次测量调用，不含推理、读写、变体合成或浏览器。

## 独立输入实测

本机缺少 lead 的原始 ONNX，采用 [公开 SegFormer B0 ONNX](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/blob/main/onnx/model.onnx)（SHA-256 `3e5c18a4be395f16646438d54c42377ddc202edfa33d5eced0c9506de75c44c2`）。4 个 CPU 线程，固定每个片段的缓存后跑所有变体。与 3 线程试跑比较，四段共有 13 个半分辨率像素类别不同，表中使用 4 线程结果。

第二场景使用 [TUM RGB-D fr1_desk](https://huggingface.co/datasets/voviktyl/TUM_RGBD-SLAM/tree/main/rgbd_dataset_freiburg1_desk) 首 64 对有效帧。下载原始 `rgb.txt`、`depth.txt`、`groundtruth.txt` 和对应图像后执行以下命令。未提交权重、原始图像或大缓存。

```sh
python Relight/tum_to_scene.py --seq /path/to/rgbd_dataset_freiburg1_desk --step 1 --max-frames 64 --cam fr1 --align-gravity --out /tmp/fr1_desk.npz
python Relight/verify_objects_rt.py --clip /tmp/fr1_desk.npz --onnx /path/to/model.onnx --out /tmp/rt-desk --expect desk
```

依据 [ADE-150 类别表](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/main/config.json)，桌类取 15/33，椅类取 19/30/31/75，窗类取 8/63/18。11 为 sidewalk，88 为 booth。没有杯子专类，98/147/135 仅另列为候选统计。输入对照以有效深度覆盖至少全图 0.8% 的同类点计算三维均值，保留所有误检。下表每格均为对同一片段基线的比较。

| 片段 | 观察类 | 有效深度支持帧 / 总帧 | 刚体变换最大误差 mm | 缩放 P95 mm | 噪声 P95 mm |
| --- | --- | ---: | ---: | ---: | ---: |
| chair_540 | 椅 | 38 / 51 | 0.00 | 5.16 | 2.56 |
| chair_666 | 桌 | 61 / 61 | 0.00 | 3.39 | 0.89 |
| chair_666 | 椅 | 48 / 61 | 0.00 | 6.35 | 1.72 |
| window_1200 | 窗 | 33 / 61 | 0.00 | 16.12 | 3.69 |
| fr1_desk | 桌 | 64 / 64 | 0.00 | 3.21 | 0.89 |

反例值得保留。椅子片段 `chair_540` 有 19 帧得到窗类点集，缩放误差 P95 达 65.73 mm，加噪后少 2 帧。该段 88 一帧最多 10,180 px。在 `fr1_desk` 中，窗类也有 4 帧达到有效深度阈值。后续应对这些候选逐帧核查几何门控，避免把语义覆盖率当作物体可见率。
