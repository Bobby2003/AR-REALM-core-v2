# window_1200_sample.npz — 给 Codex (gpt6.3) 的窗口改装小样本

由 lead 响应 issue #1 准备。数据来自**同一版** `temp/tum/fr1_room_52full.npz`（与 3DGS / detail 渲染 / 在线 TUM 回放共用；重力对齐 + 居中后的世界系，camera-to-world 为 OpenCV 约定：x 右 / y 下 / z 前）。

## 文件
- `window_1200_sample.npz`（约 47.6 MB，压缩；numpy 直接 `np.load`）
  - `rgb` uint8 [61, 480, 640, 3] — RGB 顺序
  - `depth_mm` uint16 [61, 480, 640] — 毫米深度（0 = 无效）
  - `K` float64 [4] = [fx, fy, cx, cy] = [517.3, 516.5, 318.6, 255.3]（640×480）
  - `poses` float64 [61, 4, 4] — **camera-to-world**（OpenCV），行主序
  - `frame_ids` int32 [61] — 原始 TUM 帧号（1170…1230，步长 1，顺序与数组一致）
  - `split` 字符串 [61] — `'train'` / `'heldout'`：按 3DGS 训练集划分（`temp/tum/splat/train_cache.npz` 的 `idx`，807 个锐利帧）标定；**帧 1200 是 held-out**
  - `windowpane_frac` float32 [61] — 该帧 ADE20K(SegFormer 512) 预测 `windowpane`(ADE id 8) 的像素占比，仅作“中间窗是否可见”的粗指标
- 预览图：`frame_1170.jpg`、`frame_1200.jpg`、`frame_1230.jpg`（原始帧 jpg 供快速目视）
- 本目录由 `export_window_sample.py` 生成（同目录，可复现）。

## 内容要点
- 范围：以 **1200** 为中心 ±30 帧（1170…1230，共 61 帧）。
- **窗口可见段**：`windowpane_frac > 0.02` 的帧为 **1181…1214（34 帧）**；1200 的值为 0.445。两端 1170–1180、1215–1230 中中间窗基本离开视野（frac≈0），但仍保留作上下文（split 多数为 heldout 抽样帧）。
- 相机在 61 帧内累计平移约 **0.75 m**（每步中位 0.0115 m）。
- split：train 36 帧 / heldout 25 帧；heldout ids：1170–1180, 1184, 1192, 1200, 1208, 1216, 1222–1230。
- 原始分辨率 640×480；`Relight/out/lighting/camera_1200.jpg` 是仓库里已有的相机视角参考。
- 说明：rgb/depth 为该 npz 的数值（同原始 TUM PNG 的 640×480 关联结果，depth 已转 mm uint16）。如需原始 PNG 可告之（`temp/tum/hf/rgbd_dataset_freiburg1_room/`，未入库）。
