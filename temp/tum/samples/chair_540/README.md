# chair_clip_520_570.npz — 椅子候选 A（f520–570，51 帧）

由 `Relight/export_object_clip.py --start 520 --end 570` 从本机 `temp/tum` 导出（**与 Codex 的 `window_preview.py --clip` 同格式**）。
字段：`idx` int32 [51] 原始帧号 520…570；`rgb` uint8 [51,480,640,3]（RGB 顺序）；`depth` uint16 [51,480,640]（毫米，0=无效）；`poses` [51,4,4] camera-to-world OpenCV；`K=[517.3,516.5,318.6,255.3]`；`split`（train/test/unused，按 3DGS 的 train_cache/test_cache）。
目标：深蓝色办公转椅（画面右侧前景，带扶手/网背），同时可见白色立柜、落地扇、地板与线缆。
可见段（目视）：约 **f534…f560**；圈选参考 `../objects_candidates/annot_chair_f540.jpg`（椭圆中心 (540,270)、轴 (112,215) px）。f520–533、f561–570 为上下文（椅子出画或只露一部分）。
