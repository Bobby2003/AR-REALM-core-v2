# chair_clip_640_700.npz — 椅子候选 B + 杯子候选（f640–700，61 帧）

由 `Relight/export_object_clip.py --start 640 --end 700` 从本机 `temp/tum` 导出（**与 Codex 的 `window_preview.py --clip` 同格式**）。
字段：`idx` int32 [61] 原始帧号 640…700；`rgb` uint8 [61,480,640,3]（RGB 顺序）；`depth` uint16 [61,480,640]（毫米，0=无效）；`poses` [61,4,4] camera-to-world OpenCV；`K=[517.3,516.5,318.6,255.3]`；`split`（train/test/unused，按 3DGS 的 train_cache/test_cache）。
目标 1（椅子）：深蓝色办公转椅（画面左下前景），同时有白色桌子、笔记本电脑、白色鼠标/杯、盆栽、黄色花盆、蓝色小杯、线缆。可见段（目视）：约 **f660…f684**；圈选 `../objects_candidates/annot_chair_f666.jpg`（椭圆中心 (120,330)、轴 (135,155) px）。
目标 2（杯子候选，需确认）：蓝色圆柱小杯，f666 中心约 (448,190) r≈17 px（`annot_cup_f666.jpg` / `annot_cup_f666_zoom.jpg`）；右侧黄色花盆/笔筒状物约 (535,185) r≈22 px。放大对照 `../objects_candidates/cup_region_f654_684.jpg`。
f640–659、f685–700 为上下文（椅子/杯子部分出画或视角变化）。
