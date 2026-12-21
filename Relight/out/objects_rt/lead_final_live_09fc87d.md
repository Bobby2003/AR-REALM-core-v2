# Lead 最终整轮实况（代码 09fc87d，2026-12-21 14:56–14:58）

这是 lead 在合并 PR #25 后的最新 `objects-rt-wip`（`09fc87d`）上独立运行的**实时整轮**，不是离线审计：

- 扫描：`live_scan.py --out out/objects_rt/scan --replay ../temp/tum/fr1_room_52full.npz --seconds 600`，环境 `LS_STREAM=1 LS_OBJECTS=1 LS_REPLAY_SLEEP=0.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`，本机原始 `RealityEdit/indoor_ade512.onnx` + CUDA。
- 浏览器：并发 `node check_stream.cjs objects`（1180×810，`objects_rt.html?testStream=1` 读取 `out/objects_rt/scan/current.rgbd`）。
- 环境警告：用户游戏 `stellaris.exe` 仍在运行并占用 GPU，故下列 fps 不是受控性能结果。

## 读数

- 扫描 exit 0，`done frames 1362 lost 0 elapsed 51.5s`；scan ms 中位 130.8 / p95 186.8。
- 浏览器：`times` 553 帧（first seq 1，last seq 1362），页面显示 **12.9 fps**（按 present 时刻算 12.58 fps）；`Verified styles` = `top, table, mug, rim, blind, fabric, seat` 七项全部通过自动切换/验证；无失败退出。
- 实况抓帧：`out/objects_rt/browser/` 共 **70 个帧 JSON**（每帧 c/materials/models/mask 四图 + json）、`ui-25.png`、`ui-137.png`、`ui-662.png` 三张 UI 截图；旧一轮证据已移至 `browser_before_v118/` 与 `scan_before_v118/`。
- 实况抓帧 anchors 计数（仅被浏览器抓到的 70 帧）：desk 65、window 9、cup 16、chair 3。
- `scan/stream.jsonl` 566 行（seq 1–1362）：anchor 行 desk 315、chair 16、window 38、cup 54。区间（间隔 ≤12 合并）：
  - desk：[25,83] [96,164] [177,186] [211,423] [463,493] [602,737] [903,977] [990,1112] [1131,1155] [1198,1318] [1333,1362]
  - chair：[544,559] [609,617] [662,677]
  - window：[184,221] [388,393] [408,411] [1045,1059] [1191,1211]
  - cup：[137,157] [250] [280,285] [338,385] [620] [637,725] [1270,1276] [1289,1293]

## lead 目视（本轮抓帧）

- `137-materials.jpg`：场景是房间另一处的真实书桌（书、手机、显示器、插线板、线缆）。**更正（Codex 核对原始 `137-c.jpg`，lead 复核同意）**：desk（hits 18、含 model）是真桌；**cup（hits 3）是误检——锚点 `[8,152,54,236]` 落在原图笔记本屏幕上，左下的绿杯是换装渲染出来的，不是原图中的杯子**。因此只能确认“早段 desk 锚点至少部分是房间内其他真实桌子”，不能据此确认早段 cup 为真；实例语义必须对照 `*-c.jpg` 原图。
- `662-materials.jpg`：转椅青绿格纹覆盖靠背/坐垫较完整（仍见旧深蓝细边、扶手原色）；青瓷杯盖在 Red Bull 罐位置，杯周擦除填充仍有棕绿斑驳晕；右侧桌面 oak 大片覆盖、键盘/鼠标/订书机保持不透明，但右桌键盘周围仍露白色台面与锯齿边，左侧白桌仅条带覆盖。
- `662-models.jpg`：整椅模型（青绿格纹圆角盒）盖住靠背/坐垫（扶手仍原图）；整桌模型在右桌下出现橡木抽柜（三层抽屉+拉手）与暗钢腿，台面 oak；整体偏程序化/低多边形但结构可辨、抽柜不再半盖真桌腿。
- `1198-materials.jpg` 与 `1198-models.jpg` 相同：中间窗扇被象牙白窗框 + 胡桃木横向百叶整齐覆盖，贴合窗洞，未溢出到墙面/桌面，两侧其他窗保持原图；无亚麻款截图（此轮抓帧自动切换态只抓到百叶/整桌第二款等）。

## 结论

最新代码的实时整轮在功能上跑通：全 1362 帧扫描/发布到末帧、七类样式全部可自动切换并恢复、抓帧显示桌/椅/杯/窗/整椅/整桌真实替换；相比早晨原型质量明显提升。仍有可见残留（桌面边缘破碎/白块、杯周填充斑驳、软包旧边/扶手原色、整体程序化观感）与白杯长漏检/部分跳变等跟踪项，且 fps 需在用户关闭 GPU 游戏后的干净窗口做受控 ABBA 复测；本记录不构成最终验收。
