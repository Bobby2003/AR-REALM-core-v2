# Lead 最终整轮实况 · 最新代码 1042845（含 PR #26 浅杯口 + PR #27 LS_STREAM_TIMING，2026-12-21 15:20）

代码 `1042845`（tracker/接口同 `5a785ac`，含 PR #23–#27 与 Cursor v1.16/v41/v42 渲染/steadyDesk）；原始 `RealityEdit/indoor_ade512.onnx` + CUDA，Windows；用户 `stellaris.exe` 仍在运行（GPU 争用，fps 非受控）。

- 扫描：`live_scan.py --out out/objects_rt/scan --replay ../temp/tum/fr1_room_52full.npz --seconds 600`，环境 `LS_STREAM=1 LS_OBJECTS=1 LS_STREAM_TIMING=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`。
- 浏览器：并发 `node check_stream.cjs objects`（`objects_rt.html?testStream=1`，1180×810）。
- 旧一轮证据（09fc87d）移为 `browser_before_v120/`、`scan_before_v120/`；归档分支保留其抓图与 566 行 stream。

## 读数

- 扫描 exit 0，`done frames 1362 lost 0 elapsed 49.1 s`；总驱动 elapsed 63.6 s；`stream.jsonl` 573 行（seq 1–1362），旧 `ms` P50 121.8 / P95 192.3。
- 浏览器 exit 0：`times` **559 帧**（first 1，last 1362），页面 **12.3 fps**（present 时刻 12.82 fps，受用户游戏 GPU 占用影响，不作性能验收）；`Verified styles` 仍为 `top, table, mug, rim, blind, fabric, seat` 七项全部通过。
- 实况抓帧：`out/objects_rt/browser/` **65 个帧 JSON**（每帧 c/materials/models/mask 四 JPG + json）、`ui-25.png`、`ui-136.png`、`ui-617.png`；抓到的 65 帧 anchors：desk 61、cup 14、window 9、chair 5。
- 实况 anchors 区间（573 行，间隔 ≤12 合并）：
  - desk（313 行）：[25,103] [116,188] [211,405] [423] [463,491] [603,737] [910,1112] [1131,1160] [1200,1268] [1283,1362]
  - chair（20 行）：[544,560] [613,617] [661,679]
  - window（40 行）：[184,221] [388,411] [1046,1059] [1192,1211]
  - cup（60 行）：[136,137] [281,303] [335,385] [617,620] [637,725] [945]
- 与上轮 09fc87d（70 帧抓图；desk 315/chair 16/window 38/cup 54 行；cup 曾含 [137,157] [250] [1270,1276] [1289,1293]）相比：本轮 chair 行数 16→20、cup 行数 54→60 但轨迹分布改变（早段 137 附近只余 [136,137]，新增/保留真实杯 [281,303] 等；不再发布 1270–1293 的早先远段杯），说明 PR #26 改变了杯跟踪实例/可见序列；仍需逐段原图核对实例语义。

## `LS_STREAM_TIMING`（本次带浏览器录制，毫秒）

| 行数 | pushed | predicted | pending_overwrites | ready_overwrites | geometry_ms P50/P95/max | wait_tracking_ms P50/P95/max | pack_write_ms P50/P95/max | writer_ms P50/P95/max | wait 占 writer |
|---:|---:|---:|---:|---:|---|---|---|---|---:|
| 573 | 1362 | 1288 | 74 | 715 | **56.65 / 82.85 / 213.22** | **0.02 / 0.04 / 2.35** | 5.80 / **70.48** / 377.19 | **69.36 / 127.39 / 426.58** | **0.036%** |

- 与不带浏览器诊断（timing_on：705 行，geometry 55.07/79.97，wait 0.02/0.04，pack_write 5.08/7.16，writer 60.40/85.94）一致：**等待同帧跟踪结果可忽略（P95 0.04 ms、max 2.35 ms）**；带浏览器录制时 `pack_write_ms` 的 P95 被文件写入/替换重试尖峰拉高（70.48，max 377 ms，包含浏览器并发读取/截图 I/O），P50 仅 5.80。`pushed(1362)=predicted(1288)+pending(74)` ✓，`写包行(573)=predicted(1288)−ready_overwrites(715)` ✓；on 推理完成被覆盖 715/1288 ≈55.5%。

## lead 目视（最新抓帧）

- `301-materials.jpg`：房间另一处真实工作台（多台显示器、键盘、真实绿马克杯）。desk hits36 与 cup hits7 均为真实物体：oak 覆盖桌面大片（显示器/键盘保持原图，仍有白色缺块与锯齿边），真实绿马克杯被青瓷杯模型（含把手）覆盖。早期/中段 desk/cup 锚点确实对应房间内多张真实桌面/多个杯子，并非全是噪声。
- `375-materials.jpg`：木架/桌上真实绿马克杯，被青瓷杯模型覆盖（hits16）；桌面/木架被 oak 补洞覆盖但边界破碎、木纹斑块呈散点状；画面有黑色栏杆遮挡。
- 上一轮已目视并仍适用：`662-materials/models`（椅面格纹、整椅/整桌模型、青瓷杯、右侧桌面 oak 大片+键盘区白台面/锯齿）；`1198`（象牙白窗框+胡桃百叶整齐覆盖中间窗洞无溢出）；`137`（真实书桌+绿杯；但 Codex 核对 137 与 157 杯锚相距 831 mm、first 135/145，不属同一轨迹，勿外推整段）。

## 结论

- 最新代码（含 PR #26/#27）实时整轮再次跑通：1362 帧到末帧、七类样式自动切换/验证全通过、65 组抓图含多处真实桌/杯实例的替换；PR #26 的杯检出变化在真实回放中可见（如 [281,303] 绿杯段）。
- **性能诊断已决定**：写包等跟踪不是问题；on 代价在 geometry 阶段被并行跟踪/CPU 竞争拖慢（+13–15 ms），受控 ABBA 需等用户关闭 GPU 游戏；本轮 12.3 fps 仅功能记录。
- **仍未最终验收**：桌面边缘锯齿/白块、杯周斑驳（375 散点明显）、软包旧边/扶手、程序化观感；白杯长漏检/杯序列变动/desk.model 残余；需干净窗口的受控性能与独立画质验收。
