# Lead 实况验证 · Cursor v1.31 白杯圆柱擦除 WIP（16fa81b，2026-12-21 16:47–16:49）

代码 `16fa81b`（含 v1.30 `688a053` 报告、v1.28 热修 `616cf50`、PR #29/#30/#31；白杯改动：`insideCup(q)`/`oldCup(q)` 以实测点落在跟踪杯圆柱内扩擦除与照片填充掩码，JS 传 `cupBase/cupUp/cupSize`）。原始 `RealityEdit/indoor_ade512.onnx`+CUDA、Windows；`LS_STREAM=1 LS_OBJECTS=1 LS_STREAM_TIMING=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`（`LS_TRACK_AFTER_PLANES` 未启用），并发 `check_stream.cjs objects`。条件：用户 Stellaris 未运行；桌面 Cursor 应用占 GPU 约 22%（`nvidia-smi` 见 Cursor.exe），实时压力大，故 fps 仅作功能记录。旧 616cf50 证据移为 `browser_before_v131/`、`scan_before_v131/`。

## 读数

- **scan exit 0；`done frames 1362 lost 0 elapsed 50.0 s`；驱动全程 70.6 s；stream.jsonl 413 行（seq 1–1362）；旧 ms P50 177.1 / P95 264.4**（比上一轮 124.5/186.5 慢，系统受 Cursor 后台 GPU/CPU 占用影响）。
- **browser exit 0；GL 错误 0；`times` 397 帧（first 1，last 1362）；页面 9.6 fps（present 时刻 9.03）**——非受控性能值。`Verified styles` = top, table, rim, blind, mug, fabric, seat（**七类全部通过**）。→ **新增 `cupBase/cupUp/cupSize` uniform 与 `insideCup/oldCup` 分支在真实浏览器 shader 编译/运行通过，无 GL 错误；已检查 frag 无调试着色分支。**
- **抓帧 58 个帧 JSON**（四 JPG+JSON）+ `ui-25.png`、`ui-212.png`、`ui-614.png`；抓到 anchors：desk 54、window 7、cup 7、chair 5。
- anchors 区间（413 行，间隔≤12 合并）：
  - desk（221 行）：[25,82] [99,157] [170] [183] [210,413] [472,491] [602,727] [911,963] [988,1014] [1027,1111] [1149,1162] [1200,1318] [1341,1362]
  - chair（15 行）：[547,559] [611,617] [661,678]
  - window（27 行）：[188,220] [389,404] [1048,1059] [1192,1208]
  - cup（23 行）：[280,285] [301,303] [614] [637,652] [668,721]
- 本轮采样帧数少（413 vs 上一轮 600），杯区间保留白杯候选 [280,285]/[301,303]、蓝银罐 [614]/[637,652]/[668,721]；本轮未采样到 154–158 区间，也**未出现**上轮单帧 [373] 瓶区噪声。抓帧中的含杯帧：280（desk/cup hits3）、301（desk/cup hits6）、614（desk/chair/cup）、637、668、688、707。

## lead 目视（16fa81b）

- **`280-materials.jpg`**（原图 `280-c.jpg`：白桌、显示器、书本/卡片/电话/线缆；右侧显示器旁有疑似白杯/白物）：桌面被橡木覆盖（大片，边界仍锯齿白块）；右侧显示器旁位置渲出带把手青瓷杯；**杯旁仍有白色块**（原图此处有白杯/白卡片，单帧无法区分是旧白杯残影还是邻近白物），白圈是否明显减轻需对照 Cursor 的多帧审计；至少无调试着色/异常 GL。
- **`301-materials.jpg`**（原图运动模糊的工作台/多显示器/白桌）：与 v1.29 之前比较，**桌面 oak 覆盖显著增加**（多显示器下与右下桌面大面积铺上木纹，白色缺块减少），键盘/显示器保持原图；左下渲出带把手青瓷杯，位置与原白杯候选（红笔旁/黑底座前）基本重合；仍有台面边缘锯齿、右/下白色缺块，桌面整体仍偏程序化。
- 其它类（桌/椅/窗）保持：窗口/椅子锚区间正常；本轮七类样式测试均通过并恢复。

## 结论

- **Cursor v1.31 白杯圆柱擦除 WIP 在真实浏览器实况中可编译/运行、GL 0、七类样式通过；桌面 refit 后 oak 覆盖继续明显增加；白杯段 280/301 可渲出青瓷杯**。Cursor 的临时对照（`wcup_cmp.jpg`/`wrl_cmp.jpg`）显示新掩码扩到实测圆柱、白残影/白圈减轻，但 lead 单帧 280-materials 仍见杯旁白色块（可能为邻近白物/残影混合），**需要 Cursor 补充多帧/原图对照与报告，不能宣称白环已完全解决**。
- 本轮 fps 9.6/9.03（ms 中位 177）是非受控值（Cursor 占 GPU 22%），不代表性能回归；此前 0406100 受控 ABBA（无 Cursor 重载时）off 16.91 / on 13.54 fps。功能上白杯渲染改动通过实况冒烟；白色杯长漏检的跟踪侧 PR（Codex）仍未到达。
