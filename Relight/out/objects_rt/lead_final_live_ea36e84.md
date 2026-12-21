# Lead 实况验证 · Cursor v1.33 白杯渲染完成 + 恢复 aec7507 误回退（ea36e84，2026-12-21 17:00–17:02）

代码 `ea36e84`（基于 `aec7507` 并恢复/补齐 frag/js）：

- **重要更正**：`aec7507`（lead v1.32 docs）实际把 `objects_rt.frag/js` 从 `16fa81b` 回退成了 `688a053`（不含 `insideCup/oldCup`）。原因：Cursor 为做基线对照临时 `git checkout 688a053 -- objects_rt.*`，旧文件进入暂存区，lead 提交时未核对 staged 列表而一并提交。Cursor 在报告中披露并复原工作树/暂存区。**`ea36e84` 已恢复完整新版本并加上 v1.33 三项修复**。lead 之前 16:47–16:49 实况运行是在暂存回退发生前对工作树（含 `16fa81b`）完成；但已推送的 `aec7507` 直到 `ea36e84` 才真正含该代码。之后 lead 改用限定路径 `git commit --only -- <paths>` 并先检查 `git diff --cached --name-only`。
- Cursor v1.33（frag/js 相对 aec7507 +51/−12；报告 v1.33 段 + OBJECTS_RT.md 杯行）：
  1. `insideCup(q)`（实测深度反投影落在跟踪杯圆柱：h∈(0.008, size.y+0.015)，径向 < size.x/2+0.012）；`oldCup=nearCup||insideCup` 用于擦除范围、填充取样、桌面洞口；JS 传 `cupBase/cupUp/cupSize`。
  2. `own=layer==6&&insideCup(uv)`：新杯内壁/前壁片元不被旧杯更近的实测表面遮挡（旧前壁最多近约 8 cm，超过 8.5 cm oldSurface 容差）→ 消杯口/内壁缺口。
  3. 擦除层保留旧杯前方真实前景：`front=(transpose(R)*(cupBase+cupUp*cupSize.y*.5-eye)).z-cupSize.x*.5-.02; if(z>.2&&z<front&&!insideCup(uv)) discard;` → 斜插红笔保留原图、挡在新杯前，不再擦成破洞。
  4. 杯底柔和接触阴影：世界点 c=point−cupBase，ch=dot(c,cupUp)；`shade = z>.2 && |ch|<.012 ? .28*(1-smoothstep(size.x*.5-.005, size.x*.5+.035, length(c-ch*cupUp))) : 0`；`!oldCup(uv)` 且 shade≥.01 时层 3 输出黑色 alpha=shade；填充像素乘 (1−shade)。针对深色新杯落白桌上无接触阴影形成的“亮月牙”；试过把杯底外 3 cm 并入擦除→平白圆盘，已撤回。
- Cursor 证据（公开 TUM fr1_desk 前 90 对→tum_to_scene --max-frames 64→`temp/tum_desk/fr1_desk.npz`→`out/objects_rt/cursor_fr1desk/`，杯锚 22–64 中 30 包）：`cursor_audit_v15/white_cup_fr1desk.jpg`（原图/688a053 旧/新青瓷/新珊瑚红；包 28、29、37、40、46、57、63）——**57/63 的大破洞消失、红笔在新杯前连续、杯口完整、杯有落地阴影**；剩余 28/29 杯底与阴影间约 1 px 亮线；换橡木桌面时擦除区外的阴影会被桌面层覆盖。回归：20 帧审计全 true；665/666/696 蓝罐与 bottle 15/33/46/55 目视无回归（蓝罐多了落地阴影，bottle15 杯内白点消失）；杯层耗时 RTX4060 包 37/57 on−off 0.26/0.21→0.16/0.48 ms（噪声量级）；Cursor 73 项测试、node --check OK。lead：无调试着色分支、node --check exit 0、5 模块测试 **OK**。审计图 `white_cup_fr1desk.jpg`、`wc_now_cmp.jpg`、`cup5_cmp.jpg`、`fd4_cmp.jpg`、`fd4_cmp2.jpg` 已入库 `cursor_audit_v15/`。

## lead 最新整轮实况（`ea36e84`，17:00–17:02；原始 `RealityEdit/indoor_ade512.onnx`+CUDA，`LS_STREAM=1 LS_OBJECTS=1 LS_STREAM_TIMING=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`，`LS_TRACK_AFTER_PLANES` 未启用；并发 `check_stream.cjs objects`；旧 16fa81b 证据移 `browser_before_v133/`、`scan_before_v133/`）

- **scan exit 0；`done frames 1362 lost 0 elapsed 49.2 s`；驱动 63.3 s；stream 613 行（seq 1–1362）；旧 ms P50 118.6 / P95 186.2**（较上一轮 177/264 恢复，环境负载变化）。
- **browser exit 0；GL 错误 0；`times` 582 帧（first 1，last 1362）；页面 11.8 fps（present 13.18）**——非受控（Cursor 后台可能仍占 GPU）。**`Verified styles` = top, table, rim, blind, mug, fabric, seat 七项全通过** → 恢复后的 `insideCup/oldCup` + `own` + 前景保留 + 接触阴影在真实浏览器 shader 编译/运行正常（GL0）、无调试着色。
- **抓帧 64 组**（四 JPG+JSON）+ `ui-25.png`、`ui-183.png`、`ui-669.png`。含杯抓帧：277、612、635、669、686、705、724、1091、1112。
- anchors 区间（613 行，间隔≤12 合并）：desk（335 行）[25,85] [100,187] [210,413] [463,477] [490,491] [603,736] [912,1114] [1137,1162] [1201,1319] [1333,1362]；chair（19）[543,559] [609,616] [663,679]；window（42）[183,221] [387,411] [1045,1057] [1193,1209]；**cup（35）[277,285] [612,616] [635,647] [669,724] [1091,1112]**。白杯候选 [277,285] 保留，蓝银罐 [612,616]/[635,647]/[669,724] 保留；另有 [1091,1112]（可能是另一真实杯/待核对）；本轮未采到 [301,303]。

## lead 目视

- **`277-materials.jpg`**：白桌（书本、卡片、显示器、线缆）被橡木大面覆盖；右侧显示器/纸盒旁的青瓷杯**整体成形（杯身/杯口/把手连续）**，未见旧版杯身左侧大破洞或杯口缺口；杯旁白卡片/纸张保持原图，杯底有轻微落地阴影；桌面边缘仍锯齿白块、整体偏程序化。
- **`669-materials.jpg`**：蓝银罐位被青瓷杯替代（近植物/黄花盆），杯身完整、有落地阴影；转椅青绿格纹覆盖靠背/坐垫/扶手，桌面橡木覆盖中/右桌；左侧笔记本旁未被跟踪的**真实白杯保持原图**；白纸堆/文件等保留；桌面边缘仍破碎白块。
- 与之前 `280-materials` 的白色残影/破洞相比，Cursor `white_cup_fr1desk.jpg` 多帧对照显示 57/63 大破洞消失、红笔连续在前、杯口完整、杯有落地阴影；仍有 28/29 约 1 px 亮线及换橡木时阴影被桌面层覆盖的限制。**结论：白杯渲染 v1.33 在真实实况冒烟通过，修复了杯身破洞/杯口缺口/前景笔被擦除，白圈以接触阴影缓解；不能宣称所有场景零残影。**
- **跟踪侧白杯长漏检（Codex 白杯补漏 PR）仍未到达/开出**；单帧误检/多桌实例等仍在。

## 结论与提交

- `ea36e84`（v1.33）恢复了误回退并集成 Cursor 白杯渲染三项修复；实况 GL0、七类样式全通过、64 组抓帧无调试着色，277/669 目视改善且无回归。
- 仍未最终验收：白杯跟踪长漏检、部分杯/瓶单帧误检（如 [373]/[1091,1112] 待核）、桌面边缘锯齿白块/远桌、整体程序化观感、受控整轮性能（0406100 off 16.91 / on 13.54 fps，on 波动大）；且 lead 需持续注意共享工作树中 Cursor 暂存区操作，提交前核对 staged/使用限定路径。
