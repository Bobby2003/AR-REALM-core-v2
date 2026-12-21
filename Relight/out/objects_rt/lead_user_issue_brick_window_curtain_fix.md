# 用户反馈“砖墙、窗户、窗帘全都有问题”· lead 现场复现与修复（2026-12-21 19:12–19:23）

目标（Round 1）：联系 Codex 并完整修复真实相机实时画面中砖墙、窗户、窗内帘的缺陷。已通过 issue #1 @zjywlive 联系 Codex（评论 7910132095、7910408178，附根因/修复/证据，请其复核补强）；本报告记录 lead 已完成的第一批修复与实测。

## 1) 修复前真实相机缺陷（headless Chrome 操作实时页面逐项截图，原图备份 `user_issue_before_fix_1912/`）
- **砖墙**：勾选“砖墙”后仅零散砖块覆盖，白墙大片保持原色、砖块边缘白洞/斑驳（`issue_01_brick_only.png`、`issue_04_brick_floor_ceiling.png` 旧）。保存帧分析：`coverage` 实时 P50 仅0.18（10%分位0、25%.016）；旧 `clean` 墙标签需 depth+平面残差+语义+wood/ridge 多门槛，真实相机 IR-wash 白墙深度洞/平面拟合漂移令 **80.4%像素未标签、墙面标签仅约8%画面**；而 ADE 语义 wall 约 **42.8%画面** 且连续。
- **窗户/窗内帘**：用户移动相机后，整块窗框+百叶/亚麻帘旋转约 **15–20°** 并大到盖住蓝窗帘/白墙（旧 `issue_05/06/07/08/09`）。实时流显示 window `up` 与当前 `objects.up` 点积仅0.958–0.972（12–16°失配），旧 v1.47 一致性阈值（up·up>.8、right·up<.2）过松；`track()` 对窗体每帧只混10%方向、center低增益，导致锚点严重滞后/倾斜仍累积 hits。
- **窗帘（亚麻帘）**：旧样式为6条粗水平折带，更像平百叶而非布帘；侧边真实蓝窗帘并非独立对象（体系只有窗内帘）。

## 2) lead 修复内容（待提交，基于 50b7225 / v1.47）
- **语义墙完整砖墙**（`stream_room.py`、`stream.js`、`stream.frag`、`objects_rt.frag`）：
  - `packet()` 在 ObjectTracker mask 之上，对原始语义墙 `semantic_wall=(lab==1)`（下采样后、trim 前）在 object-label byte 写 **高位 128**（`if mask.shape==semantic_wall.shape and semantic_wall.any()`）；`objectBytes` 仍64000。旧无高位数据完全兼容。
  - `objects_rt.frag` 的 `tag(uv)` 取 `&31`，忽略高位；stream.js 新增 TEXTURE9 `wallMask`（R8 NEAREST CLAMP，从同一 object bytes 上传，uniform `wallMask=9`）。
  - `stream.frag` 声明 `uniform sampler2D wallMask`；`wallSem=(mode==4&&surfaces.x)?step(.45,textureLod(wallMask,uv,0.).r):0.`；砖墙开启时 `z<.2`（IR深度洞）的语义墙也继续进入主渲染；为语义墙选择当前 k==1 墙平面或最近面向相机的墙平面 `eq[j]`（kind==1），覆盖 `id=wallId,k=1,mask=1,offset=d*wallHit,N=eq[id].xyz`，复用原 k==1 brick 程序（切线/尺度1.85/砖纹理/接缝/线缆负对比/光照）。仅 `mode==4 && surfaces.x` 生效，不影响其他模式/开关。
- **窗户/窗内帘姿态与运动跟随**（`objects_rt.py`）：
  - 暗窗 fallback 不再冻结旧 right/up；始终由**当前**平面法向与**当前** `self.up` 构造 `right=unit(cross(self.up,normal)); up=cross(normal,right)`，避免相机移动/重力估计旋转后矩形倾斜。
  - `track()` 对 window：若 `||Δcenter||>.28m` 或 `|up@prev.up|<.9995`（>1.8°）或 `|right@prev.right|<.9998`，`gain=1.` 直接 snap center/dims 并采用新测量方向；否则保留原平滑/像素面积增益。亮窗/暗窗共用（TUM 稳定性见下）。
- **亚麻帘样式**（`objects_rt.frag` 窗内帘分支）：改为 **7道竖向软褶** `pleat=st.x*7+.42*sin(st.y*4.2)`、`bulge=pow(.5+.5*sin(2πpleat),.62)`、`crease=.78+.26*bulge`，加织纹 slub、纵向渐变与卷边/下摆 `selvedge` 暗化；胡桃百叶保持。

## 3) 修复后真实相机页面实测（headless Chrome，GL0，10–12fps）
- `issue_01_brick_only.png`（新）：砖墙**连续覆盖左右两面墙**，砖缝透视/明暗自然；窗框、蓝窗帘、暖气片、踢脚、地板、天花板保持原图，不再有白洞。`issue_05_brick_window_walnut_ivory.png`（新）：砖墙+象牙白窗框+胡桃百叶+蓝窗帘组合正常，互不覆盖。
- `issue_06_window_walnut_ivory.png`、`issue_09_window_linen_ivory.png`（新）：窗框/百叶/亚麻帘**竖直对齐窗洞**，位于两片蓝窗帘之间；不再旋转或盖住窗帘。亚麻帘显示竖向布褶/织纹（`issue_09`）；胡桃百叶纹理连续。
- 实时页面状态：“相机 · #... · 11–12 fps”、`gl=0`、自动标定第2组检出1类；当前实时进程 live_scan pid41376（推荐进程环境，tracker子进程31448，1800s，19:20:11 启动）；Edge 已重新打开 http://127.0.0.1:8791/objects_rt.html。
- 语义墙高位写入验证：新包 mask unique `(0,24838),(3,11906),(128,26569),(131,687)`，highbit **27256 像素（约42.6% half-res）**。

## 4) 回归与待办
- **追加修补（v1.49 code，仍在 fab1b21 之后）**：用户移动相机后新视角实测出现**只有右墙被平面覆盖、左墙仍是白墙**（语义墙掩码覆盖左右墙~40%画面，但当前流 `planes` 只剩一面右墙平面 kind==1，左墙射线无法与它相交）。因此在 stream.frag 语义墙选择中：① 多平面时优先选与**该像素实测深度 z 误差<0.30m** 的墙平面，不再用任意延伸的平面；② 无匹配墙平面时进入 `wallFree`：使用**相机平行虚拟墙（常数距离3m、切线/上方向取相机轴 rot*x/rot*y）**绘制砖纹，避免逐像素深度孔噪声扭曲砖块、砖缝与图像轴对齐；实测 `wallHit=const` 与当前平面匹配后，左右墙均连续清晰砖化。③ 对 `wallPaint` 语义砖墙统一 `ambient=.82, visibility=.86`，并跳过原照片 ridge/dip 透射（避免深度洞/阴影在砖面形成迷彩斑块），砖墙光照更均匀。最新固定截图为 `user_issue_after_fix/issue_01_brick_only.png`、`issue_05_brick_window_walnut_ivory.png`、`issue_06_window_walnut_ivory.png`、`issue_09_window_linen_ivory.png`；Edge 新标签页已打开最新页面。
- lead 原机 default **102 tests OK**（objects_rt/stream_room/scan_or_replay/verify_objects_rt/objects_rt_probe；新增 `test_semantic_wall_bit_rides_in_object_label_byte` 验证高位仅标语义墙且低7位对象ID原样保持、objectBytes长度不变）。
- 原始 ONNX/CUDA 稳定性（新代码）：fr1_desk `failures=[]` desk62/62、cup41/64 不变；chair_666 `failures=[]` desk60/60、chair21/21、cup49/61 不变（resize window 0→1 旧暗窗 fallback 已知副作用仍在）。白杯缺口30–31、蓝罐49/61 与之前一致。
- 仍待：① Codex 复核/补强 PR（已两次 @ 联系，截至19:23未回）；② 用户继续移动相机（转向窗/墙/其他物体）时真实相机观察与进一步边界（语义墙误标家具/窗边、砖纹漂移、侧边真实蓝窗帘是否需独立替换）；③ TUM 七类整轮回归/归档在本批修改后补跑；④ 地板/顶漆用户未点名但同属房间材质，可后续核对。
