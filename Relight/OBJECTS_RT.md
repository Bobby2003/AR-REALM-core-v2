# RGB-D 实时物体换装与跨场景标定

对应 [Issue #1 在线物体任务](https://github.com/Bobby2003/AR-REALM-core-v2/issues/1#issuecomment-7901095106)。从 v38 基线增量接入。仅在本机开发和验证，未在 GitHub 代发评论或合并代码。

## 启动

在项目根目录的 PowerShell 执行 `./Relight/start_product.ps1 -Objects`，随后打开 [实时物体](http://127.0.0.1:8791/objects_rt.html)。使用与 v38 相同的 Python 环境、ONNX 模型、相机 SDK 和回放源。已有扫描运行时生产者锁会拒绝第二个进程，须等该轮结束。普通 `./Relight/start_product.ps1` 保留原墙地顶路径，不启用物体推理。直接运行 live_scan.py 时需同时设置 LS_STREAM=1、LS_OBJECTS=1。

推荐在资源允许时试用独立 CPU 跟踪进程。在新的 PowerShell 窗口先设置 `$env:LS_TRACK_PROCESS='1'` 和 `$env:LS_TRACK_AFTER_PLANES='0'`，再执行上面的 `-Objects` 命令。默认仍使用线程。详见 [Windows 进程配置和内存复核](out/objects_rt/stream_timing.md#windows-进程配置和内存复核)。

优先使用相机。若没有设备或相机流中断，监督器按既有策略切换到 TUM 回放。回放结束页面保留末帧。可在采集过程中按空格定格调材质，M 切换视图。未检测的家族自动停用，样式选择保留。定位框与掩码显示当前证据。单击清除换装，或选择相机原图核对。同帧图像可在 [实录对照](http://127.0.0.1:8791/objects_rt_review.html) 回看，回看只读取本地测试归档。

| 开关 | 样式 | 可用条件 |
|---|---|---|
| 窗框 | 象牙白、石墨灰 | 窗洞、周围竖直面、有深度的边框支持 |
| 窗内帘 | 胡桃百叶、亚麻帘 | 与窗框共享一个窗扇坐标，可单独显示；帘向窗框下沿内侧延伸 2.5 cm，亚麻带横向鼓起与折痕 |
| 转椅软包 | 青色格纹、赤陶斜纹 | 椅背与坐垫附近的实测像素，扶手可由当帧实测支撑与有界深度孔洞补足 |
| 整椅模型 | 海蓝、琥珀 | 椅背、座位与尺度通过检查，生成靠背、坐垫、扶手、转轴和五星脚 |
| 陶瓷杯 | 青瓷、珊瑚红 | 已测桌面上的紧凑直立物体，三维杯身含内壁和把手；先用杯周边像素擦除原物再绘制 |
| 桌面 | 橡木、青石 | 有语义支持的近水平表面；台面范围内深度贴合桌面平面且邻域平整的未标注像素也覆盖（每包按台面附近深度重拟合锚点平面的倾斜与高度，容差 1 cm + 0.45 cm·z²，2.2 m 内可补到锚点外的 L 形延伸，1.4 m 外平整检测的邻域加宽一倍），高出台面约 1–2 cm 的物品（键盘、鼠标、笔记本）保持原图不透明 |
| 整桌模型 | 木质抽柜、石面钢架 | 在桌面基础上需要可测的下落边界，生成厚板、侧支撑、抽屉和拉手；desk.model 换成另一矩形须连续 3 包一致才跟随，看得到实测桌面的像素不画桌体 |

整桌会在桌面关闭时使用模型自带台面材质，单独选择的桌面材质优先。整椅与软包同时开启时，模型遮挡其后方软包。整桌和整椅为程序化三维覆盖，未擦除原物或重建原物后面的背景。

## 验收状态与已知残留

依据：20 帧样式审计（520–1227，每帧关闭/样式一/样式二）全部 restored，椅段与杯段重放包审计，五个测试模块通过；图与数值见 `out/objects_rt/CURSOR_PROBE_REPORT.md` 与 `out/objects_rt/cursor_audit_v15/`。

| 对象 | 已核对 | 仍可见的残留 | 归属 |
|---|---|---|---|
| 桌面 | 近处与 2.2 m 内 L 形延伸铺满，锚点平面偏 1–2° 时由逐包重拟合补齐远端台面，键盘、鼠标、笔记本保持原图 | 1208 远处是另一张桌子，不在锚点内；平放的纸张与信封随桌面着色；深度图边缘约 40 px 无深度带不着色（传感器限制） | 跟踪（多桌实例） |
| 整桌 | 抽屉柜避开真实桌腿，看得到实测桌面处不画桌体，矩形跳变延迟 3 包确认 | 拟合矩形近边短于真实桌沿时，台面前沿厚度不出现；desk.model 在 L 形两臂间切换仍有约 4 次/61 帧 | 跟踪（desk.model 稳定性与近边） |
| 窗框、百叶、亚麻帘 | 1193–1210 铺满窗洞，叶片与褶顺窗框，窗台保留，不溢出 | 无明显残留 | — |
| 椅面软包 | 座面与靠背贴合，纹理随表面方向，不越过椅框涂到墙面 | [扶手和侧板](out/objects_rt/chair_sides.md)缺支撑时仍保留原色，部分孔洞、深色缝隙和靠背外缘描边仍可见 | 跟踪（掩码扩到扶手和侧板） |
| 整椅 | 有 `chair.model` 时整椅，`partial="back"` 时只续靠背，`model=null` 时只保留软包 | 远处或截断时整椅不可用 | 跟踪 |
| 陶瓷杯 | 原罐被杯身完全覆盖，擦除区沿轴向插值并在外圈 2–8 px 与原图渐变；桌面换材质时，周边为已着色台面的擦除区改由台面材质接续；实测点落在杯锚圆柱内即视为旧杯（标签只盖杯口时也擦除，且不遮挡新杯），杯前的笔等遮挡物保留原图，杯底加柔和接触阴影 | 杯下方偶有浅色或暗色小块，在高纹理桌面上最明显 | 渲染（可继续） |

[RTX 4060 Laptop 原机交替回放](out/objects_rt/lead_abba_proc_7c78fcc.md)中，关闭物品、默认线程、独立进程的帧率中位数分别为 12.169、10.985、12.277 fps。写包 P50 分别为 72.33、82.40、72.58 ms。测试时有其他 GPU 负载，结果用于同轮对比。进程模式需要额外内存和启动时间，[回退测试和采样](out/objects_rt/stream_timing.md#进程内存回退与配置复核)给出了其他环境的结果。

## 标定、重置与接口

自动标定的是相机坐标系中的场景方向、结构位置与物品锚点。输入仍需已配准的 RGB、毫米深度、真实内参和相机到世界的位姿。相机自身的内参和深度到彩色外参由 SDK 或数据集提供。TUM 主实验使用真值位姿。

每帧只调用一次 ADE 网络。物体分支使用原始类别，v38 使用原有 LUT。参考 [ADE-150 零基类别表](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/raw/main/config.json)，桌面仅用 15/33，11 为 sidewalk，88 为 booth。没有专用杯类，98、135、147 和颜色仅作候选支持，仍需几何门控。对无相机深度证据的整幅画面不绘制目标。玻璃缺测时允许从周围实测平面推断窗洞。

首次启动、重定位、位姿突变、输入序号回退、跟踪失效或大范围颜色及深度突变会清除物体历史。基于重力方向约束的平面拟合会用后续一致观测修正初始相机竖直方向。每类只保留一个主实例。普通物体至少两次匹配，杯状物至少三次；短时丢失仅保留关联信息，当帧无候选不绘制。超过九次更新未匹配则过期。若切换场景的两幅画面相似，建议上游明确提供 reset。

包沿用四字节小端头长度、JSON、原有每像素四字节数据。启用后 JPEG 后附 objectBytes 字节半分辨率单通道掩码，0 背景、1 桌、2 椅、3 窗、4 杯。头部 objects 含 generation、up、floor 与 anchors。每个锚点给出 center、right、up、size、box、first、hits、confidence。方向第三轴为 right × up，单位米。desk 为台面中心，desk.model 为实测桌沿约束的模型位置，chair 为座面中心，window 为窗洞中心，cup 为杯底中心。confidence 为启发式支持分，不是统计概率。stream.jsonl 保存相机及锚点时序。

## 可复查命令

在项目根目录使用项目环境执行以下命令。自动标定 CLI 和在线采集使用同一对象跟踪器。CLI 报告不参与在线定位。

```powershell
python Relight/recalibrate_objects.py --clip temp/tum/fr1_room_52full.npz --out Relight/out/objects_rt/checkFull
python Relight/recalibrate_objects.py --clip RoomStudio/room02/scene.npz --out Relight/out/objects_rt/checkRoom
python Relight/recalibrate_objects.py --clip temp/tum/fr1_room_52full.npz --start 600 --step 2 --out Relight/out/objects_rt/checkStart
python Relight/recalibrate_objects.py --clip Relight/out/objects_rt/scan --out Relight/out/objects_rt/checkPackets
```

NPZ 支持 rgb、depth 或 depth_mm、poses、K=[fx,fy,cx,cy]，可选 idx 或 frame_ids。扫描目录需保存同次运行的至少两个 .rgbd 包（可在新输出目录设置 LS_EVIDENCE=1）。单个末帧无法校验多帧稳定性。输出 calibration.json、observations.jsonl、report.md 和各检出类别的示例图。示例按可见像素与支持分选取，仅代表该次观测，不能用作下个场景的固定标定。未检测目标返回 not_detected。

在 Relight 目录执行 `python -W error -m unittest test_objects_rt test_stream_room test_scan_or_replay`。测试覆盖世界刚体变换、不同起始序号、丢帧、场景突变、重置、俯仰初值恢复、无深度和错误语义拒绝、前景遮挡、目标过期及旧路径。

在线测量使用隔离目录 out/objects_rt/scan。先运行 serve.py，环境设置 LS_STREAM=1、LS_OBJECTS=1、LS_REPLAY_SLEEP=0.03333333、LS_GRID=384,160,448、LS_GORIGIN=-6,-2.5,-7。运行 `python live_scan.py --out out/objects_rt/scan --replay ../temp/tum/fr1_room_52full.npz --seconds 600`，同时运行 `node check_stream.cjs objects`。测量脚本只用于该 1362 帧序列。结束后 `python archive_objects_rt.py 新编号` 以时间戳校验并归档。诊断工具和显示页面均不参与定位。

按需设置 `LS_STREAM_TIMING=1`，在 stream.jsonl 查看写包线程等待跟踪的耗时和两处帧覆盖计数。详见[计时方法与汇总脚本](out/objects_rt/stream_timing.md)。
