# AR-REALM-core-v2

从 `Graduation-Project` **忠实验证后重抽**的最小可运行产品栈。  
权威源：`C:\Users\Bobby2003\Desktop\杂项文件夹\end\Graduation-Project`  
本目录为干净拷贝，**未改业务逻辑**；旧版 `AR-REALM-core` 因后续改码/掺入实验文件，请勿当作源。

## 顶层结构

```text
AR-REALM-core-v2/
  README.md
  MIGRATION.md
  requirements.txt          # 推断依赖（源产品树无独立 requirements）
  ALL/                      # ★ 运行时 import 根（勿拆散）
    ARproject/              # Django Web
    Center_pipeline.py      # 总编排
    openni_process_runtime.py
    test_center_api.py
    Center_API说明.md
    Pointcloud2mesh/        # 实时 RGB-D → 网格
    PCAC/                   # 相机 + Orbbec OpenNI / DLL
    MeshFix/
    Material/               # 含 PBR 贴图库 1/ 2/ 3/
```

## 保留了什么

| 路径 | 作用 |
|------|------|
| `ALL/ARproject/` | Django 4.2 + Channels「AR REALM」Web |
| `ALL/Center_pipeline.py` | 扫描 → 网格 → 材质 → Web 总编排 |
| `ALL/Pointcloud2mesh/` | 实时重建（源码；不含 `log/` 运行日志） |
| `ALL/PCAC/` | 深度采集 / Orbbec（含 `Camera driver` DLL） |
| `ALL/MeshFix/` | 网格修复（产品路径：`mesh_refine_adapter_slim`） |
| `ALL/Material/` | 语义材质 + PBR `1/` `2/` `3/` |
| `ALL/openni_process_runtime.py` | OpenNI 进程级引用计数 |
| `ALL/test_center_api.py` / `Center_API说明.md` | 冒烟与 API 说明 |

相对路径约定：`ARproject/ARapp/center_bridge.py` 用 `parents[2]` 指向 `ALL`，再 `import Center_pipeline`。  
在 `ALL/ARproject` 下跑 Django 时，**必须保持 `ALL` 子目录同级结构**。

## 如何跑

1. **Python 3.x + MySQL**（库名默认 `arproject`，账号见 `ARproject/ARproject/settings.py`）。
2. 安装依赖（推断清单，可按本机环境微调）：

```powershell
pip install -r requirements.txt
```

> Open3D 若需 CUDA 轮子，勿用会覆盖 conda 环境的 pip 包；按本机已有 `open3d` 环境为准。

3. 启动 Web：

```powershell
cd ALL\ARproject
python manage.py migrate
python manage.py runserver
```

接 Orbbec 时建议：

```powershell
python manage.py runserver --noreload
```

4. Center 冒烟（工作目录必须是 `ALL`）：

```powershell
cd ALL
python test_center_api.py
```

## Orbbec / OpenNI

- 默认捆绑：`ALL/PCAC/Camera driver/Orbbec_Win64-Release/sdk/libs`
- 可用环境变量 `ORBBEC_SDK_PATH` 覆盖（以源码 `PCAC/orbbec_sdk.py` 为准）
- 业务代码应 import `PCAC.orbbec_sdk`

## 已知缺口

见 [`MIGRATION.md`](./MIGRATION.md)「剩余缺口」：源内硬编码密钥/密码、无官方 `requirements.txt`、未含 MySQL/相机硬件等。
