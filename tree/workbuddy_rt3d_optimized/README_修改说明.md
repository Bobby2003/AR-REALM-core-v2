# workbuddy_rt3d_optimized — 优化版 RealTime3D

本文件夹是 `tree/RealTime3D` 的副本 + 修复版，**原始目录未改动**。所有改动点以 `[workbuddy-fix]` / `[workbuddy-note]` 注释标记。

## 一、最终采用的修复

| # | 文件 | 问题 | 修复 | 验证结果 |
|---|---|---|---|---|
| 1 | `csrc/mc_kernel.cu` | 法线硬编码 `(0,0,1)` → 白模无有效法线 | TSDF 中心差分算 `-∇TSDF` 并归一化 | 法线非零率 **100%**（基线导出全 0） |
| 2 | `rt3d_verify.py` | 导出 PLY 时 `Vn=zeros_like`，丢弃 kernel 法线 | 取 `out[1]` 法线，去重求均值后归一化导出 | 同上 |
| 3 | `rt3d_live.py` | `all_tris` 未定义 → 写进 SHM 的三角恒空；显示顶点与三角索引空间不一致 | 新增 `shm_verts`/`shm_faces`，顶点用去重坐标、三角加偏移，同一空间 | `verify_fixes.py` PASS |
| 4 | `rt3d_shm.py` + `unity/RT3DSharedMesh.cs` | Unity 按固定 `MAX_VERTS*12` 偏移读三角，Python 紧凑写 → VR 端永远读错 | Unity 改读 `HEADER+nVerts*12`；两端加 seqlock 防撕裂 | `verify_fixes.py` PASS（Python 与模拟 Unity 读端均一致） |
| 5 | `rt3d_ext.py` | 加 `RT3D_JIT=1` 开关，从本副本 csrc 重编译 kernel | — | JIT 编译成功（MC/TSDF/pose 均通过） |
| 6 | `csrc/pose_kernel_v2.cu` | 雅可比用未变换点，残差在 prev 系 | 改用变换后点 `(px,py,pz)` | 精度持平（见下），理论更一致 |

## 二、反直觉的实测发现：对称化 H 矩阵是有害的

代码审查时判断"kernel 只累加 H 上三角，Python 直接 `solve` 是 bug，应对称化补全"。**数据集实测推翻了这个判断**：

| 组合 | 帧间位移误差 | 位置误差 |
|---|---|---|
| 原始（无对称化＋原雅可比） | **0.34cm** | 11.4cm |
| 只改雅可比（无对称化） | **0.34cm** | 11.4cm |
| 只加对称化（原雅可比） | 0.69cm | 17.2cm |
| 对称化＋改雅可比 | 0.69cm | 17.2cm |

结论：**对称化使 ICP 精度退化一倍**，已回退（保留 `[workbuddy-note]` 说明）。雅可比修复对精度中性、予以保留。

这说明：纯静态代码审查发现的"数学不严谨"未必是实际 bug——`np.linalg.solve` 对半矩阵＋对角阻尼的形式在这套迭代里恰好形成了有效的近似更新。**任何"修复"都必须用数据验证**，这也是本次全程跑数据集的原因。

## 三、验证方式（统一用 `dataset_20261116_195550`，731 帧 / 1280×800）

环境：`C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe`（torch 2.6+cu124，CUDA 8.9；JIT 需 VS2022 的 cl.exe）

```bash
# 1) 单元验证（秒级，无需 CUDA）：SHM 协议/seqlock、ICP 对称化数学、语法
python verify_fixes.py

# 2) 重建验证：基线用 ext/ 预编译 pyd；优化版设 RT3D_JIT=1 重编译改过的 kernel
python rt3d_verify.py --frames 731 --step 2
set RT3D_JIT=1 && python rt3d_verify.py --frames 731 --step 2

# 3) ICP 精度验证
python test_pose2_fixed.py     # 修改后（雅可比修复）
python test_pose2_orig.py      # 修改前对照
```

JIT 编译命令（Bash，需 VS2022 cl.exe + 禁 shim）：
```bash
export PATH="/c/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.43.34808/bin/Hostx64/x64:$PATH"
env -u CODEBUDDY_SESSION_ID -u CLAUDE_SESSION_ID \
  TORCH_EXTENSIONS_DIR="$PWD/output/jit_cache2" TORCH_CUDA_ARCH_LIST=8.9 RT3D_JIT=1 \
  C:/Users/Bobby2003/anaconda3/envs/graduation-cu124-o3d/python.exe <脚本>
```

## 四、关键实测数据对比

| 指标 | 修改前基线 | 修改后 | 结论 |
|---|---|---|---|
| 融合帧数/耗时 | 366 帧 / 4.6s | 366 帧 / 3.7s | 无回归 |
| 块数 | 23136 | 23136 | 几何一致 |
| MC 三角数 | 2371605 | 2371605 | 几何一致 |
| 去重顶点 | 1440247 | 1440247 | 几何一致 |
| **法线非零率** | 硬编码 (0,0,1)，PLY 导出全 0 | **100%** | 修复生效 |
| ICP 帧间误差 | 0.34cm | 0.34cm | 持平 |
| 单元验证 | — | 6/6 PASS | 全通过 |

## 五、未纳入的更深优化（P1/P2）

MC 输出缓冲全量 `zeros(max_tris*3)`、TSDF 全扫 1600 万体素、访存不合并、全局原子竞争等，需重编译预编译 pyd 且收益需真机长时验证，本轮未动。
