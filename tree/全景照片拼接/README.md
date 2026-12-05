# 全景照片拼接（图片拼接）

多张照片 → 全景图（SIFT/ORB 特征 + RANSAC 单应 + 加权融合）。

## 用法

1. 把照片放到 `input/` 目录（jpg/png，按文件名顺序拼接，相邻照片需有 20%+ 重叠）
2. 双击 `run_panorama.bat`
3. 输出：`output/panorama_*/panorama.jpg`

命令行：
```
python panorama_stitch.py --dir input          # 目录批量
python panorama_stitch.py --images a.jpg b.jpg c.jpg
python panorama_stitch.py --dir input --method opencv   # 用 OpenCV Stitcher
```

## 算法

- **特征**：SIFT（默认）/ ORB
- **匹配**：BFMatcher + Lowe ratio test (0.72)
- **对齐**：RANSAC 单应矩阵（findHomography），顺序累积（img[i]→img[i+1] 累乘到参考帧）
- **融合**：透视变换 + 加权平均（重叠区渐变）
- **兜底**：手动失败自动切 OpenCV Stitcher

## 实测

| 测试 | 结果 |
|---|---|
| 4 张数据集连续帧 | **1281×803 全景**，SIFT inliers 1187-1395，0.7 秒，接缝自然 |

## 限制

- 相邻照片需有足够重叠（建议 30%+）
- 大视差/纯白墙/移动物体可能拼接失败
- 多图（>10 张）顺序累积可能有轻微漂移；需要更稳可用 OpenCV Stitcher
