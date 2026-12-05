"""用视觉理解在原图上标注物体轮廓（bbox + 标签），验证"我看懂了什么/在哪"。

输入：原图（默认数据集同场景帧 1280x800，或 --input）
输出：annotated.jpg（原图 + 彩色 bbox + 标签）+ objects.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# 基于视觉理解的物体标注（坐标按 1280x800 原图；来源：数据集办公室场景）
# 每个: name, bbox(x0,y0,x1,y1), color, note
OBJECTS = [
    # 房间结构
    ("天花板", (0, 0, 1280, 120), (120, 120, 130), "吊顶+石膏板"),
    ("左墙",   (0, 90, 200, 700), (140, 140, 150), "白墙"),
    ("正面墙", (200, 90, 1100, 700), (150, 150, 160), "白墙"),
    ("地面",   (0, 700, 1280, 800), (110, 110, 105), "浅色地面"),
    ("顶灯",   (520, 10, 780, 70), (255, 250, 200), "方形吸顶灯"),
    # 家具/物体
    ("木柜(2个玻璃门柜)", (340, 300, 760, 640), (60, 40, 25), "深色木柜"),
    ("柜顶纸箱堆", (280, 130, 760, 310), (200, 170, 100), "3层纸箱"),
    ("纸箱(左侧地上)", (240, 380, 340, 620), (190, 160, 95), "纸箱"),
    ("木门", (880, 280, 1010, 660), (90, 60, 30), "深棕木门"),
    ("门上小窗", (890, 120, 1000, 280), (40, 40, 50), "2格深色玻璃"),
    ("管道(右侧竖管)", (1050, 250, 1090, 700), (160, 160, 160), "金属立管"),
    ("蓝色周转箱", (720, 560, 800, 720), (40, 70, 160), "塑料箱"),
    # 前景
    ("办公椅", (40, 480, 300, 800), (30, 30, 32), "黑色网面椅"),
    ("小风扇", (480, 500, 580, 640), (230, 230, 228), "白色桌面风扇"),
    ("水瓶(3个)", (560, 560, 700, 720), (170, 210, 230), "瓶装水"),
    ("绿色切割垫", (640, 640, 900, 740), (50, 140, 80), "A2切割垫"),
    ("橙色小物", (740, 620, 820, 700), (220, 130, 40), "小物件"),
    ("玻璃桌面(前景)", (300, 700, 1280, 800), (160, 210, 205), "玻璃桌"),
]


def load_image(p):
    import cv2
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2
    src = Path(args.input) if args.input else (ROOT / "temp" / "research_data" / "dataset_20261116_195550" / "color" / "00001.jpg")
    img = load_image(src)
    if img is None:
        print(f"[ann] 读图失败: {src}", flush=True)
        return 1
    h, w = img.shape[:2]
    print(f"[ann] 原图 {w}x{h}", flush=True)
    sx, sy = w / 1280.0, h / 800.0     # 标注坐标按 1280x800 设计，缩放到实际
    canvas = img.copy()
    # 半透明色块 + 边框 + 标签
    for i, (name, (x0, y0, x1, y1), color, note) in enumerate(OBJECTS):
        x0, x1 = int(x0 * sx), int(x1 * sx)
        y0, y1 = int(y0 * sy), int(y1 * sy)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
        canvas = cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 3)
        label = f"{i+1}.{name}"
        # 标签背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ly = max(y0 - 8, th + 6)
        cv2.rectangle(canvas, (x0, ly - th - 6), (x0 + tw + 8, ly + 2), color, -1)
        cv2.putText(canvas, label, (x0 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # PIL 重新绘制（中文标签）
    from PIL import Image, ImageDraw, ImageFont
    img_pil = Image.open(str(src)).convert("RGB")
    draw = ImageDraw.Draw(img_pil, "RGBA")
    font_paths = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyhbd.ttc"]
    font = None
    for fp in font_paths:
        if Path(fp).exists():
            font = ImageFont.truetype(fp, 26)
            break
    if font is None:
        font = ImageFont.load_default()
    for i, (name, (x0, y0, x1, y1), color, note) in enumerate(OBJECTS):
        x0, x1 = int(x0 * sx), int(x1 * sx)
        y0, y1 = int(y0 * sy), int(y1 * sy)
        rgba = (color[0], color[1], color[2], 46)
        draw.rectangle([x0, y0, x1, y1], fill=rgba, outline=color, width=3)
        label = f"{i+1}.{name}"
        bbox_t = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox_t[2] - bbox_t[0], bbox_t[3] - bbox_t[1]
        ly = max(y0 - th - 10, 0)
        draw.rectangle([x0, ly, x0 + tw + 10, ly + th + 10], fill=(color[0], color[1], color[2], 220))
        draw.text((x0 + 5, ly + 3), label, font=font, fill=(255, 255, 255, 255))
    out = Path(args.out) if args.out else (ROOT / "tree" / "全景照片拼接" / "annotated.jpg")
    img_pil.save(str(out), quality=92)
    # 物体清单 JSON
    objs = [dict(id=i + 1, name=name, bbox=[x0 * sx, y0 * sy, x1 * sx, y1 * sy], note=note)
            for i, (name, (x0, y0, x1, y1), color, note) in enumerate(OBJECTS)]
    (out.parent / "annotated_objects.json").write_text(json.dumps(objs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ann] 标注 {len(OBJECTS)} 个物体 -> {out}", flush=True)
    for o in objs:
        print(f"  {o['id']:2d}. {o['name']:<12s} bbox={[int(v) for v in o['bbox']]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
