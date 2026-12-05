"""SAM 像素级分割：用之前视觉标注的 18 个 bbox 作为 prompt -> 每个物体像素 mask -> 彩色叠加+轮廓。

用法: python sam_segment.py [--input <img>] [--weights sam_weights]
输出: sam_annotated.jpg（彩色 mask+轮廓+标签）+ masks/<id>_<name>.png + masks.json
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# 与 annotate_objects.py 相同的物体定义（坐标按 1280x800）
OBJECTS = [
    ("天花板", (0, 0, 1280, 120), (120, 120, 130)),
    ("左墙", (0, 90, 200, 700), (140, 140, 150)),
    ("正面墙", (200, 90, 1100, 700), (150, 150, 160)),
    ("地面", (0, 700, 1280, 800), (110, 110, 105)),
    ("顶灯", (520, 10, 780, 70), (255, 250, 200)),
    ("木柜", (340, 300, 760, 640), (60, 40, 25)),
    ("柜顶纸箱堆", (280, 130, 760, 310), (200, 170, 100)),
    ("纸箱(左侧地上)", (240, 380, 340, 620), (190, 160, 95)),
    ("木门", (880, 280, 1010, 660), (90, 60, 30)),
    ("门上小窗", (890, 120, 1000, 280), (40, 40, 50)),
    ("管道", (1050, 250, 1090, 700), (160, 160, 160)),
    ("蓝色周转箱", (720, 560, 800, 720), (40, 70, 160)),
    ("办公椅", (40, 480, 300, 800), (30, 30, 32)),
    ("小风扇", (480, 500, 580, 640), (230, 230, 228)),
    ("水瓶", (560, 560, 700, 720), (170, 210, 230)),
    ("绿色切割垫", (640, 640, 900, 740), (50, 140, 80)),
    ("橙色小物", (740, 620, 820, 700), (220, 130, 40)),
    ("玻璃桌面", (300, 700, 1280, 800), (160, 210, 205)),
]


def load_image(p):
    import cv2
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--weights", default=str(HERE / "sam_weights"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import cv2
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from transformers import SamModel, SamProcessor

    src = Path(args.input) if args.input else (ROOT / "temp" / "research_data" / "dataset_20261116_195550" / "color" / "00001.jpg")
    img_bgr = load_image(src)
    if img_bgr is None:
        print(f"[sam] 读图失败: {src}", flush=True)
        return 1
    H, W = img_bgr.shape[:2]
    print(f"[sam] 原图 {W}x{H}", flush=True)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    t0 = __import__("time").perf_counter()
    print("[sam] 加载 SAM 模型...", flush=True)
    model = SamModel.from_pretrained(str(args.weights), local_files_only=True).to("cuda")
    processor = SamProcessor.from_pretrained(str(args.weights), local_files_only=True)
    print(f"[sam] 模型加载 {__import__('time').perf_counter()-t0:.1f}s", flush=True)

    # bbox prompts（缩放到实际图尺寸）
    sx, sy = W / 1280.0, H / 800.0
    boxes = []
    for _, (x0, y0, x1, y1), _ in OBJECTS:
        boxes.append([x0 * sx, y0 * sy, x1 * sx, y1 * sy])
    print(f"[sam] {len(boxes)} 个 box prompt", flush=True)

    t0 = __import__("time").perf_counter()
    inputs = processor(images=Image.fromarray(img_rgb), input_boxes=[boxes], return_tensors="pt")
    device = "cuda"
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    iou = outputs.iou_scores.cpu().numpy()[0]   # (num_boxes, 3)
    masks = masks[0].numpy()                     # (num_boxes, 3, H, W)
    print(f"[sam] 分割完成 {__import__('time').perf_counter()-t0:.1f}s, masks {masks.shape}, iou {iou.shape}", flush=True)

    # 每个 box 取最高 iou 的 mask
    out_dir = Path(args.out) if args.out else (HERE / "sam_masks")
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    final_masks = []
    for i, (name, _, color) in enumerate(OBJECTS):
        k = int(np.argmax(iou[i]))
        m = masks[i][k] > 0.0
        final_masks.append(dict(id=i + 1, name=name, iou=float(iou[i][k]),
                                area=int(m.sum()), mask=m))
        print(f"  {i+1:2d}. {name:<10s} iou={iou[i][k]:.3f} area={int(m.sum())}", flush=True)

    # 彩色叠加 + 轮廓 + 标签
    overlay = img_rgb.astype(np.float32)
    boundaries = np.zeros((H, W), np.uint8)
    for fm in final_masks:
        m = fm["mask"]
        color = np.array(OBJECTS[fm["id"] - 1][2], dtype=np.float32)
        overlay[m] = overlay[m] * 0.55 + color * 0.45
        # 轮廓
        mm = (m.astype(np.uint8) * 255)
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(boundaries, cnts, -1, 255, 2)
        # 保存单 mask
        cv2.imencode(".png", mm)[1].tofile(str(out_dir / "masks" / f"{fm['id']:02d}_{fm['name']}.png"))
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    overlay[boundaries > 0] = [255, 255, 255]

    # 标签（PIL 中文）
    img_pil = Image.fromarray(overlay)
    draw = ImageDraw.Draw(img_pil, "RGBA")
    font = None
    for fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, 26)
            break
    for fm in final_masks:
        ys, xs = np.where(fm["mask"])
        if len(xs) == 0:
            continue
        cx, cy = int(np.median(xs)), int(np.median(ys))
        label = f"{fm['id']}.{fm['name']} ({fm['area']}px)"
        bbox_t = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox_t[2] - bbox_t[0], bbox_t[3] - bbox_t[1]
        x = min(max(cx - tw // 2, 0), W - tw - 10)
        y = min(max(cy - th // 2, 0), H - th - 10)
        draw.rectangle([x, y, x + tw + 8, y + th + 8], fill=(20, 20, 20, 210))
        draw.text((x + 4, y + 4), label, font=font, fill=(255, 255, 255, 255))
    out_p = out_dir / "sam_annotated.jpg"
    img_pil.save(str(out_p), quality=92)
    # 保存 JSON
    (out_dir / "masks.json").write_text(json.dumps([
        dict(id=f["id"], name=f["name"], iou=round(f["iou"], 3), area_px=f["area"],
             mask_png=f"masks/{f['id']:02d}_{f['name']}.png") for f in final_masks
    ], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sam] 输出: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
