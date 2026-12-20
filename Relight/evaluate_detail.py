"""Compare the two render paths on the original 175 held-out TUM poses."""
import argparse
import http.client
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "temp" / "tum" / "splat"
OUT = HERE / "out" / "detail"


def compare_renderers(poses, frames, reference):
    import torch
    sys.path.insert(0, str(DATA))
    from render_views import GSRenderer, orbit_pose, psnr_u8, ssim_torch, write_png
    from detail_renderer import DetailRenderer

    native = GSRenderer()
    enhanced = DetailRenderer(native, DATA)
    if np.intersect1d(frames, enhanced.indices).size:
        raise ValueError("Training views overlap with the evaluation split")

    def metrics(rgb, target):
        def tensor(image):
            return torch.from_numpy(image).to(native.device).permute(2, 0, 1)[None].float() / 255

        ssim = ssim_torch(tensor(rgb), tensor(target), native._win).item()
        return psnr_u8(rgb, target), ssim

    rows = []
    for pose, frame, target in zip(poses, frames, reference):
        start = time.perf_counter()
        a = native.render_pose(pose, bg=(0., 0., 0.))
        middle = time.perf_counter()
        b = enhanced.render(pose, bg=0.)
        end = time.perf_counter()
        rows.append([int(frame), *metrics(a, target), *metrics(b, target),
                     (middle - start) * 1000, (end - middle) * 1000])
        if frame in (70, 300, 1020, 1300):
            write_png(OUT / f"{frame}.png", np.hstack([a, b, target]))
        if frame == 1020:
            samples = []
            for angle in [-14, -7, 0, 7, 14]:
                viewpoint = orbit_pose(pose, yaw_deg=angle)
                pair = [native.render_pose(viewpoint, bg=(.5,) * 3), enhanced.render(viewpoint)]
                samples.append(np.hstack(pair))
            write_png(OUT / "orbit.png", np.vstack(samples))
    return rows


def compare_http(poses, frames, reference):
    client = http.client.HTTPConnection("127.0.0.1", 8792, timeout=15)
    rows = []
    try:
        for pose, frame, target in zip(poses, frames, reference):
            row = [int(frame)]
            url = "/render?pose=" + ",".join(f"{v:.6f}" for v in pose.flat)
            for query in ["&detail=0", "&detail=1", "&detail=1&preview=1"]:
                start = time.perf_counter()
                client.request("GET", url + query)
                response = client.getresponse()
                blob = response.read()
                if response.status != 200:
                    raise RuntimeError(blob[:160])
                image = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
                ms = (time.perf_counter() - start) * 1000
                expected = (480, 640) if "preview=1" in query else (960, 1280)
                if image is None or image.shape[:2] != expected:
                    raise ValueError(f"Expected a {expected} image for {query}")
                rgb = cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                row.extend([cv2.PSNR(rgb, target), ms])
            rows.append(row)
    finally:
        client.close()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="Test JPEG delivery on port 8792")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with np.load(DATA / "test_cache.npz") as test:
        inputs = test["poses"], test["idx"], test["rgb"]
    if args.http:
        results = compare_http(*inputs)
        columns = ["frame", "gs_psnr", "gs_ms", "detail_psnr", "detail_ms", "preview_psnr", "preview_ms"]
        output = OUT / "http.json"
    else:
        results = compare_renderers(*inputs)
        columns = ["frame", "gs_psnr", "gs_ssim", "detail_psnr", "detail_ssim", "gs_ms", "detail_ms"]
        output = OUT / "eval.json"
    values = np.array(results)
    print("Mean", dict(zip(columns[1:], values[:, 1:].mean(axis=0).tolist())))
    print("Median", dict(zip(columns[1:], np.median(values[:, 1:], axis=0).tolist())))
    print("PSNR improvements", int((values[:, 3] > values[:, 1]).sum()), "/", len(results))
    output.write_text(json.dumps(dict(columns=columns, results=results), indent=1), encoding="utf-8")
