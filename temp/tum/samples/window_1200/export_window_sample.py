"""Export window_1200_sample.npz (frames 1170..1230 around frame 1200) from temp/tum/fr1_room_52full.npz.
Run from repo root:  python temp/tum/samples/window_1200/export_window_sample.py
windowpane_frac uses RealityEdit/semantics.py Parser('high') (ADE20K SegFormer 512 onnx, raw argmax == 8 windowpane).
"""
from pathlib import Path
import sys
import numpy as np
import cv2
here = Path(__file__).resolve().parent
root = here.parents[3]
sys.path.insert(0, str(root / 'RealityEdit'))
from semantics import Parser

def main():
    s = np.load(root / 'temp/tum/fr1_room_52full.npz')
    t = np.load(root / 'temp/tum/splat/train_cache.npz', allow_pickle=True)
    train_idx = set(int(x) for x in np.asarray(t['idx']).tolist())
    net = Parser('high').net
    ids = np.arange(1170, 1231)
    frac = []
    for f in ids:
        im = np.asarray(s['rgb'][f])
        x = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
        x -= np.float32([0.485, 0.456, 0.406]); x /= np.float32([0.229, 0.224, 0.225])
        lg = net.run(None, {'pixel_values': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0]
        lab = cv2.resize(lg.transpose(1, 2, 0), im.shape[1::-1]).argmax(2)
        frac.append(float((lab == 8).mean()))
    split = np.array(['train' if int(f) in train_idx else 'heldout' for f in ids])
    np.savez_compressed(here / 'window_1200_sample.npz', rgb=s['rgb'][ids], depth_mm=s['depth'][ids].astype(np.uint16),
                        K=s['K'].astype(np.float64), poses=s['poses'][ids].astype(np.float64), frame_ids=ids.astype(np.int32),
                        split=split, windowpane_frac=np.array(frac, np.float32))
    print('saved', len(ids), 'frames; visible(>0.02):', ids[np.array(frac) > 0.02].min(), '..', ids[np.array(frac) > 0.02].max())

if __name__ == '__main__':
    main()
