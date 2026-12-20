"""Cache structural semantics for training views only."""
from pathlib import Path
import sys

import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'RealityEdit'))
from semantics import Parser


if __name__ == '__main__':
    parser = Parser('high')
    parser.lut[5] = 5
    with np.load(here.parent / 'temp/tum/splat/train_cache.npz') as data:
        images, ids = data['rgb'], data['idx']
    labels = []
    for i, image in enumerate(images):
        small = cv2.resize(image, (320,240), interpolation=cv2.INTER_AREA)
        labels.append(parser.predict(small))
        if i % 100 == 0:
            print(i, flush=True)
    np.savez_compressed(here/'out/training_labels.npz', ids=ids, labels=np.stack(labels))
