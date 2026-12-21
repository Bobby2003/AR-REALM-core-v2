"""Share of an object's mask pixels left unchanged by a style (old object still showing).

Usage: uncovered.py <audit tag>[,<tag>...] <control> <label> <seq> [seq...]
"""
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
SRC = HERE.parents[1] / 'Relight/out/objects_rt/cursor_full'


def mask(seq):
    data = (SRC / f'sample{seq}.rgbd').read_bytes()
    n = struct.unpack('<I', data[:4])[0]
    head = json.loads(data[4:4 + n])
    m = np.frombuffer(data[-head['objectBytes']:], 'B').reshape(head['intr'][5] // 2, head['intr'][4] // 2)
    return cv2.resize(m, (head['intr'][4], head['intr'][5]), interpolation=cv2.INTER_NEAREST)


def image(path):
    return cv2.imdecode(np.fromfile(path, 'B'), cv2.IMREAD_COLOR).astype(int)


tags, control, label = sys.argv[1].split(','), sys.argv[2], int(sys.argv[3])
for seq in sys.argv[4:]:
    m = mask(seq) == label
    row = [seq, int(m.sum())]
    for tag in tags:
        off = image(HERE / 'audit' / tag / f'{seq}-off.jpg')
        on = image(HERE / 'audit' / tag / f'{seq}-{control}1.jpg')
        same = np.abs(on - off).sum(2) < 30
        row.append(f'{tag} {100 * (same & m).sum() / max(m.sum(), 1):.1f}%')
    print(*row)
