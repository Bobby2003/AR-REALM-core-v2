"""Zoomed crops around the cup anchor box: off | style for each (dir, packet dir, seq, style).

Usage: cup_crops.py <out.jpg> <audit tag>:<packet dir>:<seq>:<style> ...
"""
import json
import struct
import sys

import cv2
import numpy as np

root = '../temp/cursor_debug/audit/'
rows = []
for spec in sys.argv[2:]:
    tag, src, seq, style = spec.split(':')
    b = open(f'{src}/sample{seq}.rgbd', 'rb').read()
    n = struct.unpack('<I', b[:4])[0]
    x, y, r, bt = json.loads(b[4:4 + n])['objects']['anchors']['cup']['box']
    cx, cy, half = (x + r) / 2, (y + bt) / 2, max(r - x, bt - y) * 1.4 + 20
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(640, cx + half)), int(min(480, cy + half))
    tiles = []
    for name in ('off', style):
        img = cv2.imdecode(np.fromfile(f'{root}{tag}/{seq}-{name}.jpg', np.uint8), 1)
        tile = cv2.resize(img[y0:y1, x0:x1], (240, 240), interpolation=cv2.INTER_CUBIC)
        cv2.putText(tile, f'{tag} {seq} {name}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        tiles.append(tile)
    rows.append(np.hstack(tiles))
ok, buf = cv2.imencode('.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
buf.tofile(sys.argv[1])
