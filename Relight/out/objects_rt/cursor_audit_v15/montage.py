import json, shutil, sys
from pathlib import Path
import cv2, numpy as np

root = Path(__file__).parent / 'audit'
old, new, out = root / sys.argv[1], root / sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
pairs = [('1196', 'blind1'), ('1196', 'blind2'), ('544', 'fabric1'), ('548', 'seat1'), ('652', 'top1'), ('652', 'table1'), ('652', 'table2'), ('1227', 'top2'), ('665', 'mug2'),
         ('666', 'mug1'), ('696', 'mug2'), ('1208', 'top1'), ('1227', 'table1'), ('1227', 'top1')]

def load(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)

for seq, ctl in pairs:
    pa, pb = old / f'{seq}-{ctl}.jpg', new / f'{seq}-{ctl}.jpg'
    if not (pa.exists() and pb.exists()):
        print('skip', seq, ctl)
        continue
    a, b = load(pa), load(pb)
    for img, name in ((a, sys.argv[1]), (b, sys.argv[2])):
        cv2.putText(img, f'{seq} {ctl} {name}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
    ok, buf = cv2.imencode('.jpg', np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    buf.tofile(str(out / f'{seq}-{ctl}.jpg'))
for name in (sys.argv[1], sys.argv[2]):
    shutil.copy(root / name / 'audit.json', out / f'audit_{name}.json')
