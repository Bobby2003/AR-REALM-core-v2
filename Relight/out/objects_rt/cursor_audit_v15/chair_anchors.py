"""List anchors in kept packets: seq(original) + P=partial back, M=model, N=model null.

Usage: chair_anchors.py [--kind cup] <dir>:<seq offset> ...
"""
import glob, json, re, struct, sys

args = sys.argv[1:]
kind = 'chair'
if args[:1] == ['--kind']:
    kind, args = args[1], args[2:]
for d, off in [(a.split(':')[0], int(a.split(':')[1])) for a in args]:
    rows = []
    files = sorted(glob.glob(f'{d}/sample*.rgbd'), key=lambda s: int(re.findall(r'(\d+)\.rgbd', s)[0]))
    for f in files:
        b = open(f, 'rb').read()
        n = struct.unpack('<I', b[:4])[0]
        h = json.loads(b[4:4 + n])
        c = (h.get('objects') or {}).get('anchors', {}).get(kind)
        if not c:
            continue
        flag = 'P' if c.get('partial') else ''
        flag += 'M' if c.get('model') else ('N' if 'model' in c and c['model'] is None else '')
        rows.append(f"{h['seq']}({h['seq'] + off}){flag}")
    print(d, ' '.join(rows))
