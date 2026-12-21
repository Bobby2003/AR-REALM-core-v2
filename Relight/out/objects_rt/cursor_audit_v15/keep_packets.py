"""Copy distinct current.rgbd packets of a live run to sample<seq>.rgbd.

Usage: keep_packets.py <out dir> [idle seconds] [comma separated seqs to keep]
"""
import json
import struct
import sys
import time
from pathlib import Path

src = Path(sys.argv[1])
wait = float(sys.argv[2]) if len(sys.argv) > 2 else 40
wanted = {int(s) for s in sys.argv[3].split(',')} if len(sys.argv) > 3 else None
seen, kept = set(), []
idle = time.time()
while time.time() - idle < wait:
    try:
        data = (src / 'current.rgbd').read_bytes()
        n = struct.unpack('<I', data[:4])[0]
        seq = json.loads(data[4:4 + n])['seq']
    except (OSError, ValueError, struct.error):
        time.sleep(.01)
        continue
    if seq not in seen:
        seen.add(seq)
        idle = time.time()
        if wanted is None or seq in wanted:
            (src / f'sample{seq}.rgbd').write_bytes(data)
            kept.append(seq)
    time.sleep(.01)
print(len(seen), 'seen', len(kept), 'kept', sorted(kept))
if wanted:
    print('missing', sorted(wanted - set(kept)))
