"""Copy every distinct current.rgbd of a live run to sample<seq>.rgbd."""
import json
import struct
import sys
import time
from pathlib import Path

src = Path(sys.argv[1])
seen = set()
idle = time.time()
while time.time() - idle < float(sys.argv[2] if len(sys.argv) > 2 else 40):
    try:
        data = (src / 'current.rgbd').read_bytes()
        n = struct.unpack('<I', data[:4])[0]
        seq = json.loads(data[4:4 + n])['seq']
    except (OSError, ValueError, struct.error):
        time.sleep(.02)
        continue
    if seq not in seen:
        seen.add(seq)
        (src / f'sample{seq}.rgbd').write_bytes(data)
        idle = time.time()
    time.sleep(.02)
print(len(seen), 'packets', sorted(seen)[:3], '...', sorted(seen)[-3:])
