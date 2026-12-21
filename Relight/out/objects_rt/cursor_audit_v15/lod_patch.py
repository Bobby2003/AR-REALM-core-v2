"""Rewrite texture(s, p) as textureLod(s, p, 0.) in a shader; writes a copy, never the input.

Usage: lod_patch.py <in.frag> <out.frag>
"""
import re
import sys

src = open(sys.argv[1], encoding='utf8', newline='').read()
out, i = [], 0
for m in re.finditer(r'\btexture\(', src):
    if m.start() < i:
        continue
    depth, j = 1, m.end()
    while depth:
        depth += {'(': 1, ')': -1}.get(src[j], 0)
        j += 1
    out.append(src[i:m.start()] + 'textureLod(' + src[m.end():j - 1] + ',0.)')
    i = j
out.append(src[i:])
open(sys.argv[2], 'w', encoding='utf8', newline='').write(''.join(out))

