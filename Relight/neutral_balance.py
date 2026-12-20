"""Neutralise the cool/purple cast of the fused vertex colours.

The gain chain (color_normalize.py) anchored at keyframe 100 leaves a global tint.  The
room's walls are white paint, so we take the ADE "wall" vertices as the white reference:
scale each channel so their mean colour becomes neutral (R = G = B).

    python neutral_balance.py      # rewrites out/room02_global.ply + .glb
"""
from __future__ import annotations
import json
import importlib.util
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

HERE = Path(__file__).resolve().parent


def main():
    spec = importlib.util.spec_from_file_location('rm', str(HERE / 'rematerialize.py'))
    rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)
    ply = HERE / 'out/room02_global.ply'
    om = o3d.io.read_triangle_mesh(str(ply), enable_post_processing=False)
    V = np.asarray(om.vertices).astype(np.float64)
    C = np.asarray(om.vertex_colors).astype(np.float64)
    C = np.clip(C if C.max() <= 1.0001 else C / 255., 0, 1) * 255.
    cls, _ = rm.semantic_classes_scene(V, step=4)
    wall = cls == 1
    m = C[wall].mean(0)
    target = float(m.mean())
    gain = target / m
    print('wall mean rgb', np.round(m, 1), '-> gain', np.round(gain, 3))
    C2 = np.clip(C * gain, 0, 255).astype(np.uint8)
    om.vertex_colors = o3d.utility.Vector3dVector(C2.astype(np.float64) / 255.)
    o3d.io.write_triangle_mesh(str(ply), om, write_ascii=False, write_vertex_colors=True)
    F = np.asarray(om.triangles).astype(np.int32)
    lin = (C2.astype(np.float32) / 255.)
    lin = np.where(lin <= .04045, lin / 12.92, ((lin + .055) / 1.055) ** 2.4)
    tm = trimesh.Trimesh(np.asarray(om.vertices).astype(np.float32), F,
                         vertex_colors=(lin * 255).astype(np.uint8), process=False)
    tm.export(str(HERE / 'out/room02_global.glb'))
    print('rewrote', ply, 'and room02_global.glb')
    print('wall mean after', np.round(C2[wall].mean(0), 1))


if __name__ == '__main__':
    main()
