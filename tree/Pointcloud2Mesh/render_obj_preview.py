"""把 OBJ（含四边形/多边形面）三角化并渲染预览图。

用法：python render_obj_preview.py <input.obj> <outdir>
（Open3D 读多边形 OBJ 不稳，这里手动解析 v/f，三角化后交给 render_mesh.py 渲染）
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    import open3d as o3d

    src = Path(sys.argv[1])
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else src.parent / "views"
    outdir.mkdir(parents=True, exist_ok=True)
    verts, faces = [], []
    for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif line.startswith("f "):
            idx = [int(x.split("/")[0]) - 1 for x in line.split()[1:]]
            if len(idx) == 4:
                faces.append([idx[0], idx[1], idx[2]])
                faces.append([idx[0], idx[2], idx[3]])
            elif len(idx) >= 3:
                for i in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[i], idx[i + 1]])
    if not verts or not faces:
        print("empty mesh")
        return 1
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(np.asarray(verts, dtype=np.float64))
    m.triangles = o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32))
    m.compute_vertex_normals()
    ply = outdir / "planar_tri.ply"
    o3d.io.write_triangle_mesh(str(ply), m, write_vertex_normals=True)
    print(f"triangulated: verts={len(verts)} tris={len(faces)} -> {ply}")
    # 调 render_mesh.py 渲染
    render = Path(__file__).resolve().parents[2] / "temp" / "research_data" / "render_mesh.py"
    if render.exists():
        subprocess.run([sys.executable, str(render), str(ply), str(outdir)],
                       cwd=str(render.parent), check=False)
        print("rendered views to", outdir)
    else:
        print("render_mesh.py not found:", render)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
