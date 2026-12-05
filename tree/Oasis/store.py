"""分块存储：把稀疏 TSDF 的块（tsdf/weight/块 mesh）落盘/读回（基础模型 M2）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ChunkStore:
    @staticmethod
    def save(tsdf_map, chunk_dir) -> dict:
        import open3d as o3d

        chunk_dir = Path(chunk_dir)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        blocks = sorted(tsdf_map.tsdf.keys())
        index = []
        for key in blocks:
            kdir = chunk_dir / f"chunk_{key[0]}_{key[1]}_{key[2]}"
            kdir.mkdir(exist_ok=True)
            np.save(kdir / "tsdf.npy", tsdf_map.tsdf[key])
            np.save(kdir / "weight.npy", tsdf_map.weight[key])
            mesh_entry = None
            if key in tsdf_map.block_mesh:
                v, f = tsdf_map.block_mesh[key]
                mesh = o3d.geometry.TriangleMesh()
                mesh.vertices = o3d.utility.Vector3dVector(v.astype(np.float64))
                mesh.triangles = o3d.utility.Vector3iVector(f.astype(np.int32))
                mesh.compute_vertex_normals()
                ply = kdir / "mesh.ply"
                o3d.io.write_triangle_mesh(str(ply), mesh, write_vertex_normals=True)
                mesh_entry = str(ply.relative_to(chunk_dir))
            meta = {"key": list(key), "verts": int(tsdf_map._n if False else 0),
                    "tsdf_shape": list(tsdf_map.tsdf[key].shape), "mesh": mesh_entry}
            (kdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            index.append(meta)
        manifest = {"chunks": index, "count": len(index)}
        (chunk_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")
        return {"ok": True, "chunks": len(index), "dir": str(chunk_dir)}

    @staticmethod
    def load(tsdf_map, chunk_dir) -> dict:
        import open3d as o3d

        chunk_dir = Path(chunk_dir)
        manifest = chunk_dir / "manifest.json"
        if not manifest.exists():
            return {"ok": False, "reason": "no manifest"}
        data = json.loads(manifest.read_text(encoding="utf-8"))
        loaded = 0
        for meta in data.get("chunks", []):
            key = tuple(int(x) for x in meta["key"])
            kdir = chunk_dir / f"chunk_{key[0]}_{key[1]}_{key[2]}"
            tsdf = np.load(kdir / "tsdf.npy")
            weight = np.load(kdir / "weight.npy")
            tsdf_map.tsdf[key] = tsdf
            tsdf_map.weight[key] = weight
            mesh_path = meta.get("mesh")
            if mesh_path:
                m = o3d.io.read_triangle_mesh(str(chunk_dir / mesh_path))
                if len(m.vertices):
                    v = np.asarray(m.vertices, dtype=np.float32)
                    f = np.asarray(m.triangles, dtype=np.int32)
                    tsdf_map.block_mesh[key] = (v, f)
            loaded += 1
        return {"ok": True, "chunks": loaded, "dir": str(chunk_dir)}
