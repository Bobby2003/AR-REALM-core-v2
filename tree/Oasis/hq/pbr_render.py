"""Filament PBR 渲染（Open3D 0.19 OffscreenRenderer）——高质量离屏渲染。

材质：defaultLit（PBR：base_color/roughness/metallic），方向光 + 关闭天空盒 IBL（避免蓝色调）。
输入：oasis_hq_final.ply / oasis_hq_polished.ply（干净单层白模，7.95 万顶点）
输出：hq_pbr/view_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SRC = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_polished.ply"
FALLBACK = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_final.ply"
OUT_DIR = ROOT / "temp" / "research_data" / "hq_pbr"
TEXTURED_PATH = Path(r"C:\Users\Bobby2003\AppData\Local\Temp\oasis_hq_opt\async_mesh_textured.obj")
TEX_DIR = TEXTURED_PATH.parent


def main() -> int:
    import open3d as o3d
    from open3d.visualization import rendering

    src = SRC if SRC.exists() else FALLBACK
    mesh = o3d.io.read_triangle_mesh(str(src))
    print(f"[pbr] loaded {src.name}: verts={len(mesh.vertices)} tris={len(mesh.triangles)} "
          f"colors={mesh.has_vertex_colors()}", flush=True)
    if not mesh.has_vertex_colors():
        mesh.paint_uniform_color([0.78, 0.76, 0.72])
    mesh.compute_vertex_normals()
    # 纹理网格（带 UV + 贴图）
    MESH_TS = None
    try:
        if TEXTURED_PATH.exists():
            MESH_TS = o3d.io.read_triangle_mesh(str(TEXTURED_PATH))
            MESH_TS.compute_vertex_normals()
            print(f"[pbr] textured mesh: verts={len(MESH_TS.vertices)} tris={len(MESH_TS.triangles)} "
                  f"tex={len(MESH_TS.textures)}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[pbr] textured mesh load failed: {exc!r}", flush=True)
    if MESH_TS is None:
        MESH_TS = mesh
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 1600, 1000
    aabb = mesh.get_axis_aligned_bounding_box()
    center = np.asarray(aabb.get_center())
    extent = float(np.linalg.norm(aabb.get_extent()))
    views = {
        "a": np.array([0.0, 0.18, -1.0]),
        "b": np.array([1.0, 0.25, -0.35]),
        "c": np.array([-1.0, 0.12, -0.25]),
        "d": np.array([0.0, 1.0, -0.3]),
    }
    for name, front in views.items():
        try:
            ri = rendering.OffscreenRenderer(W, H)
            ri.scene.set_background_color([0.16, 0.16, 0.18, 1.0])
            try:
                ri.scene.scene.set_indirect_light_intensity(2.5)
            except Exception:
                pass
            fn = front / np.linalg.norm(front)
            # 默认天空盒 IBL 提供光照（不再手动设 sun，手动设置会导致全黑）
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            mat.base_color = [1.0, 1.0, 1.0, 1.0]
            mat.base_roughness = 0.9
            mat.base_metallic = 0.0
            try:
                pngs = sorted(TEX_DIR.glob("*.png"))
                if pngs:
                    mat.albedo_img = o3d.io.read_image(str(pngs[0]))
                    print(f"[pbr] albedo image: {pngs[0].name}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[pbr] albedo load failed: {exc!r}", flush=True)
            ri.scene.add_geometry("mesh", MESH_TS, mat)
            # 相机：模型占画面主体
            up = np.array([0.0, 1.0, 0.0])
            eye = center - fn * 2.0
            lookat = center + fn * 0.8
            ri.setup_camera(70.0, lookat, eye, up)
            img = ri.render_to_image()
            o3d.io.write_image(str(OUT_DIR / f"view_{name}.png"), img)
            print(f"[pbr] rendered {name}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[pbr] render {name} failed: {exc!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
