"""可撤销融合、缺口状态机、脏块 mesh 和纹理 tile 的单元测试。不打开相机。"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d

CURRENT_DIR = Path(__file__).resolve().parent
PACKAGE_PARENT = CURRENT_DIR.parent.parent
sys.path.insert(0, str(PACKAGE_PARENT))

from Pointcloud2mesh.mapping.block_registry import BlockKey, BlockRegistry, KeyframeRecord
from Pointcloud2mesh.mapping.gap_resolver import GapResolver
from Pointcloud2mesh.mapping.incremental_mesher import IncrementalMesher
from Pointcloud2mesh.mapping.reversible_integrator import ReversibleIntegrator, clear_blocks
from Pointcloud2mesh.mapping.texture_tile_grid import TextureTileGrid
from Pointcloud2mesh.mapping.mapper import Mapper


def pose_delta(T_new, T_old):
    delta = np.asarray(T_new, dtype=np.float64) @ np.linalg.inv(np.asarray(T_old, dtype=np.float64))
    trace = float(np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
    rot = float(np.degrees(np.arccos(trace)))
    trans = float(np.linalg.norm(delta[:3, 3]))
    return trans, rot


def yaw_pose(deg):
    th = np.deg2rad(deg)
    c = float(np.cos(th))
    s = float(np.sin(th))
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0] = c
    pose[0, 2] = s
    pose[2, 0] = -s
    pose[2, 2] = c
    return pose


def tensor_numpy(tensor):
    if hasattr(tensor, "is_cpu") and not bool(tensor.is_cpu):
        tensor = tensor.cpu()
    return tensor.numpy()


def cuda_available():
    try:
        return bool(o3d.core.cuda.is_available())
    except Exception:
        return False


def volume_device():
    if cuda_available():
        return o3d.core.Device("CUDA:0")
    return o3d.core.Device("CPU:0")


def make_volume():
    return o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
        ),
        attr_channels=(
            o3d.core.SizeVector([1]),
            o3d.core.SizeVector([1]),
            o3d.core.SizeVector([3]),
        ),
        voxel_size=0.04,
        block_resolution=16,
        block_count=128,
        device=volume_device(),
    )


def integrate_wall(volume, pose, depth_mm=1000):
    depth_np = np.full((48, 64), depth_mm, dtype=np.uint16)
    color_np = np.zeros((48, 64, 3), dtype=np.uint8)
    color_np[..., 0] = 220
    color_np[..., 1] = 30
    color_np[..., 2] = 40
    device = volume.hashmap().device
    depth = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(depth_np), device=device))
    color = o3d.t.geometry.Image(o3d.core.Tensor(np.ascontiguousarray(color_np), device=device))
    intrinsic = o3d.core.Tensor(
        [[80.0, 0.0, 32.0], [0.0, 80.0, 24.0], [0.0, 0.0, 1.0]],
        dtype=o3d.core.Dtype.Float64,
    )
    extrinsic = o3d.core.Tensor(np.asarray(pose, dtype=np.float64), dtype=o3d.core.Dtype.Float64)
    blocks = volume.compute_unique_block_coordinates(depth, intrinsic, extrinsic, 1000.0, 3.0, 2.5)
    volume.integrate(blocks, depth, color, intrinsic, intrinsic, extrinsic, 1000.0, 3.0, 2.5)
    return np.asarray(tensor_numpy(blocks), dtype=np.int32), depth_np, color_np, intrinsic.numpy()


def test_gap_state_machine():
    anchor = np.eye(4)
    resolver = GapResolver(max_gap_frames=3, max_gap_seconds=10.0)
    first = resolver.step(yaw_pose(20.0), 0.0, 1, 1, anchor, pose_delta)
    assert first.integrate is False
    assert first.state == "PENDING_GAP"
    second = resolver.step(yaw_pose(21.0), 0.2, 2, 2, anchor, pose_delta)
    assert second.integrate is False
    third = resolver.step(yaw_pose(22.0), 0.4, 3, 3, anchor, pose_delta)
    assert third.integrate is False
    assert third.abandoned is True
    assert third.reason == "gap_abandoned"
    assert resolver.state == "NORMAL"

    near = GapResolver(max_gap_frames=30, max_gap_seconds=3.0)
    assert near.step(yaw_pose(20.0), 0.0, 1, 1, anchor, pose_delta).integrate is False
    hold = near.step(yaw_pose(4.0), 0.1, 2, 2, anchor, pose_delta)
    assert hold.integrate is False
    assert hold.state == "PENDING_GAP"
    back = near.step(yaw_pose(1.0), 0.2, 3, 3, anchor, pose_delta)
    assert back.integrate is True
    assert back.large_gap is True
    assert back.reason == "gap_recovered_large"

    small = GapResolver(jump_rot_deg=3.0, resume_rot_deg=2.0, small_gap_rot_deg=5.0)
    assert small.step(yaw_pose(4.0), 0.0, 1, 7, anchor, pose_delta).integrate is False
    recovered = small.step(yaw_pose(1.0), 0.1, 2, 8, anchor, pose_delta)
    assert recovered.integrate is True
    assert recovered.large_gap is False
    assert recovered.release_ids == [7]


def test_registry_debounce_and_png_spill():
    with tempfile.TemporaryDirectory() as tmp:
        registry = BlockRegistry(tmp, lru_size=1, ring_size=8)
        depth = np.full((8, 8), 1000, dtype=np.uint16)
        color = np.zeros((8, 8, 3), dtype=np.uint8)
        intrinsic = np.eye(3)
        registry.remember(
            KeyframeRecord(1, np.eye(4), intrinsic, 1000.0, 3.0, depth, color, frame_id=1)
        )
        registry.remember(
            KeyframeRecord(2, np.eye(4), intrinsic, 1000.0, 3.0, depth.copy(), color.copy(), frame_id=2)
        )
        first = registry.get(1)
        assert first.depth_u16 is not None
        assert Path(tmp, "1_depth.png").exists()
        blocks = np.asarray([[0, 0, 1], [1, 0, 1]], dtype=np.int32)
        registry.on_integrate(blocks, 2)
        assert set(registry.blocks_of(2)) == {BlockKey(0, 0, 1), BlockKey(1, 0, 1)}
        registry.mark_dirty([BlockKey(0, 0, 1)], "pose_update")
        registry.mark_dirty([BlockKey(0, 0, 1)], "pose_update")
        assert registry.dirty_count() == 1
        assert registry.pop_dirty(4) == [BlockKey(0, 0, 1)]


def test_clear_and_replay_and_incremental_mesh():
    volume = make_volume()
    if cuda_available():
        assert str(volume.hashmap().device) == "CUDA:0"
        assert volume.hashmap().is_cpu is False
    else:
        assert str(volume.hashmap().device) == "CPU:0"
        assert volume.hashmap().is_cpu is True
    blocks, depth_np, color_np, intrinsic = integrate_wall(volume, np.eye(4))
    assert blocks.shape[1] == 3
    weight_before = float(tensor_numpy(volume.attribute("weight")).sum())
    assert weight_before > 0

    with tempfile.TemporaryDirectory() as tmp:
        registry = BlockRegistry(tmp, lru_size=4, ring_size=8)
        registry.remember(
            KeyframeRecord(
                1,
                np.eye(4),
                intrinsic,
                1000.0,
                3.0,
                depth_np,
                color_np,
                frame_id=1,
            )
        )
        registry.on_integrate(blocks, 1)
        mesher = IncrementalMesher(voxel_size=0.04, block_res=16, preview_voxel=0.04)
        integrator = ReversibleIntegrator(registry, volume, mesher, 2.5, max_dirty_blocks=4096)
        cleared = clear_blocks(volume, blocks[:2])
        assert cleared == 2
        found, _mask = volume.hashmap().find(
            o3d.core.Tensor(np.ascontiguousarray(blocks[:2]), device=volume.hashmap().device)
        )
        assert float(tensor_numpy(volume.attribute("weight"))[tensor_numpy(found)].sum()) == 0.0

        dirty = [BlockKey(int(r[0]), int(r[1]), int(r[2])) for r in blocks[:8]]
        integrator.rebuild_blocks(dirty, time_budget_ms=2000.0)
        assert float(tensor_numpy(volume.attribute("weight")).sum()) > 0
        assert integrator.try_frame_to_model(1, [1]) is False

        mesher.notify(dirty)
        delta = mesher.update(volume, limit_blocks=16, time_budget_ms=2000.0)
        assert delta.vertices.shape[0] > 0
        assert abs(float(np.median(delta.vertices[:, 2])) - 1.0) < 0.08
        kept = mesher._slices.get(dirty[0])
        mesher.notify([dirty[0]])
        mesher.update(volume, limit_blocks=1, time_budget_ms=2000.0)
        assert mesher._slices.get(dirty[1]) is not None
        assert kept is not None

        turned = yaw_pose(20.0)
        registry.update_pose(1, turned)
        n_dirty = integrator.on_pose_updated(1, turned)
        assert n_dirty > 0
        integrator.rebuild_dirty(budget_blocks=64, time_budget_ms=2000.0)
        # 重放会丢掉旧的块网格，下一轮 update 才按新体素重新抽出。
        mesher.update(volume, limit_blocks=64, time_budget_ms=2000.0)

        grid = TextureTileGrid(voxel_size=0.04, block_res=16, fx=80, fy=80, cx=32, cy=24)
        grid.integrate(color_np, depth_np, intrinsic, np.eye(4), blocks[:4], max_blocks=4)
        assert any(float(weight.max()) > 0 for weight in grid._weight.values())
        mesh = mesher.as_legacy_mesh()
        textured = grid.apply_to_mesh(mesh, mesher.triangle_blocks)
        assert textured.has_textures()
        assert len(textured.triangle_uvs) == len(textured.triangles) * 3


def test_volume_prefers_cuda_and_loop_closure_does_not_rewrite():
    source = Path(PACKAGE_PARENT, "Pointcloud2mesh", "mapping", "mapper.py").read_text(encoding="utf-8")
    assert 'o3d.core.Device("CPU:0")' in source
    assert 'o3d.core.Device("CUDA:0")' in source
    assert "is_available" in source
    assert "ScalableTSDFVolume(" not in source
    loop = Path(PACKAGE_PARENT, "Pointcloud2mesh", "tracking", "loop_closure.py").read_text(encoding="utf-8")
    assert "on_keyframe_pose_updated" not in loop
    assert "VoxelBlockGrid" not in loop
    with tempfile.TemporaryDirectory() as tmp:
        mapper = Mapper(
            voxel_length=0.02,
            sdf_trunc=0.05,
            width=16,
            height=12,
            fx=10.0,
            fy=10.0,
            cx=8.0,
            cy=6.0,
            depth_scale=1000.0,
            depth_trunc=6.0,
            model_dir=tmp,
            mesh_update_interval=10**9,
        )
    if cuda_available():
        assert str(mapper.volume.hashmap().device) == "CUDA:0"
        assert mapper.volume.hashmap().is_cpu is False
    else:
        assert str(mapper.volume.hashmap().device) == "CPU:0"
        assert mapper.volume.hashmap().is_cpu is True
    assert abs(mapper.trunc_voxel_multiplier - 2.5) < 1e-9
    assert mapper._VBG_BLOCK_RESOLUTION == 16
    assert mapper._VBG_BLOCK_COUNT == 8192


def main():
    test_gap_state_machine()
    test_registry_debounce_and_png_spill()
    test_clear_and_replay_and_incremental_mesh()
    test_volume_prefers_cuda_and_loop_closure_does_not_rewrite()
    print("reversible fusion tests passed")


if __name__ == "__main__":
    main()
