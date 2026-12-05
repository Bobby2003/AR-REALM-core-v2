import threading
import numpy as np
import open3d as o3d

from .camera_trail import CameraTrail

class Renderer:
    """
    Open3D 可视化模块。
    只负责：
    - 创建窗口
    - 更新 mesh
    - 更新相机轨迹 / 当前相机位姿
    - 刷新渲染
    不参与 tracking / mapping 计算。
    """

    # 包围盒重算步长（轨迹点数增量）
    TRAIL_BBOX_STEP = 200
    # 2026-11-15 fps 优化：几何更新节流。
    # mesh 全量拷贝（30 万顶点 × 顶点/法线/颜色 ≈ 十几 MB）与轨迹 LineSet 重建都只在
    # 渲染线程做；每 2 次更新一次（12fps 渲染下 ≈6fps 几何刷新）视觉上足够，能省下可观 CPU。
    MESH_GEOM_UPDATE_STRIDE = 2
    TRAIL_GEOM_UPDATE_STRIDE = 2

    def __init__(
        self,
        window_name="TSDF Fusion",
        width=1280,
        height=720,
        background_color=(0.2, 0.2, 0.2),
        mesh_show_back_face=True,
        axis_size=0.3,
        enable_log=True,
        logger=None,
        # ---------------- 相机运动可视化 ----------------
        enable_camera_trail=True,
        camera_trail_max_points=6000,
        camera_trail_min_point_dist=0.01,
        camera_trail_axis_size=0.12,
        camera_trail_show_camera=True,
        camera_trail_save_csv=False,
        camera_trail_csv_dir=None,
        camera_trail_only=False,
        # 2026-11-15：输出轴修正旋转（mesh 在输出系时，轨迹也要转到同一系）
        output_rotation=None,
    ):
        self.window_name = window_name
        self.width = width
        self.height = height
        self.background_color = np.asarray(background_color, dtype=np.float64)
        self.mesh_show_back_face = mesh_show_back_face
        self.axis_size = axis_size
        self.enable_log = enable_log
        self.logger = logger

        self._vis = None
        self._mesh = None
        self._mesh_added = False
        self._axes = None
        self._initialized = False
        self._view_initialized = False
        self._lock = threading.RLock()

        self._last_rendered_frame_id = None
        self._last_mesh_vertex_count = 0
        self._mesh_geom_skip = 0
        self._trail_geom_skip = 0

        # 只显示相机轨迹、不显示 TSDF mesh（先校验相机位姿时用）
        self.camera_trail_only = bool(camera_trail_only)

        # 输出系旋转：mesh 会被 mapper 转到输出系（默认 diag(1,-1,-1)），
        # 轨迹若仍用重建系就会“左右正、上下翻、前后反”。这里统一到输出系。
        self._output_rotation = (
            None
            if output_rotation is None
            else np.asarray(output_rotation, dtype=np.float64).reshape(3, 3)
        )

        # 相机轨迹：pipeline 也可通过 renderer.camera_trail 直接 push
        self.camera_trail = None
        self._trail_added = False
        self._trail_last_points = 0
        self._trail_added_geoms = None

        if enable_camera_trail:
            self.camera_trail = CameraTrail(
                max_points=camera_trail_max_points,
                min_point_dist=camera_trail_min_point_dist,
                axis_size=camera_trail_axis_size,
                show_camera=camera_trail_show_camera,
                save_csv=camera_trail_save_csv,
                csv_dir=camera_trail_csv_dir,
                logger=logger if enable_log else None,
                # 2026-11-15：构造时注入输出系旋转（与每帧 push 传参形成双保险）
                output_rotation=self._output_rotation,
            )

    def _log(self, msg: str, level: str = "status", force: bool = False):
        if not self.enable_log:
            return

        if self.logger is None:
            return

        if level == "warning":
            self.logger.warning(msg, force=force)
        elif level == "debug":
            self.logger.debug(msg, force=force)
        elif level == "profile":
            if hasattr(self.logger, "profile"):
                self.logger.profile(msg, force=force)
            else:
                self.logger.status(msg, force=force)
        else:
            self.logger.status(msg, force=force)

    def initialize(self):
        with self._lock:
            if self._initialized:
                return True

            self._vis = o3d.visualization.Visualizer()
            ok = self._vis.create_window(
                window_name=self.window_name,
                width=self.width,
                height=self.height,
            )
            if not ok:
                self._log("failed to create window", level="warning", force=True)
                return False

            opt = self._vis.get_render_option()
            opt.background_color = self.background_color
            opt.mesh_show_back_face = self.mesh_show_back_face

            self._axes = o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=self.axis_size,
                origin=[0, 0, 0],
            )
            self._vis.add_geometry(self._axes)

            # 相机轨迹几何（预分配，只 add 一次）
            if self.camera_trail is not None:
                geoms = self.camera_trail.geometries()
                self._trail_added_geoms = geoms
                for g in geoms:
                    self._vis.add_geometry(g)
                self._trail_added = True
                self._log("camera trail geometry added", force=True)

            self._initialized = True
            self._log("initialized", force=True)
            return True

    def _update_mesh_geometry(self, new_mesh):
        """
        将 new_mesh 内容拷贝到内部持有的 mesh 对象，
        避免反复 add/remove geometry。
        """
        if new_mesh is None:
            return

        vnum = len(new_mesh.vertices)
        if vnum == 0:
            return

        tnum = len(new_mesh.triangles)
        if tnum == 0:
            return

        if not new_mesh.has_vertex_normals():
            new_mesh.compute_vertex_normals()

        if self._mesh is None:
            self._mesh = o3d.geometry.TriangleMesh()

        self._mesh.vertices = new_mesh.vertices
        self._mesh.triangles = new_mesh.triangles
        self._mesh.vertex_colors = new_mesh.vertex_colors
        self._mesh.vertex_normals = new_mesh.vertex_normals

        if not self._mesh_added:
            self._vis.add_geometry(self._mesh, reset_bounding_box=True)
            self._mesh_added = True
        else:
            self._vis.update_geometry(self._mesh)

        self._last_mesh_vertex_count = vnum

        if not self._view_initialized:
            self._vis.reset_view_point(True)
            self._view_initialized = True
            self._log("auto focus initialized", force=True)

    def _update_trail(self, tracking):
        """
        更新相机轨迹与当前相机位姿。
        tracking 为 None 时也会刷新已有位姿（避免静止画面卡住）。
        """
        if self.camera_trail is None or not self._trail_added:
            return

        if tracking is not None:
            self.camera_trail.push(tracking, self._output_rotation)

        try:
            alive = self._vis
            if alive is None:
                return
            self._trail_geom_skip += 1
            if self._trail_geom_skip >= self.TRAIL_GEOM_UPDATE_STRIDE:
                self._trail_geom_skip = 0
                self.camera_trail.update(alive)

            # 包围盒节流：每新增 TRAIL_BBOX_STEP 个轨迹点才处理一次。
            # 每帧重算会把镜头反复拉回，导致画面抖动，看不清轨迹走向。
            # 注意：当前 Open3D 的 Visualizer 没有 reset_bounding_box()，调用会抛
            # AttributeError 并被下面的 except 吞掉（日志里反复出现 warning）。首帧
            # add_geometry(reset_bounding_box=True) 已经设过包围盒，这里只做一次视图复位。
            snap = self.camera_trail.snapshot()
            npts = int(snap.get("trail_points", 0))
            first = self._trail_last_points == 0 and npts > 0
            grown = npts >= self._trail_last_points + self.TRAIL_BBOX_STEP
            if first or grown:
                self._trail_last_points = npts
                if not self._view_initialized:
                    self._vis.reset_view_point(True)
                    self._view_initialized = True
        except Exception as exc:  # noqa: BLE001
            self._log(f"camera trail update failed: {exc}", level="warning")

    def render(self, tracking, map_snapshot):
        """
        每次调用只渲染“最新状态”
        """
        with self._lock:
            if not self._initialized:
                ok = self.initialize()
                if not ok:
                    return False

            mesh = None
            mesh_updated = False
            if map_snapshot is not None:
                extras = getattr(map_snapshot, "extras", None)
                if extras is not None:
                    mesh = extras.get("mesh", None)

                map_data = getattr(map_snapshot, "map_data", None)
                if isinstance(map_data, dict):
                    mesh_updated = bool(map_data.get("mesh_updated", False))

            if mesh is not None and mesh_updated and not self.camera_trail_only:
                self._mesh_geom_skip += 1
                if self._mesh_geom_skip >= self.MESH_GEOM_UPDATE_STRIDE:
                    self._mesh_geom_skip = 0
                    self._update_mesh_geometry(mesh)

            self._update_trail(tracking)

            alive = self._vis.poll_events()
            self._vis.update_renderer()

            if tracking is not None:
                self._last_rendered_frame_id = tracking.frame_id

            return alive

    def print_status(self, tracking, map_snapshot):
        tracking_info = None
        if tracking is not None:
            tracking_info = {
                "frame_id": tracking.frame_id,
                "mode": tracking.mode,
                "success": tracking.success,
                "score": tracking.score,
            }

        map_info = None
        if map_snapshot is not None:
            map_info = map_snapshot.map_data

        self._log(f"tracking={tracking_info}, map={map_info}")

        if self.camera_trail is not None:
            # 节流：每 120 帧打一次（原 30 帧会把日志灌满重复的轨迹摘要）
            fid = None if tracking is None else int(getattr(tracking, "frame_id", 0) or 0)
            if fid is None or fid % 120 == 0:
                self._log(self.camera_trail.summary_text())

    def close(self):
        with self._lock:
            if self.camera_trail is not None:
                try:
                    self.camera_trail.close()
                except Exception:  # noqa: BLE001
                    pass

            if self._vis is not None:
                self._vis.destroy_window()
                self._vis = None
            self._mesh = None
            self._mesh_added = False
            self._initialized = False
            self._view_initialized = False
            self._trail_added = False
            self._trail_added_geoms = None
            self._log("closed", force=True)
