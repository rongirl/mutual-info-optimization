import cv2
import numpy as np
import open3d as o3d

from mutual_info_optimization.intrinsics import Intrinsics
from mutual_info_optimization.utils import rotvec_to_SE3


class Render:
    def __init__(self, mesh: o3d.geometry.TriangleMesh, intrinsics: Intrinsics):
        self.mesh = mesh
        self.intrinsics = intrinsics
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(
            width=intrinsics.width,
            height=intrinsics.height,
            visible=False,
            left=0,
            top=0,
        )
        self.vis.add_geometry(self.mesh)

    def render(self, initial_pose: np.ndarray, save_dir=None) -> np.ndarray:
        extrinsic = rotvec_to_SE3(initial_pose)
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width=self.intrinsics.width,
            height=self.intrinsics.height,
            fx=self.intrinsics.fx,
            fy=self.intrinsics.fy,
            cx=self.intrinsics.width / 2 - 0.5,
            cy=self.intrinsics.height / 2 - 0.5,
        )
        cam_params = o3d.camera.PinholeCameraParameters()
        cam_params.intrinsic = intrinsic
        cam_params.extrinsic = extrinsic

        view_ctrl = self.vis.get_view_control()
        view_ctrl.convert_from_pinhole_camera_parameters(cam_params)
        self.vis.poll_events()
        self.vis.update_renderer()
        image = self.vis.capture_screen_float_buffer(do_render=True)
        image = (np.asarray(image) * 255).astype(np.uint8)
        if len(image.shape) == 3:
            if save_dir is not None:
                image_save = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                cv2.imwrite(save_dir, image_save)
            img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = image

        target_flat = img_gray.flatten()
        return target_flat
