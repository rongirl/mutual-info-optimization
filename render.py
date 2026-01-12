import cv2
import numpy as np
import open3d as o3d


class Render:
    def __init__(self, mesh, camera_trajectory, intrinsics):
        self.mesh = mesh
        self.camera_trajectory = camera_trajectory
        self.intrinsics = intrinsics

    def render(self, index):
        cam_param = self.camera_trajectory.parameters[index]
        extrinsic = cam_param.extrinsic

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

        vis = o3d.visualization.Visualizer()
        vis.create_window(
            width=self.intrinsics.width, height=self.intrinsics.height, visible=False
        )
        vis.add_geometry(self.mesh)

        view_ctrl = vis.get_view_control()
        view_ctrl.convert_from_pinhole_camera_parameters(cam_params)
        vis.poll_events()
        vis.update_renderer()
        image = vis.capture_screen_float_buffer(do_render=True)
        vis.destroy_window()

        image = (np.asarray(image) * 255).astype(np.uint8)

        if len(image.shape) == 3:
            img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = image

        target_flat = img_gray.flatten()
        return target_flat
