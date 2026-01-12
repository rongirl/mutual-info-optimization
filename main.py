from pathlib import Path

import cv2
import open3d as o3d

from intrinsics import Intrinsics
from mutual_info import MutualInfo
from render import Render

fx = 638.71476371
fy = 638.58015181
cx = 644.58278916
cy = 369.71885375
width = 1280
height = 720

if __name__ == "__main__":
    mesh = o3d.io.read_triangle_mesh("mesh.ply")
    camera_trajectory_before = o3d.io.read_pinhole_camera_trajectory(
        "trajectory_processed.log"
    )
    camera_trajectory_after = o3d.io.read_pinhole_camera_trajectory(
        "trajectory_meshlab.log"
    )
    images = sorted(Path("cam_camera_color_image_raw").iterdir())
    intrinsics = Intrinsics(fx, fy, cx, cy, width, height)
    mutual_info = MutualInfo(nbins=128, bweight=2)
    render_before = Render(mesh, camera_trajectory_before, intrinsics)
    render_after = Render(mesh, camera_trajectory_after, intrinsics)
    for i in range(len(images)):
        render_image_before = render_before.render(i)
        render_image_after = render_after.render(i)
        image = cv2.imread(images[i])
        target_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).flatten()
        mi_before = mutual_info.info(
            intrinsics.width, intrinsics.height, target_image, render_image_before
        )
        mi_after = mutual_info.info(
            intrinsics.width, intrinsics.height, target_image, render_image_after
        )
        print(f"Mutual info before opt: {mi_before}, mutual info after: {mi_after}")
