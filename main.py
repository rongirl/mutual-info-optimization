import os
from pathlib import Path

os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["OPEN3D_USE_HEADLESS_RENDERING"] = "1"
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"

import argparse

import cv2
import open3d as o3d

from intrinsics import Intrinsics
from mutual_info import MutualInfo
from optimizer import Optimizer
from render import Render
from utils import SE3_to_rotvec, rotvec_to_tum_format, write_tum_format

fx = 638.71476371
fy = 638.58015181
cx = 644.58278916
cy = 369.71885375
width = 1280
height = 720


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        help="Path to data",
        default="/data",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to results",
        default="/result",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mesh = o3d.io.read_triangle_mesh(str(Path(args.input) / "simplify10.obj"))
    o3d.visualization.draw_geometries([mesh])
    camera_trajectory_before = o3d.io.read_pinhole_camera_trajectory(
        str(Path(args.input) / "trajectory.log")
    )
    save_dir = Path(args.output) / "render"
    save_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(Path(args.input) / "0.png"))
    intrinsics = Intrinsics(fx, fy, cx, cy, width, height)
    mutual_info = MutualInfo(nbins=128, intrinsics=intrinsics, bweight=2)
    render = Render(mesh, camera_trajectory_before, intrinsics)
    optimizer = Optimizer(render, mutual_info)
    optimized_poses = []
    target_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).flatten()
    initial_extrinsic = camera_trajectory_before.parameters[0].extrinsic
    initial_rotvec = SE3_to_rotvec(initial_extrinsic)
    n_calls, final_mi, x_opt = optimizer.optimize(initial_rotvec, target_image)
    print(f"Вызовов функции: {n_calls}, MI: {final_mi:.4f}")
    tx, ty, tz, qx, qy, qz, qw = rotvec_to_tum_format(x_opt)
    if save_dir is not None:
        render.render(x_opt, save_dir=save_dir / "0.png")
    result = {
        "timestamp": 0,
        "tx": float(tx),
        "ty": float(ty),
        "tz": float(tz),
        "qx": float(qx),
        "qy": float(qy),
        "qz": float(qz),
        "qw": float(qw),
    }
    optimized_poses.append(result)
    write_tum_format(optimized_poses, str(Path(args.output) / "optimized_poses.txt"))
