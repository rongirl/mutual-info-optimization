import argparse
from intrinsics import Intrinsics
from mutual_info import MutualInfo
import numpy as np
from scipy.spatial.transform import Rotation
import open3d as o3d
import cv2
from pathlib import Path
import nlopt
import time
from tqdm import tqdm

parser = argparse.ArgumentParser(
    description="Оптимизация поз камеры с использованием взаимной информации"
)
parser.add_argument(
    "-m", "--mesh", type=str, required=True, help="Путь к файлу меша (.ply)"
)
parser.add_argument(
    "-t",
    "--trajectory",
    type=str,
    required=True,
    help="Путь к файлу траектории камеры (.log)",
)
parser.add_argument(
    "-i", "--images", type=str, required=True, help="Путь к директории с изображениями"
)
parser.add_argument(
    "-o",
    "--output",
    type=str,
    default="optimized_poses.txt",
    help="Путь к выходному файлу с оптимизированными позами",
)
parser.add_argument(
    "-s",
    "--save_rendered",
    type=str,
    default=None,
    help="Директория для сохранения рендеров (опционально)",
)

args = parser.parse_args()

fx = 638.71476371
fy = 638.58015181
cx = 644.58278916
cy = 369.71885375

width = 1280
height = 720
intrinsics = Intrinsics(fx, fy, cx, cy, width, height)
mutual_info = MutualInfo(nbins=128, bweight=2)
vis = None


def extrinsic_to_vec(extrinsic):
    tx, ty, tz = extrinsic[:3, 3]
    R = extrinsic[:3, :3]
    rot = Rotation.from_matrix(R)
    w = rot.as_rotvec()
    return np.array([tx, ty, tz, w[0], w[1], w[2]])


def matrix4x4_to_quaternion(extrinsic_matrix):
    R = extrinsic_matrix[:3, :3]

    rot = Rotation.from_matrix(R)

    return rot.as_quat()


def vec_to_extrinsic(vector):
    tx, ty, tz, rx, ry, rz = vector

    rot = Rotation.from_rotvec([rx, ry, rz])

    R = rot.as_matrix()

    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = [tx, ty, tz]
    pose = np.linalg.inv(extrinsic)
    return pose


def render_pose(pose_params, mesh, intrinsics):
    global vis
    tx, ty, tz, rx, ry, rz = pose_params
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = [tx, ty, tz]

    intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
        width=intrinsics.width,
        height=intrinsics.height,
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.width / 2 - 0.5,
        cy=intrinsics.height / 2 - 0.5,
    )

    if vis is None:
        vis = o3d.visualization.Visualizer()
        vis.create_window(
            width=intrinsics.width,
            height=intrinsics.height,
            visible=False,
            left=0,
            top=0,
        )
        vis.add_geometry(mesh)
        vis.poll_events()
        vis.update_renderer()

    cam_params = o3d.camera.PinholeCameraParameters()
    cam_params.intrinsic = intrinsic_o3d
    cam_params.extrinsic = extrinsic

    ctrl = vis.get_view_control()
    ctrl.convert_from_pinhole_camera_parameters(cam_params)
    vis.poll_events()
    vis.update_renderer()

    image = vis.capture_screen_float_buffer(do_render=False)
    image = (np.asarray(image) * 255).astype(np.uint8)

    if len(image.shape) == 3:
        img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = image

    return img_gray.flatten()


def render_pose_save(pose_params, mesh, intrinsics, idx, save_dir=None):
    global vis
    tx, ty, tz, rx, ry, rz = pose_params
    R = Rotation.from_rotvec([rx, ry, rz]).as_matrix()
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = [tx, ty, tz]

    intrinsic_o3d = o3d.camera.PinholeCameraIntrinsic(
        width=intrinsics.width,
        height=intrinsics.height,
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.width / 2 - 0.5,
        cy=intrinsics.height / 2 - 0.5,
    )

    if vis is None:
        vis = o3d.visualization.Visualizer()
        vis.create_window(
            width=intrinsics.width,
            height=intrinsics.height,
            visible=False,
            left=0,
            top=0,
        )
        vis.add_geometry(mesh)
        vis.poll_events()
        vis.update_renderer()

    cam_params = o3d.camera.PinholeCameraParameters()
    cam_params.intrinsic = intrinsic_o3d
    cam_params.extrinsic = extrinsic

    ctrl = vis.get_view_control()
    ctrl.convert_from_pinhole_camera_parameters(cam_params)
    vis.poll_events()
    vis.update_renderer()

    image = vis.capture_screen_float_buffer(do_render=False)
    image = (np.asarray(image) * 255).astype(np.uint8)

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if save_dir:
            cv2.imwrite(f"{save_dir}/{idx}.png", image)
        img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = image

    return img_gray.flatten()


mesh = o3d.io.read_triangle_mesh(args.mesh)
camera_trajectory_before = o3d.io.read_pinhole_camera_trajectory(args.trajectory)
output_trajectory = args.output
images = sorted(Path(args.images).iterdir())

if args.save_rendered:
    Path(args.save_rendered).mkdir(parents=True, exist_ok=True)

optimized_poses = []

for img_idx in tqdm(
    range(min(len(images), len(camera_trajectory_before.parameters))),
    desc="Обработка изображений",
):
    print(f"\n=== Обработка изображения {img_idx} ===")
    image = cv2.imread(str(images[img_idx]))
    if image is None:
        print(f"  Пропуск: не удалось загрузить изображение")
        continue

    target_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).flatten()

    ext = camera_trajectory_before.parameters[img_idx].extrinsic.astype(np.float64)
    initial_pose = extrinsic_to_vec(ext)

    def objective(x, grad):
        rendered_flat = render_pose(x, mesh, intrinsics)
        mi = mutual_info.info(
            intrinsics.width, intrinsics.height, target_image, rendered_flat
        )
        return -mi

    n_params = 6
    opt = nlopt.opt(nlopt.LN_NEWUOA, n_params)

    bounds = 1.0
    lower_bounds = initial_pose - bounds
    upper_bounds = initial_pose + bounds
    opt.set_lower_bounds(lower_bounds)
    opt.set_upper_bounds(upper_bounds)

    rb = 0.05
    tol = 1e-6
    opt.set_initial_step(rb)
    opt.set_ftol_rel(tol)
    opt.set_maxeval(300)
    opt.set_min_objective(objective)

    try:
        x_opt = opt.optimize(initial_pose.copy())
        min_value = opt.last_optimum_value()
        final_mi = -min_value
        n_calls = opt.get_numevals()

        print(f"  Вызовов функции: {n_calls}, MI: {final_mi:.4f}")

        pose = vec_to_extrinsic(x_opt)
        qx, qy, qz, qw = matrix4x4_to_quaternion(pose)
        tx, ty, tz = pose[:3, 3]

        rendered_flat = render_pose_save(
            x_opt, mesh, intrinsics, str(images[img_idx].stem), args.save_rendered
        )

        result = {
            "timestamp": str(float(images[img_idx].stem)),
            "tx": float(tx),
            "ty": float(ty),
            "tz": float(tz),
            "qx": float(qx),
            "qy": float(qy),
            "qz": float(qz),
            "qw": float(qw),
        }
        optimized_poses.append(result)

    except Exception as e:
        print(f"  Ошибка оптимизации: {e}")


if optimized_poses:
    with open(output_trajectory, "w") as f:
        for pose in optimized_poses:
            f.write(
                f"{pose['timestamp']} {pose['tx']} {pose['ty']} {pose['tz']} "
                f"{pose['qx']} {pose['qy']} {pose['qz']} {pose['qw']}\n"
            )

    print(
        f"\nСохранено {len(optimized_poses)} оптимизированных поз в {output_trajectory}"
    )
else:
    print("\nНе удалось оптимизировать ни одной позы")
