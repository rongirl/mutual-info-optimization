import os

import numpy as np
from scipy.spatial.transform import Rotation


def SE3_to_rotvec(SE3_matrix):
    tx, ty, tz = SE3_matrix[:3, 3]
    R = SE3_matrix[:3, :3]
    rot = Rotation.from_matrix(R)
    w = rot.as_rotvec()
    return np.array([tx, ty, tz, w[0], w[1], w[2]])


def SE3_to_tum_format(SE3_matrix):
    R = SE3_matrix[:3, :3]
    rot = Rotation.from_matrix(R)
    tx, ty, tz = SE3_matrix[:3, 3]
    qx, qy, qz, qw = rot.as_quat()
    return tx, ty, tz, qx, qy, qz, qw


def inv(matrix):
    return np.linalg.inv(matrix)


def rotvec_to_SE3(rotvec):
    tx, ty, tz, rx, ry, rz = rotvec
    rot = Rotation.from_rotvec([rx, ry, rz])
    R = rot.as_matrix()
    SE3_matrix = np.eye(4)
    SE3_matrix[:3, :3] = R
    SE3_matrix[:3, 3] = [tx, ty, tz]
    return SE3_matrix


def rotvec_to_tum_format(rotvec, inverse=True):
    SE3_matrix = rotvec_to_SE3(rotvec)
    if inverse:
        SE3_matrix = np.linalg.inv(SE3_matrix)
    tx, ty, tz, qx, qy, qz, qw = SE3_to_tum_format(SE3_matrix)
    return tx, ty, tz, qx, qy, qz, qw


def write_tum_format(poses, output_file):
    with open(output_file, "w") as f:
        for pose in poses:
            f.write(
                f"{pose['timestamp']} {pose['tx']} {pose['ty']} {pose['tz']} "
                f"{pose['qx']} {pose['qy']} {pose['qz']} {pose['qw']}\n"
            )


def setup_docker_mode(enable: bool = False):
    if enable:
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
        os.environ["OPEN3D_USE_HEADLESS_RENDERING"] = "1"
        os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
    else:
        os.environ.pop("PYOPENGL_PLATFORM", None)
        os.environ.pop("OPEN3D_USE_HEADLESS_RENDERING", None)
        os.environ.pop("MESA_GL_VERSION_OVERRIDE", None)
