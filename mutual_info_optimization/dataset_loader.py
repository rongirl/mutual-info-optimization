from functools import cached_property
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import open3d as o3d
import yaml

from mutual_info_optimization.intrinsics import Intrinsics


class DatasetLoader:
    def __init__(self, path_to_config: Path):
        with open(path_to_config, "r") as f:
            self.config = yaml.load(f, Loader=yaml.SafeLoader)

    @property
    def image(self) -> np.ndarray:
        image = cv2.imread(self.config["image_path"])
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).flatten()

    @property
    def mesh(self) -> o3d.geometry.TriangleMesh:
        return o3d.io.read_triangle_mesh(self.config["mesh_path"])

    @property
    def initial_extrinsic(self) -> np.ndarray:
        camera_trajectory = o3d.io.read_pinhole_camera_trajectory(
            self.config["pose_path"]
        )
        return camera_trajectory.parameters[0].extrinsic

    @property
    def intrinsics(self) -> Intrinsics:
        return Intrinsics(
            self.config["fx"],
            self.config["fy"],
            self.config["cx"],
            self.config["cy"],
            self.config["width"],
            self.config["height"],
        )

    @property
    def timestamp(self) -> str:
        return str(Path(self.config["image_path"]).stem)

    @cached_property
    def render_path(self) -> Optional[Path]:
        if "render_path" not in self.config:
            return None
        Path(self.config["render_path"]).mkdir(parents=True, exist_ok=True)
        return Path(self.config["render_path"])

    @property
    def image_name(self) -> Path:
        return Path(self.config["image_path"]).name

    @property
    def optimized_pose_file(self) -> str:
        return self.config["optimized_pose_file"]
