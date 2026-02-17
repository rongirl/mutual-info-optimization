from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import open3d as o3d

from mutual_info_optimization.intrinsics import Intrinsics
from mutual_info_optimization.mutual_info import MutualInfo
from mutual_info_optimization.mutual_info_config import MutualInfoConfig
from mutual_info_optimization.optimizer import Optimizer
from mutual_info_optimization.render import Render
from mutual_info_optimization.utils import SE3_to_rotvec, rotvec_to_tum_format


class MutualInfoOptimization:
    def __init__(
        self,
        mesh: o3d.geometry.TriangleMesh,
        initial_extrinsic: np.ndarray,
        image: np.ndarray,
        timestamp: str,
        intrinsics: Intrinsics,
        mutual_info_config: MutualInfoConfig,
    ):
        self.mesh = mesh
        self.intrinsics = intrinsics
        self.timestamp = timestamp
        self.initial_extrinsic = initial_extrinsic
        self.mutual_info_config = mutual_info_config
        self.render = Render(
            mesh=self.mesh,
            intrinsics=self.intrinsics,
        )
        self.mutual_info = MutualInfo(
            nbins=self.mutual_info_config.nbins,
            intrinsics=self.intrinsics,
            bweight=self.mutual_info_config.bweight,
        )
        self.optimizer = Optimizer(
            render=self.render,
            mutual_info=self.mutual_info,
            max_iterations=self.mutual_info_config.max_iterations,
            bound=self.mutual_info_config.bound,
            initial_step=self.mutual_info_config.initial_step,
            tol=self.mutual_info_config.tol,
        )
        self.target_image = image
        self.optimized_poses = []

    def run(self) -> List[Dict[str, Any]]:
        initial_rotvec = SE3_to_rotvec(self.initial_extrinsic)
        n_calls, final_mi, x_opt = self.optimizer.optimize(
            initial_rotvec, self.target_image
        )
        print(f"Number of function calls: {n_calls}, Mutual Information: {final_mi:.4f}")
        tx, ty, tz, qx, qy, qz, qw = rotvec_to_tum_format(x_opt)
        result = {
            "x_opt": x_opt,
            "timestamp": self.timestamp,
            "tx": float(tx),
            "ty": float(ty),
            "tz": float(tz),
            "qx": float(qx),
            "qy": float(qy),
            "qz": float(qz),
            "qw": float(qw),
        }
        self.optimized_poses.append(result)
        return self.optimized_poses

    def save_render(self, save_path: Path):
        self.render.render(self.optimized_poses[-1]["x_opt"], save_dir=save_path)
