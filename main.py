from pathlib import Path

from mutual_info_optimization.mutual_info_config import MutualInfoConfig
from mutual_info_optimization.utils import (setup_docker_mode,
                                            write_tum_format)

mi_config = MutualInfoConfig(Path("configs/mutual_info/default.yaml"))
if mi_config.in_container:
    setup_docker_mode()

from mutual_info_optimization.dataset_loader import DatasetLoader
from mutual_info_optimization.mutual_info_optimization import \
    MutualInfoOptimization

loader = DatasetLoader(Path("configs/dataset/d456.yaml"))

pipeline = MutualInfoOptimization(
    loader.mesh,
    loader.initial_extrinsic,
    loader.image,
    loader.timestamp,
    loader.intrinsics,
    mi_config,
)
optimized_pose = pipeline.run()
if loader.render_path is not None:
    pipeline.save_render(save_path=loader.render_path / loader.image_name)
write_tum_format(optimized_pose, loader.optimized_pose_file)
