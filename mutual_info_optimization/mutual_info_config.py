from pathlib import Path

import yaml


class MutualInfoConfig:
    def __init__(self, path_to_config: Path):
        with open(path_to_config, "r") as f:
            self.config = yaml.load(f, Loader=yaml.SafeLoader)

    @property
    def max_iterations(self) -> int:
        return self.config["max_iterations"]

    @property
    def bound(self) -> float:
        return self.config["bound"]

    @property
    def initial_step(self) -> float:
        return self.config["initial_step"]

    @property
    def tol(self) -> float:
        return float(self.config["tol"])

    @property
    def nbins(self) -> int:
        return self.config["nbins"]

    @property
    def bweight(self) -> int:
        return self.config["bweight"]

    @property
    def in_container(self) -> bool:
        return self.config["in_container"]
