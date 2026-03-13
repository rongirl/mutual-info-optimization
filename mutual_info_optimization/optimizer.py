from typing import Tuple

import nlopt
import numpy as np

from mutual_info_optimization.mutual_info import MutualInfo
from mutual_info_optimization.render import Render


class Optimizer:
    def __init__(
        self,
        render: Render,
        mutual_info: MutualInfo,
        max_iterations=300,
        bound=1.0,
        initial_step=0.05,
        tol=1e-6,
    ):
        self.n_params = 6
        self.render = render
        self.mutual_info = mutual_info
        self.max_iterations = max_iterations
        self.bound = bound
        self.initial_step = initial_step
        self.tol = tol

    def optimize(
        self, initial_pose: np.ndarray, target_image: np.ndarray
    ) -> Tuple[int, float, np.ndarray]:
        def objective(x, grad):
            rendered_flat = self.render.render(x)
            mi = self.mutual_info.info(target_image, rendered_flat)
            return -mi

        opt = nlopt.opt(nlopt.LN_NEWUOA, self.n_params)
        lower_bounds = initial_pose - self.bound
        upper_bounds = initial_pose + self.bound
        opt.set_lower_bounds(lower_bounds)
        opt.set_upper_bounds(upper_bounds)

        opt.set_initial_step(self.initial_step)
        opt.set_ftol_rel(self.tol)
        opt.set_maxeval(self.max_iterations)
        opt.set_min_objective(objective)
        x_opt = opt.optimize(initial_pose.copy())
        min_value = opt.last_optimum_value()
        final_mi = -min_value
        n_calls = opt.get_numevals()
        return n_calls, final_mi, x_opt
