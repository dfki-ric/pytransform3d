from typing import Union
import numpy as np
import numpy.typing as npt

def random_trajectories(
    rng: Union[int, np.random.Generator, None] = ...,
    n_trajectories: int = ...,
    n_steps: int = ...,
    start: Union[npt.ArrayLike, None] = ...,
    goal: Union[npt.ArrayLike, None] = ...,
    scale: Union[npt.ArrayLike, None] = ...,
) -> np.ndarray: ...
def _linear_movement(
    start: npt.ArrayLike, goal: npt.ArrayLike, n_steps: int, dt: float
) -> np.ndarray: ...
def _acceleration_L(n_dims: int, n_steps: int, dt: float) -> np.ndarray: ...
def _create_fd_matrix_1d(n_steps: int, dt: float) -> np.ndarray: ...
