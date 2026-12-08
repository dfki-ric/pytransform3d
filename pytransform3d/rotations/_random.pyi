from typing import Union
import numpy as np
import numpy.typing as npt

def random_vector(
    rng: Union[int, np.random.Generator, None] = ..., n: int = ...
) -> np.ndarray: ...
def random_axis_angle(
    rng: Union[int, np.random.Generator, None] = ...,
) -> np.ndarray: ...
def random_compact_axis_angle(
    rng: Union[int, np.random.Generator, None] = ...,
) -> np.ndarray: ...
def random_quaternion(
    rng: Union[int, np.random.Generator, None] = ...,
) -> np.ndarray: ...
def random_matrix(
    rng: Union[int, np.random.Generator, None] = ...,
    mean: Union[npt.ArrayLike, None] = ...,
    cov: Union[npt.ArrayLike, None] = ...,
) -> np.ndarray: ...
