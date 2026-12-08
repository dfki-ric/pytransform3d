from typing import Union
import numpy as np
import numpy.typing as npt

def random_transform(
    rng: Union[int, np.random.Generator, None] = ...,
    mean: Union[npt.ArrayLike, None] = ...,
    cov: Union[npt.ArrayLike, None] = ...,
) -> np.ndarray: ...
def random_screw_axis(
    rng: Union[int, np.random.Generator, None] = ...,
) -> np.ndarray: ...
def random_exponential_coordinates(
    rng: Union[int, np.random.Generator, None] = ...,
    cov: Union[npt.ArrayLike, None] = ...,
) -> np.ndarray: ...
