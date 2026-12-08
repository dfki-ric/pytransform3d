import numpy as np
import numpy.typing as npt
from mpl_toolkits.mplot3d import Axes3D
from typing import Union

def plot_vector(
    ax: Union[None, Axes3D] = ...,
    start: Union[npt.ArrayLike, None] = ...,
    direction: Union[npt.ArrayLike, None] = ...,
    s: float = ...,
    arrowstyle: str = ...,
    ax_s: float = ...,
    **kwargs,
) -> Axes3D: ...
def plot_length_variable(
    ax: Union[None, Axes3D] = ...,
    start: Union[npt.ArrayLike, None] = ...,
    end: Union[npt.ArrayLike, None] = ...,
    name: str = ...,
    above: bool = ...,
    ax_s: float = ...,
    color: str = ...,
    **kwargs,
) -> Axes3D: ...
