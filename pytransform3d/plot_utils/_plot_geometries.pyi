import numpy as np
import numpy.typing as npt
from mpl_toolkits.mplot3d import Axes3D
from typing import Union

def plot_box(
    ax: Union[None, Axes3D] = ...,
    size: Union[npt.ArrayLike, None] = ...,
    A2B: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    color: str = ...,
    alpha: float = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_sphere(
    ax: Union[None, Axes3D] = ...,
    radius: float = ...,
    p: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    n_steps: int = ...,
    alpha: float = ...,
    color: str = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_spheres(
    ax: Union[None, Axes3D] = ...,
    radius: Union[npt.ArrayLike, None] = ...,
    p: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    n_steps: int = ...,
    alpha: Union[npt.ArrayLike, None] = ...,
    color: Union[npt.ArrayLike, None] = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_cylinder(
    ax: Union[None, Axes3D] = ...,
    length: float = ...,
    radius: float = ...,
    thickness: float = ...,
    A2B: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    n_steps: int = ...,
    alpha: float = ...,
    color: str = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_mesh(
    ax: Union[None, Axes3D] = ...,
    filename: Union[None, str] = ...,
    A2B: Union[npt.ArrayLike, None] = ...,
    s: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    convex_hull: bool = ...,
    alpha: float = ...,
    color: str = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_ellipsoid(
    ax: Union[None, Axes3D] = ...,
    radii: Union[npt.ArrayLike, None] = ...,
    A2B: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    n_steps: int = ...,
    alpha: float = ...,
    color: str = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_capsule(
    ax: Union[None, Axes3D] = ...,
    A2B: Union[npt.ArrayLike, None] = ...,
    height: float = ...,
    radius: float = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    n_steps: int = ...,
    alpha: float = ...,
    color: str = ...,
    linewidth: float = ...,
) -> Axes3D: ...
def plot_cone(
    ax: Union[None, Axes3D] = ...,
    height: float = ...,
    radius: float = ...,
    A2B: Union[npt.ArrayLike, None] = ...,
    ax_s: float = ...,
    wireframe: bool = ...,
    n_steps: int = ...,
    alpha: float = ...,
    color: str = ...,
    linewidth: float = ...,
) -> Axes3D: ...
