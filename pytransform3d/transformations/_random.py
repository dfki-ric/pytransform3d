"""Random transform generation."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._screws import transform_from_exponential_coordinates
from ._transform import check_transform
from ..rotations import norm_vector


def random_transform(
    rng: int | np.random.Generator | None = None,
    mean: npt.ArrayLike | None = None,
    cov: npt.ArrayLike | None = None,
) -> np.ndarray:
    r"""Generate random transform.

    Generate :math:`\Delta \boldsymbol{T}_{B_{i+1}{B_i}}
    \boldsymbol{T}_{{B_i}A}`, with :math:`\Delta \boldsymbol{T}_{B_{i+1}{B_i}}
    = Exp(S \theta)` and :math:`\mathcal{S}\theta \sim
    \mathcal{N}(\boldsymbol{0}_6, \boldsymbol{\Sigma}_{6 \times 6})`.
    The mean :math:`\boldsymbol{T}_{{B_i}A}` and the covariance
    :math:`\boldsymbol{\Sigma}_{6 \times 6}` are parameters of the function.

    Note that uncertainty is defined in the global frame B, not in the
    body frame A.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    mean : array-like, shape (4, 4), optional (default: I)
        Mean transform as homogeneous transformation matrix.

    cov : array-like, shape (6, 6), optional (default: I)
        Covariance of noise in exponential coordinate space.

    Returns
    -------
    A2B : array, shape (4, 4)
        Random transform from frame A to frame B
    """
    rng = np.random.default_rng(rng)
    if mean is None:
        mean = np.eye(4)
    if cov is None:
        cov = np.eye(6)
    mean = check_transform(mean)
    Stheta = random_exponential_coordinates(rng=rng, cov=cov)
    delta = transform_from_exponential_coordinates(Stheta)
    return np.dot(delta, mean)


def random_screw_axis(
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    r"""Generate random screw axis.

    Each component of v will be sampled from a standard normal distribution
    :math:`\mathcal{N}(\mu=0, \sigma=1)`. Components of :math:`\omega` will
    be sampled from a standard normal distribution and normalized.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    Returns
    -------
    screw_axis : array, shape (6,)
        Screw axis described by 6 values
        (omega_1, omega_2, omega_3, v_1, v_2, v_3),
        where the first 3 components are related to rotation and the last 3
        components are related to translation.
    """
    rng = np.random.default_rng(rng)
    omega = norm_vector(rng.standard_normal(size=3))
    v = rng.standard_normal(size=3)
    return np.hstack((omega, v))


def random_exponential_coordinates(
    rng: int | np.random.Generator | None = None,
    cov: npt.ArrayLike | None = None,
) -> np.ndarray:
    r"""Generate random exponential coordinates.

    Each component of Stheta will be sampled from a standard normal
    distribution :math:`\mathcal{N}(\boldsymbol{0}_6,
    \boldsymbol{\Sigma}_{6 \times 6})`.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    cov : array-like, shape (6, 6), optional (default: I)
        Covariance of normal distribution.

    Returns
    -------
    Stheta : array, shape (6,)
        Exponential coordinates of transformation:
        S * theta = (omega_1, omega_2, omega_3, v_1, v_2, v_3) * theta,
        where the first 3 components are related to rotation and the last 3
        components are related to translation. Theta is the rotation angle
        and h * theta the translation. Theta should be >= 0. Negative rotations
        will be represented by a negative screw axis instead. This is relevant
        if you want to recover theta from exponential coordinates.
    """
    rng = np.random.default_rng(rng)
    if cov is None:
        cov = np.eye(6)
    return rng.multivariate_normal(mean=np.zeros(6), cov=cov)
