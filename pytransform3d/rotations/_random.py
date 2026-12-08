"""Random rotations."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._axis_angle import matrix_from_compact_axis_angle
from ._matrix import check_matrix, norm_matrix
from ._utils import norm_vector


def random_vector(
    rng: int | np.random.Generator | None = None, n: int = 3
) -> np.ndarray:
    r"""Generate an nd vector with normally distributed components.

    Each component will be sampled from :math:`\mathcal{N}(\mu=0, \sigma=1)`.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    n : int, optional (default: 3)
        Number of vector components

    Returns
    -------
    v : array, shape (n,)
        Random vector
    """
    rng = np.random.default_rng(rng)
    return rng.standard_normal(size=n)


def random_axis_angle(
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    r"""Generate random axis-angle.

    The angle will be sampled uniformly from the interval :math:`[0, \pi)`
    and each component of the rotation axis will be sampled from
    :math:`\mathcal{N}(\mu=0, \sigma=1)` and then the axis will be normalized
    to length 1.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    Returns
    -------
    a : array, shape (4,)
        Axis of rotation and rotation angle: (x, y, z, angle)
    """
    rng = np.random.default_rng(rng)
    angle = np.pi * rng.random()
    a = np.array([0, 0, 0, angle])
    a[:3] = norm_vector(rng.standard_normal(size=3))
    return a


def random_compact_axis_angle(
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    r"""Generate random compact axis-angle.

    The angle will be sampled uniformly from the interval :math:`[0, \pi)`
    and each component of the rotation axis will be sampled from
    :math:`\mathcal{N}(\mu=0, \sigma=1)` and then the axis will be normalized
    to length 1.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    Returns
    -------
    a : array, shape (3,)
        Axis of rotation and rotation angle: angle * (x, y, z)
    """
    rng = np.random.default_rng(rng)
    a = random_axis_angle(rng)
    return a[:3] * a[3]


def random_quaternion(
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    r"""Generate uniform random quaternion.

    This is similar to scipy's implementation of uniform random sampling of
    rotations. It is based on Shoemake's algorithm [1]_, but we simplify the
    implementation by sampling a quaternion from a multivariate standard
    normal distribution and normalize it. In this way, we obtain a uniform
    distribution over rotation axes and a distribution proportional to
    :math:`\sin^2(\theta/2)` over the rotation angles, which together
    constitute the Haar measure on :math:`SO(3)`.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    Returns
    -------
    q : array, shape (4,)
        Unit quaternion to represent rotation: (w, x, y, z)

    References
    ----------
    .. [1] Shoemake, K. (1992). Uniform Random Rotations. Graphics Gems III,
       pages 124-132. Academic, New York.
       DOI: 10.1016/B978-0-08-050755-2.50036-1
    """
    rng = np.random.default_rng(rng)
    return norm_vector(rng.standard_normal(size=4))


def random_matrix(
    rng: int | np.random.Generator | None = None,
    mean: npt.ArrayLike | None = None,
    cov: npt.ArrayLike | None = None,
) -> np.ndarray:
    r"""Generate random rotation matrix.

    Generate :math:`\Delta \boldsymbol{R}_{B_{i+1}{B_i}}
    \boldsymbol{R}_{{B_i}A}`, with :math:`\Delta \boldsymbol{R}_{B_{i+1}{B_i}}
    = Exp(\hat{\omega} \theta)` and :math:`\hat{\omega}\theta \sim
    \mathcal{N}(\boldsymbol{0}_3, \boldsymbol{\Sigma}_{3 \times 3})`.
    The mean :math:`\boldsymbol{R}_{{B_i}A}` and the covariance
    :math:`\boldsymbol{\Sigma}_{3 \times 3}` are parameters of the function.

    Note that uncertainty is defined in the global frame B, not in the
    body frame A.

    Parameters
    ----------
    rng : int, np.random.Generator or None, optional (default: None)
        Random number generator or seed. None creates a new generator with
        fresh, unpredictable entropy from the operating system.

    mean : array-like, shape (3, 3), optional (default: I)
        Mean rotation matrix.

    cov : array-like, shape (3, 3), optional (default: I)
        Covariance of noise in exponential coordinate space.

    Returns
    -------
    R : array, shape (3, 3)
        Rotation matrix
    """
    rng = np.random.default_rng(rng)
    if mean is None:
        mean = np.eye(3)
    if cov is None:
        cov = np.eye(3)
    mean = check_matrix(mean)
    a = rng.multivariate_normal(mean=np.zeros(3), cov=cov)
    delta = matrix_from_compact_axis_angle(a)
    return norm_matrix(np.dot(delta, mean))
