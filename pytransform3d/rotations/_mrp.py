"""Modified Rodrigues parameters."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numpy.testing import assert_array_almost_equal

from ._angle import norm_angle
from ._axis_angle import mrp_from_axis_angle
from ._constants import two_pi, numerical_tolerance


def check_mrp(mrp: npt.ArrayLike) -> np.ndarray:
    """Input validation of modified Rodrigues parameters.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    Returns
    -------
    mrp : array, shape (3,)
        Validated modified Rodrigues parameters.

    Raises
    ------
    ValueError
        If input is invalid
    """
    mrp = np.asarray(mrp)
    if mrp.ndim != 1 or mrp.shape[0] != 3:
        raise ValueError(
            "Expected modified Rodrigues parameters with shape (3,), got "
            f"array-like object with shape {mrp.shape}"
        )
    return mrp


def norm_mrp(mrp: npt.ArrayLike) -> np.ndarray:
    """Normalize angle of modified Rodrigues parameters to range [-pi, pi].

    Normalization of modified Rodrigues parameters is required to avoid the
    singularity at a rotation angle of 2 * pi.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    Returns
    -------
    mrp : array, shape (3,)
        Modified Rodrigues parameters with angle normalized to [-pi, pi].
    """
    mrp = check_mrp(mrp)
    a = axis_angle_from_mrp(mrp)
    a[3] = norm_angle(a[3])
    return mrp_from_axis_angle(a)


def mrp_near_singularity(mrp: npt.ArrayLike, tolerance: float = 1e-6) -> bool:
    """Check if modified Rodrigues parameters are close to singularity.

    MRPs have a singularity at 2 * pi, i.e., the norm approaches infinity as
    the angle approaches 2 * pi.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    tolerance : float, optional (default: 1e-6)
        Tolerance for check.

    Returns
    -------
    near_singularity : bool
        MRPs are near singularity.
    """
    check_mrp(mrp)
    mrp_norm = np.linalg.norm(mrp)
    angle = np.arctan(mrp_norm) * 4.0
    return abs(angle - two_pi) < tolerance


def mrp_double(mrp: npt.ArrayLike) -> np.ndarray:
    r"""Other modified Rodrigues parameters representing the same orientation.

    MRPs have two representations for the same rotation:
    :math:`\boldsymbol{\psi}` and :math:`-\frac{1}{||\boldsymbol{\psi}||^2}
    \boldsymbol{\psi}` represent the same rotation and correspond to two
    antipodal unit quaternions [1]_.

    No rotation is a special case, in which no second representation exists.
    Only the zero vector represents no rotation.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    Returns
    -------
    mrp_double : array, shape (3,)
        Different modified Rodrigues parameters that represent the same
        orientation.

    References
    ----------
    .. [1] Shuster, M. D. (1993). A Survey of Attitude Representations.
       Journal of the Astronautical Sciences, 41, 439-517.
       http://malcolmdshuster.com/Pub_1993h_J_Repsurv_scan.pdf
    """
    mrp = check_mrp(mrp)
    norm = np.dot(mrp, mrp)
    if norm == 0.0:
        return mrp
    return mrp / -norm


def assert_mrp_equal(mrp1: npt.ArrayLike, mrp2: npt.ArrayLike, *args, **kwargs):
    """Raise an assertion if two MRPs are not approximately equal.

    There are two MRPs that represent the same orientation (double cover). See
    numpy.testing.assert_array_almost_equal for a more detailed documentation
    of the other parameters.

    Parameters
    ----------
    mrp1 : array-like, shape (3,)
        Modified Rodrigues parameters.

    mrp2 : array-like, shape (3,)
        Modified Rodrigues parameters.

    args : tuple
        Positional arguments that will be passed to
        `assert_array_almost_equal`

    kwargs : dict
        Positional arguments that will be passed to
        `assert_array_almost_equal`
    """
    try:
        assert_array_almost_equal(mrp1, mrp2, *args, **kwargs)
    except AssertionError:
        assert_array_almost_equal(mrp1, mrp_double(mrp2), *args, **kwargs)


def concatenate_mrp(mrp1: npt.ArrayLike, mrp2: npt.ArrayLike) -> np.ndarray:
    r"""Concatenate two rotations defined by modified Rodrigues parameters.

    Suppose we want to apply two extrinsic rotations given by modified
    Rodrigues parameters mrp1 and mrp2 to a vector v. We can either apply mrp2
    to v and then mrp1 to the result or we can concatenate mrp1 and mrp2 and
    apply the result to v.

    The solution for concatenation of two rotations
    :math:`\boldsymbol{\psi}_1,\boldsymbol{\psi}_2` is given by Shuster [1]_
    (Equation 257):

    .. math::

        \boldsymbol{\psi} =
        \frac{
        (1 - ||\boldsymbol{\psi}_1||^2) \boldsymbol{\psi}_2
        + (1 - ||\boldsymbol{\psi}_2||^2) \boldsymbol{\psi}_1
        - 2 \boldsymbol{\psi}_2 \times \boldsymbol{\psi}_1}
        {1 + ||\boldsymbol{\psi}_2||^2 ||\boldsymbol{\psi}_1||^2
        - 2 \boldsymbol{\psi}_2 \cdot \boldsymbol{\psi}_1}.

    Parameters
    ----------
    mrp1 : array-like, shape (3,)
        Modified Rodrigues parameters.

    mrp2 : array-like, shape (3,)
        Modified Rodrigues parameters.

    Returns
    -------
    mrp12 : array, shape (3,)
        Modified Rodrigues parameters that represent the concatenated rotation
        of mrp1 and mrp2.

    References
    ----------
    .. [1] Shuster, M. D. (1993). A Survey of Attitude Representations.
       Journal of the Astronautical Sciences, 41, 439-517.
       http://malcolmdshuster.com/Pub_1993h_J_Repsurv_scan.pdf
    """
    mrp1 = check_mrp(mrp1)
    mrp2 = check_mrp(mrp2)
    norm1_sq = np.linalg.norm(mrp1) ** 2
    norm2_sq = np.linalg.norm(mrp2) ** 2
    cross_product = np.cross(mrp2, mrp1)
    scalar_product = np.dot(mrp2, mrp1)
    return (
        (1.0 - norm1_sq) * mrp2 + (1.0 - norm2_sq) * mrp1 - 2.0 * cross_product
    ) / (1.0 + norm2_sq * norm1_sq - 2.0 * scalar_product)


def mrp_prod_vector(mrp: npt.ArrayLike, v: npt.ArrayLike) -> np.ndarray:
    r"""Apply rotation represented by MRPs to a vector.

    The MRP sandwich product can be simplified to a direct vector expression:

    .. math::

        \boldsymbol{w} = \boldsymbol{v} +
        \frac{4(1 - ||\boldsymbol{\psi}||^2)
        (\boldsymbol{\psi} \times \boldsymbol{v})
        + 8\boldsymbol{\psi} \times
        (\boldsymbol{\psi} \times \boldsymbol{v})}
        {(1 + ||\boldsymbol{\psi}||^2)^2}.

    This avoids the singular intermediate MRP representation that can occur
    when evaluating the two concatenations separately.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    v : array-like, shape (3,)
        3d vector

    Returns
    -------
    w : array, shape (3,)
        3d vector

    See Also
    --------
    concatenate_mrp : Concatenates MRPs.
    q_prod_vector : The same operation with a quaternion.
    """
    mrp = check_mrp(np.asarray(mrp, dtype=float))
    v = np.asarray(v, dtype=float)
    if v.shape != (3,):
        raise ValueError(
            "Expected vector with shape (3,), got array-like object "
            f"with shape {v.shape}"
        )
    norm_sq = np.dot(mrp, mrp)
    denominator = 1.0 + norm_sq
    # Scale before taking cross products to avoid squaring the denominator.
    mrp_scaled = mrp / denominator
    cross = np.cross(mrp_scaled, v)
    return (
        v
        + 4.0 * ((1.0 - norm_sq) / denominator) * cross
        + 8.0 * np.cross(mrp_scaled, cross)
    )


def quaternion_from_mrp(mrp: npt.ArrayLike) -> np.ndarray:
    """Compute quaternion from modified Rodrigues parameters.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    Returns
    -------
    q : array, shape (4,)
        Unit quaternion to represent rotation: (w, x, y, z)
    """
    mrp = check_mrp(mrp)
    dot_product_p1 = np.dot(mrp, mrp) + 1.0
    q = np.empty(4, dtype=float)
    q[0] = (2.0 - dot_product_p1) / dot_product_p1
    q[1:] = 2.0 * mrp / dot_product_p1
    return q


def axis_angle_from_mrp(mrp: npt.ArrayLike) -> np.ndarray:
    """Compute axis-angle representation from modified Rodrigues parameters.

    Parameters
    ----------
    mrp : array-like, shape (3,)
        Modified Rodrigues parameters.

    Returns
    -------
    a : array, shape (4,)
        Axis of rotation and rotation angle: (x, y, z, angle)
    """
    mrp = check_mrp(mrp)

    mrp_norm = np.linalg.norm(mrp)
    angle = np.arctan(mrp_norm) * 4.0
    if abs(angle) < numerical_tolerance:
        return np.array([1.0, 0.0, 0.0, 0.0])

    axis = mrp / mrp_norm
    return np.hstack((axis, (angle,)))
