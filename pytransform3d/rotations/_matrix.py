"""Rotation matrices."""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt
from numpy.testing import assert_array_almost_equal

from ._axis_angle import compact_axis_angle
from ._utils import norm_vector, perpendicular_to_vectors, vector_projection


def check_matrix(
    R: npt.ArrayLike, tolerance: float = 2e-6, strict_check: bool = True
) -> np.ndarray:
    r"""Input validation of a rotation matrix.

    We check whether R multiplied by its inverse is approximately the identity
    matrix

    .. math::

        \boldsymbol{R}\boldsymbol{R}^T = \boldsymbol{I}

    and whether the determinant is positive

    .. math::

        det(\boldsymbol{R}) > 0

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix

    tolerance : float, optional (default: 2e-6)
        Tolerance threshold for checks. The default accepts any rotation
        matrix with entries rounded to 6 decimals: rounding each entry by at
        most eps changes each entry of R R^T by at most
        2 sqrt(3) eps + 3 eps^2, which is about 1.73e-6 for eps = 5e-7.

    strict_check : bool, optional (default: True)
        Raise a ValueError if the rotation matrix is not numerically close
        enough to a real rotation matrix. Otherwise we print a warning.

    Returns
    -------
    R : array, shape (3, 3)
        Validated rotation matrix

    Raises
    ------
    ValueError
        If input is invalid

    See Also
    --------
    norm_matrix : Enforces orthonormality of a rotation matrix.
    robust_polar_decomposition
        A more expensive orthonormalization method that spreads the error more
        evenly between the basis vectors.
    """
    R = np.asarray(R, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != 3 or R.shape[1] != 3:
        raise ValueError(
            "Expected rotation matrix with shape (3, 3), got "
            f"array-like object with shape {R.shape}"
        )
    RRT = np.dot(R, R.T)
    if not np.allclose(RRT, np.eye(3), atol=tolerance, rtol=0.0):
        error_msg = (
            "Expected rotation matrix, but it failed the test "
            "for inversion by transposition. np.dot(R, R.T) "
            f"gives {RRT!r}"
        )
        if strict_check:
            raise ValueError(error_msg)
        warnings.warn(error_msg, UserWarning, stacklevel=2)
    R_det = np.linalg.det(R)
    if R_det < 0.0:
        error_msg = (
            "Expected rotation matrix, but it failed the test "
            f"for the determinant, which should be 1 but is {R_det:g}; "
            "that is, it probably represents a rotoreflection"
        )
        if strict_check:
            raise ValueError(error_msg)
        warnings.warn(error_msg, UserWarning, stacklevel=2)
    return R


def matrix_requires_renormalization(
    R: npt.ArrayLike, tolerance: float = 2e-6
) -> bool:
    r"""Check if a rotation matrix needs renormalization.

    This function will check if :math:`R R^T \approx I`.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix that should be orthonormal.

    tolerance : float, optional (default: 2e-6)
        Tolerance for check.

    Returns
    -------
    required : bool
        Indicates if renormalization is required.

    See Also
    --------
    norm_matrix : Orthonormalize rotation matrix.
    robust_polar_decomposition
        A more expensive orthonormalization method that spreads the error more
        evenly between the basis vectors.
    """
    R = np.asarray(R, dtype=float)
    RRT = np.dot(R, R.T)
    return not np.allclose(RRT, np.eye(3), atol=tolerance, rtol=0.0)


def norm_matrix(R: npt.ArrayLike) -> np.ndarray:
    r"""Orthonormalize rotation matrix.

    A rotation matrix is defined as

    .. math::

        \boldsymbol R =
        \left( \begin{array}{ccc}
            r_{11} & r_{12} & r_{13}\\
            r_{21} & r_{22} & r_{23}\\
            r_{31} & r_{32} & r_{33}\\
        \end{array} \right)
        \in SO(3)

    and must be orthonormal, which results in 6 constraints:

    * column vectors must have unit norm (3 constraints)
    * and must be orthogonal to each other (3 constraints)

    A more compact representation of these constraints is
    :math:`\boldsymbol R^T \boldsymbol R = \boldsymbol I`.

    Because of numerical problems, a rotation matrix might not satisfy the
    constraints anymore. This function will enforce them with Gram-Schmidt
    orthonormalization optimized for 3 dimensions.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix with small numerical errors.

    Returns
    -------
    R : array, shape (3, 3)
        Orthonormalized rotation matrix.

    See Also
    --------
    check_matrix : Checks orthonormality of a rotation matrix.
    matrix_requires_renormalization
        Checks if a rotation matrix needs renormalization.
    robust_polar_decomposition
        A more expensive orthonormalization method that spreads the error more
        evenly between the basis vectors.
    """
    R = np.asarray(R)
    c2 = R[:, 1]
    c3 = norm_vector(R[:, 2])
    c1 = norm_vector(np.cross(c2, c3))
    c2 = norm_vector(np.cross(c3, c1))
    return np.column_stack((c1, c2, c3))


def assert_rotation_matrix(R: npt.ArrayLike, *args, **kwargs):
    """Raise an assertion if a matrix is not a rotation matrix.

    The two properties :math:`\\boldsymbol{I} = \\boldsymbol{R R}^T` and
    :math:`det(R) = 1` will be checked. See
    numpy.testing.assert_array_almost_equal for a more detailed documentation
    of the other parameters.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix

    args : tuple
        Positional arguments that will be passed to
        `assert_array_almost_equal`

    kwargs : dict
        Positional arguments that will be passed to
        `assert_array_almost_equal`
    """
    assert_array_almost_equal(np.dot(R, R.T), np.eye(3), *args, **kwargs)
    assert_array_almost_equal(np.linalg.det(R), 1.0, *args, **kwargs)


def matrix_from_two_vectors(a: npt.ArrayLike, b: npt.ArrayLike) -> np.ndarray:
    """Compute rotation matrix from two vectors.

    We assume that the two given vectors form a plane so that we can compute
    a third, orthogonal vector with the cross product.

    The x-axis will point in the same direction as a, the y-axis corresponds
    to the normalized vector rejection of b on a, and the z-axis is the
    cross product of the other basis vectors.

    Parameters
    ----------
    a : array-like, shape (3,)
        First vector, must not be 0

    b : array-like, shape (3,)
        Second vector, must not be 0 or parallel to a

    Returns
    -------
    R : array, shape (3, 3)
        Rotation matrix

    Raises
    ------
    ValueError
        If vectors are parallel or one of them is the zero vector
    """
    if np.linalg.norm(a) == 0:
        raise ValueError("a must not be the zero vector.")
    if np.linalg.norm(b) == 0:
        raise ValueError("b must not be the zero vector.")

    c = perpendicular_to_vectors(a, b)
    if np.linalg.norm(c) == 0:
        raise ValueError("a and b must not be parallel.")

    a = norm_vector(a)

    b_on_a_projection = vector_projection(b, a)
    b_on_a_rejection = b - b_on_a_projection
    b = norm_vector(b_on_a_rejection)

    c = norm_vector(c)

    return np.column_stack((a, b, c))


def rotation_6d_from_matrix(
    R: npt.ArrayLike, strict_check: bool = True
) -> np.ndarray:
    r"""Compute 6D rotation representation from rotation matrix.

    The 6D representation of Zhou et al. [1]_ is a continuous representation of
    rotations that is well suited as regression target of neural networks,
    unlike quaternions, axis-angle, or Euler angles, whose mappings from
    :math:`SO(3)` are discontinuous. It is obtained by dropping the last column
    of the rotation matrix

    .. math::

        \boldsymbol{R}
        = \left( \begin{array}{ccc}
            r_{11} & r_{12} & r_{13}\\
            r_{21} & r_{22} & r_{23}\\
            r_{31} & r_{32} & r_{33}
        \end{array} \right)
        \in SO(3)

    and stacking its first two columns

    .. math::

        \left(
            r_{11}, r_{21}, r_{31}, r_{12}, r_{22}, r_{32}
        \right)^T.

    The dropped column is redundant: it can be recovered from the other two
    through the cross product (see :func:`matrix_from_rotation_6d`), which is
    why it does not have to be stored.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix.

    strict_check : bool, optional (default: True)
        Raise a ValueError if the rotation matrix is not numerically close
        enough to a real rotation matrix. Otherwise we print a warning.

    Returns
    -------
    rotation_6d : array, shape (6,)
        6D rotation representation: the first two columns of the rotation
        matrix, stacked one after the other.

    See Also
    --------
    matrix_from_rotation_6d
        Compute rotation matrix from 6D rotation representation.

    References
    ----------
    .. [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., Li, H. (2019). On the
       Continuity of Rotation Representations in Neural Networks. In IEEE
       Conference on Computer Vision and Pattern Recognition (CVPR), pp.
       5745-5753. https://arxiv.org/abs/1812.07035
    """
    R = check_matrix(R, strict_check=strict_check)
    return np.hstack((R[:, 0], R[:, 1]))


def matrix_from_rotation_6d(rotation_6d: npt.ArrayLike) -> np.ndarray:
    r"""Compute rotation matrix from 6D rotation representation.

    Recovers a rotation matrix from the continuous 6D representation of Zhou
    et al. [1]_ (see :func:`rotation_6d_from_matrix`). The representation stores
    two 3D vectors :math:`\boldsymbol{a}_1, \boldsymbol{a}_2` that are in
    general neither of unit length nor orthogonal, for instance because they
    are the raw output of a neural network. The columns
    :math:`\boldsymbol{b}_1, \boldsymbol{b}_2, \boldsymbol{b}_3` of the rotation
    matrix are reconstructed by Gram-Schmidt orthonormalization

    .. math::

        \begin{aligned}
        \boldsymbol{b}_1 &= N(\boldsymbol{a}_1)\\
        \boldsymbol{b}_2 &= N(\boldsymbol{a}_2
            - (\boldsymbol{b}_1 \cdot \boldsymbol{a}_2) \boldsymbol{b}_1)\\
        \boldsymbol{b}_3 &= \boldsymbol{b}_1 \times \boldsymbol{b}_2
        \end{aligned}

    where :math:`N(\cdot)` normalizes a vector to unit length. This maps any
    pair of non-parallel, nonzero vectors to :math:`SO(3)`.

    Parameters
    ----------
    rotation_6d : array-like, shape (6,)
        6D rotation representation: two stacked 3D vectors
        :math:`(\boldsymbol{a}_1, \boldsymbol{a}_2)` from which the first two
        columns of the rotation matrix are computed.

    Returns
    -------
    R : array, shape (3, 3)
        Rotation matrix.

    Raises
    ------
    ValueError
        If the two encoded vectors are zero or parallel, in which case no valid
        rotation matrix can be recovered.

    See Also
    --------
    rotation_6d_from_matrix
        Compute 6D rotation representation from rotation matrix.
    matrix_from_two_vectors
        Compute rotation matrix from two vectors, used to orthonormalize the
        6D representation.

    References
    ----------
    .. [1] Zhou, Y., Barnes, C., Lu, J., Yang, J., Li, H. (2019). On the
       Continuity of Rotation Representations in Neural Networks. In IEEE
       Conference on Computer Vision and Pattern Recognition (CVPR), pp.
       5745-5753. https://arxiv.org/abs/1812.07035
    """
    rotation_6d = np.asarray(rotation_6d, dtype=float)
    if rotation_6d.shape != (6,):
        raise ValueError(
            "Expected 6D rotation representation with shape (6,), got "
            f"array-like object with shape {rotation_6d.shape}"
        )
    return matrix_from_two_vectors(rotation_6d[:3], rotation_6d[3:])


def quaternion_from_matrix(
    R: npt.ArrayLike, strict_check: bool = True
) -> np.ndarray:
    """Compute quaternion from rotation matrix.

    We usually assume active rotations.

    .. warning::

        When computing a quaternion from the rotation matrix there is a sign
        ambiguity: q and -q represent the same rotation.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix

    strict_check : bool, optional (default: True)
        Raise a ValueError if the rotation matrix is not numerically close
        enough to a real rotation matrix. Otherwise we print a warning.

    Returns
    -------
    q : array, shape (4,)
        Unit quaternion to represent rotation: (w, x, y, z)
    """
    R = check_matrix(R, strict_check=strict_check)
    q = np.empty(4)

    # Source:
    # http://www.euclideanspace.com/maths/geometry/rotations/conversions
    trace = np.trace(R)
    if trace > 0.0:
        sqrt_trace = np.sqrt(1.0 + trace)
        q[0] = 0.5 * sqrt_trace
        q[1] = 0.5 / sqrt_trace * (R[2, 1] - R[1, 2])
        q[2] = 0.5 / sqrt_trace * (R[0, 2] - R[2, 0])
        q[3] = 0.5 / sqrt_trace * (R[1, 0] - R[0, 1])
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            sqrt_trace = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q[0] = 0.5 / sqrt_trace * (R[2, 1] - R[1, 2])
            q[1] = 0.5 * sqrt_trace
            q[2] = 0.5 / sqrt_trace * (R[1, 0] + R[0, 1])
            q[3] = 0.5 / sqrt_trace * (R[0, 2] + R[2, 0])
        elif R[1, 1] > R[2, 2]:
            sqrt_trace = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q[0] = 0.5 / sqrt_trace * (R[0, 2] - R[2, 0])
            q[1] = 0.5 / sqrt_trace * (R[1, 0] + R[0, 1])
            q[2] = 0.5 * sqrt_trace
            q[3] = 0.5 / sqrt_trace * (R[2, 1] + R[1, 2])
        else:
            sqrt_trace = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q[0] = 0.5 / sqrt_trace * (R[1, 0] - R[0, 1])
            q[1] = 0.5 / sqrt_trace * (R[0, 2] + R[2, 0])
            q[2] = 0.5 / sqrt_trace * (R[2, 1] + R[1, 2])
            q[3] = 0.5 * sqrt_trace
    return q


def axis_angle_from_matrix(
    R: npt.ArrayLike, strict_check: bool = True, check: bool = True
) -> np.ndarray:
    """Compute axis-angle from rotation matrix.

    This operation is called logarithmic map. Note that there are two possible
    solutions for the rotation axis when the angle is 180 degrees (pi).

    We usually assume active rotations.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix

    strict_check : bool, optional (default: True)
        Raise a ValueError if the rotation matrix is not numerically close
        enough to a real rotation matrix. Otherwise we print a warning.

    check : bool, optional (default: True)
        Check if rotation matrix is valid

    Returns
    -------
    a : array, shape (4,)
        Axis of rotation and rotation angle: (x, y, z, angle). The angle is
        constrained to [0, pi].
    """
    if check:
        R = check_matrix(R, strict_check=strict_check)

    # We can usually determine the rotation axis by inverting Rodrigues'
    # formula. Subtracting opposing off-diagonal elements gives us
    # 2 * sin(angle) * e,
    # where e is the normalized rotation axis.
    axis_unnormalized = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )

    axis_norm = np.linalg.norm(axis_unnormalized)
    sin_angle = 0.5 * axis_norm
    cos_angle = (np.trace(R) - 1.0) / 2.0
    # arctan2 gives more numerically correct results near 0 and pi
    angle = np.arctan2(sin_angle, cos_angle)

    if angle == 0.0:  # R == np.eye(3)
        return np.array([1.0, 0.0, 0.0, 0.0])

    a = np.empty(4)

    if abs(angle - np.pi) < 1e-6:  # np.trace(R) close to -1
        # Near pi the standard formula is numerically unstable. The 1e-6
        # threshold comes from
        # https://github.com/dfki-ric/pytransform3d/issues/43.
        #
        # At pi, R is symmetric, so the skew part R - R^T is zero and its
        # sign cannot recover a general axis. From Rodrigues' formula
        # R = 2 ee^T - I at pi, i.e. ee^T = 0.5 * (R + I), whose diagonal
        # holds the squared axis components e_i^2. We read the magnitudes
        # |e_i| off that diagonal and the relative signs off the dominant
        # row k = argmax(e_i^2) of the symmetric part, where
        # R_sym[k, j] gives sign(e_k) * sign(e_j). Using the symmetric part
        # (not R) keeps this accurate just below pi, where the skew part then
        # fixes the overall sign of the axis.
        R_sym = 0.5 * (R + R.T)
        eeT_diag = np.clip(0.5 * (np.diag(R_sym) + 1.0), 0.0, 1.0)
        k = np.argmax(eeT_diag)
        signs = np.where(R_sym[k] >= 0, 1, -1)
        signs[k] = 1.0
        a[:3] = np.sqrt(eeT_diag) * signs
        if angle < np.pi and np.dot(a[:3], axis_unnormalized) < 0.0:
            a[:3] = -a[:3]
        axis_norm = np.linalg.norm(a[:3])
    else:
        a[:3] = axis_unnormalized
        # The norm of axis_unnormalized is 2.0 * np.sin(angle), that is, we
        # could normalize with a[:3] = a[:3] / (2.0 * np.sin(angle)),
        # but the following is more precise for angles close to 0 or pi:
    a[:3] /= axis_norm

    a[3] = angle
    return a


def compact_axis_angle_from_matrix(
    R: npt.ArrayLike, check: bool = True
) -> np.ndarray:
    """Compute compact axis-angle from rotation matrix.

    This operation is called logarithmic map. Note that there are two possible
    solutions for the rotation axis when the angle is 180 degrees (pi).

    We usually assume active rotations.

    Parameters
    ----------
    R : array-like, shape (3, 3)
        Rotation matrix

    check : bool, optional (default: True)
        Check if rotation matrix is valid

    Returns
    -------
    a : array, shape (3,)
        Axis of rotation and rotation angle: angle * (x, y, z). The angle is
        constrained to [0, pi].
    """
    a = axis_angle_from_matrix(R, check=check)
    return compact_axis_angle(a)
