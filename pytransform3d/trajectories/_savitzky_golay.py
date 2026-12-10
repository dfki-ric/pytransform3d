"""Geometric Savitzky-Golay filtering of rotation and pose trajectories."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from ..batch_rotations import (
    axis_angles_from_quaternions,
    batch_concatenate_quaternions,
    batch_q_conj,
    cross_product_matrices,
)
from ..rotations import check_quaternions


# Below this rotation angle we evaluate the coefficients of the left Jacobian
# and its directional derivative with Taylor series. The closed-form
# coefficient of the last term of the directional derivative is of the form
# (...)/theta**4, which loses about log10(eps / theta**4) digits; at 0.05 the
# Taylor series truncated after the theta**4 term is accurate to about 1e-15.
_SERIES_CUTOFF = 0.05


def savitzky_golay_quaternions(
    Q: npt.ArrayLike, window_length: int, polyorder: int, dt: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Geometric Savitzky-Golay filter for a quaternion trajectory.

    Smooths a sequence of orientations sampled with constant time interval dt
    and simultaneously estimates angular velocities and angular
    accelerations [1]_.

    For each window center :math:`c` we fit a polynomial

    .. math::

        \boldsymbol{\rho}(\tau)
        = \sum_{k=0}^{p} \boldsymbol{\rho}_k \frac{\tau^k}{k!}

    in the Lie algebra so(3) to the rotational differences
    :math:`\log(\boldsymbol{R}_i \boldsymbol{R}_c^T)`,
    :math:`i = c - m, \ldots, c + m`, by linear least squares, where
    :math:`\tau = t_i - t_c`, :math:`p` is the polynomial order, and
    :math:`2m + 1` is the window length. The signal model is
    :math:`\boldsymbol{R}(t_c + \tau) = \exp(\boldsymbol{\rho}(\tau))
    \boldsymbol{R}_c` so that

    .. math::

        \hat{\boldsymbol{R}}_c &= \exp(\boldsymbol{\rho}_0) \boldsymbol{R}_c\\
        \hat{\boldsymbol{\omega}}_c &= \boldsymbol{J}(\boldsymbol{\rho}_0)
        \boldsymbol{\rho}_1\\
        \hat{\dot{\boldsymbol{\omega}}}_c &=
        \left(D\boldsymbol{J}(\boldsymbol{\rho}_0) \cdot
        \boldsymbol{\rho}_1\right) \boldsymbol{\rho}_1
        + \boldsymbol{J}(\boldsymbol{\rho}_0) \boldsymbol{\rho}_2,

    where :math:`\boldsymbol{J}` is the left Jacobian of SO(3) (the
    right-trivialized tangent of the exponential map) and
    :math:`D\boldsymbol{J}(\boldsymbol{\rho}_0) \cdot \boldsymbol{\rho}_1` its
    directional derivative.

    Boundaries are handled like the mode 'interp' of
    :func:`scipy.signal.savgol_filter`: the first and last m samples are
    estimated from the model of the first and last complete window,
    evaluated at the corresponding (off-center) times.

    Parameters
    ----------
    Q : array-like, shape (n_steps, 4)
        Unit quaternions to represent rotations: (w, x, y, z). The signs of
        the quaternions do not matter.

    window_length : int
        Number of samples in each window. Must be a positive odd integer that
        is not greater than n_steps.

    polyorder : int
        Order of the polynomial. Must be nonnegative and less than
        window_length.

    dt : float, optional (default: 1)
        Constant time interval between two successive samples.

    Returns
    -------
    Q_smooth : array, shape (n_steps, 4)
        Smoothed unit quaternions. Each quaternion is in the same hemisphere
        as the corresponding input quaternion, i.e., sign flips of the input
        are preserved.

    omegas : array, shape (n_steps, 3)
        Estimated angular velocities in the global (space) frame, i.e.,
        :math:`\dot{\boldsymbol{R}} = [\boldsymbol{\omega}]
        \boldsymbol{R}`, in radians per unit of time. This is the same
        convention as in :func:`~pytransform3d.rotations.quaternion_gradient`.

    omega_dots : array, shape (n_steps, 3)
        Estimated angular accelerations (time derivatives of omegas) in the
        global frame. These are zero if polyorder is 0. If polyorder is 1,
        they are not necessarily zero but not reliable either, as the model
        has no second order term.

    Raises
    ------
    ValueError
        If the input shape or the parameters are invalid.

    See Also
    --------
    savitzky_golay_pqs :
        Geometric Savitzky-Golay filter for positions and quaternions.

    pytransform3d.batch_rotations.smooth_quaternion_trajectory :
        Only resolves sign ambiguity between successive quaternions to make
        a trajectory continuous; it does not filter.

    pytransform3d.rotations.quaternion_gradient :
        Angular velocities from central finite differences.

    Notes
    -----
    The rotation between any sample and the center of its window must be
    less than pi, otherwise the logarithmic map wraps around. Hence, the
    window duration must be short in comparison to the rotational speed.

    References
    ----------
    .. [1] Jongeneel, M. J., Saccon, A. (2022). Geometric Savitzky-Golay
       Filtering of Noisy Rotations on SO(3) with Simultaneous Angular
       Velocity and Acceleration Estimation. In IEEE/RSJ International
       Conference on Intelligent Robots and Systems (IROS),
       pp. 2962-2968, doi: 10.1109/IROS47612.2022.9981409.
    """
    Q = check_quaternions(Q, unit=True)
    n_steps = len(Q)
    coefficient_map, centers, offsets = _savitzky_golay_setup(
        n_steps, window_length, polyorder, dt
    )
    half = window_length // 2
    window_indices = (
        centers[:, np.newaxis] + np.arange(-half, half + 1)[np.newaxis]
    )

    # rho_i = log(R_i R_c^T) for all windows
    Q_centers_inv = batch_q_conj(Q[centers])
    Q_rel = batch_concatenate_quaternions(
        Q[window_indices],
        np.broadcast_to(
            Q_centers_inv[:, np.newaxis], (len(centers), window_length, 4)
        ),
    )
    axis_angles = axis_angles_from_quaternions(Q_rel)
    rhos = axis_angles[..., :3] * axis_angles[..., 3, np.newaxis]

    # polynomial coefficients for all windows: (n_centers, polyorder + 1, 3)
    coefs = np.einsum("kw,cwd->ckd", coefficient_map, rhos)
    sample_centers = np.clip(np.arange(n_steps), half, n_steps - 1 - half)
    coefs = coefs[sample_centers - half]
    rho, rho_dot, rho_ddot = _evaluate_polynomials(coefs, offsets)

    Q_smooth = batch_concatenate_quaternions(
        _quaternions_from_compact_axis_angles(rho), Q[sample_centers]
    )
    Q_smooth /= np.linalg.norm(Q_smooth, axis=-1)[:, np.newaxis]
    Q_smooth *= np.where(np.sum(Q_smooth * Q, axis=-1) < 0.0, -1.0, 1.0)[
        :, np.newaxis
    ]

    J = _left_jacobians_SO3(rho)
    omegas = np.einsum("nij,nj->ni", J, rho_dot)
    dJ = _left_jacobians_SO3_directional_derivatives(rho, rho_dot)
    omega_dots = np.einsum("nij,nj->ni", dJ, rho_dot) + np.einsum(
        "nij,nj->ni", J, rho_ddot
    )
    return Q_smooth, omegas, omega_dots


def savitzky_golay_pqs(
    P: npt.ArrayLike, window_length: int, polyorder: int, dt: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Savitzky-Golay filter for a trajectory of positions and quaternions.

    Positions are filtered with the standard Savitzky-Golay filter [1]_ (with
    the same results as :func:`scipy.signal.savgol_filter` with mode 'interp')
    and orientations are filtered with the geometric Savitzky-Golay filter on
    SO(3) [2]_. See :func:`savitzky_golay_quaternions` for details.

    Parameters
    ----------
    P : array-like, shape (n_steps, 7)
        Poses represented by positions and quaternions in the
        order (x, y, z, qw, qx, qy, qz), sampled with a constant time
        interval dt.

    window_length : int
        Number of samples in each window. Must be a positive odd integer that
        is not greater than n_steps.

    polyorder : int
        Order of the polynomial. Must be nonnegative and less than
        window_length.

    dt : float, optional (default: 1)
        Constant time interval between two successive samples.

    Returns
    -------
    P_smooth : array, shape (n_steps, 7)
        Smoothed positions and unit quaternions:
        (x, y, z, qw, qx, qy, qz).

    velocities : array, shape (n_steps, 6)
        Estimated linear velocities of the positions and angular velocities in
        the global frame: (vx, vy, vz, omega_x, omega_y, omega_z).

    accelerations : array, shape (n_steps, 6)
        Estimated linear accelerations of the positions and angular
        accelerations in the global frame:
        (ax, ay, az, omega_dot_x, omega_dot_y, omega_dot_z).

    Raises
    ------
    ValueError
        If the input shape or the parameters are invalid.

    See Also
    --------
    savitzky_golay_quaternions :
        Geometric Savitzky-Golay filter for quaternions.

    pytransform3d.batch_rotations.smooth_quaternion_trajectory :
        Only resolves sign ambiguity between successive quaternions to make
        a trajectory continuous; it does not filter.

    References
    ----------
    .. [1] Savitzky, A., Golay, M. J. E. (1964). Smoothing and Differentiation
       of Data by Simplified Least Squares Procedures. Analytical Chemistry,
       36(8), pp. 1627-1639, doi: 10.1021/ac60214a047.

    .. [2] Jongeneel, M. J., Saccon, A. (2022). Geometric Savitzky-Golay
       Filtering of Noisy Rotations on SO(3) with Simultaneous Angular
       Velocity and Acceleration Estimation. In IEEE/RSJ International
       Conference on Intelligent Robots and Systems (IROS),
       pp. 2962-2968, doi: 10.1109/IROS47612.2022.9981409.
    """
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 7:
        raise ValueError(
            "Expected positions and quaternions with shape (n_steps, 7), "
            f"got array-like object with shape {P.shape}"
        )
    Q_smooth, omegas, omega_dots = savitzky_golay_quaternions(
        P[:, 3:], window_length, polyorder, dt
    )
    n_steps = len(P)
    coefficient_map, centers, offsets = _savitzky_golay_setup(
        n_steps, window_length, polyorder, dt
    )
    half = window_length // 2
    windows = np.lib.stride_tricks.sliding_window_view(
        P[:, :3], window_length, axis=0
    )  # (n_centers, 3, window_length)
    # fit differences to the window center as in the rotational case
    diffs = windows - P[centers, :3, np.newaxis]
    coefs = np.einsum("kw,cdw->ckd", coefficient_map, diffs)
    sample_centers = np.clip(np.arange(n_steps), half, n_steps - 1 - half)
    coefs = coefs[sample_centers - half]
    x, x_dot, x_ddot = _evaluate_polynomials(coefs, offsets)

    P_smooth = np.hstack((P[sample_centers, :3] + x, Q_smooth))
    velocities = np.hstack((x_dot, omegas))
    accelerations = np.hstack((x_ddot, omega_dots))
    return P_smooth, velocities, accelerations


def _savitzky_golay_setup(
    n_steps: int, window_length: int, polyorder: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check parameters and compute shared quantities of Savitzky-Golay.

    Parameters
    ----------
    n_steps : int
        Number of samples.

    window_length : int
        Number of samples in each window.

    polyorder : int
        Order of the polynomial.

    dt : float
        Time interval between two successive samples.

    Returns
    -------
    coefficient_map : array, shape (polyorder + 1, window_length)
        Linear map from values of a window (relative to its center) to the
        coefficients rho_0, ..., rho_p of the least-squares polynomial
        sum_k rho_k tau^k / k!, i.e., the k-th coefficient is the k-th
        derivative at the window center.

    centers : array, shape (n_steps - window_length + 1,)
        Indices of the centers of all complete windows.

    offsets : array, shape (n_steps,)
        Time offset of each sample to the center of the window that is used
        to estimate it.

    Raises
    ------
    ValueError
        If the parameters are invalid.
    """
    if window_length < 1 or window_length % 2 != 1:
        raise ValueError(
            f"window_length must be a positive odd integer, got {window_length}"
        )
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            "polyorder must be nonnegative and less than window_length, "
            f"got polyorder={polyorder} and window_length={window_length}"
        )
    if window_length > n_steps:
        raise ValueError(
            f"window_length ({window_length}) must not be greater than the "
            f"number of samples ({n_steps})"
        )
    if not dt > 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    half = window_length // 2
    taus = np.arange(-half, half + 1) * dt
    orders = np.arange(polyorder + 1)
    factorials = np.array([math.factorial(k) for k in orders], dtype=float)
    vandermonde = taus[:, np.newaxis] ** orders[np.newaxis] / factorials
    coefficient_map = np.linalg.pinv(vandermonde)

    centers = np.arange(half, n_steps - half)
    sample_indices = np.arange(n_steps)
    offsets = (
        sample_indices - np.clip(sample_indices, half, n_steps - 1 - half)
    ) * dt
    return coefficient_map, centers, offsets


def _evaluate_polynomials(
    coefs: np.ndarray, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate polynomials and their first two derivatives.

    Parameters
    ----------
    coefs : array, shape (n, polyorder + 1, d)
        Coefficients rho_k of polynomials sum_k rho_k tau^k / k!

    taus : array, shape (n,)
        Points at which we evaluate the polynomials.

    Returns
    -------
    values : array, shape (n, d)
        Values of the polynomials.

    first_derivatives : array, shape (n, d)
        First derivatives of the polynomials.

    second_derivatives : array, shape (n, d)
        Second derivatives of the polynomials.
    """
    n, n_coefs, d = coefs.shape
    # Derivatives shift the coefficients: the j-th derivative of
    # sum_k rho_k tau^k / k! is sum_k rho_{k+j} tau^k / k!.
    results = []
    for derivative in range(3):
        result = np.zeros((n, d))
        for k in range(n_coefs - derivative):
            result += (
                coefs[:, k + derivative]
                * (taus**k / math.factorial(k))[:, np.newaxis]
            )
        results.append(result)
    return results[0], results[1], results[2]


def _quaternions_from_compact_axis_angles(A: np.ndarray) -> np.ndarray:
    """Exponential map from compact axis-angle to quaternions.

    Parameters
    ----------
    A : array, shape (n, 3)
        Compact axis-angle representations.

    Returns
    -------
    Q : array, shape (n, 4)
        Unit quaternions (w, x, y, z).
    """
    angles = np.linalg.norm(A, axis=-1)
    Q = np.empty((len(A), 4))
    Q[:, 0] = np.cos(0.5 * angles)
    # sin(angle / 2) / angle = 0.5 * sinc(angle / (2 pi)), numerically stable
    Q[:, 1:] = 0.5 * np.sinc(angles / (2.0 * np.pi))[:, np.newaxis] * A
    return Q


def _jacobian_coefficients(
    angles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scalar coefficients of the left Jacobian and its derivative.

    Parameters
    ----------
    angles : array, shape (n,)
        Rotation angles.

    Returns
    -------
    c1 : array, shape (n,)
        (1 - cos(angle)) / angle ** 2

    c2 : array, shape (n,)
        (angle - sin(angle)) / angle ** 3

    c3 : array, shape (n,)
        (sin(angle) / angle - sin(angle/2) ** 2 / (angle/2) ** 2)
        / angle ** 2

    c4 : array, shape (n,)
        (c1 - 3 c2) / angle ** 2
    """
    small = angles < _SERIES_CUTOFF
    a2 = np.where(small, 1.0, angles) ** 2  # avoid division by zero
    a = np.sqrt(a2)
    c1 = 2.0 * np.sin(0.5 * a) ** 2 / a2
    c2 = (a - np.sin(a)) / (a2 * a)
    c3 = (np.sin(a) / a - 2.0 * c1) / a2
    c4 = (c1 - 3.0 * c2) / a2

    s2 = angles**2
    s4 = s2**2
    c1 = np.where(small, 1.0 / 2.0 - s2 / 24.0 + s4 / 720.0, c1)
    c2 = np.where(small, 1.0 / 6.0 - s2 / 120.0 + s4 / 5040.0, c2)
    c3 = np.where(small, -1.0 / 12.0 + s2 / 180.0 - s4 / 6720.0, c3)
    c4 = np.where(small, -1.0 / 60.0 + s2 / 1260.0 - s4 / 60480.0, c4)
    return c1, c2, c3, c4


def _left_jacobians_SO3(A: np.ndarray) -> np.ndarray:
    """Left Jacobians of SO(3).

    Parameters
    ----------
    A : array, shape (n, 3)
        Compact axis-angle representations.

    Returns
    -------
    J : array, shape (n, 3, 3)
        Left Jacobians.
    """
    c1, c2, _, _ = _jacobian_coefficients(np.linalg.norm(A, axis=-1))
    A_hat = cross_product_matrices(A)
    return (
        np.eye(3)[np.newaxis]
        + c1[:, np.newaxis, np.newaxis] * A_hat
        + c2[:, np.newaxis, np.newaxis] * A_hat @ A_hat
    )


def _left_jacobians_SO3_directional_derivatives(
    A: np.ndarray, Z: np.ndarray
) -> np.ndarray:
    r"""Directional derivatives of the left Jacobian of SO(3).

    Computes :math:`\lim_{\epsilon \rightarrow 0} (\boldsymbol{J}(\boldsymbol{a}
    + \epsilon \boldsymbol{z}) - \boldsymbol{J}(\boldsymbol{a})) / \epsilon`,
    see equation (22) of Jongeneel and Saccon (2022).

    Parameters
    ----------
    A : array, shape (n, 3)
        Compact axis-angle representations at which we evaluate the
        derivatives.

    Z : array, shape (n, 3)
        Directions.

    Returns
    -------
    dJ : array, shape (n, 3, 3)
        Directional derivatives of the left Jacobians.
    """
    c1, c2, c3, c4 = _jacobian_coefficients(np.linalg.norm(A, axis=-1))
    A_hat = cross_product_matrices(A)
    Z_hat = cross_product_matrices(Z)
    az = np.sum(A * Z, axis=-1)
    return (
        c1[:, np.newaxis, np.newaxis] * Z_hat
        + c2[:, np.newaxis, np.newaxis] * (A_hat @ Z_hat + Z_hat @ A_hat)
        + (c3 * az)[:, np.newaxis, np.newaxis] * A_hat
        + (c4 * az)[:, np.newaxis, np.newaxis] * A_hat @ A_hat
    )
