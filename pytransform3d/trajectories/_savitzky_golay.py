"""Geometric Savitzky-Golay filtering of position, rotation, pose trajectories.

The offline filters fit polynomials in the tangent space of R^n, SO(3), or
SE(3) to windows of samples. In 'centered' mode, each sample is estimated
from the window centered at it. In 'causal' mode, each sample is estimated
from the window that ends at it.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.linalg import expm

from ..batch_rotations import (
    axis_angles_from_quaternions,
    batch_concatenate_quaternions,
    batch_q_conj,
    cross_product_matrices,
)
from ..rotations import check_quaternions
from ._screws import transforms_from_exponential_coordinates
from ._transforms import (
    exponential_coordinates_from_transforms,
    invert_transforms,
)


# Below this rotation angle we evaluate the coefficients of the left Jacobian
# and its directional derivative with Taylor series. The closed-form
# coefficient of the last term of the directional derivative is of the form
# (...)/theta**4, which loses about log10(eps / theta**4) digits; at 0.05 the
# Taylor series truncated after the theta**4 term is accurate to about 1e-15.
_SERIES_CUTOFF = 0.05

# Below this rotation angle we evaluate the coefficients of the Q block of
# the left Jacobian of SE(3) with Taylor series, see
# pytransform3d.transformations._jacobians._Q for the derivation.
_SE3_SERIES_CUTOFF = 0.5

_MODES = ("centered", "causal")
_TWIST_FRAMES = ("spatial", "body")


def savitzky_golay_positions(
    X: npt.ArrayLike,
    window_length: int,
    polyorder: int,
    dt: float = 1.0,
    mode: str = "centered",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Savitzky-Golay filter for a trajectory of positions or vectors.

    Smooths a sequence of vectors sampled with constant time interval dt and
    simultaneously estimates their first and second time derivatives with
    the standard Savitzky-Golay filter [1]_. In mode 'centered', the results
    are the same as :func:`scipy.signal.savgol_filter` with mode 'interp'.

    Parameters
    ----------
    X : array-like, shape (n_steps, n_dims)
        Positions or other vectors, e.g., (x, y, z), sampled with a constant
        time interval dt.

    window_length : int
        Number of samples in each window. Must be a positive integer that is
        not greater than n_steps. Must be odd in mode 'centered'.

    polyorder : int
        Order of the polynomial. Must be nonnegative and less than
        window_length.

    dt : float, optional (default: 1)
        Constant time interval between two successive samples.

    mode : str, optional (default: 'centered')
        'centered': each sample is estimated from the window that is centered
        at it (window_length must be odd). This has the lowest noise and no
        time delay, but it needs future samples, so it is only suitable for
        offline processing. The first and last window_length // 2 samples are
        estimated from the first and last complete window evaluated at their
        offsets (like mode 'interp' of :func:`scipy.signal.savgol_filter`).
        'causal': each sample is estimated from the window that ends at it,
        i.e., the polynomial is evaluated at the newest sample of the window.
        This only uses past samples (no group delay, but noisier estimates
        than 'centered'). The first window_length - 1 samples are estimated
        like in the online filters from all previous samples with reduced
        polynomial order min(polyorder, i) for sample i, so that mode
        'causal' never uses future samples.

    Returns
    -------
    X_smooth : array, shape (n_steps, n_dims)
        Smoothed vectors.

    velocities : array, shape (n_steps, n_dims)
        Estimated first time derivatives (zero if polyorder is 0).

    accelerations : array, shape (n_steps, n_dims)
        Estimated second time derivatives (zero if polyorder < 2).

    Raises
    ------
    ValueError
        If the input shape or the parameters are invalid.

    See Also
    --------
    savitzky_golay_quaternions :
        Geometric Savitzky-Golay filter for quaternions.

    savitzky_golay_transforms :
        Geometric Savitzky-Golay filter for transformation matrices.

    SavitzkyGolayPositionFilter :
        Online causal Savitzky-Golay filter for positions.

    Notes
    -----
    Use this filter for offline post-processing (mode 'centered') or to
    reproduce what an online causal filter would compute (mode 'causal').

    References
    ----------
    .. [1] Savitzky, A., Golay, M. J. E. (1964). Smoothing and Differentiation
       of Data by Simplified Least Squares Procedures. Analytical Chemistry,
       36(8), pp. 1627-1639, doi: 10.1021/ac60214a047.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.trajectories import savitzky_golay_positions
    >>> t = np.arange(20) * 0.1
    >>> X = np.column_stack((t, t**2, np.zeros_like(t)))
    >>> X_smooth, V, A = savitzky_golay_positions(X, 7, 2, dt=0.1)
    >>> np.round(V[10], 6)
    array([1., 2., 0.])
    >>> np.round(A[10], 6)
    array([0., 2., 0.])
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(
            "Expected positions with shape (n_steps, n_dims), got array-like "
            f"object with shape {X.shape}"
        )
    plan = _SavitzkyGolayPlan(len(X), window_length, polyorder, dt, mode)
    X_ref = X[plan.anchors]
    diffs = X[plan.window_indices] - X_ref[:, np.newaxis]
    coefs = np.einsum("ckw,cwd->ckd", plan.coefficient_maps, diffs)
    x, x_dot, x_ddot = _evaluate_polynomials(
        coefs[plan.sample_windows], plan.offsets
    )
    return X_ref[plan.sample_windows] + x, x_dot, x_ddot


def savitzky_golay_quaternions(
    Q: npt.ArrayLike,
    window_length: int,
    polyorder: int,
    dt: float = 1.0,
    mode: str = "centered",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Geometric Savitzky-Golay filter for a quaternion trajectory.

    Smooths a sequence of orientations sampled with constant time interval dt
    and simultaneously estimates angular velocities and angular
    accelerations [1]_.

    For each window with reference sample :math:`c` (the center of the window
    in mode 'centered' and the last sample in mode 'causal'), we fit a
    polynomial

    .. math::

        \boldsymbol{\rho}(\tau)
        = \sum_{k=0}^{p} \boldsymbol{\rho}_k \frac{\tau^k}{k!}

    in the Lie algebra so(3) to the rotational differences
    :math:`\log(\boldsymbol{R}_i \boldsymbol{R}_c^T)` of all samples
    :math:`i` of the window by linear least squares, where
    :math:`\tau = t_i - t_c` and :math:`p` is the polynomial order. The
    signal model is :math:`\boldsymbol{R}(t_c + \tau) =
    \exp(\boldsymbol{\rho}(\tau)) \boldsymbol{R}_c` so that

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
    directional derivative. See the parameter mode for the handling of the
    samples at the boundaries.

    Parameters
    ----------
    Q : array-like, shape (n_steps, 4)
        Unit quaternions to represent rotations: (w, x, y, z). The signs of
        the quaternions do not matter.

    window_length : int
        Number of samples in each window. Must be a positive integer that is
        not greater than n_steps. Must be odd in mode 'centered'.

    polyorder : int
        Order of the polynomial. Must be nonnegative and less than
        window_length.

    dt : float, optional (default: 1)
        Constant time interval between two successive samples.

    mode : str, optional (default: 'centered')
        'centered': each sample is estimated from the window that is centered
        at it (window_length must be odd). This has the lowest noise and no
        time delay, but it needs future samples, so it is only suitable for
        offline processing. The first and last window_length // 2 samples are
        estimated from the first and last complete window evaluated at their
        offsets (like mode 'interp' of :func:`scipy.signal.savgol_filter`).
        'causal': each sample is estimated from the window that ends at it,
        i.e., the polynomial is evaluated at the newest sample of the window.
        This only uses past samples (no group delay, but noisier estimates
        than 'centered'). The first window_length - 1 samples are estimated
        like in the online filters from all previous samples with reduced
        polynomial order min(polyorder, i) for sample i, so that mode
        'causal' never uses future samples.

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

    savitzky_golay_transforms :
        Geometric Savitzky-Golay filter for transformation matrices.

    SavitzkyGolayQuaternionFilter :
        Online causal geometric Savitzky-Golay filter for quaternions.

    pytransform3d.batch_rotations.smooth_quaternion_trajectory :
        Only resolves sign ambiguity between successive quaternions to make
        a trajectory continuous; it does not filter.

    pytransform3d.rotations.quaternion_gradient :
        Angular velocities from central finite differences.

    Notes
    -----
    The rotation between any sample and the reference sample of its window
    must be less than pi, otherwise the logarithmic map wraps around. Hence,
    the window duration must be short in comparison to the rotational speed.

    Use mode 'centered' for offline post-processing (e.g., motion capture
    data, logs, demonstrations). It is not suitable for online use because it
    needs window_length // 2 future samples. Mode 'causal' computes what the
    online filter :class:`SavitzkyGolayQuaternionFilter` would compute.

    References
    ----------
    .. [1] Jongeneel, M. J., Saccon, A. (2022). Geometric Savitzky-Golay
       Filtering of Noisy Rotations on SO(3) with Simultaneous Angular
       Velocity and Acceleration Estimation. In IEEE/RSJ International
       Conference on Intelligent Robots and Systems (IROS),
       pp. 2962-2968, doi: 10.1109/IROS47612.2022.9981409.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.rotations import quaternion_from_compact_axis_angle
    >>> from pytransform3d.trajectories import savitzky_golay_quaternions
    >>> omega = np.array([0.0, 0.0, 0.5])
    >>> Q = np.array([quaternion_from_compact_axis_angle(omega * 0.1 * i)
    ...               for i in range(20)])
    >>> Q_smooth, omegas, omega_dots = savitzky_golay_quaternions(
    ...     Q, 7, 2, dt=0.1)
    >>> np.round(omegas[10], 6)
    array([0. , 0. , 0.5])
    """
    Q = check_quaternions(Q, unit=True)
    plan = _SavitzkyGolayPlan(len(Q), window_length, polyorder, dt, mode)

    # rho_i = log(R_i R_c^T) for all windows
    Q_ref_inv = batch_q_conj(Q[plan.anchors])
    Q_rel = batch_concatenate_quaternions(
        Q[plan.window_indices],
        np.broadcast_to(
            Q_ref_inv[:, np.newaxis], plan.window_indices.shape + (4,)
        ),
    )
    rhos = _compact_axis_angles_from_quaternions(Q_rel)

    # polynomial coefficients for all windows: (n_windows, polyorder + 1, 3)
    coefs = np.einsum("ckw,cwd->ckd", plan.coefficient_maps, rhos)
    rho, rho_dot, rho_ddot = _evaluate_polynomials(
        coefs[plan.sample_windows], plan.offsets
    )
    return _rotation_estimates(
        rho, rho_dot, rho_ddot, Q[plan.anchors[plan.sample_windows]], Q
    )


def savitzky_golay_pqs(
    P: npt.ArrayLike,
    window_length: int,
    polyorder: int,
    dt: float = 1.0,
    mode: str = "centered",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Savitzky-Golay filter for a trajectory of positions and quaternions.

    Positions are filtered with the standard Savitzky-Golay filter [1]_ (see
    :func:`savitzky_golay_positions`) and orientations are filtered
    independently with the geometric Savitzky-Golay filter on SO(3) [2]_ (see
    :func:`savitzky_golay_quaternions`). Hence, this treats poses as elements
    of R^3 x SO(3). See :func:`savitzky_golay_transforms` for a filter on
    SE(3), which couples rotation and translation.

    Parameters
    ----------
    P : array-like, shape (n_steps, 7)
        Poses represented by positions and quaternions in the
        order (x, y, z, qw, qx, qy, qz), sampled with a constant time
        interval dt.

    window_length : int
        Number of samples in each window. Must be a positive integer that is
        not greater than n_steps. Must be odd in mode 'centered'.

    polyorder : int
        Order of the polynomial. Must be nonnegative and less than
        window_length.

    dt : float, optional (default: 1)
        Constant time interval between two successive samples.

    mode : str, optional (default: 'centered')
        'centered': each sample is estimated from the window that is centered
        at it (window_length must be odd). This has the lowest noise and no
        time delay, but it needs future samples, so it is only suitable for
        offline processing. The first and last window_length // 2 samples are
        estimated from the first and last complete window evaluated at their
        offsets (like mode 'interp' of :func:`scipy.signal.savgol_filter`).
        'causal': each sample is estimated from the window that ends at it,
        i.e., the polynomial is evaluated at the newest sample of the window.
        This only uses past samples (no group delay, but noisier estimates
        than 'centered'). The first window_length - 1 samples are estimated
        like in the online filters from all previous samples with reduced
        polynomial order min(polyorder, i) for sample i, so that mode
        'causal' never uses future samples.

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
    savitzky_golay_positions :
        Savitzky-Golay filter for positions.

    savitzky_golay_quaternions :
        Geometric Savitzky-Golay filter for quaternions.

    savitzky_golay_transforms :
        Geometric Savitzky-Golay filter on SE(3).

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
        P[:, 3:], window_length, polyorder, dt, mode
    )
    X_smooth, x_dots, x_ddots = savitzky_golay_positions(
        P[:, :3], window_length, polyorder, dt, mode
    )
    return (
        np.hstack((X_smooth, Q_smooth)),
        np.hstack((x_dots, omegas)),
        np.hstack((x_ddots, omega_dots)),
    )


def savitzky_golay_transforms(
    A2Bs: npt.ArrayLike,
    window_length: int,
    polyorder: int,
    dt: float = 1.0,
    mode: str = "centered",
    twist_frame: str = "spatial",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Geometric Savitzky-Golay filter for a trajectory on SE(3).

    Smooths a sequence of poses sampled with constant time interval dt and
    simultaneously estimates twists and their time derivatives. This is the
    generalization of the geometric Savitzky-Golay filter on SO(3) [1]_ to
    SE(3), in which rotation and translation are coupled (in contrast to
    :func:`savitzky_golay_pqs`, which filters on R^3 x SO(3)).

    For each window with reference sample :math:`c` (the center of the window
    in mode 'centered' and the last sample in mode 'causal'), we fit a
    polynomial

    .. math::

        \boldsymbol{\rho}(\tau)
        = \sum_{k=0}^{p} \boldsymbol{\rho}_k \frac{\tau^k}{k!}

    in the Lie algebra se(3) (exponential coordinates, order
    :math:`(\boldsymbol{\omega}, \boldsymbol{v})`) to the differences
    :math:`\log(\boldsymbol{T}_i \boldsymbol{T}_c^{-1})` of all samples
    :math:`i` of the window by linear least squares, where
    :math:`\tau = t_i - t_c`. The signal model is
    :math:`\boldsymbol{T}(t_c + \tau) = \exp(\boldsymbol{\rho}(\tau))
    \boldsymbol{T}_c` so that

    .. math::

        \hat{\boldsymbol{T}}_c &= \exp(\boldsymbol{\rho}_0) \boldsymbol{T}_c\\
        \hat{\mathcal{V}}_c &= \boldsymbol{\mathcal{J}}(\boldsymbol{\rho}_0)
        \boldsymbol{\rho}_1\\
        \hat{\dot{\mathcal{V}}}_c &=
        \left(D\boldsymbol{\mathcal{J}}(\boldsymbol{\rho}_0) \cdot
        \boldsymbol{\rho}_1\right) \boldsymbol{\rho}_1
        + \boldsymbol{\mathcal{J}}(\boldsymbol{\rho}_0) \boldsymbol{\rho}_2,

    where :math:`\boldsymbol{\mathcal{J}}` is the left Jacobian of SE(3)
    (see :func:`~pytransform3d.transformations.left_jacobian_SE3`) and
    :math:`\hat{\mathcal{V}}` is the spatial twist, i.e.,
    :math:`\dot{\boldsymbol{T}} \boldsymbol{T}^{-1} = [\mathcal{V}]`.

    Parameters
    ----------
    A2Bs : array-like, shape (n_steps, 4, 4)
        Poses represented by homogeneous matrices, sampled with a constant
        time interval dt.

    window_length : int
        Number of samples in each window. Must be a positive integer that is
        not greater than n_steps. Must be odd in mode 'centered'.

    polyorder : int
        Order of the polynomial. Must be nonnegative and less than
        window_length.

    dt : float, optional (default: 1)
        Constant time interval between two successive samples.

    mode : str, optional (default: 'centered')
        'centered': each sample is estimated from the window that is centered
        at it (window_length must be odd). This has the lowest noise and no
        time delay, but it needs future samples, so it is only suitable for
        offline processing. The first and last window_length // 2 samples are
        estimated from the first and last complete window evaluated at their
        offsets (like mode 'interp' of :func:`scipy.signal.savgol_filter`).
        'causal': each sample is estimated from the window that ends at it,
        i.e., the polynomial is evaluated at the newest sample of the window.
        This only uses past samples (no group delay, but noisier estimates
        than 'centered'). The first window_length - 1 samples are estimated
        like in the online filters from all previous samples with reduced
        polynomial order min(polyorder, i) for sample i, so that mode
        'causal' never uses future samples.

    twist_frame : str, optional (default: 'spatial')
        Frame in which twists and their derivatives are expressed: 'spatial'
        (frame B, :math:`\dot{\boldsymbol{T}} \boldsymbol{T}^{-1}`) or
        'body' (frame A, :math:`\boldsymbol{T}^{-1} \dot{\boldsymbol{T}}`).

    Returns
    -------
    A2Bs_smooth : array, shape (n_steps, 4, 4)
        Smoothed poses.

    twists : array, shape (n_steps, 6)
        Estimated twists :math:`(\boldsymbol{\omega}, \boldsymbol{v})`.
        The linear part of a spatial twist is
        :math:`\boldsymbol{v} = \dot{\boldsymbol{p}} - \boldsymbol{\omega}
        \times \boldsymbol{p}`, i.e., the velocity of the point of the body
        that is currently at the origin of frame B, not the velocity
        :math:`\dot{\boldsymbol{p}}` of the origin of frame A. The linear
        part of a body twist is :math:`\boldsymbol{R}^T \dot{\boldsymbol{p}}`.
        Body twists are obtained from spatial twists with the adjoint
        :math:`\mathcal{V}_b = Ad_{\boldsymbol{T}^{-1}} \mathcal{V}_s`.

    twist_derivatives : array, shape (n_steps, 6)
        Estimated time derivatives of the twists in the same frame. Since
        :math:`ad_{\mathcal{V}} \mathcal{V} = \boldsymbol{0}`, we also have
        :math:`\dot{\mathcal{V}}_b = Ad_{\boldsymbol{T}^{-1}}
        \dot{\mathcal{V}}_s`. These are zero if polyorder is 0 and not
        reliable if polyorder is 1.

    Raises
    ------
    ValueError
        If the input shape or the parameters are invalid.

    See Also
    --------
    savitzky_golay_pqs :
        Savitzky-Golay filter on R^3 x SO(3).

    SavitzkyGolayTransformFilter :
        Online causal geometric Savitzky-Golay filter on SE(3).

    pytransform3d.transformations.adjoint_from_transform :
        Adjoint representation to transform twists between frames.

    Notes
    -----
    The rotation between any sample and the reference sample of its window
    must be less than pi, otherwise the logarithmic map wraps around.

    The result depends on the choice of units for translations because the
    least-squares fit weights rotational and translational components
    equally. However, the fitted model is invariant to a change of the
    global frame (left multiplication of all poses with a constant
    transformation): smoothed poses transform accordingly and spatial twists
    transform with the adjoint.

    References
    ----------
    .. [1] Jongeneel, M. J., Saccon, A. (2022). Geometric Savitzky-Golay
       Filtering of Noisy Rotations on SO(3) with Simultaneous Angular
       Velocity and Acceleration Estimation. In IEEE/RSJ International
       Conference on Intelligent Robots and Systems (IROS),
       pp. 2962-2968, doi: 10.1109/IROS47612.2022.9981409.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.trajectories import (
    ...     savitzky_golay_transforms, transforms_from_exponential_coordinates)
    >>> twist = np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0])
    >>> A2Bs = transforms_from_exponential_coordinates(
    ...     np.arange(20)[:, np.newaxis] * 0.1 * twist)
    >>> A2Bs_smooth, twists, twist_dots = savitzky_golay_transforms(
    ...     A2Bs, 7, 2, dt=0.1)
    >>> bool(np.allclose(twists[10], [0.0, 0.0, 0.5, 1.0, 0.0, 0.0]))
    True
    """
    A2Bs = _check_transforms(A2Bs)
    _check_twist_frame(twist_frame)
    plan = _SavitzkyGolayPlan(len(A2Bs), window_length, polyorder, dt, mode)

    # rho_i = log(T_i T_c^-1) for all windows
    T_ref_inv = invert_transforms(A2Bs[plan.anchors])
    rhos = exponential_coordinates_from_transforms(
        A2Bs[plan.window_indices] @ T_ref_inv[:, np.newaxis]
    )
    coefs = np.einsum("ckw,cwd->ckd", plan.coefficient_maps, rhos)
    rho, rho_dot, rho_ddot = _evaluate_polynomials(
        coefs[plan.sample_windows], plan.offsets
    )
    return _pose_estimates(
        rho,
        rho_dot,
        rho_ddot,
        A2Bs[plan.anchors[plan.sample_windows]],
        twist_frame,
    )


class _SavitzkyGolayPlan:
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

    mode : str
        'centered' or 'causal'.

    Attributes
    ----------
    coefficient_maps : array, shape (n_windows, polyorder + 1, window_length)
        Linear maps from values of a window (relative to its reference sample)
        to the coefficients rho_0, ..., rho_p of the least-squares polynomial
        sum_k rho_k tau^k / k!, i.e., the k-th coefficient is the k-th
        derivative at the reference sample.

    window_indices : array, shape (n_windows, window_length)
        Indices of the samples of all windows. In mode 'causal', the first
        window_length - 1 windows are startup windows: they contain the first
        window_length samples, but their coefficient maps only use the
        samples up to the reference sample i with polynomial order
        min(polyorder, i), like the online filters.

    anchors : array, shape (n_windows,)
        Index of the reference sample of each window.

    sample_windows : array, shape (n_steps,)
        Index of the window that is used to estimate each sample.

    offsets : array, shape (n_steps,)
        Time offset of each sample to the reference sample of the window that
        is used to estimate it.

    Raises
    ------
    ValueError
        If the parameters are invalid.
    """

    def __init__(
        self,
        n_steps: int,
        window_length: int,
        polyorder: int,
        dt: float,
        mode: str,
    ):
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        _check_window(window_length, polyorder)
        if mode == "centered" and window_length % 2 != 1:
            raise ValueError(
                "window_length must be a positive odd integer in mode "
                f"'centered', got {window_length}"
            )
        if window_length > n_steps:
            raise ValueError(
                f"window_length ({window_length}) must not be greater than "
                f"the number of samples ({n_steps})"
            )
        if not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        n_windows = n_steps - window_length + 1
        starts = np.arange(n_windows)
        sample_indices = np.arange(n_steps)
        window_offsets = np.arange(window_length)
        if mode == "centered":
            anchor_offset = window_length // 2
            taus = (window_offsets - anchor_offset) * dt
            self.coefficient_maps = np.broadcast_to(
                _polynomial_fit_map(taus, polyorder),
                (n_windows, polyorder + 1, window_length),
            )
            self.window_indices = starts[:, np.newaxis] + window_offsets
            self.anchors = starts + anchor_offset
            self.sample_windows = np.clip(
                sample_indices - anchor_offset, 0, n_windows - 1
            )
            self.offsets = (
                sample_indices - self.anchors[self.sample_windows]
            ) * dt
        else:
            # startup windows for samples 0, ..., window_length - 2 that only
            # use past samples, followed by all complete windows
            n_startup = window_length - 1
            maps = np.zeros(
                (n_startup + n_windows, polyorder + 1, window_length)
            )
            for i in range(n_startup):
                order = min(polyorder, i)
                taus = (np.arange(i + 1) - i) * dt
                maps[i, : order + 1, : i + 1] = _polynomial_fit_map(taus, order)
            maps[n_startup:] = _polynomial_fit_map(
                (window_offsets - n_startup) * dt, polyorder
            )
            self.coefficient_maps = maps
            window_starts = np.hstack((np.zeros(n_startup, dtype=int), starts))
            self.window_indices = window_starts[:, np.newaxis] + window_offsets
            self.anchors = sample_indices
            self.sample_windows = sample_indices
            self.offsets = np.zeros(n_steps)


def _check_window(window_length: int, polyorder: int):
    """Check window length and polynomial order.

    Parameters
    ----------
    window_length : int
        Number of samples in each window.

    polyorder : int
        Order of the polynomial.

    Raises
    ------
    ValueError
        If the parameters are invalid.
    """
    if window_length < 1:
        raise ValueError(
            f"window_length must be a positive integer, got {window_length}"
        )
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError(
            "polyorder must be nonnegative and less than window_length, "
            f"got polyorder={polyorder} and window_length={window_length}"
        )


def _check_twist_frame(twist_frame: str):
    """Check name of the frame of twists.

    Parameters
    ----------
    twist_frame : str
        'spatial' or 'body'.

    Raises
    ------
    ValueError
        If the frame is unknown.
    """
    if twist_frame not in _TWIST_FRAMES:
        raise ValueError(
            f"twist_frame must be one of {_TWIST_FRAMES}, got {twist_frame!r}"
        )


def _check_transforms(A2Bs: npt.ArrayLike) -> np.ndarray:
    """Check shape of transformation matrices.

    Parameters
    ----------
    A2Bs : array-like, shape (n_steps, 4, 4)
        Transformation matrices.

    Returns
    -------
    A2Bs : array, shape (n_steps, 4, 4)
        Transformation matrices.

    Raises
    ------
    ValueError
        If the shape is invalid.
    """
    A2Bs = np.asarray(A2Bs, dtype=np.float64)
    if A2Bs.ndim != 3 or A2Bs.shape[1:] != (4, 4):
        raise ValueError(
            "Expected transformation matrices with shape (n_steps, 4, 4), "
            f"got array-like object with shape {A2Bs.shape}"
        )
    return A2Bs


def _polynomial_fit_map(taus: np.ndarray, polyorder: int) -> np.ndarray:
    """Linear map from samples to least-squares polynomial coefficients.

    Parameters
    ----------
    taus : array, shape (n_samples,)
        Time offsets of the samples to the point at which we expand the
        polynomial.

    polyorder : int
        Order of the polynomial. Must be less than n_samples and the time
        offsets must be distinct.

    Returns
    -------
    coefficient_map : array, shape (polyorder + 1, n_samples)
        Linear map from sample values to the coefficients rho_0, ..., rho_p
        of the least-squares polynomial sum_k rho_k tau^k / k!.
    """
    # Normalizing the time offsets improves the condition of the
    # Vandermonde matrix: rho(tau) = sum_k c_k (tau / s)^k / k! with
    # rho_k = c_k / s^k.
    scale = np.max(np.abs(taus))
    if scale == 0.0:
        scale = 1.0
    orders = np.arange(polyorder + 1)
    factorials = np.array([math.factorial(k) for k in orders], dtype=float)
    vandermonde = (taus / scale)[:, np.newaxis] ** orders / factorials
    return np.linalg.pinv(vandermonde) / scale ** orders[:, np.newaxis]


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


def _rotation_estimates(
    rho: np.ndarray,
    rho_dot: np.ndarray,
    rho_ddot: np.ndarray,
    Q_ref: np.ndarray,
    Q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orientations, angular velocities and accelerations from polynomials.

    Parameters
    ----------
    rho : array, shape (n, 3)
        Values of the polynomials.

    rho_dot : array, shape (n, 3)
        First derivatives of the polynomials.

    rho_ddot : array, shape (n, 3)
        Second derivatives of the polynomials.

    Q_ref : array, shape (n, 4)
        Reference orientations at which the polynomials are expanded.

    Q : array, shape (n, 4)
        Input orientations. The outputs will be in the same hemisphere.

    Returns
    -------
    Q_smooth : array, shape (n, 4)
        Smoothed unit quaternions.

    omegas : array, shape (n, 3)
        Angular velocities in the global frame.

    omega_dots : array, shape (n, 3)
        Angular accelerations in the global frame.
    """
    Q_smooth = batch_concatenate_quaternions(
        _quaternions_from_compact_axis_angles(rho), Q_ref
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


def _pose_estimates(
    rho: np.ndarray,
    rho_dot: np.ndarray,
    rho_ddot: np.ndarray,
    A2Bs_ref: np.ndarray,
    twist_frame: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Poses, twists, and twist derivatives from polynomials in se(3).

    Parameters
    ----------
    rho : array, shape (n, 6)
        Values of the polynomials.

    rho_dot : array, shape (n, 6)
        First derivatives of the polynomials.

    rho_ddot : array, shape (n, 6)
        Second derivatives of the polynomials.

    A2Bs_ref : array, shape (n, 4, 4)
        Reference poses at which the polynomials are expanded.

    twist_frame : str
        'spatial' or 'body'.

    Returns
    -------
    A2Bs_smooth : array, shape (n, 4, 4)
        Smoothed poses.

    twists : array, shape (n, 6)
        Twists.

    twist_derivatives : array, shape (n, 6)
        Time derivatives of twists.
    """
    A2Bs_smooth = transforms_from_exponential_coordinates(rho) @ A2Bs_ref
    J = _left_jacobians_SE3(rho)
    twists = np.einsum("nij,nj->ni", J, rho_dot)
    dJ = _left_jacobians_SE3_directional_derivatives(rho, rho_dot)
    twist_derivatives = np.einsum("nij,nj->ni", dJ, rho_dot) + np.einsum(
        "nij,nj->ni", J, rho_ddot
    )
    if twist_frame == "body":
        adjoints = _adjoints_from_transforms(invert_transforms(A2Bs_smooth))
        twists = np.einsum("nij,nj->ni", adjoints, twists)
        twist_derivatives = np.einsum("nij,nj->ni", adjoints, twist_derivatives)
    return A2Bs_smooth, twists, twist_derivatives


def _compact_axis_angles_from_quaternions(Q: np.ndarray) -> np.ndarray:
    """Logarithmic map from quaternions to compact axis-angle.

    Parameters
    ----------
    Q : array, shape (..., 4)
        Unit quaternions (w, x, y, z).

    Returns
    -------
    A : array, shape (..., 3)
        Compact axis-angle representations with angles in [0, pi].
    """
    axis_angles = axis_angles_from_quaternions(Q)
    return axis_angles[..., :3] * axis_angles[..., 3, np.newaxis]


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


def _Q_SE3(Stheta: np.ndarray) -> np.ndarray:
    """Q blocks of the left Jacobians of SE(3) (Barfoot and Furgale).

    Vectorized version of pytransform3d.transformations._jacobians._Q.

    Parameters
    ----------
    Stheta : array, shape (n, 6)
        Exponential coordinates (omega, v).

    Returns
    -------
    Q : array, shape (n, 3, 3)
        Q blocks.
    """
    phi = Stheta[:, :3]
    ph = np.linalg.norm(phi, axis=-1)
    small = ph < _SE3_SERIES_CUTOFF

    # Taylor series, see pytransform3d.transformations._jacobians._Q
    s2 = np.where(small, ph, 0.0) ** 2
    m2_series = 1.0 / 6.0 - s2 * (
        1.0 / 120.0
        - s2
        * (
            1.0 / 5040.0
            - s2
            * (1.0 / 362880.0 - s2 * (1.0 / 39916800.0 - s2 / 6227020800.0))
        )
    )
    m3_series = -1.0 / 24.0 + s2 * (
        1.0 / 720.0
        - s2
        * (
            1.0 / 40320.0
            - s2
            * (1.0 / 3628800.0 - s2 * (1.0 / 479001600.0 - s2 / 87178291200.0))
        )
    )
    m4_series = -1.0 / 120.0 + s2 * (
        1.0 / 2520.0
        - s2
        * (
            1.0 / 120960.0
            - s2
            * (
                1.0 / 9979200.0
                - s2 * (1.0 / 1245404160.0 - s2 / 217945728000.0)
            )
        )
    )

    # closed form, avoid division by zero for small angles
    a = np.where(small, 1.0, ph)
    a2 = a * a
    a3 = a2 * a
    a4 = a3 * a
    a5 = a4 * a
    sa = np.sin(a)
    m2 = (a - sa) / a3
    m3 = (1.0 - 0.5 * a2 - np.cos(a)) / a4
    m4 = 0.5 * (m3 - 3.0 * (a - sa - a3 / 6.0) / a5)

    m2 = np.where(small, m2_series, m2)[:, np.newaxis, np.newaxis]
    m3 = np.where(small, m3_series, m3)[:, np.newaxis, np.newaxis]
    m4 = np.where(small, m4_series, m4)[:, np.newaxis, np.newaxis]

    px = cross_product_matrices(phi)
    rx = cross_product_matrices(Stheta[:, 3:])
    pxrx = px @ rx
    rxpx = rx @ px
    pxrxpx = pxrx @ px
    pxpx = px @ px
    return (
        0.5 * rx
        + m2 * (pxrx + rxpx + pxrxpx)
        - m3 * (px @ pxrx + rx @ pxpx - 3.0 * pxrxpx)
        - m4 * (pxrx @ pxpx + px @ pxrxpx)
    )


def _left_jacobians_SE3(Stheta: np.ndarray) -> np.ndarray:
    """Left Jacobians of SE(3).

    Parameters
    ----------
    Stheta : array, shape (n, 6)
        Exponential coordinates (omega, v).

    Returns
    -------
    J : array, shape (n, 6, 6)
        Left Jacobians.
    """
    J_SO3 = _left_jacobians_SO3(Stheta[:, :3])
    J = np.zeros((len(Stheta), 6, 6))
    J[:, :3, :3] = J_SO3
    J[:, 3:, 3:] = J_SO3
    J[:, 3:, :3] = _Q_SE3(Stheta)
    return J


def _adjoint_algebra(Stheta: np.ndarray) -> np.ndarray:
    """Adjoint representations ad of elements of se(3).

    Parameters
    ----------
    Stheta : array, shape (n, 6)
        Elements of se(3) in the order (omega, v).

    Returns
    -------
    ad : array, shape (n, 6, 6)
        Matrices [[omega^, 0], [v^, omega^]] so that ad_x y is the Lie
        bracket [x, y].
    """
    omega_hat = cross_product_matrices(Stheta[:, :3])
    ad = np.zeros((len(Stheta), 6, 6))
    ad[:, :3, :3] = omega_hat
    ad[:, 3:, 3:] = omega_hat
    ad[:, 3:, :3] = cross_product_matrices(Stheta[:, 3:])
    return ad


def _left_jacobians_SE3_directional_derivatives(
    Stheta: np.ndarray, Z: np.ndarray
) -> np.ndarray:
    r"""Directional derivatives of the left Jacobian of SE(3).

    Computes :math:`\lim_{\epsilon \rightarrow 0}
    (\boldsymbol{\mathcal{J}}(\boldsymbol{a} + \epsilon \boldsymbol{z})
    - \boldsymbol{\mathcal{J}}(\boldsymbol{a})) / \epsilon`.

    The left Jacobian is :math:`\boldsymbol{\mathcal{J}}(\boldsymbol{a}) =
    \phi_1(ad_{\boldsymbol{a}})` with :math:`\phi_1(\boldsymbol{M}) =
    \sum_{k=0}^{\infty} \boldsymbol{M}^k / (k + 1)!` and :math:`ad` is linear,
    hence, the directional derivative is the Fréchet derivative
    :math:`L_{\phi_1}(ad_{\boldsymbol{a}}, ad_{\boldsymbol{z}})`. We use
    two block-matrix identities: the Fréchet derivative of a matrix function
    f is the upper right block of :math:`f([[\boldsymbol{A}, \boldsymbol{E}],
    [\boldsymbol{0}, \boldsymbol{A}]])` and :math:`\phi_1(\boldsymbol{B})` is
    the upper right block of :math:`\exp([[\boldsymbol{B}, \boldsymbol{I}],
    [\boldsymbol{0}, \boldsymbol{0}]])`. Combining both, the directional
    derivative is the upper right 6x6 block of the matrix exponential of

    .. math::

        \left(\begin{array}{ccc}
        ad_{\boldsymbol{a}} & ad_{\boldsymbol{z}} & \boldsymbol{0}\\
        \boldsymbol{0} & ad_{\boldsymbol{a}} & \boldsymbol{I}\\
        \boldsymbol{0} & \boldsymbol{0} & \boldsymbol{0}
        \end{array}\right)

    (a block that only connects to the first block row has been removed).

    Parameters
    ----------
    Stheta : array, shape (n, 6)
        Exponential coordinates at which we evaluate the derivatives.

    Z : array, shape (n, 6)
        Directions.

    Returns
    -------
    dJ : array, shape (n, 6, 6)
        Directional derivatives of the left Jacobians.
    """
    n = len(Stheta)
    ad_a = _adjoint_algebra(Stheta)
    M = np.zeros((n, 18, 18))
    M[:, :6, :6] = ad_a
    M[:, 6:12, 6:12] = ad_a
    M[:, :6, 6:12] = _adjoint_algebra(Z)
    M[:, 6:12, 12:] = np.eye(6)
    return expm(M)[:, :6, 12:]


def _adjoints_from_transforms(A2Bs: np.ndarray) -> np.ndarray:
    """Adjoint representations of transformation matrices.

    Parameters
    ----------
    A2Bs : array, shape (n, 4, 4)
        Transformation matrices.

    Returns
    -------
    adjoints : array, shape (n, 6, 6)
        Adjoint representations [[R, 0], [p^ R, R]].
    """
    R = A2Bs[:, :3, :3]
    adjoints = np.zeros((len(A2Bs), 6, 6))
    adjoints[:, :3, :3] = R
    adjoints[:, 3:, 3:] = R
    adjoints[:, 3:, :3] = cross_product_matrices(A2Bs[:, :3, 3]) @ R
    return adjoints
