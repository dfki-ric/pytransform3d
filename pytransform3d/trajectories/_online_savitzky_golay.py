"""Online causal Savitzky-Golay filters for R^n, SO(3), and SE(3)."""

from __future__ import annotations

from collections import deque

import numpy as np
import numpy.typing as npt

from ..rotations import check_quaternion
from ..transformations import check_transform
from ._savitzky_golay import (
    _check_twist_frame,
    _check_window,
    _compact_axis_angles_from_quaternions,
    _polynomial_fit_map,
    _pose_estimates,
    _rotation_estimates,
)
from ._transforms import (
    exponential_coordinates_from_transforms,
    invert_transforms,
)
from ..batch_rotations import batch_concatenate_quaternions


class _OnlineSavitzkyGolayBase:
    """Shared ring buffer and polynomial fit of online Savitzky-Golay filters.

    Parameters
    ----------
    window_length : int
        Maximum number of buffered samples.

    polyorder : int
        Order of the polynomial.

    dt : float, optional (default: None)
        Time interval that is assumed between samples when no timestamp is
        given.
    """

    def __init__(
        self, window_length: int, polyorder: int, dt: float | None = None
    ):
        _check_window(window_length, polyorder)
        if dt is not None and not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.window_length = window_length
        self.polyorder = polyorder
        self.dt = dt
        self.reset()

    def reset(self) -> None:
        """Clear the buffer, e.g., after a loss of tracking.

        The next sample will be treated like the first sample.
        """
        self._samples: deque = deque(maxlen=self.window_length)
        self._times: deque = deque(maxlen=self.window_length)

    def _push(self, x: np.ndarray, t: float | None) -> np.ndarray:
        """Add sample to the buffer and compute the fit map.

        Parameters
        ----------
        x : array
            New sample.

        t : float or None
            Timestamp of the new sample.

        Returns
        -------
        coefficient_map : array, shape (order + 1, n_buffered)
            Linear map from buffered tangent vectors to polynomial
            coefficients that are expanded at the newest sample.
        """
        if t is None:
            if self.dt is None:
                raise ValueError(
                    "A timestamp t is required if the filter has been "
                    "created without dt"
                )
            t = self._times[-1] + self.dt if self._times else 0.0
        else:
            t = float(t)
            if self._times and not t > self._times[-1]:
                raise ValueError(
                    "Timestamps must be strictly increasing, got "
                    f"t={t} after t={self._times[-1]}"
                )
        self._samples.append(x)
        self._times.append(t)
        taus = np.asarray(self._times) - t
        order = min(self.polyorder, len(taus) - 1)
        return _polynomial_fit_map(taus, order)

    @staticmethod
    def _derivatives(
        coefficient_map: np.ndarray, values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Value and first two derivatives of the fitted polynomial at tau=0.

        Parameters
        ----------
        coefficient_map : array, shape (order + 1, n_buffered)
            Linear map from values to polynomial coefficients.

        values : array, shape (n_buffered, d)
            Tangent vectors of the buffered samples.

        Returns
        -------
        derivatives : array, shape (3, 1, d)
            Polynomial coefficients rho_0, rho_1, rho_2 (zero if the order is
            too low), each with a leading batch dimension of 1.
        """
        coefs = coefficient_map @ values
        derivatives = np.zeros((3, 1, values.shape[1]))
        n = min(3, len(coefs))
        derivatives[:n, 0] = coefs[:n]
        return derivatives[0], derivatives[1], derivatives[2]


class SavitzkyGolayPositionFilter(_OnlineSavitzkyGolayBase):
    """Online causal Savitzky-Golay filter for positions or vectors.

    Each call adds a new sample with its timestamp to a buffer of the
    window_length most recent samples, fits a polynomial of order polyorder
    to the buffered samples by linear least squares with their actual time
    offsets to the newest sample, and evaluates the polynomial and its first
    two derivatives at the newest sample [1]_. Hence, there is no group delay
    (in contrast to a centered Savitzky-Golay filter), the sampling rate may
    vary, and we obtain velocities and accelerations, e.g., for feedback
    control. However, estimates at the end of a window are noisier than
    estimates at its center.

    While fewer than window_length samples are buffered (after
    construction or :meth:`reset`), all buffered samples are used and the
    polynomial order is reduced to min(polyorder, n_buffered - 1). Hence, the
    first output is the first sample with zero derivatives, the second output
    uses a finite difference for the velocity, and accelerations are zero
    until at least three samples are buffered.

    For a constant sampling interval and after the first window_length - 1
    samples, the results are the same as those of
    :func:`savitzky_golay_positions` with mode 'causal'.

    Parameters
    ----------
    window_length : int
        Number of most recent samples that are used for the fit. Must be
        greater than polyorder.

    polyorder : int
        Order of the polynomial. Must be nonnegative.

    dt : float, optional (default: None)
        Time interval between samples that is assumed if no timestamp is
        passed to :meth:`__call__`.

    Raises
    ------
    ValueError
        If the parameters are invalid.

    See Also
    --------
    savitzky_golay_positions :
        Offline Savitzky-Golay filter for positions.

    OneEuroPositionFilter :
        Adaptive low-pass filter for human-in-the-loop input.

    References
    ----------
    .. [1] Savitzky, A., Golay, M. J. E. (1964). Smoothing and Differentiation
       of Data by Simplified Least Squares Procedures. Analytical Chemistry,
       36(8), pp. 1627-1639, doi: 10.1021/ac60214a047.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.trajectories import SavitzkyGolayPositionFilter
    >>> sg = SavitzkyGolayPositionFilter(window_length=5, polyorder=2)
    >>> for t in [0.0, 0.1, 0.25, 0.3, 0.42, 0.5]:
    ...     x, v, a = sg([t, t**2, 0.0], t)
    >>> bool(np.allclose(v, [1.0, 1.0, 0.0]))
    True
    >>> bool(np.allclose(a, [0.0, 2.0, 0.0]))
    True
    """

    def __init__(
        self, window_length: int, polyorder: int, dt: float | None = None
    ):
        super().__init__(window_length, polyorder, dt)

    def reset(self) -> None:
        """Clear the buffer, e.g., after a loss of tracking.

        The next sample will be treated like the first sample.
        """
        super().reset()
        self._n_dims: int | None = None

    def __call__(
        self, x: npt.ArrayLike, t: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Add sample and estimate value and derivatives at its time.

        Parameters
        ----------
        x : array-like, shape (n_dims,)
            New sample, e.g., a position (x, y, z).

        t : float, optional (default: None)
            Timestamp of the sample. Timestamps must be strictly increasing.
            If not given, the previous timestamp plus dt is used.

        Returns
        -------
        x_smooth : array, shape (n_dims,)
            Smoothed sample.

        velocity : array, shape (n_dims,)
            Estimated first time derivative.

        acceleration : array, shape (n_dims,)
            Estimated second time derivative.

        Raises
        ------
        ValueError
            If the shape of the sample or the timestamp is invalid.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or (self._n_dims is not None and len(x) != self._n_dims):
            raise ValueError(
                "Expected a vector with shape "
                f"({'n_dims' if self._n_dims is None else self._n_dims},), "
                f"got array-like object with shape {x.shape}"
            )
        coefficient_map = self._push(x, t)
        self._n_dims = len(x)
        values = np.asarray(self._samples) - x
        rho, rho_dot, rho_ddot = self._derivatives(coefficient_map, values)
        return x + rho[0], rho_dot[0], rho_ddot[0]


class SavitzkyGolayQuaternionFilter(_OnlineSavitzkyGolayBase):
    r"""Online causal geometric Savitzky-Golay filter on SO(3).

    Each call adds a new orientation with its timestamp to a buffer of the
    window_length most recent samples, fits a polynomial
    :math:`\boldsymbol{\rho}(\tau)` in so(3) to the rotational differences
    :math:`\log(\boldsymbol{R}_i \boldsymbol{R}_n^T)` with their actual
    time offsets :math:`\tau_i = t_i - t_n` to the newest sample
    :math:`n` by linear least squares, and evaluates the model
    :math:`\exp(\boldsymbol{\rho}(\tau)) \boldsymbol{R}_n` and its
    derivatives at :math:`\tau = 0` (see :func:`savitzky_golay_quaternions`
    for the equations) [1]_, [2]_. Hence, there is no group delay, the
    sampling rate may vary, and we obtain angular velocities and
    accelerations, e.g., for feedback control. However, estimates at the end
    of a window are noisier than estimates at its center.

    While fewer than window_length samples are buffered (after
    construction or :meth:`reset`), all buffered samples are used and the
    polynomial order is reduced to min(polyorder, n_buffered - 1). Hence, the
    first output is the first sample with zero derivatives, the second output
    uses a finite difference for the velocity, and accelerations are zero
    until at least three samples are buffered.

    For a constant sampling interval and after the first window_length - 1
    samples, the results are the same as those of
    :func:`savitzky_golay_quaternions` with mode 'causal'.

    Parameters
    ----------
    window_length : int
        Number of most recent samples that are used for the fit. Must be
        greater than polyorder.

    polyorder : int
        Order of the polynomial. Must be nonnegative.

    dt : float, optional (default: None)
        Time interval between samples that is assumed if no timestamp is
        passed to :meth:`__call__`.

    Raises
    ------
    ValueError
        If the parameters are invalid.

    See Also
    --------
    savitzky_golay_quaternions :
        Offline geometric Savitzky-Golay filter for quaternions.

    OneEuroQuaternionFilter :
        Adaptive low-pass filter for human-in-the-loop input.

    Notes
    -----
    The signs of input quaternions do not matter. Each output quaternion is
    in the same hemisphere as the corresponding input quaternion. The
    rotation between any buffered sample and the newest sample must be less
    than pi.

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

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.rotations import quaternion_from_compact_axis_angle
    >>> from pytransform3d.trajectories import SavitzkyGolayQuaternionFilter
    >>> sg = SavitzkyGolayQuaternionFilter(window_length=5, polyorder=2)
    >>> for t in [0.0, 0.1, 0.25, 0.3, 0.42, 0.5]:
    ...     q = quaternion_from_compact_axis_angle([0.0, 0.0, 0.5 * t])
    ...     q_smooth, omega, omega_dot = sg(q, t)
    >>> bool(np.allclose(omega, [0.0, 0.0, 0.5]))
    True
    """

    def __init__(
        self, window_length: int, polyorder: int, dt: float | None = None
    ):
        super().__init__(window_length, polyorder, dt)

    def __call__(
        self, q: npt.ArrayLike, t: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""Add orientation and estimate orientation and derivatives.

        Parameters
        ----------
        q : array-like, shape (4,)
            New unit quaternion (w, x, y, z).

        t : float, optional (default: None)
            Timestamp of the sample. Timestamps must be strictly increasing.
            If not given, the previous timestamp plus dt is used.

        Returns
        -------
        q_smooth : array, shape (4,)
            Smoothed unit quaternion.

        omega : array, shape (3,)
            Estimated angular velocity in the global frame
            (:math:`\dot{\boldsymbol{R}} = [\boldsymbol{\omega}]
            \boldsymbol{R}`).

        omega_dot : array, shape (3,)
            Estimated angular acceleration in the global frame.

        Raises
        ------
        ValueError
            If the quaternion or the timestamp is invalid.
        """
        q = check_quaternion(q, unit=True)
        coefficient_map = self._push(q, t)
        Q = np.asarray(self._samples)
        Q_rel = batch_concatenate_quaternions(
            Q, np.broadcast_to(q * np.array([1.0, -1.0, -1.0, -1.0]), Q.shape)
        )
        values = _compact_axis_angles_from_quaternions(Q_rel)
        rho, rho_dot, rho_ddot = self._derivatives(coefficient_map, values)
        Q_smooth, omegas, omega_dots = _rotation_estimates(
            rho, rho_dot, rho_ddot, q[np.newaxis], q[np.newaxis]
        )
        return Q_smooth[0], omegas[0], omega_dots[0]


class SavitzkyGolayTransformFilter(_OnlineSavitzkyGolayBase):
    r"""Online causal geometric Savitzky-Golay filter on SE(3).

    Each call adds a new pose with its timestamp to a buffer of the
    window_length most recent samples, fits a polynomial
    :math:`\boldsymbol{\rho}(\tau)` in se(3) to the differences
    :math:`\log(\boldsymbol{T}_i \boldsymbol{T}_n^{-1})` with their
    actual time offsets :math:`\tau_i = t_i - t_n` to the newest sample
    :math:`n` by linear least squares, and evaluates the model
    :math:`\exp(\boldsymbol{\rho}(\tau)) \boldsymbol{T}_n` and its
    derivatives at :math:`\tau = 0` (see :func:`savitzky_golay_transforms`
    for the equations and twist conventions) [1]_, [2]_. Hence, there is no
    group delay, the sampling rate may vary, and we obtain twists and their
    derivatives, e.g., for feedback control. However, estimates at the end of
    a window are noisier than estimates at its center.

    While fewer than window_length samples are buffered (after
    construction or :meth:`reset`), all buffered samples are used and the
    polynomial order is reduced to min(polyorder, n_buffered - 1). Hence, the
    first output is the first sample with zero derivatives, the second output
    uses a finite difference for the velocity, and accelerations are zero
    until at least three samples are buffered.

    For a constant sampling interval and after the first window_length - 1
    samples, the results are the same as those of
    :func:`savitzky_golay_transforms` with mode 'causal'.

    Parameters
    ----------
    window_length : int
        Number of most recent samples that are used for the fit. Must be
        greater than polyorder.

    polyorder : int
        Order of the polynomial. Must be nonnegative.

    dt : float, optional (default: None)
        Time interval between samples that is assumed if no timestamp is
        passed to :meth:`__call__`.

    twist_frame : str, optional (default: 'spatial')
        Frame in which twists and their derivatives are expressed: 'spatial'
        (:math:`\dot{\boldsymbol{T}} \boldsymbol{T}^{-1}`) or 'body'
        (:math:`\boldsymbol{T}^{-1} \dot{\boldsymbol{T}}`).

    Raises
    ------
    ValueError
        If the parameters are invalid.

    See Also
    --------
    savitzky_golay_transforms :
        Offline geometric Savitzky-Golay filter on SE(3).

    OneEuroTransformFilter :
        Adaptive low-pass filter for human-in-the-loop input.

    Notes
    -----
    The rotation between any buffered sample and the newest sample must be
    less than pi.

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

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.transformations import (
    ...     transform_from_exponential_coordinates)
    >>> from pytransform3d.trajectories import SavitzkyGolayTransformFilter
    >>> sg = SavitzkyGolayTransformFilter(window_length=5, polyorder=2)
    >>> twist = np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0])
    >>> for t in [0.0, 0.1, 0.25, 0.3, 0.42, 0.5]:
    ...     A2B = transform_from_exponential_coordinates(t * twist)
    ...     A2B_smooth, V, V_dot = sg(A2B, t)
    >>> bool(np.allclose(V, [0.0, 0.0, 0.5, 1.0, 0.0, 0.0]))
    True
    """

    def __init__(
        self,
        window_length: int,
        polyorder: int,
        dt: float | None = None,
        twist_frame: str = "spatial",
    ):
        _check_twist_frame(twist_frame)
        self.twist_frame = twist_frame
        super().__init__(window_length, polyorder, dt)

    def __call__(
        self, A2B: npt.ArrayLike, t: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Add pose and estimate pose, twist, and twist derivative.

        Parameters
        ----------
        A2B : array-like, shape (4, 4)
            New pose as homogeneous transformation matrix.

        t : float, optional (default: None)
            Timestamp of the sample. Timestamps must be strictly increasing.
            If not given, the previous timestamp plus dt is used.

        Returns
        -------
        A2B_smooth : array, shape (4, 4)
            Smoothed pose.

        twist : array, shape (6,)
            Estimated twist (omega, v) in the frame given by twist_frame.

        twist_derivative : array, shape (6,)
            Estimated time derivative of the twist in the same frame.

        Raises
        ------
        ValueError
            If the transformation or the timestamp is invalid.
        """
        A2B = check_transform(A2B)
        coefficient_map = self._push(A2B, t)
        T_inv = invert_transforms(A2B)
        values = exponential_coordinates_from_transforms(
            np.asarray(self._samples) @ T_inv
        )
        rho, rho_dot, rho_ddot = self._derivatives(coefficient_map, values)
        A2Bs_smooth, twists, twist_derivatives = _pose_estimates(
            rho, rho_dot, rho_ddot, A2B[np.newaxis], self.twist_frame
        )
        return A2Bs_smooth[0], twists[0], twist_derivatives[0]
