"""1€ filters for R^n, SO(3), and SE(3)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from ..rotations import (
    check_quaternion,
    compact_axis_angle_from_quaternion,
    concatenate_quaternions,
    norm_matrix,
    q_conj,
    quaternion_from_compact_axis_angle,
)
from ..transformations import (
    check_transform,
    exponential_coordinates_from_transform,
    invert_transform,
    transform_from_exponential_coordinates,
)


def _smoothing_factor(rate: float, cutoff: float | np.ndarray) -> float:
    """Smoothing factor of an exponential low-pass filter.

    Parameters
    ----------
    rate : float
        Sampling rate in Hz.

    cutoff : float or array
        Cutoff frequency in Hz.

    Returns
    -------
    alpha : float or array
        Smoothing factor in (0, 1].
    """
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau * rate)


class _OneEuroBase:
    """Parameters, timing, and state handling shared by all 1€ filters.

    Parameters
    ----------
    min_cutoff : float
        Minimum cutoff frequency in Hz.

    beta : float
        Speed coefficient.

    d_cutoff : float
        Cutoff frequency for the velocity in Hz.

    freq : float or None
        Sampling rate in Hz that is assumed without timestamps.
    """

    def __init__(
        self,
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
        freq: float | None,
    ):
        if not min_cutoff > 0.0:
            raise ValueError(f"min_cutoff must be positive, got {min_cutoff}")
        if not beta >= 0.0:
            raise ValueError(f"beta must be nonnegative, got {beta}")
        if not d_cutoff > 0.0:
            raise ValueError(f"d_cutoff must be positive, got {d_cutoff}")
        if freq is not None and not freq > 0.0:
            raise ValueError(f"freq must be positive, got {freq}")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.freq = freq
        self.reset()

    def reset(self) -> None:
        """Reset the filter, e.g., after a loss of tracking.

        The next sample will be passed through unfiltered.
        """
        self._x_hat = None
        self._velocity_hat = None
        self._t_prev = None

    def _rate(self, t: float | None) -> float | None:
        """Determine the sampling rate and store the timestamp.

        Parameters
        ----------
        t : float or None
            Timestamp of the new sample in seconds.

        Returns
        -------
        rate : float or None
            Sampling rate in Hz. None for the first sample.

        Raises
        ------
        ValueError
            If the sampling rate cannot be determined.
        """
        if t is None:
            if self.freq is None:
                raise ValueError(
                    "A timestamp t is required if the filter has been "
                    "created without freq"
                )
            rate = self.freq
        elif self._t_prev is None:
            # Only None for the first sample. Otherwise the previous sample
            # had no timestamp, which requires freq.
            rate = self.freq
            t = float(t)
        else:
            t = float(t)
            dt = t - self._t_prev
            if not dt > 0.0:
                raise ValueError(
                    "Timestamps must be strictly increasing, got "
                    f"t={t} after t={self._t_prev}"
                )
            rate = 1.0 / dt
        self._t_prev = t
        return rate


class OneEuroPositionFilter(_OneEuroBase):
    r"""1€ filter for positions or vectors.

    The 1€ filter [1]_ is an adaptive first-order low-pass filter for noisy
    signals from interactive systems. Its cutoff frequency increases with the
    speed of the signal: at low speeds, a low cutoff frequency reduces jitter;
    at high speeds, a high cutoff frequency reduces lag. For each sample
    :math:`\boldsymbol{x}` with sampling rate :math:`r`,

    .. math::

        \dot{\boldsymbol{x}} &= (\boldsymbol{x} - \hat{\boldsymbol{x}}_{prev})
        \cdot r\\
        \hat{\dot{\boldsymbol{x}}} &= \hat{\dot{\boldsymbol{x}}}_{prev}
        + \alpha(r, f_d) (\dot{\boldsymbol{x}}
        - \hat{\dot{\boldsymbol{x}}}_{prev})\\
        f_c &= f_{c,min} + \beta \| \hat{\dot{\boldsymbol{x}}} \|\\
        \hat{\boldsymbol{x}} &= \hat{\boldsymbol{x}}_{prev}
        + \alpha(r, f_c) (\boldsymbol{x} - \hat{\boldsymbol{x}}_{prev}),

    with :math:`\alpha(r, f) = 1 / (1 + \tau r)` and
    :math:`\tau = 1 / (2 \pi f)`. The first sample is passed through.

    The reference implementation filters each component of a vector with an
    independent scalar filter, so that the cutoff frequency of each component
    depends only on its own speed (per_axis=True). By default
    (per_axis=False), we use one cutoff frequency for all components that
    depends on the norm of the filtered velocity vector, which makes the
    filter invariant to rotations of the coordinate frame.

    Use this filter for human-in-the-loop interactive input (e.g., hand or
    head tracking in teleoperation or virtual reality). It is not a
    predictor, it does not compensate latency, and the internal velocity
    estimate only adapts the cutoff frequency and is not meant to be used as
    a derivative, e.g., for control. See
    :class:`SavitzkyGolayPositionFilter` for that.

    Parameters
    ----------
    min_cutoff : float, optional (default: 1)
        Minimum cutoff frequency in Hz. Decrease it to reduce jitter at rest.

    beta : float, optional (default: 0)
        Speed coefficient in Hz per (unit of x / s), e.g., Hz s / m for
        positions in meters. Increase it to reduce lag during fast motions.
        With beta=0 this is an exponential smoothing filter with constant
        cutoff frequency min_cutoff.

    d_cutoff : float, optional (default: 1)
        Cutoff frequency in Hz of the low-pass filter for the velocity.

    freq : float, optional (default: None)
        Sampling rate in Hz that is used if no timestamps are given.

    per_axis : bool, optional (default: False)
        Filter each component independently with its own cutoff frequency
        like the reference implementation.

    Raises
    ------
    ValueError
        If the parameters are invalid.

    See Also
    --------
    OneEuroQuaternionFilter : 1€ filter for orientations.

    OneEuroTransformFilter : 1€ filter for poses.

    SavitzkyGolayPositionFilter :
        Online causal Savitzky-Golay filter with derivative estimates.

    Notes
    -----
    Tuning procedure suggested by Casiez et al.: set beta to 0 and adjust
    min_cutoff while the input is at rest until jitter is acceptable, then
    increase beta while moving quickly until lag is acceptable.

    References
    ----------
    .. [1] Casiez, G., Roussel, N., Vogel, D. (2012). 1€ filter: a simple
       speed-based low-pass filter for noisy input in interactive systems. In
       Proceedings of the SIGCHI Conference on Human Factors in Computing
       Systems (CHI), pp. 2527-2530, doi: 10.1145/2207676.2208639.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.trajectories import OneEuroPositionFilter
    >>> one_euro = OneEuroPositionFilter(min_cutoff=1.0, beta=0.5)
    >>> one_euro([0.0, 0.0, 0.0], t=0.0)
    array([0., 0., 0.])
    >>> np.round(one_euro([1.0, 0.0, 0.0], t=0.01), 4)
    array([0.1991, 0.    , 0.    ])
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
        freq: float | None = None,
        per_axis: bool = False,
    ):
        self.per_axis = per_axis
        super().__init__(min_cutoff, beta, d_cutoff, freq)

    def __call__(self, x: npt.ArrayLike, t: float | None = None) -> np.ndarray:
        """Filter sample.

        Parameters
        ----------
        x : array-like, shape (n_dims,)
            New sample, e.g., position (x, y, z).

        t : float, optional (default: None)
            Timestamp in seconds. Timestamps must be strictly increasing. If
            not given, the sampling rate freq is used.

        Returns
        -------
        x_hat : array, shape (n_dims,)
            Filtered sample.

        Raises
        ------
        ValueError
            If the shape of the sample or the timestamp is invalid.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or (
            self._x_hat is not None and x.shape != self._x_hat.shape
        ):
            expected = (
                "(n_dims,)" if self._x_hat is None else str(self._x_hat.shape)
            )
            raise ValueError(
                f"Expected a vector with shape {expected}, got array-like "
                f"object with shape {x.shape}"
            )
        rate = self._rate(t)
        if self._x_hat is None:
            self._x_hat = x.copy()
            self._velocity_hat = np.zeros_like(x)
            return self._x_hat.copy()

        velocity = (x - self._x_hat) * rate
        self._velocity_hat += _smoothing_factor(rate, self.d_cutoff) * (
            velocity - self._velocity_hat
        )
        if self.per_axis:
            speed = np.abs(self._velocity_hat)
        else:
            speed = np.linalg.norm(self._velocity_hat)
        alpha = _smoothing_factor(rate, self.min_cutoff + self.beta * speed)
        self._x_hat += alpha * (x - self._x_hat)
        return self._x_hat.copy()


class OneEuroQuaternionFilter(_OneEuroBase):
    r"""1€ filter for orientations represented by quaternions.

    This is a geometric generalization of the 1€ filter [1]_ to SO(3). For
    each sample :math:`\boldsymbol{q}` with sampling rate :math:`r`, we
    compute the body angular velocity
    :math:`\boldsymbol{\omega} = \log(\hat{\boldsymbol{q}}_{prev}^{-1}
    \boldsymbol{q}) \cdot r` (compact axis-angle) with respect to the previous
    filtered orientation, low-pass filter it with cutoff frequency
    :math:`f_d`, set the cutoff frequency to
    :math:`f_c = f_{c,min} + \beta \|\hat{\boldsymbol{\omega}}\|`, and update

    .. math::

        \hat{\boldsymbol{q}} = \text{slerp}(\hat{\boldsymbol{q}}_{prev},
        \boldsymbol{q}, \alpha(r, f_c)),

    along the shortest path with :math:`\alpha(r, f) = 1 / (1 + \tau r)` and
    :math:`\tau = 1 / (2 \pi f)`. The first sample is passed through. The
    norm of the angular velocity does not depend on whether we use the body
    or the global frame. For rotations about a fixed axis, the rotation angle
    is filtered exactly like a scalar with the original 1€ filter.

    With beta=0, this is the popular quaternion low-pass filter
    ``q_hat = quaternion_slerp(q_hat, q, alpha, shortest_path=True)``, but
    alpha is computed from the actual time between samples, so the filter
    behaves consistently at varying sampling rates.

    Use this filter for human-in-the-loop interactive input (e.g., hand or
    head tracking in teleoperation or virtual reality). It is not a
    predictor, it does not compensate latency, and the internal velocity
    estimate only adapts the cutoff frequency and is not meant to be used as
    a derivative.
    See :class:`SavitzkyGolayQuaternionFilter` for that.

    Parameters
    ----------
    min_cutoff : float, optional (default: 1)
        Minimum cutoff frequency in Hz. Decrease it to reduce jitter at rest.

    beta : float, optional (default: 0)
        Speed coefficient in Hz per (rad / s), i.e., s Hz / rad. Increase it
        to reduce lag during fast rotations.

    d_cutoff : float, optional (default: 1)
        Cutoff frequency in Hz of the low-pass filter for the angular
        velocity.

    freq : float, optional (default: None)
        Sampling rate in Hz that is used if no timestamps are given.

    Raises
    ------
    ValueError
        If the parameters are invalid.

    See Also
    --------
    OneEuroPositionFilter : 1€ filter for positions.

    OneEuroTransformFilter : 1€ filter for poses.

    SavitzkyGolayQuaternionFilter :
        Online causal Savitzky-Golay filter with derivative estimates.

    pytransform3d.rotations.quaternion_slerp : Spherical linear interpolation.

    Notes
    -----
    Casiez et al. only mention that rotation axis and angle can be filtered
    separately. The generalization to SO(3) implemented here has not been
    evaluated in their paper.

    The output is continuous: each filtered quaternion is in the same
    hemisphere as the previous filtered quaternion, independent of the signs
    of the input quaternions.

    Tuning procedure suggested by Casiez et al.: set beta to 0 and adjust
    min_cutoff while the input is at rest until jitter is acceptable, then
    increase beta while rotating quickly until lag is acceptable.

    References
    ----------
    .. [1] Casiez, G., Roussel, N., Vogel, D. (2012). 1€ filter: a simple
       speed-based low-pass filter for noisy input in interactive systems. In
       Proceedings of the SIGCHI Conference on Human Factors in Computing
       Systems (CHI), pp. 2527-2530, doi: 10.1145/2207676.2208639.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.rotations import quaternion_from_compact_axis_angle
    >>> from pytransform3d.trajectories import OneEuroQuaternionFilter
    >>> one_euro = OneEuroQuaternionFilter(min_cutoff=1.0, beta=0.5)
    >>> q_hat = one_euro([1.0, 0.0, 0.0, 0.0], t=0.0)
    >>> q_hat = one_euro(
    ...     quaternion_from_compact_axis_angle([0.0, 0.0, 1.0]), t=0.01)
    >>> np.round(q_hat, 4)
    array([0.9951, 0.    , 0.    , 0.0994])
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
        freq: float | None = None,
    ):
        super().__init__(min_cutoff, beta, d_cutoff, freq)

    def __call__(self, q: npt.ArrayLike, t: float | None = None) -> np.ndarray:
        """Filter orientation.

        Parameters
        ----------
        q : array-like, shape (4,)
            New unit quaternion (w, x, y, z).

        t : float, optional (default: None)
            Timestamp in seconds. Timestamps must be strictly increasing. If
            not given, the sampling rate freq is used.

        Returns
        -------
        q_hat : array, shape (4,)
            Filtered unit quaternion.

        Raises
        ------
        ValueError
            If the quaternion or the timestamp is invalid.
        """
        q = check_quaternion(q, unit=True)
        rate = self._rate(t)
        if self._x_hat is None:
            self._x_hat = q
            self._velocity_hat = np.zeros(3)
            return self._x_hat.copy()

        # shortest path: angle in [0, pi]
        delta = compact_axis_angle_from_quaternion(
            concatenate_quaternions(q_conj(self._x_hat), q)
        )
        self._velocity_hat += _smoothing_factor(rate, self.d_cutoff) * (
            delta * rate - self._velocity_hat
        )
        alpha = _smoothing_factor(
            rate,
            self.min_cutoff + self.beta * np.linalg.norm(self._velocity_hat),
        )
        q_hat = concatenate_quaternions(
            self._x_hat, quaternion_from_compact_axis_angle(alpha * delta)
        )
        self._x_hat = q_hat / np.linalg.norm(q_hat)
        return self._x_hat.copy()


class OneEuroTransformFilter(_OneEuroBase):
    r"""1€ filter for poses represented by transformation matrices.

    This is a geometric generalization of the 1€ filter [1]_ to SE(3), in
    which rotation and translation are coupled. For each sample
    :math:`\boldsymbol{T}` with sampling rate :math:`r`, we compute the body
    twist :math:`\mathcal{V} = (\boldsymbol{\omega}, \boldsymbol{v}) =
    \log(\hat{\boldsymbol{T}}_{prev}^{-1} \boldsymbol{T}) \cdot r`
    (exponential coordinates) with respect to the previous filtered pose,
    low-pass filter it with cutoff frequency :math:`f_d`, set the cutoff
    frequency to

    .. math::

        f_c = f_{c,min} + \beta \|\hat{\boldsymbol{\omega}}\|
        + \beta_t \|\hat{\boldsymbol{v}}\|,

    and update the pose along the screw motion (ScLERP)

    .. math::

        \hat{\boldsymbol{T}} = \hat{\boldsymbol{T}}_{prev}
        \exp(\alpha(r, f_c) \log(\hat{\boldsymbol{T}}_{prev}^{-1}
        \boldsymbol{T})),

    with :math:`\alpha(r, f) = 1 / (1 + \tau r)` and
    :math:`\tau = 1 / (2 \pi f)`. The first sample is passed through. Since
    :math:`\boldsymbol{v}` is a body twist, its norm is approximately the
    speed of the origin of the moving frame. For pure translations, this is
    the vector version of the 1€ filter (see :class:`OneEuroPositionFilter`
    with per_axis=False).

    Use this filter for human-in-the-loop interactive input (e.g., hand or
    head tracking in teleoperation or virtual reality). It is not a
    predictor, it does not compensate latency, and the internal twist
    estimate only adapts the cutoff frequency and is not meant to be used as
    a derivative.
    See :class:`SavitzkyGolayTransformFilter` for that.

    Parameters
    ----------
    min_cutoff : float, optional (default: 1)
        Minimum cutoff frequency in Hz. Decrease it to reduce jitter at rest.

    beta : float, optional (default: 0)
        Speed coefficient for the angular speed in Hz per (rad / s), i.e.,
        s Hz / rad. Increase it to reduce lag during fast rotations.

    d_cutoff : float, optional (default: 1)
        Cutoff frequency in Hz of the low-pass filter for the twist.

    beta_translation : float, optional (default: 0)
        Speed coefficient for the linear speed in Hz per (unit of length / s),
        e.g., s Hz / m for translations in meters. Increase it to reduce lag
        during fast translations. It is separate from beta because angular and
        linear speeds have different units.

    freq : float, optional (default: None)
        Sampling rate in Hz that is used if no timestamps are given.

    Raises
    ------
    ValueError
        If the parameters are invalid.

    See Also
    --------
    OneEuroPositionFilter : 1€ filter for positions.

    OneEuroQuaternionFilter : 1€ filter for orientations.

    SavitzkyGolayTransformFilter :
        Online causal Savitzky-Golay filter with derivative estimates.

    pytransform3d.transformations.transform_sclerp :
        Screw linear interpolation.

    Notes
    -----
    Casiez et al. only mention that rotation axis and angle can be filtered
    separately. The generalization to SE(3) implemented here has not been
    evaluated in their paper.

    Since the update is a screw motion, the smoothed position of the frame
    depends on the rotation, i.e., the filter is not equivalent to separate
    filters for position and orientation.

    Tuning procedure suggested by Casiez et al.: set beta and
    beta_translation to 0 and adjust min_cutoff while the input is at rest
    until jitter is acceptable, then increase beta and beta_translation while
    rotating and moving quickly until lag is acceptable.

    References
    ----------
    .. [1] Casiez, G., Roussel, N., Vogel, D. (2012). 1€ filter: a simple
       speed-based low-pass filter for noisy input in interactive systems. In
       Proceedings of the SIGCHI Conference on Human Factors in Computing
       Systems (CHI), pp. 2527-2530, doi: 10.1145/2207676.2208639.

    Examples
    --------
    >>> import numpy as np
    >>> from pytransform3d.trajectories import OneEuroTransformFilter
    >>> one_euro = OneEuroTransformFilter(
    ...     min_cutoff=1.0, beta=0.5, beta_translation=0.5)
    >>> A2B_hat = one_euro(np.eye(4), t=0.0)
    >>> A2B = np.eye(4)
    >>> A2B[:3, 3] = (1.0, 0.0, 0.0)
    >>> np.round(one_euro(A2B, t=0.01)[:3, 3], 4)
    array([0.1991, 0.    , 0.    ])
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
        beta_translation: float = 0.0,
        freq: float | None = None,
    ):
        if not beta_translation >= 0.0:
            raise ValueError(
                f"beta_translation must be nonnegative, got {beta_translation}"
            )
        self.beta_translation = beta_translation
        super().__init__(min_cutoff, beta, d_cutoff, freq)

    def __call__(
        self, A2B: npt.ArrayLike, t: float | None = None
    ) -> np.ndarray:
        """Filter pose.

        Parameters
        ----------
        A2B : array-like, shape (4, 4)
            New pose as homogeneous transformation matrix.

        t : float, optional (default: None)
            Timestamp in seconds. Timestamps must be strictly increasing. If
            not given, the sampling rate freq is used.

        Returns
        -------
        A2B_hat : array, shape (4, 4)
            Filtered pose.

        Raises
        ------
        ValueError
            If the transformation or the timestamp is invalid.
        """
        A2B = check_transform(A2B)
        rate = self._rate(t)
        if self._x_hat is None:
            self._x_hat = A2B
            self._velocity_hat = np.zeros(6)
            return self._x_hat.copy()

        delta = exponential_coordinates_from_transform(
            invert_transform(self._x_hat, check=False).dot(A2B), check=False
        )
        self._velocity_hat += _smoothing_factor(rate, self.d_cutoff) * (
            delta * rate - self._velocity_hat
        )
        cutoff = (
            self.min_cutoff
            + self.beta * np.linalg.norm(self._velocity_hat[:3])
            + self.beta_translation * np.linalg.norm(self._velocity_hat[3:])
        )
        alpha = _smoothing_factor(rate, cutoff)
        A2B_hat = self._x_hat.dot(
            transform_from_exponential_coordinates(alpha * delta, check=False)
        )
        # avoid accumulation of numerical errors
        A2B_hat[:3, :3] = norm_matrix(A2B_hat[:3, :3])
        self._x_hat = A2B_hat
        return self._x_hat.copy()
