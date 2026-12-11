import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

import pytransform3d.rotations as pr
import pytransform3d.trajectories as ptr
import pytransform3d.transformations as pt


def _alpha(rate, cutoff):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    te = 1.0 / rate
    return 1.0 / (1.0 + tau / te)


class _LowPass:
    """Low-pass filter as in the pseudo code of Casiez et al. (2012)."""

    def __init__(self):
        self.first_time = True
        self.hatxprev = None

    def filter(self, x, alpha):
        if self.first_time:
            self.first_time = False
            self.hatxprev = x
        hatx = alpha * x + (1.0 - alpha) * self.hatxprev
        self.hatxprev = hatx
        return hatx


class _ScalarOneEuro:
    """1€ filter as in the pseudo code of Casiez et al. (2012)."""

    def __init__(self, mincutoff, beta, dcutoff):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.xfilt = _LowPass()
        self.dxfilt = _LowPass()
        self.first_time = True

    def __call__(self, x, rate):
        if self.first_time:
            self.first_time = False
            dx = 0.0
        else:
            dx = (x - self.xfilt.hatxprev) * rate
        edx = self.dxfilt.filter(dx, _alpha(rate, self.dcutoff))
        cutoff = self.mincutoff + self.beta * abs(edx)
        return self.xfilt.filter(x, _alpha(rate, cutoff))


class _VectorOneEuro:
    """1€ filter for vectors: one cutoff based on the norm of the speed."""

    def __init__(self, mincutoff, beta, dcutoff):
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.hatx = None
        self.edx = None

    def __call__(self, x, rate):
        if self.hatx is None:
            self.hatx = x
            self.edx = np.zeros_like(x)
            return x
        dx = (x - self.hatx) * rate
        a_d = _alpha(rate, self.dcutoff)
        self.edx = a_d * dx + (1.0 - a_d) * self.edx
        a = _alpha(rate, self.mincutoff + self.beta * np.linalg.norm(self.edx))
        self.hatx = a * x + (1.0 - a) * self.hatx
        return self.hatx


def _hand_tracking_signal(rng, n_steps, n_dims):
    """Rest phases with jitter and fast moves, jittered timestamps."""
    times = np.cumsum(rng.uniform(0.005, 0.02, size=n_steps))
    profile = np.clip((times - 0.5) * 2.0, 0.0, 1.0) - np.clip(
        (times - 1.5) * 4.0, 0.0, 1.0
    )
    direction = rng.normal(size=n_dims)
    signal = profile[:, np.newaxis] * direction
    signal += rng.normal(scale=0.01, size=signal.shape)
    return times, signal


def test_position_filter_per_axis_matches_scalar_reference():
    rng = np.random.default_rng(0)
    times, X = _hand_tracking_signal(rng, 200, 3)
    for min_cutoff, beta, d_cutoff in [
        (1.0, 0.0, 1.0),
        (0.5, 0.3, 1.0),
        (2.0, 5.0, 0.5),
    ]:
        one_euro = ptr.OneEuroPositionFilter(
            min_cutoff, beta, d_cutoff, per_axis=True
        )
        actual = np.array(
            [one_euro(x, t) for x, t in zip(X, times, strict=True)]
        )
        for d in range(3):
            reference = _ScalarOneEuro(min_cutoff, beta, d_cutoff)
            expected = [reference(X[0, d], 1.0)] + [
                reference(X[i, d], 1.0 / (times[i] - times[i - 1]))
                for i in range(1, len(times))
            ]
            assert_allclose(actual[:, d], expected, rtol=1e-12, atol=1e-14)


def test_position_filter_matches_vector_reference():
    rng = np.random.default_rng(1)
    times, X = _hand_tracking_signal(rng, 200, 3)
    one_euro = ptr.OneEuroPositionFilter(0.5, 0.7, 1.5)
    actual = np.array([one_euro(x, t) for x, t in zip(X, times, strict=True)])
    reference = _VectorOneEuro(0.5, 0.7, 1.5)
    expected = [reference(X[0], 1.0)] + [
        reference(X[i], 1.0 / (times[i] - times[i - 1]))
        for i in range(1, len(times))
    ]
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)

    # 1D: per_axis makes no difference
    one_euro1 = ptr.OneEuroPositionFilter(0.5, 0.7, 1.5)
    one_euro2 = ptr.OneEuroPositionFilter(0.5, 0.7, 1.5, per_axis=True)
    for x, t in zip(X[:, :1], times, strict=True):
        assert_allclose(one_euro1(x, t), one_euro2(x, t))

    # without per_axis, the filter is invariant to rotations
    R = pr.random_matrix(rng)
    one_euro = ptr.OneEuroPositionFilter(0.5, 0.7, 1.5)
    rotated = np.array(
        [one_euro(R.dot(x), t) for x, t in zip(X, times, strict=True)]
    )
    assert_allclose(rotated, actual @ R.T, atol=1e-12)


def test_jitter_and_lag():
    rng = np.random.default_rng(2)
    times, X = _hand_tracking_signal(rng, 300, 3)
    rest = times < 0.5
    low_pass = ptr.OneEuroPositionFilter(min_cutoff=1.0, beta=0.0)
    one_euro = ptr.OneEuroPositionFilter(min_cutoff=1.0, beta=1.0)
    Y_low_pass = np.array(
        [low_pass(x, t) for x, t in zip(X, times, strict=True)]
    )
    Y_one_euro = np.array(
        [one_euro(x, t) for x, t in zip(X, times, strict=True)]
    )
    # both reduce jitter at rest
    jitter_raw = np.std(np.diff(X[rest], axis=0))
    assert np.std(np.diff(Y_low_pass[rest], axis=0)) < 0.3 * jitter_raw
    assert np.std(np.diff(Y_one_euro[rest], axis=0)) < 0.3 * jitter_raw
    # 1€ has less lag during motion
    moving = (times > 0.5) & (times < 1.75)
    lag_low_pass = np.linalg.norm(Y_low_pass[moving] - X[moving], axis=1)
    lag_one_euro = np.linalg.norm(Y_one_euro[moving] - X[moving], axis=1)
    assert np.mean(lag_one_euro) < 0.5 * np.mean(lag_low_pass)


def test_quaternion_filter_fixed_axis_matches_scalar_reference():
    rng = np.random.default_rng(3)
    times, angles = _hand_tracking_signal(rng, 200, 1)
    angles = angles[:, 0]
    axis = pr.norm_vector(rng.normal(size=3))
    Q = np.array(
        [pr.quaternion_from_compact_axis_angle(a * axis) for a in angles]
    )
    for min_cutoff, beta, d_cutoff in [(1.0, 0.0, 1.0), (0.5, 2.0, 1.0)]:
        one_euro = ptr.OneEuroQuaternionFilter(min_cutoff, beta, d_cutoff)
        Q_hat = np.array(
            [one_euro(q, t) for q, t in zip(Q, times, strict=True)]
        )
        reference = _ScalarOneEuro(min_cutoff, beta, d_cutoff)
        expected = [reference(angles[0], 1.0)] + [
            reference(angles[i], 1.0 / (times[i] - times[i - 1]))
            for i in range(1, len(times))
        ]
        Q_expected = np.array(
            [pr.quaternion_from_compact_axis_angle(a * axis) for a in expected]
        )
        assert_allclose(Q_hat, Q_expected, atol=1e-12)


def test_quaternion_filter_beta0_is_slerp_with_dt_aware_alpha():
    rng = np.random.default_rng(4)
    times = np.cumsum(rng.uniform(0.005, 0.03, size=50))
    Q = np.array([pr.random_quaternion(rng) for _ in range(50)])
    Q = np.array(
        [pr.quaternion_slerp(Q[0], q, 0.3, shortest_path=True) for q in Q]
    )
    one_euro = ptr.OneEuroQuaternionFilter(min_cutoff=2.0)
    q_hat = Q[0]
    assert_allclose(one_euro(Q[0], times[0]), q_hat)
    for i in range(1, len(Q)):
        alpha = _alpha(1.0 / (times[i] - times[i - 1]), 2.0)
        q_hat = pr.quaternion_slerp(q_hat, Q[i], alpha, shortest_path=True)
        assert_allclose(one_euro(Q[i], times[i]), q_hat, atol=1e-12)

    # alpha depends on dt
    one_euro1 = ptr.OneEuroQuaternionFilter(min_cutoff=2.0, freq=100.0)
    one_euro2 = ptr.OneEuroQuaternionFilter(min_cutoff=2.0, freq=10.0)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q1 = pr.quaternion_from_compact_axis_angle([0.0, 0.0, 1.0])
    one_euro1(q0)
    one_euro2(q0)
    angle1 = np.linalg.norm(
        pr.compact_axis_angle_from_quaternion(one_euro1(q1))
    )
    angle2 = np.linalg.norm(
        pr.compact_axis_angle_from_quaternion(one_euro2(q1))
    )
    assert_allclose(angle1, _alpha(100.0, 2.0))
    assert_allclose(angle2, _alpha(10.0, 2.0))


def test_quaternion_filter_sign_flips_and_continuity():
    rng = np.random.default_rng(5)
    times, A = _hand_tracking_signal(rng, 100, 3)
    q0 = pr.random_quaternion(rng)
    Q = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(a), q0
            )
            for a in A
        ]
    )
    signs = rng.choice([-1.0, 1.0], size=len(Q))
    signs[0] = 1.0
    one_euro1 = ptr.OneEuroQuaternionFilter(1.0, 0.5)
    one_euro2 = ptr.OneEuroQuaternionFilter(1.0, 0.5)
    Q_hat1 = np.array([one_euro1(q, t) for q, t in zip(Q, times, strict=True)])
    Q_hat2 = np.array(
        [one_euro2(s * q, t) for s, q, t in zip(signs, Q, times, strict=True)]
    )
    assert_allclose(Q_hat1, Q_hat2, atol=1e-12)
    # continuous output
    assert np.all(np.sum(Q_hat2[1:] * Q_hat2[:-1], axis=1) > 0.0)
    assert_allclose(np.linalg.norm(Q_hat2, axis=1), 1.0)


def test_transform_filter_pure_translation_matches_vector_filter():
    rng = np.random.default_rng(6)
    times, X = _hand_tracking_signal(rng, 200, 3)
    A2Bs = np.tile(np.eye(4), (len(X), 1, 1))
    A2Bs[:, :3, 3] = X
    one_euro = ptr.OneEuroTransformFilter(
        min_cutoff=0.5, beta=3.0, d_cutoff=1.5, beta_translation=0.7
    )
    A2Bs_hat = np.array(
        [one_euro(A2B, t) for A2B, t in zip(A2Bs, times, strict=True)]
    )
    position_filter = ptr.OneEuroPositionFilter(0.5, 0.7, 1.5)
    expected = np.array(
        [position_filter(x, t) for x, t in zip(X, times, strict=True)]
    )
    assert_allclose(A2Bs_hat[:, :3, 3], expected, atol=1e-12)
    assert_allclose(A2Bs_hat[:, :3, :3], np.tile(np.eye(3), (len(X), 1, 1)))


def test_transform_filter_pure_rotation_matches_quaternion_filter():
    rng = np.random.default_rng(7)
    times, A = _hand_tracking_signal(rng, 200, 3)
    q0 = pr.random_quaternion(rng)
    Q = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(a), q0
            )
            for a in A
        ]
    )
    A2Bs = np.tile(np.eye(4), (len(Q), 1, 1))
    A2Bs[:, :3, :3] = [pr.matrix_from_quaternion(q) for q in Q]
    one_euro = ptr.OneEuroTransformFilter(
        min_cutoff=0.5, beta=2.0, d_cutoff=1.5, beta_translation=10.0
    )
    A2Bs_hat = np.array(
        [one_euro(A2B, t) for A2B, t in zip(A2Bs, times, strict=True)]
    )
    quaternion_filter = ptr.OneEuroQuaternionFilter(0.5, 2.0, 1.5)
    Q_hat = np.array(
        [quaternion_filter(q, t) for q, t in zip(Q, times, strict=True)]
    )
    assert_allclose(
        A2Bs_hat[:, :3, :3],
        [pr.matrix_from_quaternion(q) for q in Q_hat],
        atol=1e-10,
    )
    assert_allclose(A2Bs_hat[:, :3, 3], 0.0, atol=1e-12)


def test_transform_filter_beta0_is_sclerp_and_frame_invariant():
    rng = np.random.default_rng(8)
    times = np.cumsum(rng.uniform(0.005, 0.03, size=40))
    A2B0 = pt.random_transform(rng)
    A2Bs = [
        pt.transform_sclerp(A2B0, pt.random_transform(rng), 0.2)
        for _ in range(40)
    ]
    one_euro = ptr.OneEuroTransformFilter(min_cutoff=3.0)
    A2B_hat = A2Bs[0]
    A2Bs_hat = [one_euro(A2Bs[0], times[0])]
    for i in range(1, len(A2Bs)):
        alpha = _alpha(1.0 / (times[i] - times[i - 1]), 3.0)
        A2B_hat = pt.transform_sclerp(A2B_hat, A2Bs[i], alpha)
        A2Bs_hat.append(one_euro(A2Bs[i], times[i]))
        assert_allclose(A2Bs_hat[-1], A2B_hat, atol=1e-10)

    # left-invariant: change of the global frame
    C2B = pt.random_transform(rng)
    one_euro = ptr.OneEuroTransformFilter(
        min_cutoff=1.0, beta=0.5, beta_translation=0.5
    )
    one_euro2 = ptr.OneEuroTransformFilter(
        min_cutoff=1.0, beta=0.5, beta_translation=0.5
    )
    for A2B, t in zip(A2Bs, times, strict=True):
        assert_allclose(
            one_euro2(C2B.dot(A2B), t), C2B.dot(one_euro(A2B, t)), atol=1e-10
        )


def test_reset_and_freq():
    rng = np.random.default_rng(9)
    times, X = _hand_tracking_signal(rng, 50, 3)
    for one_euro, samples in [
        (ptr.OneEuroPositionFilter(1.0, 0.5), X),
        (
            ptr.OneEuroQuaternionFilter(1.0, 0.5),
            [pr.quaternion_from_compact_axis_angle(x) for x in X],
        ),
        (
            ptr.OneEuroTransformFilter(1.0, 0.5, beta_translation=0.5),
            [
                pt.transform_from_exponential_coordinates(np.hstack((x, x)))
                for x in X
            ],
        ),
    ]:
        first = [one_euro(s, t) for s, t in zip(samples, times, strict=True)]
        one_euro.reset()
        # first sample is passed through, timestamps may restart
        assert_allclose(one_euro(samples[10], 0.0), samples[10])
        one_euro.reset()
        second = [one_euro(s, t) for s, t in zip(samples, times, strict=True)]
        assert_allclose(first, second)

    # freq is equivalent to constant timestamps
    one_euro1 = ptr.OneEuroPositionFilter(1.0, 0.5, freq=50.0)
    one_euro2 = ptr.OneEuroPositionFilter(1.0, 0.5)
    for i, x in enumerate(X):
        assert_allclose(one_euro1(x), one_euro2(x, 1.0 + i / 50.0))

    # mix: freq is used whenever there are no two successive timestamps
    one_euro1 = ptr.OneEuroPositionFilter(1.0, 0.5, freq=50.0)
    one_euro2 = ptr.OneEuroPositionFilter(1.0, 0.5, freq=50.0)
    for i, x in enumerate(X):
        t = None if i == 20 else i / 50.0
        assert_allclose(one_euro1(x, t), one_euro2(x))


def test_invalid_arguments():
    for kwargs in [
        {"min_cutoff": 0.0},
        {"beta": -1.0},
        {"d_cutoff": 0.0},
        {"freq": 0.0},
    ]:
        name = next(iter(kwargs))
        with pytest.raises(ValueError, match=name):
            ptr.OneEuroPositionFilter(**kwargs)
        with pytest.raises(ValueError, match=name):
            ptr.OneEuroQuaternionFilter(**kwargs)
        with pytest.raises(ValueError, match=name):
            ptr.OneEuroTransformFilter(**kwargs)
    with pytest.raises(ValueError, match="beta_translation"):
        ptr.OneEuroTransformFilter(beta_translation=-1.0)

    one_euro = ptr.OneEuroPositionFilter()
    with pytest.raises(ValueError, match="timestamp"):
        one_euro(np.zeros(3))
    with pytest.raises(ValueError, match=r"\(n_dims,\)"):
        one_euro(np.zeros((3, 1)), 0.0)
    one_euro(np.zeros(3), 1.0)
    with pytest.raises(ValueError, match=r"\(3,\)"):
        one_euro(np.zeros(2), 2.0)
    with pytest.raises(ValueError, match="increasing"):
        one_euro(np.zeros(3), 1.0)

    with pytest.raises(ValueError, match="quaternion"):
        ptr.OneEuroQuaternionFilter()(np.zeros(3), 0.0)
    with pytest.raises(ValueError, match="transformation"):
        ptr.OneEuroTransformFilter()(np.zeros((3, 3)), 0.0)
