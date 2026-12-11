import numpy as np
import pytest
from numpy.testing import assert_allclose

import pytransform3d.rotations as pr
import pytransform3d.trajectories as ptr
import pytransform3d.transformations as pt


def _run(sg, samples, times):
    outputs = [sg(x, t) for x, t in zip(samples, times, strict=True)]
    return tuple(np.array(o) for o in zip(*outputs, strict=True))


def _noisy_quaternions(rng, n_steps, dt, sigma):
    omega = np.array([0.4, -0.7, 1.1])
    q0 = pr.random_quaternion(rng)
    Q = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(
                    omega * np.sin(i * dt) + rng.normal(scale=sigma, size=3)
                ),
                q0,
            )
            for i in range(n_steps)
        ]
    )
    return Q


def _noisy_transforms(rng, n_steps, dt, sigma):
    twist = np.array([0.4, -0.7, 1.1, 0.5, 1.0, -2.0])
    Sthetas = twist * np.sin(np.arange(n_steps) * dt)[:, np.newaxis]
    Sthetas += rng.normal(scale=sigma, size=Sthetas.shape)
    return ptr.transforms_from_exponential_coordinates(Sthetas) @ (
        pt.random_transform(rng)
    )


def test_online_matches_batch_causal():
    rng = np.random.default_rng(0)
    dt = 0.01
    n_steps = 40
    X = np.cumsum(rng.normal(size=(n_steps, 3)), axis=0)
    Q = _noisy_quaternions(rng, n_steps, dt, 0.05)
    # random sign flips
    Q *= rng.choice([-1.0, 1.0], size=n_steps)[:, np.newaxis]
    A2Bs = _noisy_transforms(rng, n_steps, dt, 0.05)
    times = np.arange(n_steps) * dt
    for window_length, polyorder in [(1, 0), (2, 1), (5, 2), (8, 3), (9, 4)]:
        start = window_length - 1
        err_msg = f"window_length={window_length}, polyorder={polyorder}"

        online = _run(
            ptr.SavitzkyGolayPositionFilter(window_length, polyorder),
            X,
            times,
        )
        batch = ptr.savitzky_golay_positions(
            X, window_length, polyorder, dt, mode="causal"
        )
        for o, b in zip(online, batch, strict=True):
            assert_allclose(o[start:], b[start:], atol=1e-6, err_msg=err_msg)

        online = _run(
            ptr.SavitzkyGolayQuaternionFilter(window_length, polyorder),
            Q,
            times,
        )
        batch = ptr.savitzky_golay_quaternions(
            Q, window_length, polyorder, dt, mode="causal"
        )
        for o, b in zip(online, batch, strict=True):
            assert_allclose(o[start:], b[start:], atol=1e-6, err_msg=err_msg)

        for twist_frame in ["spatial", "body"]:
            online = _run(
                ptr.SavitzkyGolayTransformFilter(
                    window_length, polyorder, twist_frame=twist_frame
                ),
                A2Bs,
                times,
            )
            batch = ptr.savitzky_golay_transforms(
                A2Bs,
                window_length,
                polyorder,
                dt,
                mode="causal",
                twist_frame=twist_frame,
            )
            for o, b in zip(online, batch, strict=True):
                assert_allclose(
                    o[start:], b[start:], atol=1e-5, err_msg=err_msg
                )


def test_dt_instead_of_timestamps():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 2))
    with_t = _run(
        ptr.SavitzkyGolayPositionFilter(6, 2), X, np.arange(20) * 0.1 + 3.0
    )
    sg = ptr.SavitzkyGolayPositionFilter(6, 2, dt=0.1)
    without_t = _run(sg, X, [None] * 20)
    for a, b in zip(with_t, without_t, strict=True):
        assert_allclose(a, b, atol=1e-10)


def test_startup_reduced_order():
    sg = ptr.SavitzkyGolayPositionFilter(window_length=5, polyorder=3)
    x, v, a = sg([1.0, 2.0], 0.0)
    assert_allclose(x, [1.0, 2.0])
    assert_allclose(v, 0.0)
    assert_allclose(a, 0.0)
    x, v, a = sg([2.0, 2.0], 0.5)
    assert_allclose(x, [2.0, 2.0])
    assert_allclose(v, [2.0, 0.0])
    assert_allclose(a, 0.0)
    # quadratic through three samples is interpolated
    x, v, a = sg([4.0, 2.0], 1.0)
    assert_allclose(x, [4.0, 2.0])
    assert_allclose(v, [5.0, 0.0], atol=1e-12)
    assert_allclose(a, [4.0, 0.0], atol=1e-12)

    sg = ptr.SavitzkyGolayQuaternionFilter(window_length=5, polyorder=2)
    q, omega, omega_dot = sg([0.0, 1.0, 0.0, 0.0], 0.0)
    assert_allclose(q, [0.0, 1.0, 0.0, 0.0])
    assert_allclose(omega, 0.0)
    assert_allclose(omega_dot, 0.0)

    sg = ptr.SavitzkyGolayTransformFilter(window_length=5, polyorder=2)
    A2B = pt.random_transform(np.random.default_rng(2))
    A2B_smooth, twist, twist_dot = sg(A2B, 0.0)
    assert_allclose(A2B_smooth, A2B, atol=1e-14)
    assert_allclose(twist, 0.0)
    assert_allclose(twist_dot, 0.0)


def test_reset():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(15, 3))
    times = np.arange(15) * 0.1
    sg = ptr.SavitzkyGolayPositionFilter(5, 2)
    first = _run(sg, X, times)
    _run(sg, X, times + 10.0)
    sg.reset()
    # timestamps may restart after reset
    second = _run(sg, X, times)
    for a, b in zip(first, second, strict=True):
        assert_allclose(a, b)

    sg = ptr.SavitzkyGolayPositionFilter(5, 2)
    sg(np.zeros(3), 0.0)
    sg.reset()
    # dimension may change after reset
    sg(np.zeros(2), 0.0)


def test_variable_sampling_rate():
    rng = np.random.default_rng(4)
    times = np.cumsum(rng.uniform(0.005, 0.02, size=60))

    # polynomials are reproduced exactly
    X = np.column_stack(
        (1.0 + 2.0 * times - times**2, 0.5 * times**2, 3.0 * times)
    )
    X_smooth, V, A = _run(ptr.SavitzkyGolayPositionFilter(7, 2), X, times)
    assert_allclose(X_smooth, X, atol=1e-12)
    assert_allclose(
        V[2:],
        np.column_stack((2.0 - 2.0 * times, times, 3.0 + 0.0 * times))[2:],
        atol=1e-9,
    )
    assert_allclose(A[2:], np.tile([-2.0, 1.0, 0.0], (58, 1)), atol=1e-6)

    # constant angular velocity
    omega = np.array([0.3, -0.5, 0.8])
    q0 = pr.random_quaternion(rng)
    Q = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(omega * t), q0
            )
            for t in times
        ]
    )
    Q_smooth, omegas, omega_dots = _run(
        ptr.SavitzkyGolayQuaternionFilter(7, 2), Q, times
    )
    assert_allclose(Q_smooth, Q, atol=1e-12)
    assert_allclose(omegas[1:], np.tile(omega, (59, 1)), atol=1e-9)
    assert_allclose(omega_dots, 0.0, atol=1e-6)

    # constant twist
    twist = np.array([0.3, -0.5, 0.8, 1.0, -2.0, 0.5])
    A2B0 = pt.random_transform(rng)
    A2Bs = (
        ptr.transforms_from_exponential_coordinates(
            times[:, np.newaxis] * twist
        )
        @ A2B0
    )
    A2Bs_smooth, twists, twist_dots = _run(
        ptr.SavitzkyGolayTransformFilter(7, 2), A2Bs, times
    )
    assert_allclose(A2Bs_smooth, A2Bs, atol=1e-12)
    assert_allclose(twists[1:], np.tile(twist, (59, 1)), atol=1e-8)
    assert_allclose(twist_dots, 0.0, atol=1e-5)
    _, body_twists, _ = _run(
        ptr.SavitzkyGolayTransformFilter(7, 2, twist_frame="body"),
        A2Bs,
        times,
    )
    assert_allclose(
        body_twists[1:],
        [
            pt.adjoint_from_transform(pt.invert_transform(A2B)).dot(twist)
            for A2B in A2Bs[1:]
        ],
        atol=1e-8,
    )


def test_quaternion_sign_flips():
    rng = np.random.default_rng(5)
    Q = _noisy_quaternions(rng, 30, 0.01, 0.05)
    times = np.arange(30) * 0.01
    signs = rng.choice([-1.0, 1.0], size=30)
    Q_smooth, omegas, omega_dots = _run(
        ptr.SavitzkyGolayQuaternionFilter(7, 2), Q, times
    )
    Q_smooth2, omegas2, omega_dots2 = _run(
        ptr.SavitzkyGolayQuaternionFilter(7, 2),
        signs[:, np.newaxis] * Q,
        times,
    )
    assert_allclose(Q_smooth2, signs[:, np.newaxis] * Q_smooth, atol=1e-12)
    assert_allclose(omegas2, omegas, atol=1e-10)
    assert_allclose(omega_dots2, omega_dots, atol=1e-8)


def test_noise_reduction_and_no_delay():
    rng = np.random.default_rng(6)
    dt = 0.01
    times = np.arange(300) * dt
    X_true = np.column_stack((np.sin(times), np.cos(2.0 * times), times))
    X = X_true + rng.normal(scale=0.01, size=X_true.shape)
    X_smooth, V, _ = _run(ptr.SavitzkyGolayPositionFilter(21, 2), X, times)
    errors = np.linalg.norm(X_smooth - X_true, axis=1)[20:]
    raw_errors = np.linalg.norm(X - X_true, axis=1)[20:]
    assert np.mean(errors) < 0.7 * np.mean(raw_errors)
    V_true = np.column_stack(
        (np.cos(times), -2.0 * np.sin(2.0 * times), np.ones_like(times))
    )
    # no systematic lag: the mean velocity error is small
    assert np.linalg.norm(np.mean(V[20:] - V_true[20:], axis=0)) < 0.05


def test_invalid_arguments():
    for window_length, polyorder in [(0, 0), (3, 3), (3, -1)]:
        with pytest.raises(ValueError, match="window_length"):
            ptr.SavitzkyGolayPositionFilter(window_length, polyorder)
    with pytest.raises(ValueError, match="dt"):
        ptr.SavitzkyGolayPositionFilter(5, 2, dt=0.0)
    with pytest.raises(ValueError, match="twist_frame"):
        ptr.SavitzkyGolayTransformFilter(5, 2, twist_frame="world")

    sg = ptr.SavitzkyGolayPositionFilter(5, 2)
    with pytest.raises(ValueError, match="timestamp"):
        sg(np.zeros(3))
    with pytest.raises(ValueError, match=r"\(n_dims,\)"):
        sg(np.zeros((3, 1)), 0.0)
    sg(np.zeros(3), 1.0)
    with pytest.raises(ValueError, match=r"\(3,\)"):
        sg(np.zeros(2), 2.0)
    with pytest.raises(ValueError, match="increasing"):
        sg(np.zeros(3), 1.0)
    with pytest.raises(ValueError, match="increasing"):
        sg(np.zeros(3), 0.5)

    with pytest.raises(ValueError, match="quaternion"):
        ptr.SavitzkyGolayQuaternionFilter(5, 2)(np.zeros(3), 0.0)
    with pytest.raises(ValueError, match="transformation"):
        ptr.SavitzkyGolayTransformFilter(5, 2)(np.zeros((3, 3)), 0.0)
