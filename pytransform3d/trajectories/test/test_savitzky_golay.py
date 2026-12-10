import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal
from scipy.signal import savgol_filter

import pytransform3d.rotations as pr
import pytransform3d.trajectories as ptr
from pytransform3d.trajectories._savitzky_golay import (
    _SERIES_CUTOFF,
    _left_jacobians_SO3,
    _left_jacobians_SO3_directional_derivatives,
)


def _constant_velocity_quaternions(q0, omega, dt, n_steps):
    return np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(omega * i * dt), q0
            )
            for i in range(n_steps)
        ]
    )


def _sine_trajectory(t, lambda0, lambda1, amplitude, frequency):
    """Rotation trajectory R(t) = exp(phi(t)) as in Jongeneel & Saccon."""
    w = 2.0 * np.pi * frequency
    phis = lambda0 + lambda1 * amplitude * np.sin(w * t)[:, np.newaxis]
    phi_dots = lambda1 * amplitude * w * np.cos(w * t)[:, np.newaxis]
    Q = np.array([pr.quaternion_from_compact_axis_angle(p) for p in phis])
    # spatial angular velocity: omega = J_l(phi) phi_dot
    omegas = np.array(
        [
            pr.left_jacobian_SO3(p).dot(pd)
            for p, pd in zip(phis, phi_dots, strict=True)
        ]
    )
    return Q, omegas


def _rotation_errors(Q1, Q2):
    return np.array(
        [pr.quaternion_dist(q1, q2) for q1, q2 in zip(Q1, Q2, strict=True)]
    )


def test_left_jacobians_SO3():
    rng = np.random.default_rng(0)
    for angle in [0.0, 1e-9, 1e-4, 0.5 * _SERIES_CUTOFF, 0.5, 2.0, 3.1]:
        directions = rng.normal(size=(5, 3))
        A = directions / np.linalg.norm(directions, axis=1)[:, np.newaxis]
        A *= angle
        J_expected = np.array([pr.left_jacobian_SO3(a) for a in A])
        assert_allclose(
            _left_jacobians_SO3(A),
            J_expected,
            atol=1e-14,
            err_msg=f"angle={angle}",
        )


def test_left_jacobians_SO3_directional_derivatives():
    rng = np.random.default_rng(1)
    h = 1e-6
    for angle in [
        0.0,
        1e-9,
        1e-4,
        0.5 * _SERIES_CUTOFF,
        0.999 * _SERIES_CUTOFF,
        1.001 * _SERIES_CUTOFF,
        0.5,
        2.0,
        3.1,
    ]:
        directions = rng.normal(size=(5, 3))
        A = directions / np.linalg.norm(directions, axis=1)[:, np.newaxis]
        A *= angle
        Z = rng.normal(size=(5, 3))
        dJ_expected = np.array(
            [
                (
                    pr.left_jacobian_SO3(a + h * z)
                    - pr.left_jacobian_SO3(a - h * z)
                )
                / (2.0 * h)
                for a, z in zip(A, Z, strict=True)
            ]
        )
        assert_allclose(
            _left_jacobians_SO3_directional_derivatives(A, Z),
            dJ_expected,
            atol=1e-9,
            err_msg=f"angle={angle}",
        )
    # derivative in direction of the rotation axis: d/dt J(t a) a = 0
    a = np.array([[0.3, -1.2, 0.7]])
    assert_allclose(
        _left_jacobians_SO3_directional_derivatives(a, a)[0].dot(a[0]),
        np.zeros(3),
        atol=1e-15,
    )


def test_savitzky_golay_quaternions_constant_angular_velocity():
    rng = np.random.default_rng(2)
    q0 = pr.random_quaternion(rng)
    omega = np.array([0.3, -0.5, 0.8])
    for window_length, polyorder, dt in [
        (1, 0, 0.01),
        (3, 1, 0.01),
        (5, 2, 0.1),
        (11, 3, 0.01),
        (21, 5, 0.05),
        (41, 2, 0.001),
    ]:
        err_msg = f"window_length={window_length}, polyorder={polyorder}"
        Q = _constant_velocity_quaternions(q0, omega, dt, 50)
        Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
            Q, window_length, polyorder, dt
        )
        assert_allclose(Q_smooth, Q, atol=1e-13, err_msg=err_msg)
        if polyorder == 0:
            assert_allclose(omegas, 0.0, err_msg=err_msg)
        else:
            assert_allclose(
                omegas,
                np.tile(omega, (len(Q), 1)),
                atol=1e-10,
                err_msg=err_msg,
            )
        assert_allclose(omega_dots, 0.0, atol=1e-8, err_msg=err_msg)


def test_savitzky_golay_quaternions_reference_implementation():
    """Compare to a direct implementation of Jongeneel & Saccon (2022)."""
    rng = np.random.default_rng(3)
    t = np.arange(40) * 0.02
    Q, _ = _sine_trajectory(t, rng.normal(size=3), rng.normal(size=3), 0.5, 1.0)
    noise = rng.normal(scale=0.05, size=(len(Q), 3))
    Q = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(e), q
            )
            for e, q in zip(noise, Q, strict=True)
        ]
    )
    dt = 0.02
    for window_length, polyorder in [(7, 2), (11, 3), (5, 4)]:
        err_msg = f"window_length={window_length}, polyorder={polyorder}"
        Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
            Q, window_length, polyorder, dt
        )
        m = window_length // 2
        for c in range(m, len(Q) - m):
            R_c = pr.matrix_from_quaternion(Q[c])
            A = []
            b = []
            for i in range(c - m, c + m + 1):
                tau = (i - c) * dt
                A.append(
                    np.hstack(
                        [
                            tau**k / math.factorial(k) * np.eye(3)
                            for k in range(polyorder + 1)
                        ]
                    )
                )
                R_i = pr.matrix_from_quaternion(Q[i])
                b.append(pr.compact_axis_angle_from_matrix(R_i.dot(R_c.T)))
            rho = np.linalg.lstsq(np.vstack(A), np.hstack(b), rcond=None)[0]
            rho = np.hstack((rho, np.zeros(9))).reshape(-1, 3)
            J = pr.left_jacobian_SO3(rho[0])
            h = 1e-6
            dJ = (
                pr.left_jacobian_SO3(rho[0] + h * rho[1])
                - pr.left_jacobian_SO3(rho[0] - h * rho[1])
            ) / (2.0 * h)
            R_expected = pr.matrix_from_compact_axis_angle(rho[0]).dot(R_c)
            assert_allclose(
                pr.matrix_from_quaternion(Q_smooth[c]),
                R_expected,
                atol=1e-12,
                err_msg=err_msg,
            )
            assert_allclose(
                omegas[c], J.dot(rho[1]), atol=1e-10, err_msg=err_msg
            )
            assert_allclose(
                omega_dots[c],
                dJ.dot(rho[1]) + J.dot(rho[2]),
                rtol=1e-6,
                atol=1e-6,
                err_msg=err_msg,
            )


def test_savitzky_golay_quaternions_velocity_ground_truth():
    rng = np.random.default_rng(4)
    dt = 0.005
    t = np.arange(401) * dt
    lambda0 = rng.normal(size=3)
    lambda1 = rng.normal(size=3)
    Q, omegas_expected = _sine_trajectory(t, lambda0, lambda1, 0.3, 1.0)
    # angular acceleration from central differences of the ground truth
    _, omegas_plus = _sine_trajectory(t + 1e-5, lambda0, lambda1, 0.3, 1.0)
    _, omegas_minus = _sine_trajectory(t - 1e-5, lambda0, lambda1, 0.3, 1.0)
    omega_dots_expected = (omegas_plus - omegas_minus) / 2e-5

    # noise-free data: small window, high accuracy everywhere
    Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(Q, 9, 4, dt)
    assert_allclose(Q_smooth, Q, atol=1e-8)
    assert_allclose(omegas, omegas_expected, atol=1e-4)
    assert_allclose(omega_dots, omega_dots_expected, atol=1e-2)
    # the result is much better than finite differences
    omegas_fd = pr.quaternion_gradient(Q, dt)
    assert (
        np.abs(omegas_fd - omegas_expected).max()
        > 1e2 * np.abs(omegas - omegas_expected).max()
    )

    # noisy data: estimates agree with ground truth
    noise = rng.normal(scale=0.01, size=(len(Q), 3))
    Q_noisy = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(e), q
            )
            for e, q in zip(noise, Q, strict=True)
        ]
    )
    Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
        Q_noisy, 51, 3, dt
    )
    omega_scale = np.abs(omegas_expected).max()
    velocity_errors = np.linalg.norm(omegas - omegas_expected, axis=1)
    fd_errors = np.linalg.norm(
        pr.quaternion_gradient(Q_noisy, dt) - omegas_expected, axis=1
    )
    assert np.median(velocity_errors) < 0.05 * omega_scale
    assert np.median(velocity_errors) < 0.05 * np.median(fd_errors)
    # interior acceleration estimates are reasonable
    interior = slice(25, -25)
    acceleration_errors = np.linalg.norm(
        omega_dots[interior] - omega_dots_expected[interior], axis=1
    )
    assert (
        np.median(acceleration_errors) < 0.2 * np.abs(omega_dots_expected).max()
    )


def test_savitzky_golay_quaternions_noise_reduction():
    rng = np.random.default_rng(5)
    dt = 0.01
    t = np.arange(300) * dt
    Q, _ = _sine_trajectory(t, rng.normal(size=3), rng.normal(size=3), 0.5, 0.5)
    for sigma in [0.01, 0.05, 0.1]:
        noise = rng.normal(scale=sigma, size=(len(Q), 3))
        Q_noisy = np.array(
            [
                pr.concatenate_quaternions(
                    pr.quaternion_from_compact_axis_angle(e), q
                )
                for e, q in zip(noise, Q, strict=True)
            ]
        )
        Q_smooth, _, _ = ptr.savitzky_golay_quaternions(Q_noisy, 31, 3, dt)
        raw_error = np.mean(_rotation_errors(Q_noisy, Q))
        smooth_error = np.mean(_rotation_errors(Q_smooth, Q))
        assert smooth_error < 0.5 * raw_error, f"sigma={sigma}"


def test_savitzky_golay_quaternions_unit_and_sign_flips():
    rng = np.random.default_rng(6)
    dt = 0.01
    t = np.arange(100) * dt
    Q, _ = _sine_trajectory(t, rng.normal(size=3), rng.normal(size=3), 0.5, 1.0)
    Q = Q + rng.normal(scale=0.03, size=Q.shape)
    Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(Q, 15, 3, dt)
    assert_allclose(np.linalg.norm(Q_smooth, axis=1), 1.0, atol=1e-14)

    signs = rng.choice([-1.0, 1.0], size=len(Q))
    Q_flipped = signs[:, np.newaxis] * Q
    Q_smooth2, omegas2, omega_dots2 = ptr.savitzky_golay_quaternions(
        Q_flipped, 15, 3, dt
    )
    assert_allclose(np.linalg.norm(Q_smooth2, axis=1), 1.0, atol=1e-14)
    # each output is in the hemisphere of the corresponding input
    assert np.all(np.sum(Q_smooth2 * Q_flipped, axis=1) > 0.0)
    assert_allclose(Q_smooth2, signs[:, np.newaxis] * Q_smooth, atol=1e-12)
    assert_allclose(omegas2, omegas, atol=1e-10)
    assert_allclose(omega_dots2, omega_dots, atol=1e-8)


def test_savitzky_golay_quaternions_invalid_arguments():
    Q = np.tile([1.0, 0.0, 0.0, 0.0], (10, 1))
    for window_length, polyorder, dt in [
        (4, 2, 1.0),  # even window
        (-1, 0, 1.0),  # negative window
        (5, -1, 1.0),  # negative polyorder
        (5, 5, 1.0),  # polyorder too large
        (11, 2, 1.0),  # window longer than data
        (5, 2, 0.0),  # zero dt
        (5, 2, -0.1),  # negative dt
    ]:
        with pytest.raises(ValueError):
            ptr.savitzky_golay_quaternions(Q, window_length, polyorder, dt)
    with pytest.raises(ValueError, match="quaternion"):
        ptr.savitzky_golay_quaternions(np.zeros((10, 3)), 5, 2)
    with pytest.raises(ValueError, match=r"\(n_steps, 7\)"):
        ptr.savitzky_golay_pqs(np.zeros((10, 6)), 5, 2)


def test_savitzky_golay_pqs_matches_scipy():
    rng = np.random.default_rng(7)
    n_steps = 60
    positions = np.cumsum(rng.normal(size=(n_steps, 3)), axis=0)
    Q = _constant_velocity_quaternions(
        pr.random_quaternion(rng), np.array([0.1, 0.2, -0.3]), 0.1, n_steps
    )
    P = np.hstack((positions, Q))
    for window_length, polyorder, dt in [
        (1, 0, 1.0),
        (5, 2, 0.1),
        (11, 3, 0.01),
        (21, 4, 0.5),
        (9, 8, 1.0),
        (n_steps - 1, 3, 0.1),
    ]:
        err_msg = (
            f"window_length={window_length}, polyorder={polyorder}, dt={dt}"
        )
        P_smooth, velocities, accelerations = ptr.savitzky_golay_pqs(
            P, window_length, polyorder, dt
        )
        for deriv, actual in enumerate(
            [P_smooth[:, :3], velocities[:, :3], accelerations[:, :3]]
        ):
            if deriv > polyorder:
                expected = np.zeros_like(positions)
            else:
                expected = savgol_filter(
                    positions,
                    window_length,
                    polyorder,
                    deriv=deriv,
                    delta=dt,
                    axis=0,
                    mode="interp",
                )
            scale = max(1.0, np.abs(expected).max())
            assert_allclose(
                actual,
                expected,
                atol=1e-9 * scale,
                err_msg=f"{err_msg}, deriv={deriv}",
            )
        Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
            Q, window_length, polyorder, dt
        )
        assert_array_almost_equal(P_smooth[:, 3:], Q_smooth)
        assert_array_almost_equal(velocities[:, 3:], omegas)
        assert_array_almost_equal(accelerations[:, 3:], omega_dots)
