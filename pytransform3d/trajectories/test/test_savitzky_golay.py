import math

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal
from scipy.signal import savgol_filter

import pytransform3d.rotations as pr
import pytransform3d.trajectories as ptr
import pytransform3d.transformations as pt
from pytransform3d.trajectories._savitzky_golay import (
    _SE3_SERIES_CUTOFF,
    _SERIES_CUTOFF,
    _left_jacobians_SE3,
    _left_jacobians_SE3_directional_derivatives,
    _left_jacobians_SO3,
    _left_jacobians_SO3_directional_derivatives,
    _polynomial_fit_map,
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
        (0, 0, 1.0),  # empty window
    ]:
        with pytest.raises(ValueError):
            ptr.savitzky_golay_quaternions(Q, window_length, polyorder, dt)
    with pytest.raises(ValueError, match="quaternion"):
        ptr.savitzky_golay_quaternions(np.zeros((10, 3)), 5, 2)
    with pytest.raises(ValueError, match=r"\(n_steps, 7\)"):
        ptr.savitzky_golay_pqs(np.zeros((10, 6)), 5, 2)
    with pytest.raises(ValueError, match="mode"):
        ptr.savitzky_golay_quaternions(Q, 5, 2, mode="interp")
    with pytest.raises(ValueError, match="odd"):
        ptr.savitzky_golay_quaternions(Q, 4, 2, mode="centered")
    # even windows are allowed in causal mode
    ptr.savitzky_golay_quaternions(Q, 4, 2, mode="causal")
    with pytest.raises(ValueError, match=r"\(n_steps, n_dims\)"):
        ptr.savitzky_golay_positions(np.zeros(10), 5, 2)
    with pytest.raises(ValueError, match=r"\(n_steps, 4, 4\)"):
        ptr.savitzky_golay_transforms(np.zeros((10, 3, 3)), 5, 2)
    with pytest.raises(ValueError, match="twist_frame"):
        ptr.savitzky_golay_transforms(
            np.tile(np.eye(4), (10, 1, 1)), 5, 2, twist_frame="world"
        )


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


def _causal_fit(window, polyorder, dt):
    """Least-squares polynomial fit evaluated at the last sample of a window.

    Uses the reduced order min(polyorder, len(window) - 1).
    """
    order = min(polyorder, len(window) - 1)
    taus = (np.arange(len(window)) - (len(window) - 1)) * dt
    A = np.column_stack([taus**k / math.factorial(k) for k in range(order + 1)])
    coefs = np.linalg.lstsq(A, window, rcond=None)[0]
    coefs = np.vstack((coefs, np.zeros((2, window.shape[1]))))
    return coefs[0], coefs[1], coefs[2]


def _causal_reference(values, window_length, polyorder, dt):
    """Direct implementation of causal Savitzky-Golay for vectors."""
    results = np.zeros((3,) + values.shape)
    for i in range(len(values)):
        window = values[max(0, i - window_length + 1) : i + 1]
        for deriv, value in enumerate(_causal_fit(window, polyorder, dt)):
            results[deriv, i] = value
    return results


def test_polynomial_fit_map():
    rng = np.random.default_rng(10)
    taus = np.sort(rng.uniform(-1e-3, 0.0, size=8))
    taus[-1] = 0.0
    coefs = rng.normal(size=4)
    values = sum(
        coefs[k] * taus**k / math.factorial(k) for k in range(len(coefs))
    )
    # well-conditioned even for small time offsets
    assert_allclose(_polynomial_fit_map(taus, 3).dot(values), coefs, rtol=1e-4)
    assert_allclose(_polynomial_fit_map(np.zeros(1), 0), [[1.0]])


def test_savitzky_golay_positions_matches_scipy():
    rng = np.random.default_rng(11)
    X = np.cumsum(rng.normal(size=(50, 2)), axis=0)
    for window_length, polyorder, dt in [
        (1, 0, 1.0),
        (5, 2, 0.1),
        (11, 3, 0.01),
        (9, 8, 1.0),
        (21, 5, 0.001),
    ]:
        results = ptr.savitzky_golay_positions(X, window_length, polyorder, dt)
        for deriv, actual in enumerate(results):
            if deriv > polyorder:
                expected = np.zeros_like(X)
            else:
                expected = savgol_filter(
                    X,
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
                err_msg=f"{window_length}, {polyorder}, {dt}, {deriv}",
            )


def test_savitzky_golay_positions_causal():
    rng = np.random.default_rng(12)
    X = np.cumsum(rng.normal(size=(40, 3)), axis=0)
    for window_length, polyorder, dt in [
        (1, 0, 1.0),
        (4, 1, 0.1),
        (7, 2, 0.01),
        (10, 4, 0.5),
    ]:
        results = ptr.savitzky_golay_positions(
            X, window_length, polyorder, dt, mode="causal"
        )
        expected = _causal_reference(X, window_length, polyorder, dt)
        for deriv in range(3):
            scale = max(1.0, np.abs(expected[deriv]).max())
            assert_allclose(
                results[deriv],
                expected[deriv],
                atol=1e-9 * scale,
                err_msg=f"{window_length}, {polyorder}, {dt}, {deriv}",
            )
    # polynomials are reproduced exactly as soon as the order is reached
    t = np.arange(30) * 0.1
    X = np.column_stack((1.0 + 2.0 * t - t**2, 0.5 * t**2, np.ones_like(t)))
    X_smooth, V, A = ptr.savitzky_golay_positions(X, 6, 2, 0.1, mode="causal")
    assert_allclose(X_smooth, X, atol=1e-12)
    assert_allclose(
        V[2:], np.column_stack((2.0 - 2.0 * t, t, 0.0 * t))[2:], atol=1e-10
    )
    assert_allclose(A[2:], np.tile([-2.0, 1.0, 0.0], (28, 1)), atol=1e-9)
    # startup: first sample passes through, then finite differences
    assert_allclose(V[0], 0.0)
    assert_allclose(V[1], (X[1] - X[0]) / 0.1)
    assert_allclose(A[:2], 0.0)


def test_savitzky_golay_causal_does_not_use_future_samples():
    rng = np.random.default_rng(22)
    n_steps = 25
    X = rng.normal(size=(n_steps, 3))
    Q = np.array([pr.random_quaternion(rng) for _ in range(n_steps)])
    Q = np.array(
        [pr.quaternion_slerp(Q[0], q, 0.2, shortest_path=True) for q in Q]
    )
    A2Bs = ptr.transforms_from_exponential_coordinates(
        0.2 * rng.normal(size=(n_steps, 6))
    )
    P = np.hstack((X, Q))
    window_length, polyorder, dt = 7, 3, 0.1

    def run(X, Q, P, A2Bs):
        args = (window_length, polyorder, dt)
        return (
            ptr.savitzky_golay_positions(X, *args, mode="causal"),
            ptr.savitzky_golay_quaternions(Q, *args, mode="causal"),
            ptr.savitzky_golay_pqs(P, *args, mode="causal"),
            ptr.savitzky_golay_transforms(A2Bs, *args, mode="causal"),
            ptr.savitzky_golay_transforms(
                A2Bs, *args, mode="causal", twist_frame="body"
            ),
        )

    reference = run(X, Q, P, A2Bs)
    for i in range(n_steps - 1):
        # perturb all samples after sample i
        X2 = X.copy()
        X2[i + 1 :] += rng.normal(size=X2[i + 1 :].shape)
        Q2 = Q.copy()
        Q2[i + 1 :] = [pr.random_quaternion(rng) for _ in range(i + 1, n_steps)]
        P2 = np.hstack((X2, Q2))
        A2Bs2 = A2Bs.copy()
        A2Bs2[i + 1 :] = ptr.transforms_from_exponential_coordinates(
            rng.normal(size=(n_steps - i - 1, 6))
        )
        perturbed = run(X2, Q2, P2, A2Bs2)
        for ref_outputs, outputs in zip(reference, perturbed, strict=True):
            for ref, out in zip(ref_outputs, outputs, strict=True):
                assert_allclose(out[: i + 1], ref[: i + 1], err_msg=f"i={i}")


def test_savitzky_golay_quaternions_causal():
    rng = np.random.default_rng(13)
    dt = 0.01
    t = np.arange(200) * dt
    lambda0 = rng.normal(size=3)
    lambda1 = rng.normal(size=3)
    Q, omegas_expected = _sine_trajectory(t, lambda0, lambda1, 0.3, 1.0)

    # constant angular velocity: exact
    omega = np.array([0.3, -0.5, 0.8])
    Q_const = _constant_velocity_quaternions(Q[0], omega, dt, 30)
    Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
        Q_const, 8, 2, dt, mode="causal"
    )
    assert_allclose(Q_smooth, Q_const, atol=1e-12)
    # the first sample has zero velocity, then it is exact
    assert_allclose(omegas[0], 0.0)
    assert_allclose(omegas[1:], np.tile(omega, (29, 1)), atol=1e-9)
    assert_allclose(omega_dots, 0.0, atol=1e-7)

    # smooth trajectory: accurate without delay
    Q_smooth, omegas, _ = ptr.savitzky_golay_quaternions(
        Q, 9, 4, dt, mode="causal"
    )
    assert_allclose(Q_smooth, Q, atol=1e-7)
    # after the startup phase with reduced polynomial order
    assert_allclose(omegas[8:], omegas_expected[8:], atol=1e-3)

    # reference implementation per window
    noise = rng.normal(scale=0.05, size=(len(Q), 3))
    Q_noisy = np.array(
        [
            pr.concatenate_quaternions(
                pr.quaternion_from_compact_axis_angle(e), q
            )
            for e, q in zip(noise, Q, strict=True)
        ]
    )
    window_length, polyorder = 6, 2
    Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
        Q_noisy, window_length, polyorder, dt, mode="causal"
    )
    for i in [0, 1, 3, window_length - 1, 50, len(Q) - 1]:
        end = i
        rhos = np.array(
            [
                pr.compact_axis_angle_from_quaternion(
                    pr.concatenate_quaternions(
                        Q_noisy[j], pr.q_conj(Q_noisy[end])
                    )
                )
                for j in range(max(0, i - window_length + 1), i + 1)
            ]
        )
        rho, rho_dot, rho_ddot = _causal_fit(rhos, polyorder, dt)
        q_expected = pr.concatenate_quaternions(
            pr.quaternion_from_compact_axis_angle(rho), Q_noisy[end]
        )
        assert_allclose(
            pr.matrix_from_quaternion(Q_smooth[i]),
            pr.matrix_from_quaternion(q_expected),
            atol=1e-12,
        )
        J = pr.left_jacobian_SO3(rho)
        assert_allclose(omegas[i], J.dot(rho_dot), atol=1e-9)
        h = 1e-6
        dJ = (
            pr.left_jacobian_SO3(rho + h * rho_dot)
            - pr.left_jacobian_SO3(rho - h * rho_dot)
        ) / (2.0 * h)
        assert_allclose(
            omega_dots[i],
            dJ.dot(rho_dot) + J.dot(rho_ddot),
            rtol=1e-6,
            atol=1e-6,
        )


def test_savitzky_golay_pqs_causal():
    rng = np.random.default_rng(14)
    P = np.hstack(
        (
            np.cumsum(rng.normal(size=(30, 3)), axis=0),
            _constant_velocity_quaternions(
                pr.random_quaternion(rng), np.array([0.1, 0.2, -0.3]), 0.1, 30
            ),
        )
    )
    P_smooth, velocities, accelerations = ptr.savitzky_golay_pqs(
        P, 6, 2, 0.1, mode="causal"
    )
    X_smooth, x_dots, x_ddots = ptr.savitzky_golay_positions(
        P[:, :3], 6, 2, 0.1, mode="causal"
    )
    Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
        P[:, 3:], 6, 2, 0.1, mode="causal"
    )
    assert_allclose(P_smooth, np.hstack((X_smooth, Q_smooth)))
    assert_allclose(velocities, np.hstack((x_dots, omegas)))
    assert_allclose(accelerations, np.hstack((x_ddots, omega_dots)))


def _random_exponential_coordinates(rng, angle, n):
    Sthetas = rng.normal(size=(n, 6))
    norms = np.linalg.norm(Sthetas[:, :3], axis=1)[:, np.newaxis]
    Sthetas[:, :3] *= angle / norms
    return Sthetas


SE3_TEST_ANGLES = [
    0.0,
    1e-9,
    1e-4,
    0.5 * _SERIES_CUTOFF,
    0.999 * _SE3_SERIES_CUTOFF,
    1.001 * _SE3_SERIES_CUTOFF,
    1.0,
    2.0,
    3.1,
]


def test_left_jacobians_SE3():
    rng = np.random.default_rng(15)
    for angle in SE3_TEST_ANGLES:
        Sthetas = _random_exponential_coordinates(rng, angle, 5)
        J_expected = np.array([pt.left_jacobian_SE3(s) for s in Sthetas])
        assert_allclose(
            _left_jacobians_SE3(Sthetas),
            J_expected,
            atol=1e-13,
            err_msg=f"angle={angle}",
        )


def test_left_jacobians_SE3_directional_derivatives():
    rng = np.random.default_rng(16)
    h = 1e-6
    for angle in SE3_TEST_ANGLES:
        Sthetas = _random_exponential_coordinates(rng, angle, 5)
        Z = rng.normal(size=(5, 6))
        dJ = _left_jacobians_SE3_directional_derivatives(Sthetas, Z)
        dJ_expected = np.array(
            [
                (
                    pt.left_jacobian_SE3(s + h * z)
                    - pt.left_jacobian_SE3(s - h * z)
                )
                / (2.0 * h)
                for s, z in zip(Sthetas, Z, strict=True)
            ]
        )
        assert_allclose(dJ, dJ_expected, atol=1e-8, err_msg=f"angle={angle}")
        # block structure: [[dJ_SO3, 0], [dQ, dJ_SO3]]
        dJ_SO3 = _left_jacobians_SO3_directional_derivatives(
            Sthetas[:, :3], Z[:, :3]
        )
        assert_allclose(dJ[:, :3, :3], dJ_SO3, atol=1e-14)
        assert_allclose(dJ[:, 3:, 3:], dJ_SO3, atol=1e-14)
        assert_allclose(dJ[:, :3, 3:], 0.0, atol=1e-14)
    # derivative in its own direction: d/dt J(t a) a = 0
    a = np.array([[0.3, -1.2, 0.7, 0.5, 2.0, -1.0]])
    assert_allclose(
        _left_jacobians_SE3_directional_derivatives(a, a)[0].dot(a[0]),
        np.zeros(6),
        atol=1e-14,
    )


def _sine_trajectory_SE3(t, lambda0, lambda1, amplitude, frequency):
    """Pose trajectory T(t) = exp(phi(t)) with spatial twists."""
    w = 2.0 * np.pi * frequency
    phis = lambda0 + lambda1 * amplitude * np.sin(w * t)[:, np.newaxis]
    phi_dots = lambda1 * amplitude * w * np.cos(w * t)[:, np.newaxis]
    A2Bs = ptr.transforms_from_exponential_coordinates(phis)
    twists = np.array(
        [
            pt.left_jacobian_SE3(p).dot(pd)
            for p, pd in zip(phis, phi_dots, strict=True)
        ]
    )
    return A2Bs, twists


def _body_twists(A2Bs, twists):
    return np.array(
        [
            pt.adjoint_from_transform(pt.invert_transform(A2B)).dot(V)
            for A2B, V in zip(A2Bs, twists, strict=True)
        ]
    )


def test_savitzky_golay_transforms_constant_twist():
    rng = np.random.default_rng(17)
    A2B0 = pt.random_transform(rng)
    twist = np.array([0.3, -0.5, 0.8, 1.0, -2.0, 0.5])
    dt = 0.02
    A2Bs = (
        ptr.transforms_from_exponential_coordinates(
            np.arange(40)[:, np.newaxis] * dt * twist
        )
        @ A2B0
    )
    for mode in ["centered", "causal"]:
        for window_length, polyorder in [(1, 0), (3, 1), (7, 2), (11, 4)]:
            err_msg = f"{mode}, {window_length}, {polyorder}"
            A2Bs_smooth, twists, twist_dots = ptr.savitzky_golay_transforms(
                A2Bs, window_length, polyorder, dt, mode=mode
            )
            assert_allclose(A2Bs_smooth, A2Bs, atol=1e-12, err_msg=err_msg)
            expected = np.tile(
                twist if polyorder > 0 else np.zeros(6), (len(A2Bs), 1)
            )
            if mode == "causal":
                # the first sample of causal mode has zero velocity
                expected[0] = 0.0
            assert_allclose(
                twists,
                expected,
                atol=1e-9,
                err_msg=err_msg,
            )
            assert_allclose(twist_dots, 0.0, atol=1e-6, err_msg=err_msg)

            # body twists: V_b = Ad_{T^-1} V_s, V_b' = Ad_{T^-1} V_s'
            _, body_twists, body_twist_dots = ptr.savitzky_golay_transforms(
                A2Bs, window_length, polyorder, dt, mode, twist_frame="body"
            )
            assert_allclose(
                body_twists,
                _body_twists(A2Bs, twists),
                atol=1e-9,
                err_msg=err_msg,
            )
            assert_allclose(body_twist_dots, 0.0, atol=1e-6, err_msg=err_msg)


def test_savitzky_golay_transforms_velocity_ground_truth():
    rng = np.random.default_rng(18)
    dt = 0.005
    t = np.arange(401) * dt
    lambda0 = rng.normal(size=6)
    lambda1 = rng.normal(size=6)
    args = (lambda0, lambda1, 0.3, 1.0)
    A2Bs, twists_expected = _sine_trajectory_SE3(t, *args)
    _, twists_plus = _sine_trajectory_SE3(t + 1e-5, *args)
    _, twists_minus = _sine_trajectory_SE3(t - 1e-5, *args)
    twist_dots_expected = (twists_plus - twists_minus) / 2e-5

    for mode in ["centered", "causal"]:
        A2Bs_smooth, twists, twist_dots = ptr.savitzky_golay_transforms(
            A2Bs, 9, 4, dt, mode=mode
        )
        assert_allclose(A2Bs_smooth, A2Bs, atol=1e-7, err_msg=mode)
        # reduced order during startup in causal mode
        s = slice(8, None) if mode == "causal" else slice(None)
        assert_allclose(twists[s], twists_expected[s], atol=1e-3, err_msg=mode)
        assert_allclose(
            twist_dots[s], twist_dots_expected[s], atol=5e-2, err_msg=mode
        )
        # linear part of the spatial twist is p_dot - omega x p
        p = A2Bs[:, :3, 3]
        p_dots = np.gradient(p, dt, axis=0)
        assert_allclose(
            twists[8:-1, 3:],
            p_dots[8:-1] - np.cross(twists[8:-1, :3], p[8:-1]),
            atol=5e-3,
        )
        _, body_twists, body_twist_dots = ptr.savitzky_golay_transforms(
            A2Bs, 9, 4, dt, mode=mode, twist_frame="body"
        )
        assert_allclose(
            body_twists, _body_twists(A2Bs_smooth, twists), atol=1e-12
        )
        assert_allclose(
            body_twist_dots,
            _body_twists(A2Bs_smooth, twist_dots),
            atol=1e-10,
        )


def test_savitzky_golay_transforms_reference_implementation():
    rng = np.random.default_rng(19)
    dt = 0.02
    t = np.arange(30) * dt
    A2Bs, _ = _sine_trajectory_SE3(
        t, rng.normal(size=6), rng.normal(size=6), 0.5, 1.0
    )
    noise = rng.normal(scale=0.05, size=(len(A2Bs), 6))
    A2Bs = ptr.transforms_from_exponential_coordinates(noise) @ A2Bs
    for mode, window_length, polyorder in [
        ("centered", 7, 2),
        ("centered", 11, 3),
        ("causal", 6, 3),
    ]:
        A2Bs_smooth, twists, twist_dots = ptr.savitzky_golay_transforms(
            A2Bs, window_length, polyorder, dt, mode=mode
        )
        if mode == "centered":
            anchor_offset = window_length // 2
        else:
            anchor_offset = window_length - 1
        for c in range(anchor_offset, len(A2Bs) - window_length + 1):
            T_c_inv = pt.invert_transform(A2Bs[c])
            A = []
            b = []
            for i in range(
                c - anchor_offset, c - anchor_offset + window_length
            ):
                tau = (i - c) * dt
                A.append(
                    np.hstack(
                        [
                            tau**k / math.factorial(k) * np.eye(6)
                            for k in range(polyorder + 1)
                        ]
                    )
                )
                b.append(
                    pt.exponential_coordinates_from_transform(
                        A2Bs[i].dot(T_c_inv)
                    )
                )
            rho = np.linalg.lstsq(np.vstack(A), np.hstack(b), rcond=None)[0]
            rho = np.hstack((rho, np.zeros(18))).reshape(-1, 6)
            J = pt.left_jacobian_SE3(rho[0])
            h = 1e-6
            dJ = (
                pt.left_jacobian_SE3(rho[0] + h * rho[1])
                - pt.left_jacobian_SE3(rho[0] - h * rho[1])
            ) / (2.0 * h)
            assert_allclose(
                A2Bs_smooth[c],
                pt.transform_from_exponential_coordinates(rho[0]).dot(A2Bs[c]),
                atol=1e-12,
            )
            assert_allclose(twists[c], J.dot(rho[1]), atol=1e-9)
            assert_allclose(
                twist_dots[c],
                dJ.dot(rho[1]) + J.dot(rho[2]),
                rtol=1e-6,
                atol=1e-5,
            )


def test_savitzky_golay_transforms_noise_and_invariance():
    rng = np.random.default_rng(20)
    dt = 0.01
    t = np.arange(200) * dt
    A2Bs, twists_expected = _sine_trajectory_SE3(
        t, rng.normal(size=6), rng.normal(size=6), 0.5, 0.5
    )
    noise = rng.normal(scale=0.02, size=(len(A2Bs), 6))
    A2Bs_noisy = ptr.transforms_from_exponential_coordinates(noise) @ A2Bs
    A2Bs_smooth, twists, _ = ptr.savitzky_golay_transforms(
        A2Bs_noisy, 31, 3, dt
    )

    def errors(A2Bs1, A2Bs2):
        return np.linalg.norm(
            ptr.exponential_coordinates_from_transforms(
                A2Bs1 @ ptr.invert_transforms(A2Bs2)
            ),
            axis=1,
        )

    assert np.mean(errors(A2Bs_smooth, A2Bs)) < 0.5 * np.mean(
        errors(A2Bs_noisy, A2Bs)
    )
    # much better than central finite differences
    twists_fd = ptr.exponential_coordinates_from_transforms(
        A2Bs_noisy[2:] @ ptr.invert_transforms(A2Bs_noisy[:-2])
    ) / (2.0 * dt)
    sg_errors = np.linalg.norm(twists - twists_expected, axis=1)[1:-1]
    fd_errors = np.linalg.norm(twists_fd - twists_expected[1:-1], axis=1)
    assert np.median(sg_errors) < 0.1 * np.median(fd_errors)

    # change of the global frame: poses transform from the left, spatial
    # twists with the adjoint
    C2B = pt.random_transform(rng)
    A2Bs_smooth2, twists2, twist_dots2 = ptr.savitzky_golay_transforms(
        C2B @ A2Bs_noisy, 31, 3, dt
    )
    _, _, twist_dots = ptr.savitzky_golay_transforms(A2Bs_noisy, 31, 3, dt)
    assert_allclose(A2Bs_smooth2, C2B @ A2Bs_smooth, atol=1e-10)
    Ad = pt.adjoint_from_transform(C2B)
    assert_allclose(twists2, twists @ Ad.T, atol=1e-8)
    assert_allclose(twist_dots2, twist_dots @ Ad.T, atol=1e-6)


def test_savitzky_golay_transforms_pure_rotation_and_translation():
    rng = np.random.default_rng(21)
    dt = 0.01
    t = np.arange(60) * dt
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
    # pure rotations: same as on SO(3)
    A2Bs = np.tile(np.eye(4), (len(Q), 1, 1))
    A2Bs[:, :3, :3] = [pr.matrix_from_quaternion(q) for q in Q]
    for mode, window_length in [("centered", 9), ("causal", 8)]:
        A2Bs_smooth, twists, twist_dots = ptr.savitzky_golay_transforms(
            A2Bs, window_length, 3, dt, mode=mode
        )
        Q_smooth, omegas, omega_dots = ptr.savitzky_golay_quaternions(
            Q, window_length, 3, dt, mode=mode
        )
        assert_allclose(
            A2Bs_smooth[:, :3, :3],
            [pr.matrix_from_quaternion(q) for q in Q_smooth],
            atol=1e-12,
        )
        assert_allclose(A2Bs_smooth[:, :3, 3], 0.0, atol=1e-12)
        assert_allclose(twists[:, :3], omegas, atol=1e-9)
        assert_allclose(twists[:, 3:], 0.0, atol=1e-9)
        assert_allclose(twist_dots[:, :3], omega_dots, atol=1e-6)

    # pure translations: same as on R^3
    X = np.cumsum(rng.normal(size=(60, 3)), axis=0)
    A2Bs = np.tile(np.eye(4), (len(X), 1, 1))
    A2Bs[:, :3, 3] = X
    for mode, window_length in [("centered", 9), ("causal", 8)]:
        A2Bs_smooth, twists, twist_dots = ptr.savitzky_golay_transforms(
            A2Bs, window_length, 3, dt, mode=mode
        )
        X_smooth, V, A = ptr.savitzky_golay_positions(
            X, window_length, 3, dt, mode=mode
        )
        assert_allclose(A2Bs_smooth[:, :3, 3], X_smooth, atol=1e-10)
        assert_allclose(twists[:, 3:], V, atol=1e-8)
        assert_allclose(twist_dots[:, 3:], A, atol=1e-5)
        assert_allclose(twists[:, :3], 0.0)


def test_savitzky_golay_transforms_unit_of_length():
    rng = np.random.default_rng(42)
    A2Bs = ptr.random_trajectories(rng, n_trajectories=1, n_steps=60)[0]
    A2Bs[:, :3, 3] += rng.normal(scale=0.05, size=(60, 3))
    scale = 1000.0
    A2Bs_scaled = A2Bs.copy()
    A2Bs_scaled[:, :3, 3] *= scale
    for mode in ["centered", "causal"]:
        for twist_frame in ["spatial", "body"]:
            A2Bs_smooth, twists, twist_derivatives = (
                ptr.savitzky_golay_transforms(
                    A2Bs, 11, 3, 0.1, mode=mode, twist_frame=twist_frame
                )
            )
            A2Bs_smooth2, twists2, twist_derivatives2 = (
                ptr.savitzky_golay_transforms(
                    A2Bs_scaled,
                    11,
                    3,
                    0.1,
                    mode=mode,
                    twist_frame=twist_frame,
                )
            )
            assert_array_almost_equal(
                A2Bs_smooth[:, :3, :3], A2Bs_smooth2[:, :3, :3]
            )
            assert_array_almost_equal(
                A2Bs_smooth[:, :3, 3], A2Bs_smooth2[:, :3, 3] / scale
            )
            assert_array_almost_equal(twists[:, :3], twists2[:, :3])
            assert_array_almost_equal(twists[:, 3:], twists2[:, 3:] / scale)
            assert_array_almost_equal(
                twist_derivatives[:, 3:], twist_derivatives2[:, 3:] / scale
            )
