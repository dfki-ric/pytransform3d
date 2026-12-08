import numpy as np
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_almost_equal,
    assert_array_equal,
)
from scipy.linalg import expm

import pytransform3d.batch_rotations as pbr
import pytransform3d.rotations as pr
import pytransform3d.trajectories as ptr
import pytransform3d.transformations as pt


def se3_generator_matrix(coordinates):
    wx, wy, wz, vx, vy, vz = coordinates
    return np.array(
        [[0, -wz, wy, vx], [wz, 0, -wx, vy], [-wy, wx, 0, vz], [0, 0, 0, 0]],
        dtype=float,
    )


def test_invert_transforms_0dims():
    rng = np.random.default_rng(0)
    A2B = pt.random_transform(rng)
    B2A = pt.invert_transform(A2B)
    assert_array_almost_equal(B2A, ptr.invert_transforms(A2B))


def test_invert_transforms_1dims():
    rng = np.random.default_rng(1)
    A2Bs = np.empty((3, 4, 4))
    B2As = np.empty((3, 4, 4))
    for i in range(len(A2Bs)):
        A2Bs[i] = pt.random_transform(rng)
        B2As[i] = pt.invert_transform(A2Bs[i])
    assert_array_almost_equal(B2As, ptr.invert_transforms(A2Bs))


def test_invert_transforms_2dims():
    rng = np.random.default_rng(1)
    A2Bs = np.empty((9, 4, 4))
    B2As = np.empty((9, 4, 4))
    for i in range(len(A2Bs)):
        A2Bs[i] = pt.random_transform(rng)
        B2As[i] = pt.invert_transform(A2Bs[i])
    assert_array_almost_equal(
        B2As.reshape(3, 3, 4, 4),
        ptr.invert_transforms(A2Bs.reshape(3, 3, 4, 4)),
    )


def test_concat_one_to_many():
    rng = np.random.default_rng(482)
    A2B = pt.random_transform(rng)
    B2C = pt.random_transform(rng)
    A2C = pt.concat(A2B, B2C)
    assert_array_almost_equal(A2C, ptr.concat_one_to_many(A2B, [B2C])[0])

    B2Cs = [pt.random_transform(rng) for _ in range(5)]
    A2Cs = [pt.concat(A2B, B2C) for B2C in B2Cs]
    assert_array_almost_equal(A2Cs, ptr.concat_one_to_many(A2B, B2Cs))


def test_concat_many_to_one():
    rng = np.random.default_rng(482)
    A2B = pt.random_transform(rng)
    B2C = pt.random_transform(rng)
    A2C = pt.concat(A2B, B2C)
    assert_array_almost_equal(A2C, ptr.concat_many_to_one([A2B], B2C)[0])

    A2Bs = [pt.random_transform(rng) for _ in range(5)]
    A2Cs = [pt.concat(A2B, B2C) for A2B in A2Bs]
    assert_array_almost_equal(A2Cs, ptr.concat_many_to_one(A2Bs, B2C))


def test_concat_dynamic():
    rng = np.random.default_rng(84320)
    n_rotations = 5
    A2Bs = np.stack([pt.random_transform(rng) for _ in range(n_rotations)])
    B2Cs = np.stack([pt.random_transform(rng) for _ in range(n_rotations)])
    A2Cs = ptr.concat_dynamic(A2Bs, B2Cs)

    for i in range(len(A2Cs)):
        # check n_rotations - n_rotations case
        assert_array_almost_equal(A2Cs[i], pt.concat(A2Bs[i], B2Cs[i]))
        # check 1 - 1 case
        assert_array_almost_equal(A2Cs[i], ptr.concat_dynamic(A2Bs[i], B2Cs[i]))
    # check 1 - n_rotations case
    assert_array_almost_equal(
        ptr.concat_dynamic(A2Bs[0], B2Cs), ptr.concat_one_to_many(A2Bs[0], B2Cs)
    )
    # check n_rotations - 1 case
    assert_array_almost_equal(
        ptr.concat_dynamic(A2Bs, B2Cs[0]), ptr.concat_many_to_one(A2Bs, B2Cs[0])
    )

    with pytest.raises(ValueError, match="Expected ndim 2 or 3"):
        ptr.concat_dynamic(A2Bs, B2Cs[np.newaxis])
    with pytest.raises(ValueError, match="Expected ndim 2 or 3"):
        ptr.concat_dynamic(A2Bs[np.newaxis], B2Cs)


def test_concat_many_to_many():
    rng = np.random.default_rng(84320)
    n_rotations = 5
    A2Bs = np.stack([pt.random_transform(rng) for _ in range(n_rotations)])
    B2Cs = np.stack([pt.random_transform(rng) for _ in range(n_rotations)])
    A2Cs = ptr.concat_many_to_many(A2Bs, B2Cs)
    for i in range(len(A2Bs)):
        assert_array_almost_equal(A2Cs[i], pt.concat(A2Bs[i], B2Cs[i]))

    with pytest.raises(ValueError):
        ptr.concat_many_to_many(A2Bs, B2Cs[:-1])

    with pytest.raises(ValueError):
        ptr.concat_many_to_many(A2Bs, B2Cs[0])


def test_transforms_from_pqs_0dims():
    rng = np.random.default_rng(0)
    pq = np.empty(7)
    pq[:3] = rng.standard_normal(size=3)
    pq[3:] = pr.random_quaternion(rng)
    A2B = ptr.transforms_from_pqs(pq, False)
    assert_array_almost_equal(A2B, pt.transform_from_pq(pq))


def test_transforms_from_pqs_1dim():
    P = np.empty((10, 7))
    rng = np.random.default_rng(0)
    P[:, :3] = rng.standard_normal(size=(len(P), 3))
    P[:, 3:] = pbr.norm_vectors(rng.standard_normal(size=(len(P), 4)))

    H = ptr.transforms_from_pqs(P)
    P2 = ptr.pqs_from_transforms(H)

    assert_array_almost_equal(P[:, :3], H[:, :3, 3])
    assert_array_almost_equal(P[:, :3], P2[:, :3])

    for t in range(len(P)):
        pr.assert_quaternion_equal(
            P[t, 3:], pr.quaternion_from_matrix(H[t, :3, :3])
        )
        pr.assert_quaternion_equal(P[t, 3:], P2[t, 3:])


def test_transforms_from_pqs_4dims():
    rng = np.random.default_rng(0)
    P = rng.standard_normal(size=(2, 3, 4, 5, 7))
    P[..., 3:] = pbr.norm_vectors(P[..., 3:])

    H = ptr.transforms_from_pqs(P)
    P2 = ptr.pqs_from_transforms(H)

    assert_array_almost_equal(P[..., :3], H[..., :3, 3])
    assert_array_almost_equal(P[..., :3], P2[..., :3])


def test_transforms_from_exponential_coordinates():
    A2B = np.eye(4)
    Stheta = pt.exponential_coordinates_from_transform(A2B)
    assert_array_almost_equal(Stheta, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    A2B2 = ptr.transforms_from_exponential_coordinates(Stheta[np.newaxis])[0]
    assert_array_almost_equal(A2B, A2B2)
    A2B2 = ptr.transforms_from_exponential_coordinates(Stheta)
    assert_array_almost_equal(A2B, A2B2)
    A2B2 = ptr.transforms_from_exponential_coordinates([[Stheta], [Stheta]])[
        0, 0
    ]
    assert_array_almost_equal(A2B, A2B2)

    A2B = pt.translate_transform(np.eye(4), [1.0, 5.0, 0.0])
    Stheta = pt.exponential_coordinates_from_transform(A2B)
    assert_array_almost_equal(Stheta, [0.0, 0.0, 0.0, 1.0, 5.0, 0.0])
    A2B2 = ptr.transforms_from_exponential_coordinates(Stheta[np.newaxis])[0]
    assert_array_almost_equal(A2B, A2B2)
    A2B2 = ptr.transforms_from_exponential_coordinates(Stheta)
    assert_array_almost_equal(A2B, A2B2)
    A2B2 = ptr.transforms_from_exponential_coordinates([[Stheta], [Stheta]])[
        0, 0
    ]
    assert_array_almost_equal(A2B, A2B2)

    A2B = pt.rotate_transform(
        np.eye(4), pr.active_matrix_from_angle(2, 0.5 * np.pi)
    )
    Stheta = pt.exponential_coordinates_from_transform(A2B)
    assert_array_almost_equal(Stheta, [0.0, 0.0, 0.5 * np.pi, 0.0, 0.0, 0.0])
    A2B2 = ptr.transforms_from_exponential_coordinates(Stheta[np.newaxis])[0]
    assert_array_almost_equal(A2B, A2B2)
    A2B2 = ptr.transforms_from_exponential_coordinates(Stheta)
    assert_array_almost_equal(A2B, A2B2)
    A2B2 = ptr.transforms_from_exponential_coordinates([[Stheta], [Stheta]])[
        0, 0
    ]
    assert_array_almost_equal(A2B, A2B2)

    rng = np.random.default_rng(53)
    for _ in range(5):
        A2B = pt.random_transform(rng)
        Stheta = pt.exponential_coordinates_from_transform(A2B)
        A2B2 = ptr.transforms_from_exponential_coordinates(Stheta[np.newaxis])[
            0
        ]
        assert_array_almost_equal(A2B, A2B2)
        A2B2 = ptr.transforms_from_exponential_coordinates(Stheta)
        assert_array_almost_equal(A2B, A2B2)
        A2B2 = ptr.transforms_from_exponential_coordinates(
            [[Stheta], [Stheta]]
        )[0, 0]
        assert_array_almost_equal(A2B, A2B2)


def test_transforms_from_exponential_coordinates_small_angles():
    for angle in [1e-12, 1e-8, 1e-6, 1e-4, 0.1, 1.0]:
        Sthetas = np.array(
            [
                [0.0, 0.0, angle, 1.0, 2.0, 3.0],
                [angle, 0.0, 0.0, -2.0, 1.0, 0.5],
            ]
        )
        A2Bs = ptr.transforms_from_exponential_coordinates(Sthetas)
        for Stheta, A2B in zip(Sthetas, A2Bs, strict=True):
            assert_allclose(
                A2B, expm(se3_generator_matrix(Stheta)), rtol=0, atol=1e-14
            )
            assert_allclose(
                A2B,
                pt.transform_from_exponential_coordinates(Stheta),
                rtol=0,
                atol=1e-14,
            )


def test_transforms_from_exponential_coordinates_mixed_zero_and_small():
    Sthetas = np.zeros((2, 3, 6))
    Sthetas[..., 3:] = [1.0, 2.0, 3.0]
    Sthetas[0, 1, 2] = 1e-8
    A2Bs = ptr.transforms_from_exponential_coordinates(Sthetas)
    assert_allclose(A2Bs[0, 0, :3, 3], [1, 2, 3])
    assert_allclose(
        A2Bs[0, 1, :3, 3], [1 - 1e-8, 2 + 0.5e-8, 3], rtol=0, atol=2e-14
    )


def test_exponential_coordinates_from_transforms_0dims():
    rng = np.random.default_rng(842)
    Sthetas = rng.standard_normal(size=6)
    H = ptr.transforms_from_exponential_coordinates(Sthetas)
    Sthetas2 = ptr.exponential_coordinates_from_transforms(H)
    H2 = ptr.transforms_from_exponential_coordinates(Sthetas2)
    assert_array_almost_equal(H, H2)


def test_exponential_coordinates_from_transforms_2dims():
    rng = np.random.default_rng(843)
    Sthetas = rng.standard_normal(size=(4, 4, 6))
    H = ptr.transforms_from_exponential_coordinates(Sthetas)
    Sthetas2 = ptr.exponential_coordinates_from_transforms(H)
    H2 = ptr.transforms_from_exponential_coordinates(Sthetas2)
    assert_array_almost_equal(H, H2)


def test_exponential_coordinates_from_transforms_small_angle():
    for angle in [
        1e-4,
        1e-6,
        1e-8,
        1e-10,
        1e-16,
        1e-100,
    ]:
        msg = f"angle={angle}"
        axis = np.array([1.0, 2.0, 3.0])
        axis /= np.linalg.norm(axis)
        A2B = pt.transform_from(
            pr.matrix_from_axis_angle(np.r_[axis, angle]), [1.0, 2.0, 3.0]
        )
        expected = pt.exponential_coordinates_from_transform(A2B)
        np.testing.assert_allclose(
            expected[:3], axis * angle, rtol=1e-12, err_msg=msg
        )

        # 0D
        Stheta = ptr.exponential_coordinates_from_transforms(A2B)
        np.testing.assert_allclose(
            Stheta, expected, rtol=1e-12, atol=1e-15, err_msg=msg
        )

        # 1D
        Sthetas = ptr.exponential_coordinates_from_transforms(
            np.array([A2B, A2B])
        )
        np.testing.assert_allclose(
            Sthetas, [expected, expected], rtol=1e-12, atol=1e-15, err_msg=msg
        )


def test_exponential_coordinates_from_transforms_no_rotation():
    A2Bs = np.array([np.eye(4), pt.transform_from(np.eye(3), [1.0, 2.0, 3.0])])
    with np.errstate(all="raise"):
        Sthetas = ptr.exponential_coordinates_from_transforms(A2Bs)
    assert_array_almost_equal(
        Sthetas, [[0.0] * 6, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]]
    )


def test_dual_quaternions_from_pqs_0dims():
    rng = np.random.default_rng(844)
    pq = rng.standard_normal(size=7)
    pq[3:] /= np.linalg.norm(pq[3:], axis=-1)[..., np.newaxis]
    dq = ptr.dual_quaternions_from_pqs(pq)
    pq2 = ptr.pqs_from_dual_quaternions(dq)
    assert_array_almost_equal(pq[:3], pq2[:3])
    pr.assert_quaternion_equal(pq[3:], pq2[3:])


def test_dual_quaternions_from_pqs_1dim():
    rng = np.random.default_rng(845)
    pqs = rng.standard_normal(size=(20, 7))
    pqs[..., 3:] /= np.linalg.norm(pqs[..., 3:], axis=-1)[..., np.newaxis]
    dqs = ptr.dual_quaternions_from_pqs(pqs)
    pqs2 = ptr.pqs_from_dual_quaternions(dqs)
    for pq, pq2 in zip(pqs, pqs2, strict=True):
        assert_array_almost_equal(pq[:3], pq2[:3])
        pr.assert_quaternion_equal(pq[3:], pq2[3:])


def test_dual_quaternions_from_pqs_2dims():
    rng = np.random.default_rng(846)
    pqs = rng.standard_normal(size=(5, 5, 7))
    pqs[..., 3:] /= np.linalg.norm(pqs[..., 3:], axis=-1)[..., np.newaxis]
    dqs = ptr.dual_quaternions_from_pqs(pqs)
    pqs2 = ptr.pqs_from_dual_quaternions(dqs)
    for pq, pq2 in zip(pqs.reshape(-1, 7), pqs2.reshape(-1, 7), strict=True):
        assert_array_almost_equal(pq[:3], pq2[:3])
        pr.assert_quaternion_equal(pq[3:], pq2[3:])


def test_batch_concatenate_dual_quaternions_0dims():
    rng = np.random.default_rng(847)
    pqs = rng.standard_normal(size=(2, 7))
    pqs[..., 3:] /= np.linalg.norm(pqs[..., 3:], axis=-1)[..., np.newaxis]
    dqs = ptr.dual_quaternions_from_pqs(pqs)
    dq1 = dqs[0]
    dq2 = dqs[1]

    assert_array_almost_equal(
        ptr.batch_concatenate_dual_quaternions(dq1, dq2),
        pt.concatenate_dual_quaternions(dq1, dq2),
    )


def test_batch_concatenate_dual_quaternions_2dims():
    rng = np.random.default_rng(848)
    pqs = rng.standard_normal(size=(2, 2, 2, 7))
    pqs[..., 3:] /= np.linalg.norm(pqs[..., 3:], axis=-1)[..., np.newaxis]
    dqs = ptr.dual_quaternions_from_pqs(pqs)
    dqs1 = dqs[0]
    dqs2 = dqs[1]

    dqs_result = ptr.batch_concatenate_dual_quaternions(dqs1, dqs2)
    for dq_result, dq1, dq2 in zip(
        dqs_result.reshape(-1, 8),
        dqs1.reshape(-1, 8),
        dqs2.reshape(-1, 8),
        strict=True,
    ):
        assert_array_almost_equal(
            pt.concatenate_dual_quaternions(dq1, dq2), dq_result
        )


def test_batch_dual_quaternion_vector_product_0dims():
    rng = np.random.default_rng(849)
    pq = rng.standard_normal(size=7)
    pq[3:] /= np.linalg.norm(pq[3:], axis=-1)[..., np.newaxis]
    dq = ptr.dual_quaternions_from_pqs(pq)
    v = rng.standard_normal(size=3)

    assert_array_almost_equal(
        ptr.batch_dq_prod_vector(dq, v), pt.dq_prod_vector(dq, v)
    )


def test_batch_dual_quaternion_vector_product_2dims():
    rng = np.random.default_rng(850)
    pqs = rng.standard_normal(size=(3, 4, 7))
    pqs[..., 3:] /= np.linalg.norm(pqs[..., 3:], axis=-1)[..., np.newaxis]
    dqs = ptr.dual_quaternions_from_pqs(pqs)
    V = rng.standard_normal(size=(3, 4, 3))

    V_transformed = ptr.batch_dq_prod_vector(dqs, V)
    assert V_transformed.shape == (3, 4, 3)
    for v_t, dq, v in zip(
        V_transformed.reshape(-1, 3),
        dqs.reshape(-1, 8),
        V.reshape(-1, 3),
        strict=True,
    ):
        assert_array_almost_equal(v_t, pt.dq_prod_vector(dq, v))


def test_batch_conversions_dual_quaternions_transforms_0dims():
    rng = np.random.default_rng(851)
    pq = rng.standard_normal(size=7)
    pq[3:] /= np.linalg.norm(pq[3:], axis=-1)[..., np.newaxis]
    dq = ptr.dual_quaternions_from_pqs(pq)

    A2B = ptr.transforms_from_dual_quaternions(dq)
    dq2 = ptr.dual_quaternions_from_transforms(A2B)
    pt.assert_unit_dual_quaternion_equal(dq, dq2)
    A2B2 = ptr.transforms_from_dual_quaternions(dq2)
    assert_array_almost_equal(A2B, A2B2)


def test_batch_conversions_dual_quaternions_transforms_3dims():
    rng = np.random.default_rng(852)
    pqs = rng.standard_normal(size=(3, 4, 5, 7))
    pqs[..., 3:] /= np.linalg.norm(pqs[..., 3:], axis=-1)[..., np.newaxis]
    dqs = ptr.dual_quaternions_from_pqs(pqs)

    A2Bs = ptr.transforms_from_dual_quaternions(dqs)
    dqs2 = ptr.dual_quaternions_from_transforms(A2Bs)
    for dq1, dq2 in zip(dqs.reshape(-1, 8), dqs2.reshape(-1, 8), strict=True):
        pt.assert_unit_dual_quaternion_equal(dq1, dq2)
    A2Bs2 = ptr.transforms_from_dual_quaternions(dqs2)
    assert_array_almost_equal(A2Bs, A2Bs2)


def test_mirror_screw_axis():
    pose = np.array(
        [
            [0.10156069, -0.02886784, 0.99441042, 0.6753021],
            [-0.4892026, -0.87182166, 0.02465395, -0.2085889],
            [0.86623683, -0.48897203, -0.10266503, 0.30462221],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    exponential_coordinates = pt.exponential_coordinates_from_transform(pose)
    mirror_exponential_coordinates = ptr.mirror_screw_axis_direction(
        exponential_coordinates.reshape(1, 6)
    )[0]
    pose2 = pt.transform_from_exponential_coordinates(
        mirror_exponential_coordinates
    )
    assert_array_almost_equal(pose, pose2)


def test_mirror_screw_axis_preserves_straight_translation_trajectory():
    coordinates = np.zeros((5, 6))
    coordinates[:, 3:] = np.arange(5)[:, None] * np.array([0.2, -0.1, 0.3])
    saved = coordinates.copy()
    mirrored = ptr.mirror_screw_axis_direction(coordinates)
    assert_array_equal(mirrored, coordinates)
    assert_array_equal(coordinates, saved)
    for original, transformed in zip(coordinates, mirrored, strict=True):
        assert_allclose(
            expm(se3_generator_matrix(transformed)),
            expm(se3_generator_matrix(original)),
            rtol=1e-14,
            atol=1e-14,
        )


def test_mirror_screw_axis_near_zero_rotation():
    coordinates = np.array([[3.0 * np.finfo(float).eps, 0, 0, 1.0, 2.0, 3.0]])
    mirrored = ptr.mirror_screw_axis_direction(coordinates)
    assert_array_equal(mirrored, coordinates)


def test_mirror_screw_axis_mixed_translation_and_rotation_segments():
    coordinates = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.2, -0.3, 0.1],
            [0.1, -0.2, 0.3, 0.4, -0.2, 0.5],
            [0.0, 0.0, 0.0, -0.5, 0.2, 0.7],
        ]
    )
    with np.errstate(all="raise"):
        mirrored = ptr.mirror_screw_axis_direction(coordinates)
    assert np.isfinite(mirrored).all()
    for original, transformed in zip(coordinates, mirrored, strict=True):
        assert_allclose(
            expm(se3_generator_matrix(transformed)),
            expm(se3_generator_matrix(original)),
            rtol=1e-13,
            atol=1e-13,
        )
    assert_array_equal(mirrored[[0, 1, 3]], coordinates[[0, 1, 3]])


def test_mirror_screw_axis_empty_and_readonly_translation_inputs():
    assert ptr.mirror_screw_axis_direction(np.empty((0, 6))).shape == (0, 6)
    coordinates = np.array([[0.0, 0.0, 0.0, 0.2, -0.1, 0.3]])
    coordinates.flags.writeable = False
    actual = ptr.mirror_screw_axis_direction(coordinates)
    assert_array_equal(actual, coordinates)
    actual[0, 3] = 0.8
    assert coordinates[0, 3] == 0.2


def test_mirror_screw_axis_preserves_rotations_below_threshold():
    eps = np.finfo(float).eps
    rotations = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5 * eps, 0.0, 0.0],
            [-0.5 * eps, 0.0, 0.0],
            [0.0, np.nextafter(eps, 0.0), 0.0],
            [0.5 * eps, -0.5 * eps, 0.5 * eps],
        ]
    )
    coordinates = np.column_stack(
        (rotations, np.tile([0.2, -0.3, 0.1], (len(rotations), 1)))
    )
    saved = coordinates.copy()
    with np.errstate(all="raise"):
        mirrored = ptr.mirror_screw_axis_direction(coordinates)
    assert_array_equal(mirrored, coordinates)
    assert_array_equal(coordinates, saved)
    for original, transformed in zip(coordinates, mirrored, strict=True):
        assert_allclose(
            expm(se3_generator_matrix(transformed)),
            expm(se3_generator_matrix(original)),
        )


def test_mirror_screw_axis_rotates_at_and_above_threshold():
    threshold = 10.0 * np.finfo(float).eps  # rotation is zero below this
    rotations = np.array(
        [
            [threshold, 0.0, 0.0],
            [0.0, -2.0 * threshold, 0.0],
            [0.75 * threshold] * 3,
        ]
    )
    coordinates = np.column_stack((rotations, np.zeros_like(rotations)))
    with np.errstate(all="raise"):
        mirrored = ptr.mirror_screw_axis_direction(coordinates)
    angles = np.linalg.norm(rotations, axis=1)
    assert_allclose(np.linalg.norm(mirrored[:, :3], axis=1), 2 * np.pi - angles)
    for original, transformed in zip(coordinates, mirrored, strict=True):
        assert_allclose(
            expm(se3_generator_matrix(transformed)),
            expm(se3_generator_matrix(original)),
            rtol=1e-13,
            atol=1e-13,
        )


def test_screw_parameters_from_dual_quaternions():
    case_idx0 = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    case_idx1 = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.65, 0.7]])

    dqs = np.vstack([case_idx0, case_idx1])
    q, s_axis, h, theta = ptr.screw_parameters_from_dual_quaternions(dqs)

    assert_array_almost_equal(q[0], np.zeros(3))
    assert_array_almost_equal(q[0], np.zeros(3))
    assert_array_almost_equal(s_axis[0], np.array([1, 0, 0]))
    assert np.isinf(h[0])
    assert pytest.approx(theta[0]) == 0

    assert_array_almost_equal(q[1], np.zeros(3))
    assert_array_almost_equal(
        s_axis[1], pbr.norm_vectors(np.array([1.2, 1.3, 1.4]))
    )
    assert np.isinf(h[1])
    assert pytest.approx(theta[1]) == np.linalg.norm(np.array([1.2, 1.3, 1.4]))

    rng = np.random.default_rng(83343)
    dqs = ptr.dual_quaternions_from_transforms(
        np.array([pt.random_transform(rng) for _ in range(10)])
    ).reshape(5, 2, -1)
    qs, s_axes, hs, thetas = ptr.screw_parameters_from_dual_quaternions(dqs)
    for q, s_axis, h, theta, dq in zip(
        qs.reshape(10, -1),
        s_axes.reshape(10, -1),
        hs.reshape(10),
        thetas.reshape(10),
        dqs.reshape(10, -1),
        strict=True,
    ):
        q2, s_axis2, h2, theta2 = pt.screw_parameters_from_dual_quaternion(dq)
        assert_array_almost_equal(q, q2)
        assert_array_almost_equal(s_axis, s_axis2)
        assert pytest.approx(h) == h2
        assert pytest.approx(theta) == theta2

    q, s_axis, h, theta = ptr.screw_parameters_from_dual_quaternions(case_idx0)
    q2, s_axis2, h2, theta2 = pt.screw_parameters_from_dual_quaternion(
        case_idx0
    )
    assert_array_almost_equal(q, q2)
    assert_array_almost_equal(s_axis, s_axis2)
    assert pytest.approx(h) == h2
    assert pytest.approx(theta) == theta2


def test_dual_quaternions_from_screw_parameters():
    q_0 = np.zeros(3)
    s_axis_0 = np.array([1, 0, 0])
    h_0 = np.inf
    theta_0 = 0.0

    q_1 = np.zeros(3)
    s_axis_1 = np.array([0.55297409, 0.57701644, 0.6010588])
    h_1 = np.inf
    theta_1 = 3.6

    q_2 = np.zeros(3)
    s_axis_2 = np.array([0.55396089, 0.5770426, 0.6001243])
    h_2 = 0.0
    theta_2 = 4.1

    qs = np.vstack([q_0, q_1, q_2])
    s_axis = np.vstack([s_axis_0, s_axis_1, s_axis_2])
    hs = np.array([h_0, h_1, h_2])
    thetas = np.array([theta_0, theta_1, theta_2])

    dqs = ptr.dual_quaternions_from_screw_parameters(qs, s_axis, hs, thetas)
    pqs = ptr.pqs_from_dual_quaternions(dqs)

    assert_array_almost_equal(dqs[0], np.array([1, 0, 0, 0, 0, 0, 0, 0]))
    assert_array_almost_equal(pqs[1], np.r_[s_axis[1] * thetas[1], 1, 0, 0, 0])
    assert_array_almost_equal(pqs[2, :3], [0, 0, 0])

    rng = np.random.default_rng(83323)
    dqs = np.array(
        [
            ptr.dual_quaternions_from_transforms(pt.random_transform(rng))
            for _ in range(18)
        ]
    )

    # 1D
    screw_parameters = ptr.screw_parameters_from_dual_quaternions(dqs[0])
    pt.assert_unit_dual_quaternion_equal(
        dqs[0], ptr.dual_quaternions_from_screw_parameters(*screw_parameters)
    )

    # 2D
    screw_parameters = ptr.screw_parameters_from_dual_quaternions(dqs)
    dqs2 = ptr.dual_quaternions_from_screw_parameters(*screw_parameters)
    for dq1, dq2 in zip(dqs, dqs2, strict=True):
        pt.assert_unit_dual_quaternion_equal(dq1, dq2)

    # 3D
    dqs = dqs.reshape(6, 3, 8)
    screw_parameters = ptr.screw_parameters_from_dual_quaternions(dqs)
    dqs2 = ptr.dual_quaternions_from_screw_parameters(*screw_parameters)
    for dq1, dq2 in zip(dqs.reshape(-1, 8), dqs2.reshape(-1, 8), strict=True):
        pt.assert_unit_dual_quaternion_equal(dq1, dq2)


def test_dual_quaternions_sclerp_same_dual_quaternions():
    rng = np.random.default_rng(19)

    pose0 = pt.random_transform(rng)
    dq0 = pt.dual_quaternion_from_transform(pose0)
    pose1 = pt.random_transform(rng)
    dq1 = pt.dual_quaternion_from_transform(pose1)
    dqs = np.vstack([dq0, dq1])

    ts = np.array([0.5, 0.8])

    dqs_res = ptr.dual_quaternions_sclerp(dqs, dqs, ts)

    assert_array_almost_equal(dqs, dqs_res)

    with pytest.raises(ValueError, match="must have the same shape"):
        ptr.dual_quaternions_sclerp(dqs, dqs[:-1], ts)

    with pytest.raises(ValueError, match="same number of elements"):
        ptr.dual_quaternions_sclerp(dqs, dqs, ts[:-1])

    with pytest.raises(ValueError, match="same number of elements"):
        ptr.dual_quaternions_sclerp(dqs, dqs, ts[0])


def test_dual_quaternions_sclerp():
    rng = np.random.default_rng(4832238)
    Ts = np.array([pt.random_transform(rng) for _ in range(20)])

    # 3D
    dqs_start = ptr.dual_quaternions_from_transforms(Ts).reshape(5, 4, -1)
    dqs_end = ptr.dual_quaternions_from_transforms(Ts).reshape(5, 4, -1)
    ts = np.linspace(0, 1, 20).reshape(5, 4)
    dqs_int = ptr.dual_quaternions_sclerp(dqs_start, dqs_end, ts)
    assert dqs_int.shape == (5, 4, 8)
    for dq_start, dq_end, t, dq_int in zip(
        dqs_start.reshape(-1, 8),
        dqs_end.reshape(-1, 8),
        ts.reshape(-1),
        dqs_int.reshape(-1, 8),
        strict=True,
    ):
        pt.assert_unit_dual_quaternion_equal(
            dq_int, pt.dual_quaternion_sclerp(dq_start, dq_end, t)
        )

    # 1D
    pt.assert_unit_dual_quaternion_equal(
        pt.dual_quaternion_sclerp(dqs_start[0, 0], dqs_end[0, 0], ts[0, 0]),
        ptr.dual_quaternions_sclerp(dqs_start[0, 0], dqs_end[0, 0], ts[0, 0]),
    )


def test_batch_dq_q_conj():
    rng = np.random.default_rng(48338)
    Ts = np.array([pt.random_transform(rng) for _ in range(20)])
    dqs = ptr.dual_quaternions_from_transforms(Ts).reshape(5, 4, -1)

    # 1D
    assert_array_almost_equal(
        pt.transform_from_dual_quaternion(
            pt.concatenate_dual_quaternions(
                dqs[0, 0], ptr.batch_dq_q_conj(dqs[0, 0])
            )
        ),
        np.eye(4),
    )

    # 3D
    dqs_inv = ptr.batch_dq_q_conj(dqs)
    dqs_id = ptr.batch_concatenate_dual_quaternions(dqs, dqs_inv)
    Is = ptr.transforms_from_dual_quaternions(dqs_id)
    for I in Is.reshape(-1, 4, 4):
        assert_array_almost_equal(I, np.eye(4))


def test_random_trajectories_rng_argument():
    kwargs = dict(n_trajectories=2, n_steps=5)
    assert_array_equal(
        ptr.random_trajectories(rng=42, **kwargs),
        ptr.random_trajectories(rng=np.random.default_rng(42), **kwargs),
    )
    assert ptr.random_trajectories(rng=None, **kwargs).shape == (2, 5, 4, 4)


def test_random_trajectories():
    rng = np.random.default_rng(3427)
    start = pt.random_transform(rng)
    goal = pt.random_transform(rng)

    trajectories = ptr.random_trajectories(
        rng,
        n_trajectories=7,
        n_steps=132,
        start=start,
        goal=goal,
        scale=[100] * 6,
    )
    assert trajectories.shape == (7, 132, 4, 4)
    assert_array_almost_equal(trajectories[0, 0], start, decimal=2)
    assert_array_almost_equal(trajectories[0, -1], goal, decimal=2)

    # check scaling, we assume start and goal are equal so that the linear
    # movement from start to goal does not interfere with the random motion
    rng = np.random.default_rng(3429)
    trajectories1 = ptr.random_trajectories(
        rng, n_trajectories=3, n_steps=20, scale=[1.0] * 6
    )
    rng = np.random.default_rng(3429)
    trajectories2 = ptr.random_trajectories(
        rng, n_trajectories=3, n_steps=20, scale=[2.0] * 6
    )
    Sthetas1 = ptr.exponential_coordinates_from_transforms(trajectories1)
    acc1 = np.abs(
        np.gradient(
            np.gradient(Sthetas1, axis=1, edge_order=1), axis=1, edge_order=1
        )
    )
    Sthetas2 = ptr.exponential_coordinates_from_transforms(trajectories2)
    acc2 = np.abs(
        np.gradient(
            np.gradient(Sthetas2, axis=1, edge_order=1), axis=1, edge_order=1
        )
    )
    assert np.all(acc1 <= acc2)
