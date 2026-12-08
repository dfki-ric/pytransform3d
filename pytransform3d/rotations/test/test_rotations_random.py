import numpy as np
from numpy.testing import assert_array_almost_equal, assert_array_equal

import pytransform3d.rotations as pr


def test_random_matrices():
    rng = np.random.default_rng(33)
    mean = pr.random_matrix(rng, np.eye(3), np.eye(3))
    cov = np.eye(3) * 1e-10
    samples = np.stack([pr.random_matrix(rng, mean, cov) for _ in range(10)])
    for sample in samples:
        assert_array_almost_equal(sample, mean, decimal=4)


def test_random_rotations_rng_argument():
    for f in [
        pr.random_vector,
        pr.random_axis_angle,
        pr.random_compact_axis_angle,
        pr.random_quaternion,
        pr.random_matrix,
    ]:
        assert_array_equal(f(rng=42), f(rng=42))
        assert_array_equal(f(rng=42), f(rng=np.random.default_rng(42)))
        assert f(rng=None).shape == f(rng=42).shape
