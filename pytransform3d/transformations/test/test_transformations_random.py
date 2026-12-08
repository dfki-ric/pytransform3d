import numpy as np
from numpy.testing import assert_array_equal

import pytransform3d.transformations as pt


def test_random_screw_axis():
    rng = np.random.default_rng(893)
    for _ in range(5):
        S = pt.random_screw_axis(rng)
        pt.check_screw_axis(S)


def test_random_transformations_rng_argument():
    for f in [
        pt.random_transform,
        pt.random_screw_axis,
        pt.random_exponential_coordinates,
    ]:
        assert_array_equal(f(rng=42), f(rng=42))
        assert_array_equal(f(rng=42), f(rng=np.random.default_rng(42)))
        assert f(rng=None).shape == f(rng=42).shape
