"""Tests for pointtorch.transforms.RandomMirror."""

from typing import Optional

from hypothesis import given, strategies as st, settings
import numpy as np
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import RandomMirror


class TestRandomMirror:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.transforms.RandomMirror."""

    @pytest.mark.parametrize("generator", [None, np.random.default_rng()])
    @given(inplace=st.booleans())
    @settings(deadline=None)
    def test_random_mirror(self, generator: Optional[np.random.Generator], inplace: bool):
        original_point_cloud = PointCloud([[1, 1, 1, 1]], columns=["x", "y", "z", "intensity"])
        point_cloud = original_point_cloud.copy()

        transform = RandomMirror(generator=generator, inplace=inplace, mirror_probability=1.0)
        transformed_point_cloud = transform(point_cloud)
        expected = PointCloud([[-1, -1, -1, 1]], columns=["x", "y", "z", "intensity"])

        np.testing.assert_array_equal(transformed_point_cloud, expected)

        if inplace:
            np.testing.assert_array_equal(transformed_point_cloud, point_cloud)
        else:
            np.testing.assert_array_equal(point_cloud, original_point_cloud)

    def test_seed(self):
        point_cloud = PointCloud([[-1, -1, 0, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])

        def get_transformed_point_cloud(seed: Optional[int]):
            generator = np.random.default_rng(seed)
            transform = RandomMirror(generator=generator)
            return transform(point_cloud)

        transformed_point_cloud_1 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_2 = get_transformed_point_cloud(seed=42)

        assert transformed_point_cloud_1.equals(transformed_point_cloud_2)

    def test_invalid_probability(self):

        with pytest.raises(ValueError):
            RandomMirror(mirror_probability=-1)

        with pytest.raises(ValueError):
            RandomMirror(mirror_probability=2)
