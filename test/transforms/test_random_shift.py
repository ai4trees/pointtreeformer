"""Tests for pointtorch.transforms.RandomShift."""

from typing import Optional

from hypothesis import given, strategies as st, settings
import numpy
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import RandomShift


class TestRandomShifts:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.transforms.RandomShift."""

    @pytest.mark.parametrize("generator", [None, numpy.random.default_rng()])
    @given(
        clip=st.one_of([st.floats(min_value=0, max_value=1), st.none()]),
        inplace=st.booleans(),
        scale=st.floats(min_value=0, max_value=1),
    )
    @settings(deadline=None)
    def test_random_shift(self, clip: float, generator: Optional[numpy.random.Generator], inplace: bool, scale: float):
        num_points = 50
        point_cloud = PointCloud(numpy.random.randn(num_points, 4), columns=["x", "y", "z", "intensity"])
        original_point_cloud = point_cloud.copy()
        transform = RandomShift(clip=clip, generator=generator, inplace=inplace, scale=scale)
        transformed_point_cloud = transform(point_cloud)

        shift = point_cloud.xyz() - transformed_point_cloud.xyz()

        numpy.testing.assert_almost_equal(shift.min(axis=0), shift.max(axis=0))

        if inplace:
            numpy.testing.assert_array_equal(transformed_point_cloud.to_numpy(), point_cloud.to_numpy())
        else:
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), point_cloud.to_numpy())

    def test_seed(self):
        point_cloud = PointCloud([[-1, -1, 0, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])

        def get_transformed_point_cloud(seed: Optional[int]):
            generator = numpy.random.default_rng(seed)
            transform = RandomShift(generator=generator)
            return transform(point_cloud)

        transformed_point_cloud_1 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_2 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_3 = get_transformed_point_cloud(seed=None)

        assert transformed_point_cloud_1.equals(transformed_point_cloud_2)
        assert not transformed_point_cloud_1.equals(transformed_point_cloud_3)
