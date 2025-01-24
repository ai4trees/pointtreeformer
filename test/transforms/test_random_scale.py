""" Tests for pointtorch.transforms.RandomScale. """

from hypothesis import given, strategies as st, settings

import numpy
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import RandomScale


class TestRandomScale:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.transforms.RandomScale."""

    @pytest.mark.parametrize("generator", [None, numpy.random.default_rng()])
    @given(
        clip=st.one_of([st.floats(min_value=0, max_value=1), st.none()]),
        inplace=st.booleans(),
        mean=st.floats(min_value=0, max_value=1),
        scale=st.floats(min_value=0, max_value=1),
    )
    @settings(deadline=None)
    def test_random_scale(
        self, clip: float, generator: numpy.random.Generator, inplace: bool, mean: float, scale: float
    ):
        num_points = 50
        point_cloud = PointCloud(numpy.random.randn(num_points, 4), columns=["x", "y", "z", "intensity"])
        eps = 1e-4
        point_cloud[["x", "y", "z"]] = numpy.abs(point_cloud.xyz()) + eps
        original_point_cloud = point_cloud.copy()

        transform = RandomScale(clip=clip, generator=generator, inplace=inplace, mean=mean, scale=scale)
        transformed_point_cloud = transform(point_cloud)

        scales = transformed_point_cloud[["x", "y", "z"]] / original_point_cloud[["x", "y", "z"]]

        numpy.testing.assert_array_almost_equal(scales.min(axis=0) - scales.max(axis=0), numpy.zeros(3))

        numpy.testing.assert_array_equal(
            point_cloud["intensity"].to_numpy(), transformed_point_cloud["intensity"].to_numpy()
        )

        if inplace:
            numpy.testing.assert_array_equal(transformed_point_cloud.to_numpy(), point_cloud.to_numpy())
        else:
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), point_cloud.to_numpy())
