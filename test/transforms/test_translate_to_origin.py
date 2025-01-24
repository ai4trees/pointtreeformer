""" Tests for pointtorch.transforms.TranslateToOrigin. """

from hypothesis import given, strategies as st, settings
import numpy
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import TranslateToOrigin


class TestTranslateToOrigin:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.transforms.TranslateToOrigin."""

    @pytest.mark.parametrize("pass_center", [True, False])
    @given(inplace=st.booleans())
    @settings(deadline=None)
    def test_translate_to_origin(self, inplace: bool, pass_center: bool):
        num_points = 50
        point_cloud = PointCloud(numpy.random.randn(num_points, 4), columns=["x", "y", "z", "intensity"])
        original_point_cloud = point_cloud.copy()
        center = point_cloud.xyz().mean(axis=0) if pass_center else None

        transform = TranslateToOrigin(inplace=inplace)
        transformed_point_cloud = transform(point_cloud, center=center)

        numpy.testing.assert_almost_equal(
            numpy.array([0.0, 0.0, 0.0]), transformed_point_cloud[["x", "y", "z"]].mean(axis=0)
        )

        if inplace:
            numpy.testing.assert_array_equal(transformed_point_cloud.to_numpy(), point_cloud.to_numpy())
        else:
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), point_cloud.to_numpy())
