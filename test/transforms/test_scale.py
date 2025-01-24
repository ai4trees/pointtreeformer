""" Tests for pointtorch.transforms.Scale. """

from typing import Union

import numpy
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import Scale


class TestScale:
    """Tests for pointtorch.transforms.Scale."""

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("scale", [2, numpy.array([2, 2, 2])])
    def test_scale(self, inplace: bool, scale: Union[float, numpy.ndarray]):
        point_cloud = PointCloud(numpy.array([[0, 0, 0, 1], [1, 1, 1, 2]]), columns=["x", "y", "z", "intensity"])
        original_point_cloud = point_cloud.copy()

        transform = Scale(scale=scale, inplace=inplace)
        transformed_point_cloud = transform(point_cloud)

        numpy.testing.assert_array_equal(numpy.array([[0, 0, 0, 1], [2, 2, 2, 2]]), transformed_point_cloud.to_numpy())

        if inplace:
            numpy.testing.assert_array_equal(transformed_point_cloud.to_numpy(), point_cloud.to_numpy())
        else:
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), point_cloud.to_numpy())

    def test_invalid_scale(self):
        with pytest.raises(ValueError):
            Scale(numpy.array([1, 1], dtype=numpy.float64))
