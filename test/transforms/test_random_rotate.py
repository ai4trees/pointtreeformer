"""Tests for pointtorch.transforms.RandomRotate."""

from typing import Optional

from hypothesis import given, strategies as st, settings
import numpy
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import RandomRotate


class TestRandomRotate:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.transforms.RandomRotate."""

    @pytest.mark.parametrize("generator", [None, numpy.random.default_rng()])
    @given(inplace=st.booleans())
    @settings(deadline=None)
    def test_random_rotate(self, generator: Optional[numpy.random.Generator], inplace: bool):
        original_point_cloud = PointCloud([[-1, -1, -1, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])
        first_point_cloud = original_point_cloud.copy()
        second_point_cloud = original_point_cloud.copy()
        third_point_cloud = original_point_cloud.copy()
        rotate_x = RandomRotate(generator=generator, inplace=inplace, axis="x")
        rotate_y = RandomRotate(generator=generator, inplace=inplace, axis="y")
        rotate_z = RandomRotate(generator=generator, inplace=inplace, axis="z")

        point_cloud_rotated_x = rotate_x(first_point_cloud)
        point_cloud_rotated_y = rotate_y(second_point_cloud)
        point_cloud_rotated_z = rotate_z(third_point_cloud)

        numpy.testing.assert_array_equal(
            original_point_cloud[["x", "intensity"]].to_numpy(), point_cloud_rotated_x[["x", "intensity"]].to_numpy()
        )
        numpy.testing.assert_array_equal(
            original_point_cloud[["y", "z"]].mean(), point_cloud_rotated_x[["y", "z"]].mean()
        )

        numpy.testing.assert_array_equal(
            original_point_cloud[["y", "intensity"]].to_numpy(), point_cloud_rotated_y[["y", "intensity"]].to_numpy()
        )
        numpy.testing.assert_array_equal(
            original_point_cloud[["x", "z"]].mean(), point_cloud_rotated_y[["x", "z"]].mean()
        )

        numpy.testing.assert_array_equal(
            original_point_cloud[["z", "intensity"]].to_numpy(), point_cloud_rotated_z[["z", "intensity"]].to_numpy()
        )
        numpy.testing.assert_array_equal(
            original_point_cloud[["x", "y"]].mean(), point_cloud_rotated_z[["x", "y"]].mean()
        )

        if inplace:
            numpy.testing.assert_array_equal(point_cloud_rotated_x.to_numpy(), first_point_cloud.to_numpy())
            numpy.testing.assert_array_equal(point_cloud_rotated_y.to_numpy(), second_point_cloud.to_numpy())
            numpy.testing.assert_array_equal(point_cloud_rotated_z.to_numpy(), third_point_cloud.to_numpy())
        else:
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), first_point_cloud.to_numpy())
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), second_point_cloud.to_numpy())
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), third_point_cloud.to_numpy())

    def test_seed(self):
        point_cloud = PointCloud([[-1, -1, 0, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])

        def get_transformed_point_cloud(seed: Optional[int]):
            generator = numpy.random.default_rng(seed)
            transform = RandomRotate(generator=generator)
            return transform(point_cloud)

        transformed_point_cloud_1 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_2 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_3 = get_transformed_point_cloud(seed=None)

        assert transformed_point_cloud_1.equals(transformed_point_cloud_2)
        assert not transformed_point_cloud_1.equals(transformed_point_cloud_3)
