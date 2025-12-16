"""Tests for pointtorch.transforms.ElasticDistortion."""

from typing import Optional

from hypothesis import given, strategies as st, settings
import numpy as np
from pointtorch import PointCloud
import pytest

from pointtorch_dev.transforms import ElasticDistortion


class TestElasticDistortion:  # pylint: disable=too-few-public-methods
    """Tests for pointtorch.transforms.ElasticDistortion."""

    @pytest.mark.parametrize("generator", [None, np.random.default_rng()])
    def test_elastic_distortion(self, generator: Optional[np.random.Generator]):
        point_cloud = PointCloud(
            [
                [1, 1, 1, 2],
                [-1, -1, -1, 2],
                [-1, 1, 1, 2],
                [1, -1, 1, 2],
                [1, 1, -1, 2],
                [-1, -1, 1, 2],
                [-1, 1, -1, 2],
                [1, -1, -1, 2],
            ],
            columns=["x", "y", "z", "intensity"],
        )

        transform = ElasticDistortion(generator=generator)
        transformed_point_cloud = transform(point_cloud)

        np.testing.assert_array_equal(
            point_cloud["intensity"].to_numpy(), transformed_point_cloud["intensity"].to_numpy()
        )

        assert np.all(np.not_equal(point_cloud.xyz(), transformed_point_cloud.xyz()))

    def test_seed(self):
        point_cloud = PointCloud([[-1, -1, 0, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])

        def get_transformed_point_cloud(seed: Optional[int]):
            generator = np.random.default_rng(seed)
            transform = ElasticDistortion(generator=generator)
            return transform(point_cloud)

        transformed_point_cloud_1 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_2 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_3 = get_transformed_point_cloud(seed=None)

        assert transformed_point_cloud_1.equals(transformed_point_cloud_2)
        assert not transformed_point_cloud_1.equals(transformed_point_cloud_3)

    def test_invalid_parameters(self):

        with pytest.raises(ValueError):
            ElasticDistortion(grid_cell_size=0)

        with pytest.raises(ValueError):
            ElasticDistortion(num_smoothing_iterations=-1)

    @given(inplace=st.booleans())
    @settings(deadline=None)
    def test_inplace(self, inplace: bool):
        num_points = 50
        point_cloud = PointCloud(np.random.randn(num_points, 3), columns=["x", "y", "z"])
        original_point_cloud = point_cloud.copy()

        transform = ElasticDistortion(inplace=inplace)
        transformed_point_cloud = transform(point_cloud)

        if inplace:
            np.testing.assert_array_equal(transformed_point_cloud.to_numpy(), point_cloud.to_numpy())
        else:
            np.testing.assert_array_equal(original_point_cloud.to_numpy(), point_cloud.to_numpy())
