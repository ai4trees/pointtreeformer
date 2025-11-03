"""Tests for pointtorch.transforms.RandomJitter."""

from typing import Optional

from hypothesis import given, strategies as st, settings
import numpy
import pytest

from pointtorch import PointCloud
from pointtorch_dev.transforms import RandomJitter


class TestRandomJitter:
    """Tests for pointtorch.transforms.RandomJitter."""

    @pytest.mark.parametrize("generator", [None, numpy.random.default_rng()])
    @given(
        clip=st.one_of([st.floats(min_value=0, max_value=1), st.none()]),
        inplace=st.booleans(),
        mean=st.floats(min_value=0, max_value=1),
        scale=st.floats(min_value=0, max_value=1),
    )
    @settings(deadline=None)
    def test_random_jitter(
        self, clip: float, generator: Optional[numpy.random.Generator], inplace: bool, mean: float, scale: float
    ):
        num_points = 50
        point_cloud = PointCloud(numpy.random.randn(num_points, 4), columns=["x", "y", "z", "intensity"])
        original_point_cloud = point_cloud.copy()

        transform = RandomJitter(clip=clip, generator=generator, mean=mean, inplace=inplace, scale=scale)
        transformed_point_cloud = transform(point_cloud)

        numpy.testing.assert_array_equal(
            point_cloud["intensity"].to_numpy(), transformed_point_cloud["intensity"].to_numpy()
        )
        difference = point_cloud[["x", "y", "z"]].to_numpy() - transformed_point_cloud[["x", "y", "z"]].to_numpy()

        if clip is not None:
            eps = 1e-5
            assert numpy.abs(difference).max() <= mean + clip + eps

        if inplace:
            numpy.testing.assert_array_equal(transformed_point_cloud.to_numpy(), point_cloud.to_numpy())
        else:
            numpy.testing.assert_array_equal(original_point_cloud.to_numpy(), point_cloud.to_numpy())

    def test_random_jitter_invalid_clip(self):
        with pytest.raises(ValueError):
            RandomJitter(clip=-1)

    def test_random_jitter_invalid_mean(self):
        with pytest.raises(ValueError):
            RandomJitter(mean=-1)

    def test_random_jitter_invalid_scale(self):
        with pytest.raises(ValueError):
            RandomJitter(scale=-1)

    def test_seed(self):
        point_cloud = PointCloud([[-1, -1, 0, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])

        def get_transformed_point_cloud(seed: Optional[int]):
            generator = numpy.random.default_rng(seed)
            transform = RandomJitter(generator=generator)
            return transform(point_cloud)

        transformed_point_cloud_1 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_2 = get_transformed_point_cloud(seed=42)
        transformed_point_cloud_3 = get_transformed_point_cloud(seed=None)

        assert transformed_point_cloud_1.equals(transformed_point_cloud_2)
        assert not transformed_point_cloud_1.equals(transformed_point_cloud_3)
