"""Tests for pointtorch.dataloading.PanopticSegmentationDataset"""

from pathlib import Path
import shutil

import numpy
from pointtorch import PointCloud
import pytest

from pointtorch_dev.dataloading import UnsupervisedPretrainingDataset
from pointtorch_dev.transforms import MultiViewGenerator


class TestUnsupervisedPretrainingDataset:
    """Tests for pointtorch.dataloading.PanopticSegmentationDataset"""

    @pytest.fixture
    def point_cloud(self):
        return PointCloud(numpy.random.randn(100, 3), columns=["x", "y", "z"])

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/io/TestPanopticSegmentationDataset")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    def test_get_item(self, point_cloud, cache_dir):
        num_global_views = 2
        num_local_views = 4
        max_points_per_view = 10

        view_generator = MultiViewGenerator(
            num_global_views=num_global_views,
            num_local_views=num_local_views,
            base_tile_radius=1.0,
            global_scale_interval=(1.0, 1.2),
            local_scale_interval=(0.8, 1.0),
        )

        dataset = UnsupervisedPretrainingDataset(
            point_cloud=point_cloud,
            dataset_id="test",
            tile_width=5.0,
            buffer_width=0.5,
            cache_dir=cache_dir,
            max_points_per_view=max_points_per_view,
            view_generator=view_generator,
        )

        query_point = numpy.array([0.0, 0.0, 0.0])
        assert dataset[query_point]

        item = dataset[query_point]

        # coordinates + origincal coordinates per view
        assert len(item) == 2 * (num_global_views + num_local_views)

        for i in range(num_global_views):
            key = f"points_global_view_{i}"
            original_key = f"points_original_global_view_{i}"
            assert key in item
            assert original_key in item

            assert item[key].shape == item[original_key].shape
            assert item[key].shape[1] == 3
            assert item[key].shape[0] <= max_points_per_view

        for i in range(num_local_views):
            key = f"points_local_view_{i}"
            original_key = f"points_original_local_view_{i}"
            assert key in item
            assert original_key in item

            assert item[key].shape == item[original_key].shape
            assert item[key].shape[1] == 3
            assert item[key].shape[0] <= max_points_per_view
