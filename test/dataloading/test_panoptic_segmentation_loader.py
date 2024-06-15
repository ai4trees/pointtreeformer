""" Tests for pointtorch.dataloading.PanopticSegmentationLoader. """

import os
from pathlib import Path
import shutil
from typing import List, Literal, Optional

import pytest
import numpy

from pointtorch import PointCloud
from pointtorch.dataloading import PanopticSegmentationLoader


class TestPanopticSegmentationLoader:
    """Tests for pointtorch.dataloading.PanopticSegmentationLoader."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/io/TestPanopticSegmentationLoader"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def point_cloud_files(self, cache_dir: str) -> List[Path]:
        files = []
        columns = ["x", "y", "z", "intensity", "classification", "instance_id"]
        points = numpy.array(
            [
                [[0, 0, 0, 1, 0, 1], [0, 0.5, 0, 2, 1, 1], [0, 10, 0, 1, 1, -1], [0, 10.8, 0, 2, 0, 2]],
                [[1, 0, 0, 1, 0, 1], [1, 0.5, 0, 2, 1, 1], [1, 10, 0, 1, 1, -1], [1, 10.9, 0, 2, 0, 2]],
            ]
        )
        for idx, data in enumerate(points):
            file_path = Path(cache_dir) / f"point_cloud_{idx}.h5"
            point_cloud = PointCloud(data, columns=columns)
            point_cloud["classification"] = point_cloud["classification"].astype(int)
            point_cloud["instance_id"] = point_cloud["instance_id"].astype(int)
            point_cloud.to(file_path)
            files.append(file_path)
        return files

    @pytest.mark.parametrize("batch_size, max_points_per_tile", [(2, 10), (2, None)])
    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("columns, expected_dims", [(None, 3), (["intensity"], 4)])
    @pytest.mark.parametrize("load_files_async", [True, False])
    @pytest.mark.parametrize("num_workers", [0, 2])
    @pytest.mark.parametrize("seed", [42, None])
    def test_loader(
        self,
        point_cloud_files: List[Path],
        batch_size: int,
        max_points_per_tile: Optional[int],
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        columns: Optional[List[str]],
        expected_dims: int,
        load_files_async: bool,
        num_workers: int,
        seed: Optional[int],
    ):

        loader = PanopticSegmentationLoader(
            batch_size,
            point_cloud_files,
            task=task,
            tile_width=2.0,
            buffer_width=1.0,
            train=True,
            cache_dir=None,
            columns=columns,
            instance_segmentation_target_column="instance_id",
            load_files_async=load_files_async,
            mask_column=None,
            max_points_per_tile=max_points_per_tile,
            num_workers=num_workers,
            overwrite_cache=False,
            seed=seed,
            semantic_segmentation_target_column="classification",
        )

        num_batches = 0
        for batch in loader:
            num_batches += 1

            assert "points" in batch
            assert batch["points"].shape == (4, expected_dims)

            assert "batch_indices" in batch
            assert len(numpy.unique(batch["batch_indices"]) == 2)

            assert "point_cloud_sizes" in batch
            numpy.testing.assert_array_equal([2, 2], batch["point_cloud_sizes"])

        assert num_batches == 2
