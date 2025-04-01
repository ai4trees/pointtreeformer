"""Tests for pointtorch.dataloading.PanopticSegmentationLoader."""

import os
from pathlib import Path
import shutil
from typing import List, Literal, Optional

import pytest
import numpy as np

from pointtorch import PointCloud
from pointtorch_dev.dataloading import PanopticSegmentationLoader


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
        points = np.array(
            [
                [[0, 0, 0, 1, 0, 1], [0, 0.5, 0, 2, 1, 1], [0, 10, 0, 1, 1, -1], [0, 10.8, 0, 2, 1, 2]],
                [[1, 0, 0, 1, 0, 1], [1, 0.5, 0, 2, 1, 1], [1, 10, 0, 1, 1, -1], [1, 10.9, 0, 2, 1, 2]],
            ],
            dtype=np.float64,
        )
        for idx, data in enumerate(points):
            file_path = Path(cache_dir) / f"point_cloud_{idx}.h5"
            point_cloud = PointCloud(data, columns=columns, identifier=f"point_cloud_{idx}")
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
    @pytest.mark.parametrize("train", [True, False])
    def test_loader(
        self,
        batch_size: int,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        max_points_per_tile: Optional[int],
        point_cloud_files: List[Path],
        columns: Optional[List[str]],
        expected_dims: int,
        load_files_async: bool,
        num_workers: int,
        seed: Optional[int],
        train: bool,
    ):

        loader = PanopticSegmentationLoader(
            batch_size,
            point_cloud_files,
            task=task,
            tile_width=2.0,
            buffer_width=1.0,
            train=train,
            cache_dir=None,
            columns=columns,
            id_to_class={0: "test_0", 1: "test_1"},
            instance_segmentation_target_column="instance_id",
            load_files_async=load_files_async,
            mask_column=None,
            max_points_per_tile=max_points_per_tile,
            num_workers=num_workers,
            overwrite_cache=False,
            seed=seed,
            semantic_segmentation_target_column="classification",
        )

        assert loader.dataset_size("point_cloud_1") == 4

        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            np.testing.assert_array_equal(np.array([2, 6]), loader.class_distribution())

        num_batches = 0
        for batch in loader:
            num_batches += 1

            assert "points" in batch
            assert batch["points"].shape[1] == expected_dims

            assert "batch_indices" in batch
            assert len(np.unique(batch["batch_indices"]) == 2)

            assert "point_cloud_sizes" in batch
            assert len(batch["point_cloud_sizes"]) == 2
            assert batch["point_cloud_sizes"][0] in [1, 2] if train else [2]
            assert batch["point_cloud_sizes"][1] in [1, 2] if train else [2]

        assert num_batches == 2

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation"])
    def test_invalid_configuration(self, point_cloud_files: List[Path], task: str):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                batch_size=2,
                file_paths=point_cloud_files,
                task=task,
                tile_width=2.0,
                buffer_width=1.0,
                train=True,
                cache_dir=None,
                columns=["x", "y", "z"],
                id_to_class=None,
                instance_segmentation_target_column="instance_id",
                load_files_async=False,
                mask_column=None,
                max_points_per_tile=2,
                overwrite_cache=False,
                semantic_segmentation_target_column="classification",
            )
