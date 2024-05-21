""" Tests for pointtorch.dataloading.PanopticSegmentationDataset """

import os
import shutil
from typing import Any, Dict, Optional, List, Literal, Union

import pytest

import numpy

from pointtorch import PointCloud
from pointtorch.dataloading import PanopticSegmentationDataset


class TestPanopticSegmentationDataset:
    """Tests for pointtorch.dataloading.PanopticSegmentationDataset"""

    @pytest.fixture
    def point_cloud(self) -> PointCloud:
        columns = ["x", "y", "z", "intensity", "classification", "instance_id"]
        return PointCloud(
            [[0, 0, 0, 1, 0, 1], [0, 1, 0, 2, 1, 1], [0, 4, 0, 1, 1, -1], [0, 5, 0, 2, 0, 2]], columns=columns
        )

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/io/TestPanopticSegmentationDataset"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("features", [None, ["intensity"]])
    @pytest.mark.parametrize("instance_segmentation_target_column", [None, "instance_segmentation_label"])
    @pytest.mark.parametrize("semantic_segmentation_target_column", [None, "semantic_segmentation_label"])
    @pytest.mark.parametrize("index", [1, numpy.array([0.0, 1.0]), numpy.array([0.0, 1.0, 0.0])])
    def test__panoptic_segmentation_dataset(  # pylint: disable=too-many-locals
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        features: Optional[List[str]],
        instance_segmentation_target_column: str,
        semantic_segmentation_target_column: str,
        index: Union[int, numpy.ndarray],
        point_cloud: PointCloud,
    ):
        kwargs: Dict[str, Any] = {}
        if instance_segmentation_target_column is not None:
            point_cloud = point_cloud.rename(  # type: ignore[assignment]
                {"instance_id": instance_segmentation_target_column}, axis=1
            )
            kwargs["instance_segmentation_target_column"] = instance_segmentation_target_column
        else:
            instance_segmentation_target_column = "instance_id"

        if semantic_segmentation_target_column is not None:
            point_cloud = point_cloud.rename(  # type: ignore[assignment]
                {"classification": semantic_segmentation_target_column}, axis=1
            )
            kwargs["semantic_segmentation_target_column"] = semantic_segmentation_target_column
        else:
            semantic_segmentation_target_column = "classification"

        dataset = PanopticSegmentationDataset(
            point_cloud, task=task, tile_width=2, train=True, features=features, **kwargs
        )

        assert len(dataset) == len(point_cloud)

        tile = dataset[index]
        tile_sort_indices = numpy.argsort(tile["indices"])

        selected_features = ["x", "y", "z"]
        if features is not None:
            selected_features.extend(features)
        expected_points = point_cloud.iloc[[0, 1]][selected_features].to_numpy()

        expected_indices = numpy.array([0, 1], dtype=numpy.int64)
        expected_semantic_segmentation_target = point_cloud.iloc[[0, 1]][semantic_segmentation_target_column].to_numpy()
        expected_instance_segmentation_target = numpy.array([[0, 0.5, 0], [0, -0.5, 0]], dtype=numpy.float64)

        numpy.testing.assert_array_equal(expected_points, tile["points"][tile_sort_indices])
        numpy.testing.assert_array_equal(expected_indices, tile["indices"][tile_sort_indices])
        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            numpy.testing.assert_array_equal(
                expected_semantic_segmentation_target, tile["semantic_segmentation_target"][tile_sort_indices]
            )
        if task in ["instance_segmentation", "panoptic_segmentation"]:
            numpy.testing.assert_array_equal(
                expected_instance_segmentation_target, tile["instance_segmentation_target"][tile_sort_indices]
            )

        assert len(tile["not_selected_points"]) == 0
        assert len(tile["not_selected_indices"]) == 0

    @pytest.mark.parametrize(
        "task, column_to_drop",
        [
            ("panoptic_segmentation", "classification"),
            ("panoptic_segmentation", "instance_id"),
            ("instance_segmentation", "instance_id"),
            ("semantic_segmentation", "classification"),
        ],
    )
    def test_missing_labels_during_training(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        column_to_drop: str,
        point_cloud: PointCloud,
    ):
        with pytest.raises(ValueError):
            point_cloud.drop(column_to_drop, axis=1, inplace=True)
            PanopticSegmentationDataset(point_cloud, task=task, tile_width=2, train=True)

    @pytest.mark.parametrize("index", [numpy.array([[0, 0], [1, 1]]), numpy.array([0])])
    def test_invalid_index(self, index: numpy.ndarray, point_cloud: PointCloud):
        with pytest.raises(ValueError):
            dataset = PanopticSegmentationDataset(point_cloud, task="panoptic_segmentation", tile_width=2, train=True)
            _ = dataset[index]

    def test_kd_tree_caching(self, point_cloud: PointCloud, cache_dir: str):

        kd_tree_files = [file for file in os.listdir(cache_dir) if file.endswith(".pickle")]

        assert len(kd_tree_files) == 0

        PanopticSegmentationDataset(
            point_cloud, task="panoptic_segmentation", tile_width=2, train=True, cache_dir=cache_dir
        )

        kd_tree_files = [file for file in os.listdir(cache_dir) if file.endswith(".pickle")]
        kd_tree_file_path = os.path.join(cache_dir, kd_tree_files[0])
        kd_tree_file_size = os.path.getsize(kd_tree_file_path)

        assert len(kd_tree_files) == 1

        dataset = PanopticSegmentationDataset(
            point_cloud, task="panoptic_segmentation", tile_width=2, train=True, cache_dir=cache_dir
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        numpy.testing.assert_array_equal(numpy.array([0, 1], dtype=numpy.int64), tile["indices"][tile_sort_indices])

        # the cached file is overwritten here
        # since the overwrite_cache option is enabled in the following, the cached file should be recreated
        with open(kd_tree_file_path, "w", encoding="utf-8") as f:
            f.write("test")

        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            train=True,
            cache_dir=cache_dir,
            overwrite_cache=True,
        )
        new_kd_tree_file_size = os.path.getsize(kd_tree_file_path)

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        assert kd_tree_file_size == new_kd_tree_file_size
        numpy.testing.assert_array_equal(numpy.array([0, 1], dtype=numpy.int64), tile["indices"][tile_sort_indices])

    def test_transforms(self, point_cloud: PointCloud):
        def shift_point_cloud(point_cloud: PointCloud):
            point_cloud[["x", "y", "z"]] = point_cloud.xyz() + 1
            return point_cloud

        dataset = PanopticSegmentationDataset(
            point_cloud, task="panoptic_segmentation", tile_width=2, train=True, transforms=[shift_point_cloud]
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        numpy.testing.assert_array_equal(
            numpy.array([[1, 1, 1], [1, 2, 1]], dtype=numpy.float64), tile["points"][tile_sort_indices]
        )
        numpy.testing.assert_array_equal(numpy.array([0, 1], dtype=numpy.int64), tile["indices"][tile_sort_indices])

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    def test_custom_instance_center(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        point_cloud: PointCloud,
    ):
        def get_instance_center(instance_points: numpy.ndarray) -> numpy.ndarray:
            return instance_points.min(axis=0)

        dataset = PanopticSegmentationDataset(
            point_cloud, task=task, tile_width=2, train=True, get_instance_center=get_instance_center
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        numpy.testing.assert_array_equal(
            numpy.array([[0, 0, 0], [0, -1, 0]], dtype=numpy.float64),
            tile["instance_segmentation_target"][tile_sort_indices],
        )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("invalid_instance_id", [-1, -2])
    def test_offset_for_points_without_instance_id(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        invalid_instance_id: int,
        point_cloud: PointCloud,
    ):
        point_cloud.replace({"instance_id": {-1: invalid_instance_id}}, inplace=True)
        dataset = PanopticSegmentationDataset(
            point_cloud, task=task, tile_width=0.5, train=True, invalid_instance_id=invalid_instance_id
        )

        tile = dataset[2]

        assert tile["instance_segmentation_target"][0, 0] == -1

    def test_limited_tile_size(self, point_cloud: PointCloud):
        dataset = PanopticSegmentationDataset(
            point_cloud, task="panoptic_segmentation", tile_width=2, train=True, max_points_per_tile=1
        )

        tile = dataset[1]

        assert len(tile["indices"]) == 1
        assert tile["indices"][0] in [0, 1]
        assert tile["not_selected_indices"][0] in [0, 1]
        assert tile["indices"][0] != tile["not_selected_indices"][0]

    def test_custom_random_generator(self, point_cloud: PointCloud):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            train=True,
            generator=numpy.random.Generator(numpy.random.PCG64()),
        )

        tile = dataset[1]

        assert len(tile["indices"]) == 2
