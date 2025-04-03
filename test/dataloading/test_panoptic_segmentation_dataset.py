"""Tests for pointtorch.dataloading.PanopticSegmentationDataset"""

import os
import shutil
from typing import cast, Any, Dict, Optional, List, Literal, Union

import pytest

import numpy

from pointtorch import PointCloud
from pointtorch_dev.dataloading import PanopticSegmentationDataset
from pointtorch_dev.transforms import TranslateToOrigin, RandomRotate, RandomJitter


class TestPanopticSegmentationDataset:
    """Tests for pointtorch.dataloading.PanopticSegmentationDataset"""

    @pytest.fixture
    def point_cloud(self) -> PointCloud:
        columns = ["x", "y", "z", "intensity", "classification", "instance_id"]
        return PointCloud(
            [[0, 0, 0, 1, 0, 1], [0, 1, 0, 2, 1, 1], [0, 2.5, 0, 2, 1, -1], [0, 4, 0, 1, 1, -1], [0, 5, 0, 2, 0, 2]],
            columns=columns,
            identifier="test",
        )

    @pytest.fixture
    def point_cloud_full_resolution(self) -> PointCloud:
        columns = ["x", "y", "z", "intensity", "classification", "instance_id", "is_in_downsampled"]
        return PointCloud(
            [
                [0, 0, 0, 1, 0, 1, True],
                [0, 0.9, 0, 1, 0, 1, False],
                [0, 1, 0, 2, 1, 1, True],
                [0, 1.2, 0, 2, 1, 1, False],
                [0, 2.5, 0, 2, 1, -1, True],
                [0, 4, 0, 1, 1, -1, True],
                [0, 5, 0, 2, 0, 2, True],
            ],
            columns=columns,
            identifier="test",
        )

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/io/TestPanopticSegmentationDataset"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("columns", [None, ["intensity"]])
    @pytest.mark.parametrize("semantic_segmentation_target_column", [None, "semantic_segmentation_label"])
    @pytest.mark.parametrize("index", [1, numpy.array([0.0, 1.0]), numpy.array([0.0, 1.0, 0.0])])
    @pytest.mark.parametrize("full_resolution", [True, False])
    @pytest.mark.parametrize("train", [True, False])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_panoptic_segmentation_dataset(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        columns: Optional[List[str]],
        semantic_segmentation_target_column: str,
        index: Union[int, numpy.ndarray],
        full_resolution: bool,
        train: bool,
        return_not_selected_points: Optional[bool],
        point_cloud: PointCloud,
        point_cloud_full_resolution: PointCloud,
    ):
        kwargs: Dict[str, Any] = {}
        if full_resolution:
            kwargs["mask_column"] = "is_in_downsampled"

        point_cloud = point_cloud_full_resolution if full_resolution else point_cloud

        if semantic_segmentation_target_column is not None:
            point_cloud = point_cloud.rename(  # type: ignore[assignment]
                {"classification": semantic_segmentation_target_column}, axis=1
            )
            kwargs["semantic_segmentation_target_column"] = semantic_segmentation_target_column
        else:
            semantic_segmentation_target_column = "classification"

        dataset = PanopticSegmentationDataset(
            point_cloud,
            task=task,
            tile_width=2,
            buffer_width=1,
            columns=columns,
            return_not_selected_points=return_not_selected_points,
            train=train,
            **kwargs,
        )

        assert len(dataset) == len(point_cloud)

        tile = dataset[index]
        tile_sort_indices = numpy.argsort(tile["indices"])

        selected_features = ["x", "y", "z"]
        if columns is not None:
            selected_features.extend(columns)

        expected_dataset_id = "test"
        expected_indices = (
            numpy.array([0, 2, 4], dtype=numpy.int64) if full_resolution else numpy.array([0, 1, 2], dtype=numpy.int64)
        )
        expected_points = point_cloud.iloc[expected_indices][selected_features].to_numpy()
        expected_is_in_center = numpy.array([True, True, False])
        expected_semantic_segmentation_target = point_cloud.iloc[expected_indices][
            semantic_segmentation_target_column
        ].to_numpy()

        assert expected_dataset_id == tile["dataset_id"]
        numpy.testing.assert_almost_equal(expected_points, cast(numpy.ndarray, tile["points"][tile_sort_indices]))
        numpy.testing.assert_array_equal(expected_indices, tile["indices"][tile_sort_indices])
        numpy.testing.assert_array_equal(expected_is_in_center, tile["is_in_center"][tile_sort_indices])
        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            numpy.testing.assert_array_equal(
                expected_semantic_segmentation_target, tile["semantic_segmentation_target"][tile_sort_indices]
            )

        if full_resolution and return_not_selected_points:
            tile_sort_indices = numpy.argsort(tile["indices_not_selected"])
            expected_indices_not_selected = numpy.array([1, 3], dtype=numpy.int64)
            expected_points_not_selected = point_cloud.iloc[expected_indices_not_selected][selected_features].to_numpy()
            numpy.testing.assert_array_equal(
                expected_indices_not_selected, tile["indices_not_selected"][tile_sort_indices]
            )
            numpy.testing.assert_almost_equal(
                expected_points_not_selected, cast(numpy.ndarray, tile["points_not_selected"][tile_sort_indices])
            )

            if task in ["semantic_segmentation", "panoptic_segmentation"]:
                expected_semantic_segmentation_target = point_cloud.iloc[expected_indices_not_selected][
                    semantic_segmentation_target_column
                ].to_numpy()

                numpy.testing.assert_array_equal(
                    expected_semantic_segmentation_target,
                    tile["semantic_segmentation_target_not_selected"][tile_sort_indices],
                )
        elif return_not_selected_points:
            assert len(tile["points_not_selected"]) == 0
            assert len(tile["indices_not_selected"]) == 0
            assert len(tile["is_in_center_not_selected"]) == 0
            if task in ["semantic_segmentation", "panoptic_segmentation"]:
                assert len(tile["semantic_segmentation_target_not_selected"]) == 0
        else:
            assert "points_not_selected" not in tile
            assert "indices_not_selected" not in tile
            assert "is_in_center_not_selected" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile

    @pytest.mark.parametrize("instance_segmentation_target_column", [None, "instance_segmentation_label"])
    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("train", [True, False])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_instance_segmentation_target(
        self,
        point_cloud: PointCloud,
        instance_segmentation_target_column: Optional[str],
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        train: bool,
        return_not_selected_points: bool,
    ):

        if instance_segmentation_target_column is not None:
            point_cloud = point_cloud.rename(  # type: ignore[assignment]
                {"instance_id": instance_segmentation_target_column}, axis=1
            )
        else:
            instance_segmentation_target_column = "instance_id"

        transforms = []
        if train:
            transforms = [TranslateToOrigin(), RandomRotate(), RandomJitter()]

        dataset = PanopticSegmentationDataset(
            point_cloud,
            task=task,
            tile_width=2,
            buffer_width=1,
            train=train,
            transforms=transforms,
            instance_segmentation_target_column=instance_segmentation_target_column,
            return_not_selected_points=return_not_selected_points,
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        expected_instance_segmentation_target = numpy.array([1, 1, -1], dtype=numpy.float64)

        numpy.testing.assert_array_equal(
            expected_instance_segmentation_target, tile["instance_segmentation_target"][tile_sort_indices]
        )
        if return_not_selected_points:
            assert len(tile["instance_segmentation_target_not_selected"]) == 0

        if len(transforms) == 0:
            expected_instance_segmentation_offset_target = numpy.array(
                [[0, 0.5, 0], [0, -0.5, 0], [-1, -1, -1]], dtype=numpy.float64
            )

            numpy.testing.assert_array_equal(
                expected_instance_segmentation_offset_target,
                tile["instance_segmentation_offset_target"][tile_sort_indices],
            )
        else:
            instance_ids = tile["instance_segmentation_target"]
            for instance_id in numpy.unique(instance_ids):
                if instance_id == -1:
                    assert (tile["instance_segmentation_offset_target"][instance_ids == instance_id] == -1).all()
                else:
                    instance_centers = (
                        tile["points"][:, :3][instance_ids == instance_id]
                        + tile["instance_segmentation_offset_target"][instance_ids == instance_id]
                    )
                    # offsets for all points of an instance should point to the same center
                    assert (instance_centers - instance_centers[0] < 1e-4).all()

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("train", [True, False])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_extra_columns(
        self,
        point_cloud: PointCloud,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        train: bool,
        return_not_selected_points: bool,
    ):

        extra_columns = ["intensity"]
        dataset = PanopticSegmentationDataset(
            point_cloud,
            task=task,
            tile_width=2,
            buffer_width=1,
            train=train,
            extra_columns=extra_columns,
            return_not_selected_points=return_not_selected_points,
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        assert "intensity" in tile
        expected_intensity = numpy.array([1, 2, 2], dtype=numpy.float64)
        numpy.testing.assert_array_equal(expected_intensity, tile["intensity"][tile_sort_indices])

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
            PanopticSegmentationDataset(point_cloud, task=task, tile_width=2, buffer_width=1, train=True)

    def test_invalid_mask_column(self, point_cloud: PointCloud):
        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                train=True,
                mask_column="invalid",
            )

    @pytest.mark.parametrize("index", [numpy.array([[0, 0], [1, 1]]), numpy.array([0])])
    def test_invalid_index(self, index: numpy.ndarray, point_cloud: PointCloud):
        with pytest.raises(ValueError):
            dataset = PanopticSegmentationDataset(
                point_cloud, task="panoptic_segmentation", tile_width=2, buffer_width=1, train=True
            )
            _ = dataset[index]

    def test_kd_tree_caching(self, point_cloud: PointCloud, cache_dir: str):

        kd_tree_files = [file for file in os.listdir(cache_dir) if file.endswith(".pickle")]

        assert len(kd_tree_files) == 0

        PanopticSegmentationDataset(
            point_cloud, task="panoptic_segmentation", tile_width=2, buffer_width=1, train=True, cache_dir=cache_dir
        )

        kd_tree_files = [file for file in os.listdir(cache_dir) if file.endswith(".pickle")]
        kd_tree_file_path = os.path.join(cache_dir, kd_tree_files[0])
        kd_tree_file_size = os.path.getsize(kd_tree_file_path)

        assert len(kd_tree_files) == 1

        dataset = PanopticSegmentationDataset(
            point_cloud, task="panoptic_segmentation", tile_width=2, buffer_width=1, train=True, cache_dir=cache_dir
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        numpy.testing.assert_array_equal(numpy.array([0, 1, 2], dtype=numpy.int64), tile["indices"][tile_sort_indices])

        # the cached file is overwritten here
        # since the overwrite_cache option is enabled in the following, the cached file should be recreated
        with open(kd_tree_file_path, "w", encoding="utf-8") as f:
            f.write("test")

        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            train=True,
            cache_dir=cache_dir,
            overwrite_cache=True,
        )
        new_kd_tree_file_size = os.path.getsize(kd_tree_file_path)

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        assert kd_tree_file_size == new_kd_tree_file_size
        numpy.testing.assert_array_equal(numpy.array([0, 1, 2], dtype=numpy.int64), tile["indices"][tile_sort_indices])

    def test_transforms(self, point_cloud: PointCloud):
        def shift_point_cloud(point_cloud: PointCloud):
            point_cloud[["x", "y", "z"]] = point_cloud.xyz() + 1
            return point_cloud

        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            train=True,
            transforms=[shift_point_cloud],
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        numpy.testing.assert_array_equal(
            numpy.array([[1, 1, 1], [1, 2, 1], [1, 3.5, 1]], dtype=numpy.float64), tile["points"][tile_sort_indices]
        )
        numpy.testing.assert_array_equal(numpy.array([0, 1, 2], dtype=numpy.int64), tile["indices"][tile_sort_indices])

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    def test_custom_instance_center(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        point_cloud: PointCloud,
    ):
        def get_instance_center(instance_points: PointCloud) -> numpy.ndarray:
            return instance_points.xyz().min(axis=0)

        dataset = PanopticSegmentationDataset(
            point_cloud, task=task, tile_width=2, buffer_width=0, train=True, get_instance_center=get_instance_center
        )

        tile = dataset[1]
        tile_sort_indices = numpy.argsort(tile["indices"])

        numpy.testing.assert_array_equal(
            numpy.array([[0, 0, 0], [0, -1, 0]], dtype=numpy.float64),
            tile["instance_segmentation_offset_target"][tile_sort_indices],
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
            point_cloud,
            task=task,
            tile_width=0.5,
            buffer_width=0.5,
            train=True,
            invalid_instance_id=invalid_instance_id,
        )

        tile = dataset[2]

        assert tile["instance_segmentation_offset_target"][0, 0] == -1  # type: ignore[index]

    def test_limited_tile_size(self, point_cloud: PointCloud):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            return_not_selected_points=True,
            train=True,
            max_points_per_tile=1,
        )

        tile = dataset[1]

        assert len(tile["points"]) == 1
        assert len(tile["indices"]) == 1
        assert tile["indices"][0] in [0, 1]
        assert len(tile["points_not_selected"]) == 2
        assert len(tile["indices_not_selected"]) == 2
        assert numpy.isin(tile["indices_not_selected"], [0, 1, 2]).all()
        assert tile["indices"][0] not in tile["indices_not_selected"]
        assert tile["is_in_center_not_selected"].sum() == 1
        assert tile["indices_not_selected"][numpy.argmin(tile["is_in_center_not_selected"])] == 2

    def test_custom_random_generator(self, point_cloud: PointCloud):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            train=True,
            generator=numpy.random.Generator(numpy.random.PCG64()),
        )

        tile = dataset[1]

        assert len(tile["indices"]) == 3

    def test_empty_tile_train(self, point_cloud: PointCloud):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            return_not_selected_points=True,
            train=True,
            max_points_per_tile=1,
        )

        tile = dataset[numpy.array([1000, 1000, 1000])]

        assert len(tile["points"]) == 0
        assert len(tile["indices"]) == 0
