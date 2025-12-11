"""Tests for pointtorch.dataloading.PanopticSegmentationDataset"""

from pathlib import Path
import shutil
from typing import cast, Any, Dict, Optional, List, Literal

import numpy as np
import numpy.typing as npt
import pytest

from pointtorch import PointCloud
from pointtorch_dev.dataloading import PanopticSegmentationDataset
from pointtorch_dev.transforms import RandomJitter, RandomRotate, TranslateToOrigin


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
        cache_dir = Path("./tmp/test/io/TestPanopticSegmentationDataset")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("in_memory", [True, False])
    def test_internal_tile_io(  # pylint: disable=too-many-locals
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        stage: str,
        in_memory: bool,
    ):
        def create_dataset(
            num_points: Optional[int] = None, overwrite_cache: bool = False
        ) -> PanopticSegmentationDataset:
            return PanopticSegmentationDataset(
                point_cloud.iloc[:num_points],
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage=stage,
                cache_dir=cache_dir,
                in_memory=in_memory,
                overwrite_cache=overwrite_cache,
            )

        tiles_dir = cache_dir / "tiles"

        # check that tile_origin is correct and that exactly one file was created and buffer its info for later checks
        dataset = create_dataset()

        np.testing.assert_array_equal(dataset.tile_origin, np.array([0, 0]))

        cache_files = list(tiles_dir.iterdir())
        assert len(cache_files) == 1
        file = cache_files[0]
        file_path, file_size = str(file), file.stat().st_size

        # check that the in_memory flag indeed loads the tiles into memory, not relying on the (deleted) file on disk
        file.unlink()

        query_point = np.array([0.0, 1.0])
        if in_memory:
            assert dataset[query_point]
        else:
            with pytest.raises(FileNotFoundError):
                _ = dataset[query_point]

        # check that the overwrite_cache flag indeed overwrites the (temporarily dummy) cache file and that the
        # resulting file is identical to the original dataset's one
        _ = create_dataset()

        for cache_file in tiles_dir.iterdir():
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write("Dummy")

        _ = create_dataset(overwrite_cache=True)

        cache_files = list(tiles_dir.iterdir())
        assert len(cache_files) == 1
        assert file_path == str(cache_files[0])
        assert file_size == cache_files[0].stat().st_size

        # check that a different file results from creating a dataset with identical parameters, but on a subset of the
        # original point cloud
        cache_files[0].unlink()

        _ = create_dataset(num_points=3)

        cache_files = list(tiles_dir.iterdir())
        assert len(cache_files) == 1
        assert file_path != str(cache_files[0])
        assert file_size > cache_files[0].stat().st_size

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("in_memory", [True, False])
    def test_internal_tile_querying(self, point_cloud: PointCloud, cache_dir: Path, stage: str, in_memory: bool):
        # run twice to test fresh creation of internal tiles and then loading them from disk
        for _ in range(2):
            dataset = PanopticSegmentationDataset(
                point_cloud,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage=stage,
                cache_dir=cache_dir,
                in_memory=in_memory,
            )

            query_point = np.array([0.0, 1.4])
            tiles = dataset._fetch_tiles(query_point)  # pylint: disable=protected-access

            expected_tile_columns = ["x", "y", "z", "intensity", "classification", "instance_id", "point_indices"]
            assert isinstance(tiles, PointCloud) and expected_tile_columns == tiles.columns.tolist()

            expected_point_indices = np.array([0, 1, 2, 3, 4] if stage == "train" else [0, 1, 2, 3])
            np.testing.assert_array_equal(expected_point_indices, tiles["point_indices"].sort_values())

            query_point = np.array([0.0, 6.6])
            tiles = dataset._fetch_tiles(query_point)  # pylint: disable=protected-access

            expected_point_indices = np.array([2, 3, 4] if stage == "train" else [3, 4])
            np.testing.assert_array_equal(expected_point_indices, tiles["point_indices"].sort_values())

            query_point = np.array([1000, 1000])
            tiles = dataset._fetch_tiles(query_point)  # pylint: disable=protected-access
            assert isinstance(tiles, PointCloud) and len(tiles) == 0

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("in_memory", [True, False])
    @pytest.mark.parametrize("test_loading", [True, False])
    def test_internal_tile_in_memory_loading(
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        stage: str,
        in_memory: bool,
        test_loading: bool,
    ):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage=stage,
            cache_dir=cache_dir,
            in_memory=in_memory,
        )

        # either way, loads internal tiles into memory or keeps them there
        dataset.load_tiles()

        if not test_loading:
            # either way, unloads internal tiles from memory (removes their references, if any)
            dataset.unload_tiles()

        # delete all cache files to verify, if tiles are currently kept in memory
        cache_files = list((cache_dir / "tiles").iterdir())
        for cache_file in cache_files:
            cache_file.unlink()

        query_point = np.array([0.0, 1.0])
        if test_loading:
            assert dataset[query_point]
        else:
            with pytest.raises(FileNotFoundError):
                _ = dataset[query_point]

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("columns", [None, ["intensity"]])
    @pytest.mark.parametrize("semantic_segmentation_target_column", [None, "semantic_segmentation_label"])
    @pytest.mark.parametrize("query_point", [np.array([0.0, 1.0]), np.array([0.0, 1.0, 0.0])])
    @pytest.mark.parametrize("full_resolution", [True, False])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_panoptic_segmentation_dataset(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        columns: Optional[List[str]],
        semantic_segmentation_target_column: str,
        query_point: npt.NDArray,
        full_resolution: bool,
        stage: str,
        return_not_selected_points: Optional[bool],
        point_cloud: PointCloud,
        point_cloud_full_resolution: PointCloud,
        cache_dir: Path,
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
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=1,
            columns=columns,
            return_not_selected_points=return_not_selected_points,
            stage=stage,
            **kwargs,
        )

        assert len(dataset) == len(point_cloud)

        tile = dataset[query_point]
        tile_sort_indices = np.argsort(tile["indices"])

        selected_features = ["x", "y", "z"]
        if columns is not None:
            selected_features.extend(columns)

        expected_dataset_id = "test"
        expected_indices = (
            np.array([0, 2, 4], dtype=np.int64) if full_resolution else np.array([0, 1, 2], dtype=np.int64)
        )
        expected_points = point_cloud.iloc[expected_indices][selected_features].to_numpy()
        expected_is_in_center = np.array([True, True, False])
        expected_semantic_segmentation_target = point_cloud.iloc[expected_indices][
            semantic_segmentation_target_column
        ].to_numpy()

        assert expected_dataset_id == tile["dataset_id"]
        np.testing.assert_almost_equal(expected_points, cast(npt.NDArray, tile["points"][tile_sort_indices]))
        np.testing.assert_array_equal(expected_indices, tile["indices"][tile_sort_indices])
        np.testing.assert_array_equal(expected_is_in_center, tile["is_in_center"][tile_sort_indices])
        if task in ["semantic_segmentation", "panoptic_segmentation"] and stage != "predict":
            np.testing.assert_array_equal(
                expected_semantic_segmentation_target, tile["semantic_segmentation_target"][tile_sort_indices]
            )

        if full_resolution and return_not_selected_points:
            tile_sort_indices = np.argsort(tile["indices_not_selected"])
            expected_indices_not_selected = np.array([1, 3], dtype=np.int64)
            expected_points_not_selected = point_cloud.iloc[expected_indices_not_selected][selected_features].to_numpy()
            np.testing.assert_array_equal(
                expected_indices_not_selected, tile["indices_not_selected"][tile_sort_indices]
            )
            np.testing.assert_almost_equal(
                expected_points_not_selected, cast(npt.NDArray, tile["points_not_selected"][tile_sort_indices])
            )

            if task in ["semantic_segmentation", "panoptic_segmentation"] and stage != "predict":
                expected_semantic_segmentation_target = point_cloud.iloc[expected_indices_not_selected][
                    semantic_segmentation_target_column
                ].to_numpy()

                np.testing.assert_array_equal(
                    expected_semantic_segmentation_target,
                    tile["semantic_segmentation_target_not_selected"][tile_sort_indices],
                )
        elif return_not_selected_points:
            assert len(tile["points_not_selected"]) == 0
            assert len(tile["indices_not_selected"]) == 0
            if task in ["semantic_segmentation", "panoptic_segmentation"] and stage != "predict":
                assert len(tile["semantic_segmentation_target_not_selected"]) == 0
        else:
            assert "points_not_selected" not in tile
            assert "indices_not_selected" not in tile
            assert "is_in_center_not_selected" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile

        if stage == "predict":
            assert "semantic_segmentation_target" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile

    @pytest.mark.parametrize("instance_segmentation_target_column", [None, "instance_segmentation_label"])
    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "val", "test", "predict"])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_instance_segmentation_target(  # pylint: disable=too-many-locals
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        instance_segmentation_target_column: Optional[str],
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        stage: str,
        return_not_selected_points: bool,
    ):

        if instance_segmentation_target_column is not None:
            point_cloud = point_cloud.rename(  # type: ignore[assignment]
                {"instance_id": instance_segmentation_target_column}, axis=1
            )
        else:
            instance_segmentation_target_column = "instance_id"

        transforms = [TranslateToOrigin(), RandomRotate(), RandomJitter()] if stage == "train" else []

        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=1,
            stage=stage,
            transforms=transforms,
            instance_segmentation_target_column=instance_segmentation_target_column,
            return_not_selected_points=return_not_selected_points,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])

        if stage != "predict":
            expected_instance_segmentation_target = np.array([1, 1, -1], dtype=np.float64)

            np.testing.assert_array_equal(
                expected_instance_segmentation_target, tile["instance_segmentation_target"][tile_sort_indices]
            )
            if return_not_selected_points:
                assert len(tile["instance_segmentation_target_not_selected"]) == 0

            if len(transforms) == 0:
                expected_instance_segmentation_offset_target = np.array(
                    [[0, 0.5, 0], [0, -0.5, 0], [-1, -1, -1]], dtype=np.float64
                )

                np.testing.assert_array_equal(
                    expected_instance_segmentation_offset_target,
                    tile["instance_segmentation_offset_target"][tile_sort_indices],
                )
            else:
                instance_ids = tile["instance_segmentation_target"]
                for instance_id in np.unique(instance_ids):
                    if instance_id == -1:
                        assert (tile["instance_segmentation_offset_target"][instance_ids == instance_id] == -1).all()
                    else:
                        instance_centers = (
                            tile["points"][:, :3][instance_ids == instance_id]
                            + tile["instance_segmentation_offset_target"][instance_ids == instance_id]
                        )
                        # offsets for all points of an instance should point to the same center
                        assert (instance_centers - instance_centers[0] < 1e-4).all()
        else:
            assert "semantic_segmentation_target" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile
            assert "instance_segmentation_target" not in tile
            assert "instance_segmentation_target_not_selected" not in tile
            assert "instance_segmentation_offset_target" not in tile

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("id_to_class", [None, {0: "class_0", 1: "class_1"}])
    @pytest.mark.parametrize("use_semantic_segmentation_target_column", [True, False])
    def test_semantic_class_distribution(
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        id_to_class: Optional[Dict[int, str]],
        use_semantic_segmentation_target_column: bool,
    ):
        if not use_semantic_segmentation_target_column:
            point_cloud.drop(columns="classification", inplace=True)

        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=1,
            stage="train" if use_semantic_segmentation_target_column else "predict",
            id_to_class=id_to_class,
        )

        if use_semantic_segmentation_target_column and id_to_class is not None:
            expected_class_distribution = np.array([2, 3], dtype=np.int64)
            np.testing.assert_array_equal(expected_class_distribution, dataset.semantic_class_distribution())
        else:
            assert dataset.semantic_class_distribution() is None

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("move_to_to_tile_corner", [True, False])
    def test_is_in_center(self, point_cloud: PointCloud, cache_dir: Path, stage: str, move_to_to_tile_corner: bool):
        if move_to_to_tile_corner:
            point_cloud.loc[0, ["x", "y"]] = [-1, 0]

        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage=stage,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])

        # in train mode, a random rotation is applied to the tile that would move corner points from within (excludes
        # buffer region) out of the center region
        expected_is_in_center = (
            np.array([False, True, False])
            if (stage == "train" and move_to_to_tile_corner)
            else np.array([True, True, False])
        )
        np.testing.assert_array_equal(expected_is_in_center, tile["is_in_center"][tile_sort_indices])

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_extra_columns(
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        stage: str,
        return_not_selected_points: bool,
    ):

        extra_columns = ["intensity"]
        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=1,
            stage=stage,
            extra_columns=extra_columns,
            return_not_selected_points=return_not_selected_points,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])

        assert "intensity" in tile
        expected_intensity = np.array([1, 2, 2], dtype=np.float64)
        np.testing.assert_array_equal(expected_intensity, tile["intensity"][tile_sort_indices])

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
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            point_cloud.drop(column_to_drop, axis=1, inplace=True)
            PanopticSegmentationDataset(
                point_cloud, cache_dir=cache_dir, task=task, tile_width=2, buffer_width=1, stage="train"
            )

    def test_invalid_mask_column(self, point_cloud: PointCloud, cache_dir: Path):
        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage="train",
                mask_column="invalid",
            )

    @pytest.mark.parametrize("query_point", [np.array([[0, 0], [1, 1]]), np.array([0])])
    def test_invalid_query_point(self, query_point: npt.NDArray, point_cloud: PointCloud, cache_dir: Path):
        with pytest.raises(ValueError):
            dataset = PanopticSegmentationDataset(
                point_cloud,
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage="train",
            )
            _ = dataset[query_point]

    def test_transforms(self, point_cloud: PointCloud, cache_dir: Path):
        def shift_point_cloud(pc: PointCloud):
            pc[["x", "y", "z"]] = pc.xyz() + 1
            return pc

        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage="train",
            transforms=[shift_point_cloud],
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])

        np.testing.assert_array_equal(
            np.array([[1, 1, 1], [1, 2, 1], [1, 3.5, 1]], dtype=np.float64), tile["points"][tile_sort_indices]
        )
        np.testing.assert_array_equal(np.array([0, 1, 2], dtype=np.int64), tile["indices"][tile_sort_indices])

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    def test_custom_instance_center(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        point_cloud: PointCloud,
        cache_dir: Path,
    ):
        def get_instance_center(instance_points: PointCloud) -> npt.NDArray:
            return instance_points.xyz().min(axis=0)

        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=0,
            stage="train",
            get_instance_center=get_instance_center,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])

        np.testing.assert_array_equal(
            np.array([[0, 0, 0], [0, -1, 0]], dtype=np.float64),
            tile["instance_segmentation_offset_target"][tile_sort_indices],
        )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("invalid_instance_id", [-1, -2])
    def test_offset_for_points_without_instance_id(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        invalid_instance_id: int,
        point_cloud: PointCloud,
        cache_dir: Path,
    ):
        point_cloud.replace({"instance_id": {-1: invalid_instance_id}}, inplace=True)
        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task=task,
            tile_width=0.5,
            buffer_width=0.5,
            stage="train",
            invalid_instance_id=invalid_instance_id,
        )

        tile = dataset[np.array([0.0, 2.5])]

        assert tile["instance_segmentation_offset_target"][0, 0] == -1  # type: ignore[index]

    def test_limited_tile_size(self, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            return_not_selected_points=True,
            stage="train",
            max_points_per_tile=1,
        )

        tile = dataset[np.array([0.0, 1.0])]

        assert len(tile["points_not_selected"]) == 2
        assert len(tile["indices_not_selected"]) == 2
        assert np.isin(tile["indices_not_selected"], [0, 1, 2]).all()
        assert tile["indices"][0] not in tile["indices_not_selected"]
        assert tile["is_in_center_not_selected"].sum() == 1
        assert tile["indices_not_selected"][np.argmin(tile["is_in_center_not_selected"])] == 2

    def test_custom_random_generator(self, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage="train",
            generator=np.random.Generator(np.random.PCG64()),
        )

        tile = dataset[np.array([0.0, 1.0])]

        assert len(tile["indices"]) == 3

    def test_empty_tile_train(self, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            return_not_selected_points=True,
            stage="train",
            max_points_per_tile=1,
        )

        tile = dataset[np.array([1000, 1000, 1000])]

        assert len(tile["points"]) == 0
        assert len(tile["indices"]) == 0
