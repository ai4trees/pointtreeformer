"""Tests for pointtorch.dataloading.PanopticSegmentationDataset"""  # pylint: disable=too-many-lines

from pathlib import Path
import gc
import shutil
from typing import cast, Any, Dict, List, Literal, Optional, Union

import numpy as np
import numpy.typing as npt
import pytest

from pointtorch import PointCloud
from pointtorch_dev.dataloading import PanopticSegmentationDataset
from pointtorch_dev.transforms import RandomJitter, RandomRotate, TranslateToOrigin, TreeMixer


class TestPanopticSegmentationDataset:  # pylint: disable=too-many-public-methods
    """Tests for pointtorch.dataloading.PanopticSegmentationDataset."""

    @pytest.fixture
    def point_cloud(self) -> PointCloud:
        columns = ["x", "y", "z", "intensity", "classification", "instance_id"]
        point_cloud = PointCloud(
            [[0, 0, 0, 1, 0, 0], [0, 1, 2, 2, 1, 0], [0, 2.5, 1, 2, 1, -1], [0, 4, 0, 1, 1, -1], [0, 5, 0, 2, 0, 1]],
            columns=columns,
            identifier="test",
        )
        point_cloud[["x", "y", "z"]] = point_cloud[["x", "y", "z"]].astype(np.float64)
        return point_cloud

    @pytest.fixture
    def point_cloud_full_resolution(self) -> PointCloud:
        columns = ["x", "y", "z", "intensity", "classification", "instance_id", "is_in_downsampled"]
        point_cloud = PointCloud(
            [
                [0, 0, 0, 1, 0, 0, True],
                [0, 0.9, 0, 1, 0, 0, False],
                [0, 1, 2, 2, 1, 0, True],
                [0, 1.2, 0, 2, 1, 0, False],
                [0, 2.5, 1, 2, 1, -1, True],
                [0, 4, 0, 1, 1, -1, True],
                [0, 5, 0, 2, 0, 1, True],
            ],
            columns=columns,
            identifier="test",
        )
        point_cloud[["x", "y", "z"]] = point_cloud[["x", "y", "z"]].astype(np.float64)
        return point_cloud

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/io/TestPanopticSegmentationDataset")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        gc.collect()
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
            num_points: Optional[int] = None,
            tile_width: float = 2,
            min_instance_proportion_per_tile: Optional[float] = None,
            overwrite_cache: bool = False,
        ) -> PanopticSegmentationDataset:
            return PanopticSegmentationDataset(
                point_cloud.iloc[:num_points],
                dataset_id=point_cloud.identifier,
                task="panoptic_segmentation",
                tile_width=tile_width,
                buffer_width=1,
                stage=stage,
                cache_dir=cache_dir,
                in_memory=in_memory,
                min_instance_proportion_per_tile=min_instance_proportion_per_tile,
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

        # check that a new and different file results from creating a dataset with identical parameters, but on a subset
        # of the original point cloud or on the same point cloud, but with a major parameter changed
        for params in [{"num_points": 3}, {"tile_width": 1}, {"min_instance_proportion_per_tile": 0.5}]:
            cache_files[0].unlink()

            _ = create_dataset(**params)

            cache_files = list(tiles_dir.iterdir())
            assert len(cache_files) == 1
            assert file_path != str(cache_files[0])

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("in_memory", [True, False])
    def test_internal_tile_querying(self, point_cloud: PointCloud, cache_dir: Path, stage: str, in_memory: bool):
        # run twice to test fresh creation of internal tiles and then loading them from disk
        for _ in range(2):
            dataset = PanopticSegmentationDataset(
                point_cloud,
                dataset_id=point_cloud.identifier,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage=stage,
                cache_dir=cache_dir,
                in_memory=in_memory,
            )

            tile_indices = [(0, 0), (0, 0)]
            tiles = dataset._get_tiles_by_index(tile_indices)  # pylint: disable=protected-access

            # verify that only unique tiles of all requested (duplicate) ones are loaded and returned
            expected_point_indices = np.array([0, 1]) if stage == "train" else np.array([0, 1, 2])
            np.testing.assert_array_equal(expected_point_indices, tiles["point_indices"].sort_values())

            query_point = np.array([0.0, 1.4])
            tiles = dataset._fetch_tiles(query_point)  # pylint: disable=protected-access

            expected_tile_columns = [
                "x",
                "y",
                "z",
                "intensity",
                "classification",
                "instance_id",
                "point_indices",
                "downsampled_point_indices",
            ]
            assert isinstance(tiles, PointCloud) and expected_tile_columns == tiles.columns.tolist()

            # Train mode: All indices being part of the result verifies that the search for tiles in reach (here of
            # the tile with index [0, 0]) is not bounded to direct neighbors => result includes tiles [0, 1] and [0, 2].
            # Non-train mode: Indices 1 and 2 each being part of the result only once also verifies the internal de-
            # duplication of indices, as they are shared with the tiles [0, 0] and [0, 1] (their buffer regions).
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
    def test_internal_tile_in_memory_loading(  # pylint: disable=too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        stage: str,
        in_memory: bool,
        test_loading: bool,
    ):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id=point_cloud.identifier,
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
    @pytest.mark.parametrize("center_width", [None, 1.9])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_panoptic_segmentation_dataset(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements, too-many-positional-arguments
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        columns: Optional[List[str]],
        semantic_segmentation_target_column: str,
        query_point: npt.NDArray,
        full_resolution: bool,
        stage: str,
        center_width: Optional[float],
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
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            tile_width=2.7,
            buffer_width=0.3,
            center_width=center_width,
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
        expected_is_in_center = (
            np.array([False, True, False]) if center_width is not None else np.array([True, True, False])
        )
        if center_width is None:
            expected_is_in_overlap = np.array([False, False, True])
        else:
            expected_is_in_overlap = np.array([True, False, True])
        expected_is_in_buffer = np.array([False, False, True])
        expected_semantic_segmentation_target = point_cloud.iloc[expected_indices][
            semantic_segmentation_target_column
        ].to_numpy()

        assert expected_dataset_id == tile["dataset_id"]
        np.testing.assert_almost_equal(cast(npt.NDArray, tile["points"][tile_sort_indices]), expected_points)
        np.testing.assert_array_equal(tile["tile_center"], query_point[:2].reshape(1, -1))
        np.testing.assert_array_equal(tile["indices"][tile_sort_indices], expected_indices)

        if stage != "train":
            # during training is_in_buffer and is_in_center mask may be different due to tile rotation
            # this is already tested in test_is_buffer_and_center, so we only test validation here
            np.testing.assert_array_equal(tile["is_in_buffer"][tile_sort_indices], expected_is_in_buffer)
            np.testing.assert_array_equal(tile["is_in_center"][tile_sort_indices], expected_is_in_center)
            np.testing.assert_array_equal(tile["is_in_overlap"][tile_sort_indices], expected_is_in_overlap)
        else:
            assert "is_in_overlap" not in tile
            assert "is_in_center" in tile
            assert "is_in_buffer" in tile

        if task in ["semantic_segmentation", "panoptic_segmentation"] and stage != "predict":
            np.testing.assert_array_equal(
                expected_semantic_segmentation_target, tile["semantic_segmentation_target"][tile_sort_indices]
            )

        if full_resolution and return_not_selected_points:
            tile_sort_indices = np.argsort(tile["indices_not_selected"])
            expected_indices_not_selected = np.array([1, 3], dtype=np.int64)
            expected_points_not_selected = point_cloud.iloc[expected_indices_not_selected][selected_features].to_numpy()
            expected_is_in_center_not_selected = np.array([True, True])
            expected_is_in_overlap_not_selected = np.array([False, False])
            np.testing.assert_array_equal(
                expected_indices_not_selected, tile["indices_not_selected"][tile_sort_indices]
            )
            np.testing.assert_almost_equal(
                expected_points_not_selected, cast(npt.NDArray, tile["points_not_selected"][tile_sort_indices])
            )
            np.testing.assert_array_equal(
                tile["is_in_center_not_selected"][tile_sort_indices], expected_is_in_center_not_selected
            )
            if stage != "train":
                np.testing.assert_array_equal(
                    tile["is_in_overlap_not_selected"][tile_sort_indices], expected_is_in_overlap_not_selected
                )
            else:
                assert "is_in_overlap_not_selected" not in tile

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
            assert "is_in_buffer_not_selected" not in tile
            assert "is_in_center_not_selected" not in tile
            assert "is_in_overlap_not_selected" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile

        if stage == "predict":
            assert "semantic_segmentation_target" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile

    @pytest.mark.parametrize("instance_segmentation_target_column", [None, "instance_segmentation_label"])
    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "val", "test", "predict"])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    @pytest.mark.parametrize("return_instance_offsets", [True, False])
    @pytest.mark.parametrize("invalid_instance_id", [-1, 0])
    def test_instance_segmentation_target(  # pylint: disable=too-many-locals, too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        instance_segmentation_target_column: Optional[str],
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        stage: str,
        return_not_selected_points: bool,
        return_instance_offsets: bool,
        invalid_instance_id: int,
    ):
        start_instance_id = invalid_instance_id + 1

        if instance_segmentation_target_column is not None:
            point_cloud = point_cloud.rename(  # type: ignore[assignment]
                {"instance_id": instance_segmentation_target_column}, axis=1
            )
        else:
            instance_segmentation_target_column = "instance_id"
        point_cloud[instance_segmentation_target_column] += start_instance_id

        transforms = [TranslateToOrigin(), RandomRotate(), RandomJitter()] if stage == "train" else []

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=1,
            stage=stage,
            transforms=transforms,
            instance_segmentation_target_column=instance_segmentation_target_column,
            return_not_selected_points=return_not_selected_points,
            return_instance_offsets=return_instance_offsets,
            invalid_instance_id=invalid_instance_id,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])
        instance_segmentation_offset_target = "instance_segmentation_offset_target"

        if stage != "predict":
            expected_instance_segmentation_target = np.array([0, 0, -1], dtype=np.float64) + start_instance_id

            np.testing.assert_array_equal(
                expected_instance_segmentation_target, tile["instance_segmentation_target"][tile_sort_indices]
            )
            if return_not_selected_points:
                assert len(tile["instance_segmentation_target_not_selected"]) == 0

            if not return_instance_offsets:
                assert instance_segmentation_offset_target not in tile
            elif len(transforms) == 0:
                expected_instance_segmentation_offset_target = np.array(
                    [[0, 0.5, 1], [0, -0.5, -1], [-1, -1, -1]], dtype=np.float64
                )

                np.testing.assert_array_equal(
                    expected_instance_segmentation_offset_target,
                    tile[instance_segmentation_offset_target][tile_sort_indices],
                )
            else:
                instance_ids = tile["instance_segmentation_target"]
                for instance_id in np.unique(instance_ids):
                    if instance_id == invalid_instance_id:
                        assert (tile[instance_segmentation_offset_target][instance_ids == instance_id] == -1).all()
                    else:
                        instance_centers = (
                            tile["points"][:, :3][instance_ids == instance_id]
                            + tile[instance_segmentation_offset_target][instance_ids == instance_id]
                        )
                        # offsets for all points of an instance should point to the same center
                        assert (instance_centers - instance_centers[0] < 1e-4).all()
        else:
            assert "semantic_segmentation_target" not in tile
            assert "semantic_segmentation_target_not_selected" not in tile
            assert "instance_segmentation_target" not in tile
            assert "instance_segmentation_target_not_selected" not in tile
            assert instance_segmentation_offset_target not in tile

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("invalid_instance_id", [-1, 0])
    def test_custom_instance_center(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        point_cloud: PointCloud,
        cache_dir: Path,
        invalid_instance_id: int,
    ):
        start_instance_id = invalid_instance_id + 1

        def get_instance_center(instance_points: PointCloud) -> npt.NDArray:
            return instance_points.xyz().min(axis=0)

        point_cloud["instance_id"] += start_instance_id

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=0,
            stage="train",
            get_instance_center=get_instance_center,
            invalid_instance_id=invalid_instance_id,
            return_instance_offsets=True,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sort_indices = np.argsort(tile["indices"])

        np.testing.assert_array_equal(
            np.array([[0, 0, 0], [0, -1, -2]], dtype=np.float64),
            tile["instance_segmentation_offset_target"][tile_sort_indices],
        )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("invalid_instance_id", [0, -1])
    def test_offset_for_points_without_instance_id(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        invalid_instance_id: int,
        point_cloud: PointCloud,
        cache_dir: Path,
    ):
        start_instance_id = invalid_instance_id + 1
        point_cloud["instance_id"] += start_instance_id

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            tile_width=0.5,
            buffer_width=0.5,
            stage="train",
            invalid_instance_id=invalid_instance_id,
            return_instance_offsets=True,
        )

        tile = dataset[np.array([0.0, 2.5])]

        assert tile["instance_segmentation_offset_target"][0, 0] == -1  # type: ignore[index]

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation"])
    def test_unlabeled_instance_ids_are_ignored(
        self,
        task: Literal["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"],
        point_cloud: PointCloud,
        cache_dir: Path,
    ):
        unlabeled_instance_id = -2
        point_cloud.loc[1, "instance_id"] = unlabeled_instance_id

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            tile_width=0.5,
            buffer_width=0,
            stage="train",
            invalid_instance_id=-1,
            unlabeled_instance_id=unlabeled_instance_id,
            return_instance_offsets=True,
        )

        tile = dataset[np.array([0.0, 1.0])]

        assert len(tile["points"]) == 1

        assert (cast(npt.NDArray, tile["instance_segmentation_target"]) == unlabeled_instance_id).all()
        assert (cast(npt.NDArray, tile["instance_segmentation_offset_target"]) == -1).all()

    @pytest.mark.parametrize(
        "stage, task, return_instance_size_ratios",
        [
            ("train", "panoptic_segmentation", True),
            ("validate", "panoptic_segmentation", True),
            ("train", "panoptic_segmentation", False),
            ("predict", "panoptic_segmentation", True),
            ("train", "semantic_segmentation", True),
        ],
    )
    @pytest.mark.parametrize("downsampled", [True, False])
    @pytest.mark.parametrize("invalid_instance_id", [0, -1])
    def test_instance_size_ratios(
        self,
        stage: Literal["train", "predict"],
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        return_instance_size_ratios: bool,
        downsampled: bool,
        invalid_instance_id: int,
        point_cloud: PointCloud,
        point_cloud_full_resolution: PointCloud,
        cache_dir: Path,
    ):
        start_instance_id = invalid_instance_id + 1
        point_cloud["instance_id"] += start_instance_id
        point_cloud_full_resolution["instance_id"] += start_instance_id

        dataset = PanopticSegmentationDataset(
            point_cloud if downsampled else point_cloud_full_resolution,
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            stage=stage,
            tile_width=1,
            buffer_width=0,
            invalid_instance_id=invalid_instance_id,
            return_instance_size_ratios=return_instance_size_ratios,
        )

        tile = dataset[np.array([0.0, 0.1])]

        if downsampled:
            expected_instance_size_ratios = {start_instance_id: 0.5}
        else:
            expected_instance_size_ratios = {start_instance_id: 0.25}

        if return_instance_size_ratios and stage != "predict" and task != "semantic_segmentation":
            assert tile["instance_size_ratios"] == expected_instance_size_ratios
        else:
            assert "instance_size_ratios" not in tile

    @pytest.mark.parametrize("min_instance_proportion_per_tile", [None, 0.5, 0.8])
    @pytest.mark.parametrize("use_large_instance", [True, False])
    @pytest.mark.parametrize("instance_ids_mode", ["default", "invalid"])
    @pytest.mark.parametrize("invalid_instance_id", [0, -1])
    def test_instance_data(  # pylint: disable=too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        min_instance_proportion_per_tile: Optional[float],
        use_large_instance: bool,
        instance_ids_mode: Literal["default", "invalid"],
        invalid_instance_id: int,
    ):
        start_instance_id = invalid_instance_id + 1
        # temp. create an instance that spans multiple internal tiles (then only one instance present overall)
        if use_large_instance:
            point_cloud.loc[4, "instance_id"] = 0

        if instance_ids_mode == "invalid":
            point_cloud["instance_id"] = invalid_instance_id
        else:
            point_cloud["instance_id"] += start_instance_id

        # run twice to test fresh collection of instances and then loading their data from disk
        for _ in range(2):
            dataset = PanopticSegmentationDataset(
                point_cloud,
                dataset_id=point_cloud.identifier,
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                stage="train",
                tile_width=2,
                buffer_width=1,
                min_instance_proportion_per_tile=min_instance_proportion_per_tile,
                invalid_instance_id=invalid_instance_id,
            )

            instance_origins, instance_shapes, instance_sizes = dataset.instance_data()

            if instance_ids_mode == "invalid":
                assert instance_origins is None and instance_shapes is None
                assert len(instance_sizes) == 0
            else:
                if use_large_instance:
                    expected_instance_sizes = np.array([3], dtype=np.int64)
                    if min_instance_proportion_per_tile in [None, 0.8]:  # all 3 points considered
                        expected_instance_origins = np.array([[0, 2, 0]], dtype=np.float64)
                        expected_instance_shapes = np.array([[3, 2]], dtype=np.int64)
                    else:  # single point in distant tile is ignored
                        expected_instance_origins = np.array([[0, 0.5, 0]], dtype=np.float64)
                        expected_instance_shapes = np.array([[0.5, 2]], dtype=np.float64)
                else:
                    expected_instance_sizes = np.array([2, 1], dtype=np.int64)
                    expected_instance_origins = np.array([[0, 0.5, 0], [0, 5, 0]], dtype=np.float64)
                    expected_instance_shapes = np.array([[0.5, 2], [0, 0]], dtype=np.float64)

                np.testing.assert_array_equal(expected_instance_sizes, instance_sizes)
                np.testing.assert_array_equal(expected_instance_origins, instance_origins)
                np.testing.assert_array_equal(expected_instance_shapes, instance_shapes)

    @pytest.mark.parametrize("min_instance_proportion_per_tile", [None, 0.5, 0.8])
    @pytest.mark.parametrize("use_large_instance", [True, False])
    @pytest.mark.parametrize("invalid_instance_id", [0, -1])
    def test_get_instances_by_id(  # pylint: disable=too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        min_instance_proportion_per_tile: Optional[float],
        use_large_instance: bool,
        invalid_instance_id: int,
    ):
        start_instance_id = invalid_instance_id + 1

        # temp. create an instance that spans multiple internal tiles (then only one instance present overall)
        if use_large_instance:
            point_cloud.loc[4, "instance_id"] = 0
        point_cloud["instance_id"] += start_instance_id

        # run twice to test fresh collection of instances and then loading their data from disk
        for _ in range(2):
            dataset = PanopticSegmentationDataset(
                point_cloud,
                dataset_id=point_cloud.identifier,
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                stage="train",
                tile_width=2,
                buffer_width=1,
                min_instance_proportion_per_tile=min_instance_proportion_per_tile,
                invalid_instance_id=invalid_instance_id,
            )

            instance_ids = np.array([0]) if use_large_instance else np.array([0, 1])
            instances = dataset.get_instances_by_id(instance_ids + start_instance_id)
            assert len(instances) == len(instance_ids)

            instance = instances[0]
            assert isinstance(instance, PointCloud)
            assert instance.identifier is not None and str(start_instance_id) in instance.identifier
            assert instance.columns.tolist() == [
                "x",
                "y",
                "z",
                "intensity",
                "classification",
                "instance_id",
                "point_indices",
                "downsampled_point_indices",
            ]

            sorting_indices = np.argsort(instance["point_indices"])

            if use_large_instance and min_instance_proportion_per_tile in [None, 0.8]:
                expected_instance_point_indices = np.array([0, 1, 4])
                expected_instance_classificaton = np.array([0, 1, 0])
            else:
                expected_instance_point_indices = np.array([0, 1])
                expected_instance_classificaton = np.array([0, 1])

            np.testing.assert_array_equal(
                expected_instance_point_indices, instance["point_indices"].iloc[sorting_indices]
            )
            np.testing.assert_array_equal(
                expected_instance_classificaton, instance["classification"].iloc[sorting_indices]
            )

    @pytest.mark.parametrize("in_memory", [True, False])
    @pytest.mark.parametrize("test_loading", [True, False])
    def test_instance_data_in_memory(  # pylint: disable=too-many-positional-arguments
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        in_memory: bool,
        test_loading: bool,
    ):
        def create_dataset() -> PanopticSegmentationDataset:
            return PanopticSegmentationDataset(
                point_cloud,
                dataset_id=point_cloud.identifier,
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                stage="train",
                tile_width=2,
                buffer_width=1,
                in_memory=in_memory,
            )

        # create the dataset already once to generate cache files, so the next dataset loads all tile and instance data
        # from disk first instead of initially computing it
        if test_loading:
            _ = create_dataset()

        dataset = create_dataset()

        # delete all cache files to verify, if instance data is currently kept in memory
        cache_files = list((cache_dir / "tiles").iterdir())
        for cache_file in cache_files:
            cache_file.unlink()

        assert dataset.instance_data()[0] is not None
        # loading an instance requires the internal tiles to still be accessible
        if in_memory:
            assert dataset.get_instances_by_id(np.array([0])) is not None

    @pytest.mark.parametrize("center_width", [None, 2.0])
    @pytest.mark.parametrize("stage", ["predict", "train"])  # "train",
    def test_is_buffer_and_center(self, point_cloud: PointCloud, cache_dir: Path, center_width: float, stage: str):

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2.7,
            buffer_width=0.3,
            center_width=center_width,
            return_overlap_mask=True,
            stage=stage,
        )

        query_point = np.array([0.0, 1.0])
        tile = dataset[query_point]
        tile_sort_indices = np.argsort(tile["indices"])

        # in train mode, a random rotation is applied to the tile that can move corner points out of the buffer region
        if stage == "train":
            possible_is_in_buffer = (np.array([False, False, True]), np.array([False, False, False]))
            is_in_buffer_is_correct = False
            expected_is_in_buffer = possible_is_in_buffer[0]

            for possible_expected_is_in_buffer in possible_is_in_buffer:
                if (tile["is_in_buffer"][tile_sort_indices] == possible_expected_is_in_buffer).all():
                    expected_is_in_buffer = possible_expected_is_in_buffer
                    is_in_buffer_is_correct = True
                    break

            assert is_in_buffer_is_correct
        else:
            expected_is_in_buffer = np.array([False, False, True])
            np.testing.assert_array_equal(tile["is_in_buffer"][tile_sort_indices], expected_is_in_buffer)

        np.testing.assert_array_equal(tile["tile_center"], query_point.reshape(1, -1))

        if center_width is None:
            expected_is_in_center = ~expected_is_in_buffer
            expected_is_in_overlap = np.array([False, False, True])
        else:
            expected_is_in_center = np.array([True, True, False])
            expected_is_in_overlap = np.array([True, False, True])

        np.testing.assert_array_equal(tile["is_in_center"][tile_sort_indices], expected_is_in_center)
        np.testing.assert_array_equal(tile["is_in_overlap"][tile_sort_indices], expected_is_in_overlap)

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation", "instance_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("return_not_selected_points", [True, False])
    def test_extra_columns(  # pylint: disable=too-many-positional-arguments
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
            dataset_id=point_cloud.identifier,
            cache_dir=cache_dir,
            task=task,
            tile_width=2,
            buffer_width=1,
            stage=stage,
            extra_columns=extra_columns,
            return_not_selected_points=return_not_selected_points,
        )

        tile = dataset[np.array([0.0, 1.0])]
        tile_sorting_indices = np.argsort(tile["indices"])

        assert "intensity" in tile
        expected_intensity = np.array([1, 2, 2], dtype=np.float64)
        np.testing.assert_array_equal(expected_intensity, tile["intensity"][tile_sorting_indices])

    def test_invalid_invalid_instance_id(
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage="train",
                invalid_instance_id=2,
            )

    @pytest.mark.parametrize("min_instance_proportion_per_tile", [-1, 1.5])
    def test_invalid_min_instance_proportion_per_tile(
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        min_instance_proportion_per_tile: Optional[float],
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage="train",
                min_instance_proportion_per_tile=min_instance_proportion_per_tile,
            )

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("use_instance_segmentation_target_column", [True, False])
    def test_invalid_get_instance_by_id_access(
        self,
        point_cloud: PointCloud,
        cache_dir: Path,
        stage: str,
        use_instance_segmentation_target_column: bool,
    ):
        if not use_instance_segmentation_target_column:
            point_cloud.drop(columns=["instance_id"], inplace=True)
            stage = "predict"  # in this case, train mode of panoptic segmentation requires presence of instance IDs

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage=stage,
        )

        if not use_instance_segmentation_target_column or stage == "predict":
            # no instances present in the dataset
            with pytest.raises(ValueError):
                dataset.get_instances_by_id(np.array([0]))
        else:
            # invalid format of provided instance IDs
            with pytest.raises(ValueError):
                dataset.get_instances_by_id(np.array([[0], [1]]))
            with pytest.raises(ValueError):
                dataset.get_instances_by_id(np.array([]))
            # instance ID out of range
            with pytest.raises(IndexError):
                dataset.get_instances_by_id(np.array([-1, 0]))
            with pytest.raises(IndexError):
                dataset.get_instances_by_id(np.array([1, 5]))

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
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                task=task,
                tile_width=2,
                buffer_width=1,
                stage="train",
            )

    @pytest.mark.parametrize("new_instance_id", [3, 1])
    def test_non_consecutive_instance_ids(self, point_cloud: PointCloud, cache_dir: Path, new_instance_id: int):
        # now have invalid ID, ID 1 and potentially ID 3 => non-consecutive or not starting at ID 0
        point_cloud.loc[[0, 1], "instance_id"] = new_instance_id

        with pytest.raises(ValueError):
            _ = PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage="train",
            )

    def test_invalid_mask_column(self, point_cloud: PointCloud, cache_dir: Path):
        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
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
                dataset_id="test",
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
            dataset_id="test",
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
            np.array([[1, 1, 1], [1, 2, 3], [1, 3.5, 2]], dtype=np.float64), tile["points"][tile_sort_indices]
        )
        np.testing.assert_array_equal(np.array([0, 1, 2], dtype=np.int64), tile["indices"][tile_sort_indices])

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("invalid_instance_id", [-1, 0])
    def test_tree_mixer(self, point_cloud: PointCloud, cache_dir: Path, stage: str, invalid_instance_id: int):
        start_instance_id = invalid_instance_id + 1

        # adjust coordinates and instance IDs for ease of computation, so new instance 1 has 3 points and xy mean [0, 5]
        point_cloud.loc[3, ["x", "y"]] = [0, 4.5]
        point_cloud.loc[4, ["x", "y"]] = [0, 8]
        point_cloud.loc[[2, 3], "instance_id"] = 1
        point_cloud["instance_id"] += start_instance_id

        tree_mixer = (
            TreeMixer(
                replace_probability_per_instance=1,
                rescale_to_replaced_instance=False,
                invalid_instance_id=invalid_instance_id,
            )
            if stage == "train"
            else None
        )
        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=0,
            stage=stage,
            tree_mixer=tree_mixer,
            invalid_instance_id=invalid_instance_id,
            return_instance_size_ratios=True,
        )
        if tree_mixer is not None:
            tree_mixer.set_datasets([dataset])

        num_calls = 10
        tiles = [dataset[np.array([0.0, 1.0])] for _ in range(num_calls)]

        # verify that the called tree mixing occasionally causes changes in the tile points (here just due to instance
        # replacements, not tile rotation) AND clips the tile correctly afterwards, but only in train mode
        # => specifically, instance 0 (indices 0-1, xy mean [0, 0.5]) might be switched out for instance 1 (indices 2-4,
        # xy mean [0, 5]), but indices 2 and 4 exceed the tile bounds around the query point after translation
        instance_replaced = [
            (1 not in tiles[i]["indices"] and 3 in tiles[i]["indices"] and 4 not in tiles[i]["indices"])
            for i in range(num_calls)
        ]
        assert any(instance_replaced) == (stage == "train")

        if stage != "predict":
            first_replaced_idx = np.argmax(instance_replaced)
            first_non_replaced_idx = np.argmin(instance_replaced)

            if instance_replaced[first_replaced_idx]:
                # if instance 0 is replaced by instance 1, only one of the three points of instance 1 is inside the
                # query tile
                assert tiles[first_replaced_idx]["instance_size_ratios"] == {start_instance_id: 1 / 3}
            if not instance_replaced[first_non_replaced_idx]:
                # both points of instance 0 are inside the query tile if it is not replaced
                assert tiles[first_non_replaced_idx]["instance_size_ratios"] == {start_instance_id: 1.0}

    @pytest.mark.parametrize("buffer_width", (1.0, 0.0))
    def test_limited_tile_size(self, buffer_width: float, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=buffer_width,
            center_width=1,
            return_not_selected_points=True,
            return_overlap_mask=True,
            stage="train",
            max_points_per_tile=1,
        )

        tile = dataset[np.array([0.0, 1.0])]

        if buffer_width > 0:
            expected_indices = [0, 1, 2]
        else:
            expected_indices = [0, 1]

        assert len(tile["points_not_selected"]) == len(expected_indices) - 1
        assert len(tile["indices_not_selected"]) == len(expected_indices) - 1

        assert tile["indices"][0] not in tile["indices_not_selected"]

        assert np.isin(tile["indices_not_selected"], expected_indices).all()
        assert len(tile["is_in_center_not_selected"]) == len(tile["indices_not_selected"])
        assert len(tile["is_in_overlap_not_selected"]) == len(tile["indices_not_selected"])

        if buffer_width > 0:
            assert len(tile["is_in_buffer_not_selected"]) == len(tile["indices_not_selected"])

    @pytest.mark.parametrize("stage", ["val", "predict"])
    def test_inference_tile_only_buffer_points_in_mask(
        self, point_cloud_full_resolution: PointCloud, cache_dir: Path, stage: Literal["val", "predict"]
    ):
        point_cloud = cast(PointCloud, point_cloud_full_resolution.copy())

        # Mimic a downsampled tile in which the only selected representative point lies in the buffer region, while all
        # non-buffer points of the tile are masked out. Such tiles are returned as empty tiles in all stages (outside of
        # training, the PanopticSegmentationLoader does not create query points for them).
        point_cloud["is_in_downsampled"] = np.array([False, False, False, False, True, True, True], dtype=bool)

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage=stage,
            mask_column="is_in_downsampled",
        )

        tile = dataset[np.array([0.0, 1.0])]

        assert len(tile["points"]) == 0
        assert len(tile["indices"]) == 0
        assert "dataset_id" not in tile

    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_random_rotation_in_train(self, point_cloud: PointCloud, cache_dir: Path, stage: str):
        # move point with index 0 such that it lies at the tile's bottom left corner of the following query point
        point_cloud.loc[0, ["x", "y"]] = [-2, -1]

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage=stage,
        )

        tile = dataset[np.array([0.0, 1.0])]

        # verify that a random rotation angle has been used to determine the result tile, but only in train mode
        # => without rotation, expect indices 0, 1 and 2 to lie in the tile, else index 0 is out
        rotation_applied = len(tile["indices"]) < 3
        assert rotation_applied == (stage == "train")

    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_point_shuffling_in_train(self, point_cloud: PointCloud, cache_dir: Path, stage: str):
        transforms = [TranslateToOrigin(), RandomRotate(), RandomJitter()] if (stage == "train") else None
        tree_mixer = TreeMixer(replace_probability_per_instance=1) if (stage == "train") else None

        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage=stage,
            transforms=transforms,
            tree_mixer=tree_mixer,
        )

        num_calls = 5
        tiles = [dataset[np.array([0.0, 1.0])] for _ in range(num_calls)]

        # verify that the tile points have been shuffled even after all data augmentations
        # test for multiple calls to effectively guarantee that a shuffling can be observed like this
        shuffling_applied = any(
            not np.array_equal(np.arange(len(tiles[i]["indices"])), np.argsort(tiles[i]["indices"]))
            for i in range(num_calls)
        )
        assert shuffling_applied

    def test_custom_random_generator(self, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            stage="train",
            generator=np.random.Generator(np.random.PCG64()),
        )

        tile = dataset[np.array([0.0, 1.0])]

        assert len(tile["indices"]) == 3

    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_seed(self, point_cloud: PointCloud, cache_dir: Path, stage: str):  # pylint: disable=too-many-locals
        # move one point towards the top right corner of the resulting tile (incl. buffer) to test consistent rotation
        # when also using the TreeMixer => after rotation, index 2 sometimes should be part of the tile, sometimes not
        point_cloud.loc[2, ["x", "y"]] = [1.9, 2.9]

        transforms = (
            [TranslateToOrigin(), RandomRotate(), RandomJitter()] if stage == "train" else [TranslateToOrigin()]
        )
        tree_mixer = TreeMixer(replace_probability_per_instance=1) if stage == "train" else None

        num_calls = 5

        def get_tiles(seed: Optional[int], new_seed: Optional[int] = None) -> List[Dict[str, Union[str, npt.NDArray]]]:
            generator = np.random.default_rng(seed)
            dataset = PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                stage=stage,
                transforms=transforms,
                tree_mixer=tree_mixer,
                generator=generator,
            )
            if new_seed is not None:
                new_generator = np.random.default_rng(new_seed)
                dataset.set_generator(new_generator)
            if tree_mixer is not None:
                tree_mixer.set_datasets([dataset])
            return [dataset[np.array([0.0, 1.0])] for _ in range(num_calls)]

        def is_tile_equal(
            tile_1: Dict[str, Union[str, npt.NDArray]], tile_2: Dict[str, Union[str, npt.NDArray]]
        ) -> bool:
            is_equal = True
            is_equal &= tile_1.keys() == tile_2.keys()
            values_equal = all(
                np.array_equal(v1, v2) if (isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray)) else v1 == v2
                for v1, v2 in zip(tile_1.values(), tile_2.values())
            )
            is_equal &= values_equal
            return is_equal

        tiles_1 = get_tiles(seed=42)
        tiles_2 = get_tiles(seed=42)
        tiles_3 = get_tiles(seed=0, new_seed=42)
        tiles_4 = get_tiles(seed=None)

        # verify identical result for same seed and different result for random seed
        equal_same_seed = all(is_tile_equal(tiles_1[i], tiles_2[i]) for i in range(num_calls))
        equal_same_set_seed = all(is_tile_equal(tiles_1[i], tiles_3[i]) for i in range(num_calls))
        equal_random_seed = all(is_tile_equal(tiles_1[i], tiles_4[i]) for i in range(num_calls))
        assert equal_same_seed
        assert equal_same_set_seed
        assert not equal_random_seed

    def test_empty_tile_train(self, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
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

    def test_missing_instance_origins_and_shapes(self, point_cloud: PointCloud, cache_dir: Path):
        dataset = PanopticSegmentationDataset(
            point_cloud,
            dataset_id="test",
            cache_dir=cache_dir,
            task="panoptic_segmentation",
            tile_width=2,
            buffer_width=1,
            return_not_selected_points=True,
            stage="predict",
            max_points_per_tile=1,
        )
        relevant_instance_points_mask = np.zeros(len(point_cloud), dtype=bool)
        all_instance_tiles = []

        with pytest.raises(RuntimeError):
            dataset._compute_instance_origins_and_shapes(  # pylint: disable=protected-access
                point_cloud, relevant_instance_points_mask, all_instance_tiles
            )

    def test_invalid_center_width(self, point_cloud: PointCloud, cache_dir: Path):
        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                center_width=-1,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                return_not_selected_points=True,
                stage="predict",
                max_points_per_tile=1,
            )

        with pytest.raises(ValueError):
            PanopticSegmentationDataset(
                point_cloud,
                dataset_id="test",
                cache_dir=cache_dir,
                center_width=3,
                task="panoptic_segmentation",
                tile_width=2,
                buffer_width=1,
                return_not_selected_points=True,
                stage="predict",
                max_points_per_tile=1,
            )
