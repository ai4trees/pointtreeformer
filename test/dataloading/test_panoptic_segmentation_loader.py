"""Tests for pointtorch.dataloading.PanopticSegmentationLoader."""  # pylint: disable=too-many-lines

from contextlib import nullcontext
import gc
from pathlib import Path
import shutil
from typing import cast, Dict, List, Literal, Optional

import mock
import numpy as np
import numpy.typing as npt
import pytest
import torch

from pointtorch import PointCloud, read
from pointtorch_dev.config.transforms import (
    DataTransformConfig,
    RandomScaleConfig,
    TranslateToOriginConfig,
    TreeMixingConfig,
)
from pointtorch_dev.dataloading import PanopticSegmentationLoader, PanopticSegmentationDataset
from pointtorch_dev.transforms import MultiViewGenerator, TranslateToOrigin, RandomScale


class TestPanopticSegmentationLoader:  # pylint: disable=too-many-public-methods
    """Tests for pointtorch.dataloading.PanopticSegmentationLoader."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/io/TestPanopticSegmentationLoader")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        gc.collect()
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def point_cloud_files(self, request, cache_dir: Path) -> List[Path]:
        kwargs = getattr(request, "param", {}).copy()

        files = []
        columns = ["x", "y", "z", "intensity", "classification", "instance_id", "mask"]
        points = np.array(
            [
                [
                    [0, 0, 0, 1, 0, 0, 1],  # cluster 1 of point cloud 1
                    [0, 1.1, 0, 2, 0, 0, 1],
                    [10.1, 10.9, 0, 1, 1, -1, 1],  # cluster 2 of point cloud 1
                    [10.1, 11.1, 0, 2, 1, 1, 1],
                    [0.1, 2.8, 0, 2, 0, 0, 1],  # cluster 3 of point cloud 1
                    [0.1, 3.1, 0, 2, 0, 0, 1],
                ],
                [
                    [0, 0, 0, 1, 1, 0, 1],  # cluster 1 of point cloud 2
                    [0.1, 1.1, 0, 2, 1, 0, 1],
                    [13.1, 10.9, 0, 1, 1, -1, 1],  # cluster 2 of point cloud 2
                    [13.1, 11.1, 0, 2, 1, 1, 1],
                    [0.1, 2.9, 0, 2, 1, 0, 1],  # cluster 3 of point cloud 2
                    [0.1, 3.1, 0, 2, 1, 0, 1],
                ],
            ],
            dtype=np.float64,
        )

        if not kwargs.get("include_neighboring_tiles", False):
            points = points[:, :4]

        for idx, data in enumerate(points):
            file_path = Path(cache_dir) / f"point_cloud_{idx}.h5"
            point_cloud = PointCloud(data, columns=columns, identifier=f"point_cloud_{idx}")
            point_cloud["classification"] = point_cloud["classification"].astype(int)
            point_cloud["instance_id"] = point_cloud["instance_id"].astype(int)
            point_cloud["mask"] = point_cloud["mask"].astype(bool)
            point_cloud.to(file_path)
            files.append(file_path)
        return files

    @pytest.fixture
    def file_ids(self, cache_dir: Path, point_cloud_files: List[Path]) -> List[str]:
        return [str(file_path.relative_to(cache_dir).with_suffix("")) for file_path in point_cloud_files]

    @pytest.fixture
    def class_distribution(self) -> npt.NDArray:
        return np.array([2, 6], dtype=np.int64)

    @pytest.fixture
    def point_cloud_files_with_heterogenous_labels(self, point_cloud_files: List[Path]) -> List[Path]:
        file_paths: List[Path] = []
        for idx, file_path in enumerate(point_cloud_files):
            point_cloud = read(file_path)
            if idx == 1:
                semantic_labels = point_cloud["classification"].to_numpy()
                print("semantic_labels", semantic_labels)
                semantic_labels[1] = 2
                semantic_labels[2:] = 3
                point_cloud["classification"] = semantic_labels
            updated_file_path = (
                file_path.parent / f"{file_path.stem.replace("point_cloud", "point_cloud_heterogenous_labels")}.h5"
            )
            point_cloud.to(updated_file_path)
            file_paths.append(updated_file_path)

        return file_paths

    @pytest.fixture
    def file_ids_with_heterogenous_labels(
        self, cache_dir: Path, point_cloud_files_with_heterogenous_labels: List[Path]
    ) -> List[str]:
        return [
            str(file_path.relative_to(cache_dir).with_suffix(""))
            for file_path in point_cloud_files_with_heterogenous_labels
        ]

    @pytest.fixture
    def labeling_types(self):
        return {"point_cloud_heterogenous_labels_0": "binary", "point_cloud_heterogenous_labels_1": "stem_crown"}

    @pytest.fixture
    def class_aggregation_per_labeling_type(self) -> Dict[str, Dict[str, List[str]]]:
        return {
            "stem_crown": {
                "terrain": ["terrain"],
                "low vegetation": ["low vegetation"],
                "stem": ["stem"],
                "crown": ["crown"],
            },
            "binary": {
                "non-vegetation": ["terrain"],
                "vegetation": ["low vegetation", "stem", "crown"],
            },
        }

    @pytest.fixture
    def class_to_id_per_labeling_type(self) -> Dict[str, Dict[str, int]]:
        return {
            "stem_crown": {
                "terrain": 0,
                "low vegetation": 1,
                "stem": 2,
                "crown": 3,
            },
            "binary": {
                "non-vegetation": 0,
                "vegetation": 1,
            },
        }

    @pytest.fixture
    def class_distribution_per_labeling_type(self) -> Dict[str, npt.NDArray]:
        return {"stem_crown": np.array([0, 1, 1, 2], dtype=np.int64), "binary": np.array([2, 2], dtype=np.int64)}

    @pytest.mark.parametrize(
        "stage, point_cloud_files",
        [("predict", {"include_neighboring_tiles": True}), ("train", {"include_neighboring_tiles": False})],
        indirect=["point_cloud_files"],
    )
    @pytest.mark.parametrize(
        "batch_size, use_variable_batching, max_points_per_tile", [(2, True, 20), (2, False, 20), (2, False, None)]
    )
    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize(
        "columns, extra_columns, mask_column", [(None, None, None), (["intensity"], ["intensity"], "mask")]
    )
    @pytest.mark.parametrize("num_workers", [0, 2, -1])
    @pytest.mark.parametrize("input_tile_stride", [None, 1.0])
    def test_loader(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        batch_size: int,
        use_variable_batching: bool,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        max_points_per_tile: Optional[int],
        point_cloud_files: List[Path],
        file_ids: List[str],
        columns: Optional[List[str]],
        extra_columns: Optional[List[str]],
        mask_column: Optional[str],
        num_workers: int,
        input_tile_stride: Optional[float],
        stage: str,
        cache_dir: Path,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task=task,
            input_tile_width=2.0,
            input_buffer_width=0.7,
            batch_size=batch_size,
            stage=stage,
            cache_dir=cache_dir,
            apply_random_shift=False,
            columns=columns,
            extra_columns=extra_columns,
            class_distribution=np.array([10, 20]),
            id_to_class={0: "test_0", 1: "test_1"},
            input_tile_stride=input_tile_stride,
            instance_segmentation_target_column="instance_id",
            mask_column=mask_column,
            max_points_per_tile=max_points_per_tile,
            num_workers=num_workers,
            overwrite_cache=False,
            sampling_mode="regular",
            sampling_class_weight="unweighted" if task == "instance_segmentation" else "square_root",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
            use_variable_batching=use_variable_batching,
        )

        tile_0 = loader[0]
        tile_1 = loader[2] if stage == "train" else loader[1]

        for tile in [tile_0, tile_1]:
            assert "dataset_id" in tile
            assert tile["dataset_id"] == "point_cloud_0"

        assert "indices" in tile_0 and len(tile_0["indices"]) == 2
        assert 0 in tile_0["indices"] and 1 in tile_0["indices"]

        if stage == "train":
            assert "indices" in tile_1 and len(tile_1["indices"]) == 2
            assert 2 in tile_1["indices"] and 3 in tile_1["indices"]
        elif input_tile_stride is not None:
            assert "indices" in tile_1 and len(tile_1["indices"]) == 4
            assert (
                0 in tile_1["indices"] and 1 in tile_1["indices"] and 4 in tile_1["indices"] and 5 in tile_1["indices"]
            )
        else:
            assert "indices" in tile_1 and len(tile_1["indices"]) == 2
            assert 4 in tile_1["indices"] and 5 in tile_1["indices"]

        num_points = 4 if stage == "train" else 6
        if stage == "train":
            num_tiles = 4
        else:
            if input_tile_stride is not None:
                num_tiles = 16
            else:
                num_tiles = 6

        assert loader.dataset_size("point_cloud_0") == num_points
        assert loader.dataset_size("point_cloud_1") == num_points
        assert loader.dataset_size("dummy") is None

        expected_dims = 4 if columns is not None else 3
        # in the first case, all points of the mock dataset fit into one batch
        expected_num_batch_items = num_tiles if max_points_per_tile is not None and use_variable_batching else 2
        expected_num_batches = num_tiles // expected_num_batch_items

        num_batches = 0
        for batch in loader:
            num_batches += 1

            assert "points" in batch and isinstance(batch["points"], torch.Tensor)
            assert batch["points"].shape[1] == expected_dims

            assert "batch_indices" in batch
            assert len(np.unique(batch["batch_indices"])) == expected_num_batch_items

            assert "point_cloud_sizes" in batch
            assert len(batch["point_cloud_sizes"]) == expected_num_batch_items

            if extra_columns is not None:
                assert "intensity" in batch

        assert num_batches == expected_num_batches

    @pytest.mark.parametrize("point_cloud_files", [{"include_neighboring_tiles": True}], indirect=["point_cloud_files"])
    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["val", "test", "predict"])
    @pytest.mark.parametrize("input_tile_stride", [None, 1.0])
    def test_non_train_mode(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: Literal["val", "test", "predict"],
        input_tile_stride: Optional[float],
        cache_dir: Path,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task=task,
            input_tile_width=2.0,
            input_buffer_width=0.7 if input_tile_stride else 1.0,
            batch_size=8 if input_tile_stride else 3,
            stage=stage,
            cache_dir=cache_dir,
            class_distribution=np.array([10, 20]),
            id_to_class={0: "test_0", 1: "test_1"},
            input_tile_stride=input_tile_stride,
            instance_segmentation_target_column="instance_id",
            sampling_tile_width=1.0,
            seed=None,  # is fully deterministic
            semantic_segmentation_target_column="classification",
            sampling_class_weight="unweighted" if task == "instance_segmentation" else "square_root",
        )

        # both batches cover the two different point clouds completely and sequentially
        for idx, batch in enumerate(loader):
            assert all(dataset_id == f"point_cloud_{idx}" for dataset_id in batch["dataset_id"])
            assert len(np.unique(batch["indices"])) == 6
            expected_batch_items = [
                np.array([0, 1, 4], dtype=np.int64),
                np.array([1, 4, 5], dtype=np.int64),
                np.array([2, 3], dtype=np.int64),
            ]
            if input_tile_stride is None:
                # some points are included several times due to the larger buffer that is used when no stride is set
                expected_batch_items = [
                    np.array([0, 1, 4], dtype=np.int64),
                    np.array([1, 4, 5], dtype=np.int64),
                    np.array([2, 3], dtype=np.int64),
                ]
            else:
                # some points are included several times due to smaller stride
                expected_batch_items = [
                    np.array([0, 1], dtype=np.int64),
                    np.array([0, 1, 4, 5], dtype=np.int64),
                    np.array([1, 4, 5], dtype=np.int64),
                    np.array([4, 5], dtype=np.int64),
                    np.array([2, 3], dtype=np.int64),
                    np.array([2, 3], dtype=np.int64),
                    np.array([2, 3], dtype=np.int64),
                    np.array([2, 3], dtype=np.int64),
                ]
            for batch_idx in range(len(batch["point_cloud_sizes"])):
                batch_mask = batch["batch_indices"] == batch_idx
                np.testing.assert_array_equal(sorted(batch["indices"][batch_mask]), expected_batch_items[batch_idx])

    @pytest.mark.parametrize(
        "transforms, expected_points",
        [
            (None, np.array([[0.0, -0.55, 0.0], [0.0, 0.55, 0.0]], dtype=np.float64)),
            ([], np.array([[0.0, 0.0, 0.0], [0.0, 1.1, 0.0]], dtype=np.float64)),
            (
                [TranslateToOriginConfig(), RandomScaleConfig(mean=2.0, scale=0.0, clip=0.0)],
                np.array([[0.0, -1.1, 0.0], [0.0, 1.1, 0.0]], dtype=np.float64),
            ),
            (
                [TranslateToOrigin(), RandomScale(mean=2.0, scale=0.0, clip=0.0)],
                np.array([[0.0, -1.1, 0.0], [0.0, 1.1, 0.0]], dtype=np.float64),
            ),
        ],
    )
    def test_transforms(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        cache_dir: Path,
        transforms: Optional[List[DataTransformConfig]],
        expected_points: npt.NDArray,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="predict",
            cache_dir=cache_dir,
            class_distribution=np.array([10, 20]),
            id_to_class={0: "test_0", 1: "test_1"},
            instance_segmentation_target_column="instance_id",
            semantic_segmentation_target_column="classification",
            transforms=transforms,
        )

        tile = loader[0]
        tile_sort_indices = np.argsort(tile["indices"])

        np.testing.assert_array_equal(np.array([0, 1], dtype=np.int64), tile["indices"][tile_sort_indices])
        np.testing.assert_almost_equal(expected_points, tile["points"][tile_sort_indices])

    @pytest.mark.parametrize(
        "stage, train_transforms, expected_scale",
        [
            # in training, the train transforms replace the transforms
            ("train", [RandomScaleConfig(mean=2.0, scale=0.0, clip=0.0)], 2.0),
            # without train transforms, the transforms are also applied in training
            ("train", None, 4.0),
            # the train transforms are only applied in training
            ("predict", [RandomScaleConfig(mean=2.0, scale=0.0, clip=0.0)], 4.0),
        ],
    )
    def test_train_transforms(  # pylint: disable=too-many-positional-arguments
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        cache_dir: Path,
        stage: str,
        train_transforms: Optional[List[DataTransformConfig]],
        expected_scale: float,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage=stage,  # type: ignore[arg-type]
            cache_dir=cache_dir,
            class_distribution=np.array([10, 20]),
            id_to_class={0: "test_0", 1: "test_1"},
            instance_segmentation_target_column="instance_id",
            semantic_segmentation_target_column="classification",
            apply_random_shift=False,
            transforms=[RandomScaleConfig(mean=4.0, scale=0.0, clip=0.0)],
            train_transforms=train_transforms,
        )

        tile = loader[0]
        tile_sort_indices = np.argsort(tile["indices"])

        np.testing.assert_array_equal(np.array([0, 1], dtype=np.int64), tile["indices"][tile_sort_indices])
        # the two points of the tile have a distance of 1.1 before scaling
        points = tile["points"][tile_sort_indices]
        np.testing.assert_almost_equal(np.linalg.norm(points[1, :3] - points[0, :3]), expected_scale * 1.1, decimal=5)

    @pytest.mark.parametrize("stage", ["val", "test"])
    def test_no_empty_tiles_outside_training(self, cache_dir: Path, stage: str):
        # tiles along the x-axis (tile width 2, buffer width 0.5):
        # [0, 2): model input point in the center
        # [2, 4): only non-input points in the center, model input point at x = 1.8 in the buffer
        # [4, 6): model input point in the center
        # [6, 8): only non-input points, no model input points within the tile including its buffer
        columns = ["x", "y", "z", "classification", "instance_id", "is_in_downsampled", "voxel_index"]
        points = np.array(
            [
                [0.0, 0.5, 0, 0, 0, 0, 0],
                [1.8, 0.5, 0, 0, 0, 1, 0],
                [3.0, 0.5, 0, 0, 0, 0, 0],
                [5.0, 0.5, 0, 1, 1, 1, 1],
                [7.5, 0.5, 0, 1, 1, 0, 1],
            ],
            dtype=np.float64,
        )
        file_path = cache_dir / "point_cloud_0.h5"
        point_cloud = PointCloud(points, columns=columns, identifier="point_cloud_0")
        for column in ["classification", "instance_id", "voxel_index"]:
            point_cloud[column] = point_cloud[column].astype(int)
        point_cloud["is_in_downsampled"] = point_cloud["is_in_downsampled"].astype(bool)
        point_cloud.to(file_path)

        loader = PanopticSegmentationLoader(
            [file_path],
            ["point_cloud_0"],
            task="instance_segmentation",
            input_tile_width=2.0,
            input_buffer_width=0.5,
            batch_size=1,
            stage=stage,  # type: ignore[arg-type]
            cache_dir=cache_dir,
            mask_column="is_in_downsampled",
            instance_segmentation_target_column="instance_id",
        )

        tiles = []
        while True:
            try:
                tiles.append(loader[len(tiles)])
            except KeyError:
                break

        # only the tiles with model input points in their center are created
        assert len(tiles) == 2
        np.testing.assert_almost_equal([tile["tile_center"][0, 0] for tile in tiles], [1.0, 5.0])
        assert all(len(tile["points"]) > 0 for tile in tiles)
        assert [bool(tile["is_last_tile_of_dataset"].item()) for tile in tiles] == [False, True]

        del loader
        gc.collect()

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("max_shift", [0.0, 2.0, None])
    def test_train_mode_random_offsets(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage,
        max_shift: Optional[float],
        cache_dir: Path,
        mocker,
    ):
        input_tile_width = 2.0
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task=task,
            input_tile_width=input_tile_width,
            input_buffer_width=1.0,
            batch_size=2,
            stage=stage,
            cache_dir=cache_dir,
            apply_random_shift=True,
            class_distribution=np.array([10, 20]),
            id_to_class={0: "test_0", 1: "test_1"},
            instance_segmentation_target_column="instance_id",
            max_shift=max_shift,
            sampling_tile_width=1.0,
            seed=0,
            semantic_segmentation_target_column="classification",
            sampling_class_weight="unweighted" if task == "instance_segmentation" else "square_root",
        )

        max_num_iter = 20
        num_points_in_tile: List[int] = []
        if stage == "train":
            original_query_point = np.array([0.5, 0.5], dtype=np.float64)
        else:
            original_query_point = np.array([1.0, 1.0], dtype=np.float64)

        max_expected_shift = max_shift if max_shift is not None else input_tile_width / 2
        getitem_spy = mocker.spy(PanopticSegmentationDataset, "__getitem__")
        for idx in range(max_num_iter):
            tile = loader[0]  # internally shifts query point with index 0
            num_points = len(tile["indices"])
            num_points_in_tile.append(num_points)
            if idx > 0 and num_points != num_points_in_tile[0]:
                break

            # the first positional argument of the spied method is the dataset object itself
            offset_query_point = getitem_spy.call_args[0][1]

            assert (np.abs(original_query_point - offset_query_point) <= max_expected_shift).all()

        # randomly offsetting query points from their original location occasionally yields a different number of points
        # in the tile, but it is only applied in train mode
        if len(np.unique(num_points_in_tile)) > 1:
            assert stage == "train" and max_shift != 0

        getitem_spy.reset_mock()
        del loader
        gc.collect()

    @pytest.mark.parametrize("sampling_class_weight", ["unweighted", "linear", "square_root"])
    def test_train_mode_random_sampling_class_weighted(  # pylint: disable=too-many-locals
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        sampling_class_weight: Literal["unweighted", "linear", "square_root"],
        cache_dir: Path,
    ):
        for point_cloud_file in point_cloud_files:
            # move points exactly to tile centers to ensure that no points fall outside a tile due to random rotation
            point_cloud = read(point_cloud_file)
            point_cloud.loc[0, ["x", "y"]] = [1, 1]
            point_cloud.loc[1, ["x", "y"]] = [1, 1]
            point_cloud.loc[2, ["x", "y"]] = [11, 11]
            point_cloud.loc[3, ["x", "y"]] = [11, 11]
            point_cloud.to(point_cloud_file)

        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=class_distribution,
            id_to_class={0: "test_0", 1: "test_1"},
            in_memory=True,  # to limit test execution time
            instance_segmentation_target_column="instance_id",
            sampling_class_weight=sampling_class_weight,
            sampling_mode="random",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
        )

        # class 0 is present three times less than class 1 and gets oversampled in "linear" and "square_root"
        if sampling_class_weight == "linear":
            expected_class_distribution = np.array([0.5, 0.5], dtype=np.float64)
        elif sampling_class_weight == "square_root":
            expected_class_distribution = np.array([np.sqrt(1), 3 / np.sqrt(3)], dtype=np.float64)
            expected_class_distribution = expected_class_distribution / expected_class_distribution.sum()
        else:
            expected_class_distribution = np.array([1 / 4, 3 / 4], dtype=np.float64)

        actual_class_distribution = loader.semantic_class_distribution()

        assert actual_class_distribution is not None
        np.testing.assert_almost_equal(actual_class_distribution["full"], expected_class_distribution)

        num_samples = 1000
        # further limit test execution time (no full recreations of the loader, etc.)
        loader._num_samples = num_samples  # pylint: disable=protected-access

        drawn_samples = 0
        class_counts = np.array([0, 0])
        for batch in loader:
            drawn_samples += len(batch["dataset_id"])
            for class_label in batch["semantic_segmentation_target"]:
                class_counts[int(class_label)] += 1

        assert num_samples == drawn_samples

        # use high tolerance because of not too high sample size in order to limit test execution time
        np.testing.assert_allclose(class_counts / class_counts.sum(), expected_class_distribution, atol=0.05)

    @pytest.mark.parametrize("sampling_class_weight", ["unweighted", "linear", "square_root"])
    @pytest.mark.parametrize("allow_partial_labels", [True, False])
    @pytest.mark.parametrize(
        "sampling_weight_per_labeling_type", [{"stem_crown": 1.0, "binary": 0.0}, {"stem_crown": 0.75, "binary": 0.25}]
    )
    def test_train_mode_random_sampling_class_weighted_with_heterogenous_labels(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        point_cloud_files_with_heterogenous_labels: List[Path],
        file_ids_with_heterogenous_labels: List[str],
        labeling_types: Dict[str, str],
        class_distribution: npt.NDArray,
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
        class_distribution_per_labeling_type: Dict[str, npt.NDArray],
        sampling_class_weight: Literal["unweighted", "linear", "square_root"],
        allow_partial_labels: bool,
        sampling_weight_per_labeling_type: Dict[str, npt.NDArray],
        cache_dir: Path,
    ):

        for point_cloud_file in point_cloud_files_with_heterogenous_labels:
            # move points exactly to tile centers to ensure that no points fall outside a tile due to random rotation
            point_cloud = read(point_cloud_file)
            point_cloud.loc[0, ["x", "y"]] = [1, 1]
            point_cloud.loc[1, ["x", "y"]] = [1, 1]
            point_cloud.loc[2, ["x", "y"]] = [11, 11]
            point_cloud.loc[3, ["x", "y"]] = [11, 11]
            point_cloud.to(point_cloud_file)

        loader = PanopticSegmentationLoader(
            point_cloud_files_with_heterogenous_labels,
            file_ids_with_heterogenous_labels,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=class_distribution,
            id_to_class={0: "terrain", 1: "low vegetation", 2: "stem", 3: "crown"},
            in_memory=True,  # to limit test execution time
            instance_segmentation_target_column="instance_id",
            sampling_class_weight=sampling_class_weight,
            sampling_mode="random",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
            labeling_types=labeling_types,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            sampling_weight_per_labeling_type=sampling_weight_per_labeling_type,
            allow_partial_labels=allow_partial_labels,
            unlabeled_class_id=-1,
        )

        if sampling_class_weight == "linear":
            if allow_partial_labels:
                if sampling_weight_per_labeling_type["binary"] == 0:
                    expected_class_distribution = {
                        "stem_crown": np.array([0, 1 / 4, 1 / 4, 1 / 4]),
                        "binary": np.array([1 / 4, 0]),
                    }
                else:
                    expected_class_distribution = {
                        "stem_crown": np.array(
                            [
                                0,
                                1 / 4 * 0.75 + 1 / 12 * 0.25,
                                1 / 4 * 0.75 + 1 / 12 * 0.25,
                                1 / 4 * 0.75 + 2 / 12 * 0.25,
                            ]
                        ),
                        "binary": np.array([1 / 4 * 0.75 + 1 / 2 * 0.25, 2 / 12 * 0.25]),
                    }
            else:
                if sampling_weight_per_labeling_type["binary"] == 0:
                    expected_class_distribution = {
                        "stem_crown": np.array([0, 1 / 3, 1 / 3, 1 / 3]),
                        "binary": np.array([0, 0]),
                    }
                else:
                    expected_class_distribution = {
                        "stem_crown": np.array(
                            [
                                0,
                                1 / 3 * 0.75 + 1 / 12 * 0.25,
                                1 / 3 * 0.75 + 1 / 12 * 0.25,
                                1 / 3 * 0.75 + 2 / 12 * 0.25,
                            ]
                        ),
                        "binary": np.array([1 / 2 * 0.25, 2 / 12 * 0.25]),
                    }
        elif sampling_class_weight == "square_root":
            if allow_partial_labels:
                class_weights_stem_crown_fine = np.array([0, 1, 1, 2 / np.sqrt(2)])
                class_weights_binary_fine = np.array([2 / np.sqrt(2), 0])
            else:
                class_weights_stem_crown_fine = np.array([0, 1, 1, 2 / np.sqrt(2)])
                class_weights_binary_fine = np.array([0, 0])

            class_weights_stem_crown_coarse = np.array([0, 1 / np.sqrt(6), 1 / np.sqrt(6), 2 / np.sqrt(6)])
            class_weights_binary_coarse = np.array([2 / np.sqrt(2), 2 / np.sqrt(6)])

            class_dist_wood_leaf = sampling_weight_per_labeling_type["stem_crown"] * class_weights_stem_crown_fine / (
                class_weights_stem_crown_fine.sum() + class_weights_binary_fine.sum()
            ) + sampling_weight_per_labeling_type["binary"] * class_weights_stem_crown_coarse / (
                class_weights_stem_crown_coarse.sum() + class_weights_binary_coarse.sum()
            )

            class_dist_binary = sampling_weight_per_labeling_type["stem_crown"] * class_weights_binary_fine / (
                class_weights_stem_crown_fine.sum() + class_weights_binary_fine.sum()
            ) + sampling_weight_per_labeling_type["binary"] * class_weights_binary_coarse / (
                class_weights_stem_crown_coarse.sum() + class_weights_binary_coarse.sum()
            )

            expected_class_distribution = {
                "stem_crown": class_dist_wood_leaf,
                "binary": class_dist_binary,
            }
        else:
            expected_class_distribution = {
                "stem_crown": np.array([0, 1 / 8, 1 / 8, 2 / 8]),
                "binary": np.array([2 / 8, 2 / 8]),
            }

        class_distribution = loader.semantic_class_distribution()

        for labeling_type, current_expected_class_distribution in expected_class_distribution.items():
            np.testing.assert_almost_equal(class_distribution[labeling_type], current_expected_class_distribution)
        num_samples = 500
        # further limit test execution time (no full recreations of the loader, etc.)
        loader._num_samples = num_samples  # pylint: disable=protected-access

        drawn_samples = 0
        class_counts_binary = np.array([0, 0], dtype=np.float64)
        class_counts_stem_crown = np.array([0, 0, 0, 0], dtype=np.float64)

        for batch in loader:
            drawn_samples += len(batch["dataset_id"])

            binary_mask = np.zeros(len(batch["points"]), dtype=bool)
            stem_crown_mask = np.zeros(len(batch["points"]), dtype=bool)

            for batch_idx, dataset_id in enumerate(batch["dataset_id"]):
                if labeling_types[cast(str, dataset_id)] == "binary":
                    binary_mask[batch["batch_indices"] == batch_idx] = True
                else:
                    stem_crown_mask[batch["batch_indices"] == batch_idx] = True

            for class_label in batch["semantic_segmentation_target"][binary_mask]:
                class_counts_binary[int(class_label)] += 1

            for class_label in batch["semantic_segmentation_target"][stem_crown_mask]:
                class_counts_stem_crown[int(class_label)] += 1

        assert num_samples == drawn_samples

        class_dist_binary = class_counts_binary / (class_counts_stem_crown.sum() + class_counts_binary.sum())
        class_dist_stem_crown = class_counts_stem_crown / (class_counts_stem_crown.sum() + class_counts_binary.sum())

        np.testing.assert_almost_equal(class_dist_binary, expected_class_distribution["binary"], decimal=1)
        np.testing.assert_almost_equal(class_dist_stem_crown, expected_class_distribution["stem_crown"], decimal=1)

    def test_train_mode_regular_sampling_unweighted(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        cache_dir: Path,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=np.array([10, 20]),
            id_to_class={0: "test_0", 1: "test_1"},
            in_memory=True,  # to limit test execution time
            instance_segmentation_target_column="instance_id",
            sampling_class_weight="unweighted",
            sampling_mode="regular",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
        )
        num_samples = 100
        # further limit test execution time (no full recreations of the loader, etc.)
        loader._num_samples = num_samples  # pylint: disable=protected-access

        drawn_samples = 0
        class_counts: List[int] = [0, 0]
        for batch in loader:
            drawn_samples += len(batch["dataset_id"])
            for class_label in batch["semantic_segmentation_target"]:
                class_counts[int(class_label)] += 1

        assert num_samples == drawn_samples

        # class 0 is present three times less than class 1 and because no class info is provided to the regular sampler
        # (and it doesn't sample a freshly sampled cluster right after), class 0 also gets sampled three times less
        assert 3 * class_counts[0] == class_counts[1]

    @pytest.mark.parametrize("sampling_class_weight", ["linear", "square_root"])
    @pytest.mark.parametrize("num_samples", [200, 2000])
    def test_train_mode_regular_sampling_class_weighted(  # pylint: disable=too-many-locals
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        sampling_class_weight: Literal["linear", "square_root"],
        num_samples: int,
        cache_dir: Path,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=class_distribution,
            id_to_class={0: "test_0", 1: "test_1"},
            in_memory=True,  # to limit test execution time
            instance_segmentation_target_column="instance_id",
            sampling_class_weight=sampling_class_weight,
            sampling_mode="regular",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
        )
        # further limit test execution time (no full recreations of the loader, etc.)
        # test on very low and on reasonable sample size to also verify the spatial distribution of regular samples
        loader._num_samples = num_samples  # pylint: disable=protected-access

        actual_num_samples = 0
        class_0_counts = 0
        per_cluster_class_1_counts: List[int] = [0, 0, 0]
        for batch in loader:
            actual_num_samples += len(batch["dataset_id"])
            for i, (class_label, point_idx) in enumerate(zip(batch["semantic_segmentation_target"], batch["indices"])):
                dataset_id = batch["dataset_id"][0 if i < 2 else 1]
                if int(class_label) == 0:
                    class_0_counts += 1
                else:
                    if dataset_id == "point_cloud_0":
                        per_cluster_class_1_counts[0] += 1
                    else:
                        if int(point_idx) in [0, 1]:
                            per_cluster_class_1_counts[1] += 1
                        else:
                            per_cluster_class_1_counts[2] += 1

        assert num_samples == actual_num_samples

        class_1_counts = sum(per_cluster_class_1_counts)

        # class 0 is present three times less than class 1 and gets oversampled in "linear" and "square_root"
        # use high tolerance of 0.2 because of (still) not too high sample size in order to limit test execution time
        if num_samples == 2000:
            if sampling_class_weight == "unweighted":
                assert 3 * class_0_counts == pytest.approx(class_1_counts, rel=0.2)
            elif sampling_class_weight == "linear":
                assert class_0_counts == pytest.approx(class_1_counts, rel=0.2)
            else:  # sampling_class_weight == "square_root"
                assert class_0_counts < class_1_counts < 3 * class_0_counts

        # Additionally, the regular sampling ensures that freshly sampled clusters are not directly resampled, which
        # results in almost equal counts for all clusters of class 1 (even on a low number of samples).
        # The second clusters of each point cloud (here, index 0 and 2) having equal counts (also to cluster 1 of
        # point cloud 1) despite very similar coordinates further verifies that the regular sampling respects the
        # belonging to different point clouds. Internally, the point clouds are offset in a way, such that reducing the
        # sampling probability of a query point's neighbors is bounded to the points of the corresponding point cloud.
        assert per_cluster_class_1_counts[0] == pytest.approx(per_cluster_class_1_counts[1], rel=0.1)
        assert per_cluster_class_1_counts[0] == pytest.approx(per_cluster_class_1_counts[2], rel=0.1)
        assert per_cluster_class_1_counts[1] == pytest.approx(per_cluster_class_1_counts[2], rel=0.1)

    def test_train_mode_query_point_class_labels(
        self, point_cloud_files: List[Path], file_ids: List[str], class_distribution: npt.NDArray, cache_dir: Path
    ):

        for idx, point_cloud_file in enumerate(point_cloud_files):
            # move one point of each tile exactly to tile centers to ensure that no tiles are skipped because they
            # are empty after rotation
            point_cloud = read(point_cloud_file)
            if idx == 0:
                # change the semantic class of a specific point to get a sampling tile with two points of now different
                # classes
                point_cloud.loc[2, "classification"] = 0
            point_cloud.loc[1, ["x", "y"]] = [1, 1]
            point_cloud.loc[3, ["x", "y"]] = [11, 11]
            point_cloud.to(point_cloud_file)

        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=class_distribution,
            id_to_class={0: "test_0", 1: "test_1"},
            in_memory=True,  # to limit test execution time
            instance_segmentation_target_column="instance_id",
            sampling_class_weight="linear",
            sampling_mode="random",
            sampling_tile_width=2.0,
            semantic_segmentation_target_column="classification",
        )
        num_samples = 2000
        # further limit test execution time (no full recreations of the loader, etc.)
        loader._num_samples = num_samples  # pylint: disable=protected-access

        dataset_counts = np.array([0, 0], dtype=np.float64)
        for batch in loader:
            for dataset_id in batch["dataset_id"]:
                dataset_counts[0 if "0" in dataset_id else 1] += 1

        assert dataset_counts[0] + dataset_counts[1] == num_samples
        assert dataset_counts[0] > dataset_counts[1]

        # Here, class 0 is present 2 times and class 1 6 times, so their linear weights are 8/2 and 8/6, respectively.
        # The weight of each sampling tile is obtained by averaging the class weights for all contained points,
        # tile 1 of point cloud 1 - 2 points of class 0
        # tile 2 of point cloud 1 - 1 point of class 0 and 1 point of class 1
        # tile 1 of point cloud 2 - 2 points of class 1
        # tile 2 of point cloud 2 - 2 points of class 1
        # use high tolerance of 0.1 because of not too high sample size in order to limit test execution time

        expected_class_weights = np.array([8 / 3, 8 / 5], dtype=np.float64)
        expected_class_weights = expected_class_weights / expected_class_weights.sum()

        expected_tile_weights = np.array(
            [
                expected_class_weights[0],
                expected_class_weights.mean(),
                expected_class_weights[1],
                expected_class_weights[1],
            ]
        )
        expected_tile_weights = expected_tile_weights / expected_tile_weights.sum()

        assert dataset_counts[0] / dataset_counts.sum() == pytest.approx(expected_tile_weights[:2].sum(), abs=0.1)
        assert dataset_counts[1] / dataset_counts.sum() == pytest.approx(expected_tile_weights[2:].sum(), abs=0.1)

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("apply_random_shift", [True, False])
    @pytest.mark.parametrize("sampling_mode", ["random", "regular"])
    def test_seed(  # pylint: disable=too-many-positional-arguments, too-many-locals
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        stage: str,
        apply_random_shift: bool,
        sampling_mode: Literal["random", "regular"],
        cache_dir: Path,
    ):
        def create_loader(seed: int) -> PanopticSegmentationLoader:
            return PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="panoptic_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                apply_random_shift=apply_random_shift,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                in_memory=True,
                instance_segmentation_target_column="instance_id",
                max_shift=0.5,
                sampling_class_weight="linear",
                sampling_mode=sampling_mode,
                sampling_tile_width=1.0,
                seed=seed,
                semantic_segmentation_target_column="classification",
            )

        seed = 42
        loader_1 = create_loader(seed=seed)
        loader_2 = create_loader(seed=seed)
        loader_3 = create_loader(seed=seed - 1)

        loader_3.set_seed(seed)  # type: ignore[operator]
        all_iter_points: List[npt.NDArray] = []

        for loader in [loader_1, loader_2, loader_3]:
            iter_points_per_batch: List[npt.NDArray] = []
            for batch in loader:
                assert isinstance(batch["points"], torch.Tensor)
                iter_points_per_batch.append(batch["points"].numpy())
            iter_points = np.concatenate(iter_points_per_batch, axis=0)
            all_iter_points.append(iter_points)

        # Despite involving several non-deterministic operations (at least in train mode), results should always be
        # consistent between multiple loaders under the same seed. This holds true even if a loader is initialized with
        # another seed, but set to the same seed before starting the iteration.
        np.testing.assert_array_equal(all_iter_points[0], all_iter_points[1])
        np.testing.assert_array_equal(all_iter_points[0], all_iter_points[2])

    @pytest.mark.parametrize("use_worker_init_fn", (True, False))
    def test_worker_init_fn_multiprocess_dataloading(
        self,
        use_worker_init_fn: bool,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        cache_dir: Path,
    ):
        # Tests that copies of the dataloader in different worker processes are seeded differently in order to avoid
        # that each worker applies the same random shifts, augmentations, etc.

        point_cloud = read(point_cloud_files[0])
        # shift point 1 to avoid empty tiles due to rotation
        point_cloud.loc[1, ["x", "y"]] = [1, 1]
        point_cloud.to(point_cloud_files[0])

        if use_worker_init_fn:
            context = nullcontext()
        else:
            context = mock.patch(
                "pointtorch_dev.dataloading._variable_point_cloud_loader.worker_init_fn", return_value=None
            )

        with context:
            loader = PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="panoptic_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
                apply_random_shift=True,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                in_memory=True,  # to limit test execution time
                instance_segmentation_target_column="instance_id",
                sampling_class_weight="linear",
                sampling_mode="random",
                sampling_tile_width=2.0,
                semantic_segmentation_target_column="classification",
                num_workers=2,
                seed=42,
            )
            num_samples = 2
            # further limit test execution time (no full recreations of the loader, etc.)
            loader._num_samples = num_samples  # pylint: disable=protected-access

            for batch in loader:
                # if both workers use generators initialized with the same seed they apply the same random offsets and
                # augmentations
                batch_item_1_mask = batch["batch_indices"] == 0
                batch_item_2_mask = batch["batch_indices"] == 1
                offset_1 = (
                    batch["points"][batch_item_1_mask]
                    - point_cloud.xyz()[batch["indices"][batch_item_1_mask].cpu().numpy()]
                )
                offset_2 = (
                    batch["points"][batch_item_2_mask]
                    - point_cloud.xyz()[batch["indices"][batch_item_2_mask].cpu().numpy()]
                )

                if use_worker_init_fn:
                    assert (offset_1.cpu().numpy() != offset_2.cpu().numpy()).any()
                else:
                    np.testing.assert_array_equal(offset_1.cpu().numpy(), offset_2.cpu().numpy())

    def test_num_samples(
        self, point_cloud_files: List[Path], file_ids: List[str], class_distribution: npt.NDArray, cache_dir: Path
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=True,
            class_distribution=class_distribution,
            id_to_class={0: "test_0", 1: "test_1"},
            in_memory=True,  # to limit test execution time
            instance_segmentation_target_column="instance_id",
            sampling_class_weight="linear",
            sampling_mode="random",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
            num_workers=2,
            seed=42,
        )
        expected_num_samples = 4

        # if some sampled tiles are empty, additional tiles should be sampled to return the expected number of samples
        num_samples = 0
        for batch in loader:
            num_samples += len(batch["dataset_id"])

        assert expected_num_samples == num_samples

    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_in_memory_loading(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        cache_dir: Path,
        stage: str,
    ):
        def create_loader() -> PanopticSegmentationLoader:
            return PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="panoptic_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                in_memory=True,
                instance_segmentation_target_column="instance_id",
                sampling_tile_width=1.0,
                semantic_segmentation_target_column="classification",
            )

        loader = create_loader()

        ### non-train mode (val, test or predict) should not have loaded tiles into memory of later datasets ###

        assert loader[0]

        # delete all cache files to verify, if tiles are currently kept in memory
        cache_files = list((cache_dir / "tiles").iterdir())
        for cache_file in cache_files:
            cache_file.unlink()

        assert loader[1]

        if stage == "train":
            assert loader[3]
        else:
            with pytest.raises(FileNotFoundError):
                _ = loader[3]

        ### non-train mode should unload tiles from memory of a finished dataset ###

        loader = create_loader()

        assert loader[0]
        assert loader[2]

        cache_files = list((cache_dir / "tiles").iterdir())
        for cache_file in cache_files:
            cache_file.unlink()

        assert loader[3]

        if stage == "train":
            assert loader[1]
        else:
            with pytest.raises(FileNotFoundError):
                _ = loader[1]

    @pytest.mark.parametrize("in_memory", [True, False])
    def test_tile_unloading_without_first_query_point(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        cache_dir: Path,
        in_memory: bool,
        mocker,
    ):
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="predict",
            cache_dir=cache_dir,
            id_to_class={0: "test_0", 1: "test_1"},
            in_memory=in_memory,
            instance_segmentation_target_column="instance_id",
            semantic_segmentation_target_column="classification",
        )
        load_tiles_spy = mocker.spy(PanopticSegmentationDataset, "load_tiles")
        unload_tiles_spy = mocker.spy(PanopticSegmentationDataset, "unload_tiles")

        # with multiple data loading workers, the query points are distributed across the workers, so a worker may not
        # receive the first query point of a point cloud; the following calls mimic the query points that the first of
        # three workers would receive (0 and 3), although the second point cloud starts at query point 2
        # (no worker processes are used here, since the loader is indexed directly)
        assert loader[0]["dataset_id"] == "point_cloud_0"
        assert loader[3]["dataset_id"] == "point_cloud_1"

        # the tiles of the first point cloud are unloaded when the worker switches to the second point cloud
        assert [call.args[0].dataset_id for call in unload_tiles_spy.call_args_list] == ["point_cloud_0"]
        expected_loaded = ["point_cloud_0", "point_cloud_1"] if in_memory else []
        assert [call.args[0].dataset_id for call in load_tiles_spy.call_args_list] == expected_loaded

        # the spies keep references to the datasets, which hold open tile cache files
        load_tiles_spy.reset_mock()
        unload_tiles_spy.reset_mock()
        del loader
        gc.collect()

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "val", "test", "predict"])
    def test_semantic_class_distribution(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        cache_dir: Path,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: Literal["train", "val", "test", "predict"],
    ):
        sampling_class_weight = "unweighted" if task == "instance_segmentation" else "square_root"
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task=task,
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage=stage,
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=class_distribution,
            id_to_class={0: "test_0", 1: "test_1"},
            instance_segmentation_target_column="instance_id",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
            sampling_class_weight=sampling_class_weight,
        )

        if stage == "train" and task in ["panoptic_segmentation", "semantic_segmentation"]:
            if sampling_class_weight == "unweighted":
                expected_class_distribution = np.array([2, 6], dtype=np.float64)
            else:
                expected_class_distribution = np.array([2 / np.sqrt(2), 6 / np.sqrt(6)], dtype=np.float64)

            expected_class_distribution = expected_class_distribution / expected_class_distribution.sum()
            np.testing.assert_almost_equal(loader.semantic_class_distribution()["full"], expected_class_distribution)
        else:  # stage == "predict" or task == "instance_segmentation"
            assert loader.semantic_class_distribution() is None

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_tree_mixer(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        cache_dir: Path,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
    ):
        tree_mixing_config = TreeMixingConfig(replace_probability_per_instance=1)
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task=task,
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage=stage,
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=class_distribution,
            id_to_class={0: "test_0", 1: "test_1"},
            instance_segmentation_target_column="instance_id",
            sampling_tile_width=1.0,
            semantic_segmentation_target_column="classification",
            tree_mixing_config=tree_mixing_config,
        )

        num_calls = 10
        tiles = [loader[0] for _ in range(num_calls)]

        # verify that the tree mixing config is correctly passed through and the TreeMixer instance occasionally causes
        # changes in the tile points (here just due to instance switches, not tile rotation), but only in train mode and
        # tasks involving instance IDs
        # => specifically, instance 0 of point cloud 1 with indices 0, 1 might be switched out for an instance with just
        # one point (i.e., instance 1 with index 3 of either point cloud 1 or 2)
        instance_switched = any((0 not in tiles[i]["indices"] and 3 in tiles[i]["indices"]) for i in range(num_calls))
        assert instance_switched == (stage == "train" and task in ["panoptic_segmentation", "instance_segmentation"])

    def test_tree_mixer_with_heterogenous_labels(
        self,
        point_cloud_files_with_heterogenous_labels: List[Path],
        file_ids_with_heterogenous_labels: List[str],
        labeling_types: Dict[str, str],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
        class_distribution_per_labeling_type: Dict[str, npt.NDArray],
        cache_dir: Path,
    ):
        tree_mixing_config = TreeMixingConfig(
            replace_probability_per_instance=1,
            randomly_rotate_replacements=False,
            rescale_to_replaced_instance=False,
        )
        loader = PanopticSegmentationLoader(
            point_cloud_files_with_heterogenous_labels,
            file_ids_with_heterogenous_labels,
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            apply_random_shift=False,
            class_distribution=np.array([2, 6]),
            id_to_class={0: "terrain", 1: "low vegetation", 2: "stem", 3: "crown"},
            instance_segmentation_target_column="instance_id",
            sampling_tile_width=2.0,
            semantic_segmentation_target_column="classification",
            transforms=[],
            tree_mixing_config=tree_mixing_config,
            labeling_types=labeling_types,
            class_aggregation_per_labeling_type=class_aggregation_per_labeling_type,
            class_to_id_per_labeling_type=class_to_id_per_labeling_type,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            unlabeled_class_id=-1,
        )

        num_calls = 30
        tiles = [loader[0] for _ in range(num_calls)]

        instance_switched = [(0 not in tiles[i]["indices"] and 3 in tiles[i]["indices"]) for i in range(num_calls)]

        assert any(instance_switched)

        tile_with_switched_instance = tiles[np.argmax(instance_switched)]

        np.testing.assert_array_equal(
            tile_with_switched_instance["instance_segmentation_target"], np.zeros(1, dtype=np.int64)
        )
        np.testing.assert_array_equal(
            tile_with_switched_instance["semantic_segmentation_target"], np.ones(1, dtype=np.int64)
        )

        tiles = [loader[3] for _ in range(num_calls)]

        labels_remapped = [(-1 in tiles[i]["semantic_segmentation_target"]) for i in range(num_calls)]

        assert any(labels_remapped)

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "val", "test", "predict"])
    @pytest.mark.parametrize(
        "column_operation, changed_column",
        [
            ("drop", "classification"),
            ("drop", "instance_id"),
            ("drop", "mask"),
            ("rename", "classification"),
            ("rename", "instance_id"),
            ("rename", "mask"),
        ],
    )
    def test_missing_required_columns(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: Literal["train", "val", "test", "predict"],
        column_operation: Literal["drop", "rename"],
        changed_column: str,
        cache_dir: Path,
    ):
        # remove/rename column in only one point cloud
        point_cloud = read(point_cloud_files[1])
        if column_operation == "drop":
            point_cloud.drop(columns=changed_column, inplace=True)
        else:  # column_operation == "rename"
            point_cloud.rename(columns={changed_column: "dummy"}, inplace=True)
        point_cloud.to(point_cloud_files[1])

        if changed_column == "mask":
            mask_column = "dummy" if column_operation == "rename" else changed_column
        else:
            mask_column = None

        label_missing = stage != "predict" and (
            changed_column == "classification"
            and task in ["semantic_segmentation", "panoptic_segmentation"]
            or changed_column == "instance_id"
            and task in ["instance_segmentation", "panoptic_segmentation"]
        )
        mask_missing = changed_column == "mask"

        # If a required column is not contained (or named differently) in even one of the given point clouds, a
        # ValueError should be thrown on loader creation, else no error should occur (nullcontext for brevity).
        expected_behavior = pytest.raises((ValueError, KeyError)) if (label_missing or mask_missing) else nullcontext()

        with expected_behavior:
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                mask_column=mask_column,
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_batch_size(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=0,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_input_tile_width(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=-1.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_input_buffer_width(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=-1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_max_points_per_tile(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                max_points_per_tile=0,
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_max_shift(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                max_shift=-1.0,
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_sampling_tile_width(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
                sampling_tile_width=-1.0,
            )

    def test_empty_input_paths(self, cache_dir: Path):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                [],
                [],
                task="instance_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
            )

    def test_different_number_of_input_paths_and_file_ids(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids[:-1],
                task="instance_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation"])
    def test_missing_class_distribution_for_train_mode(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        task: Literal["panoptic_segmentation", "semantic_segmentation"],
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
                id_to_class={0: "test_0", 1: "test_1"},
            )

    @pytest.mark.parametrize(
        "missing_argument",
        [
            "class_aggregation_per_labeling_type",
            "class_to_id_per_labeling_type",
            "unlabeled_class_id",
            "class_distribution_per_labeling_type",
            "sampling_weight_per_labeling_type",
        ],
    )
    def test_missing_heterogenous_label_arguments(
        self,
        point_cloud_files_with_heterogenous_labels: List[Path],
        file_ids_with_heterogenous_labels: List[str],
        labeling_types: Dict[str, str],
        class_aggregation_per_labeling_type: Dict[str, Dict[str, List[str]]],
        class_to_id_per_labeling_type: Dict[str, Dict[str, int]],
        class_distribution_per_labeling_type: Dict[str, npt.NDArray],
        missing_argument: str,
        cache_dir: Path,
    ):
        kwargs = {
            "class_aggregation_per_labeling_type": class_aggregation_per_labeling_type,
            "class_to_id_per_labeling_type": class_to_id_per_labeling_type,
            "class_distribution_per_labeling_type": class_distribution_per_labeling_type,
            "sampling_weight_per_labeling_type": {"stem_crown": 0.5, "binary": 0.5},
            "unlabeled_class_id": -1,
        }
        kwargs[missing_argument] = None

        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files_with_heterogenous_labels,
                file_ids_with_heterogenous_labels,
                task="panoptic_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
                class_distribution=np.array([2, 6]),
                id_to_class={0: "terrain", 1: "low vegetation", 2: "stem", 3: "crown"},
                sampling_class_weight="linear",
                semantic_segmentation_target_column="classification",
                labeling_types=labeling_types,
                **kwargs,
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_missing_id_to_class(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class=None,
            )

    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_sampling_mode(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        stage: Literal["train", "predict"],
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="semantic_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                sampling_mode="invalid_sampling_mode",
                sampling_class_weight="linear",
            )

    @pytest.mark.parametrize("stage", ["train", "predict"])
    @pytest.mark.parametrize("sampling_mode", ["random", "regular"])
    def test_invalid_class_weighted_instance_segmentation(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        stage: Literal["train", "predict"],
        sampling_mode: Literal["random", "regular"],
        cache_dir: Path,
    ):
        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="instance_segmentation",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                sampling_mode=sampling_mode,
                sampling_class_weight="linear",
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"])
    @pytest.mark.parametrize("stage", ["train", "predict"])
    def test_invalid_query_point_index(
        self,
        point_cloud_files: List[Path],
        file_ids: List[str],
        class_distribution: npt.NDArray,
        task: Literal["panoptic_segmentation", "instance_segmentation", "semantic_segmentation"],
        stage: str,
        cache_dir: Path,
    ):
        with pytest.raises(KeyError):
            loader = PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task=task,
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage=stage,
                cache_dir=cache_dir,
                class_distribution=class_distribution,
                id_to_class={0: "test_0", 1: "test_1"},
            )
            _ = loader[10]

    def test_unsupervised_pretraining(self, point_cloud_files: List[Path], file_ids: List[str], cache_dir: Path):
        num_global_views = 2
        num_local_views = 4

        view_generator = MultiViewGenerator(1.0)
        loader = PanopticSegmentationLoader(
            point_cloud_files,
            file_ids,
            task="unsupervised_pretraining",
            input_tile_width=2.0,
            input_buffer_width=1.0,
            batch_size=2,
            stage="train",
            cache_dir=cache_dir,
            columns=["x", "y", "z"],
            view_generator=view_generator,
        )

        for batch in loader:
            for i in range(num_global_views):
                assert f"points_global_view_{i}" in batch
                assert f"points_original_global_view_{i}" in batch
            for i in range(num_local_views):
                assert f"points_local_view_{i}" in batch
                assert f"points_original_local_view_{i}" in batch

    def test_invalid_view_generator(self, point_cloud_files: List[Path], file_ids: List[str], cache_dir: Path):

        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="unsupervised_pretraining",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
                columns=["x", "y", "z"],
                view_generator=None,
            )

        with pytest.raises(ValueError):
            PanopticSegmentationLoader(
                point_cloud_files,
                file_ids,
                task="unsupervised_pretraining",
                input_tile_width=2.0,
                input_buffer_width=1.0,
                batch_size=2,
                stage="train",
                cache_dir=cache_dir,
                columns=["x", "y", "z"],
            )

    def test_predict_with_full_resolution_files(self, cache_dir: Path):
        point_cloud = PointCloud(
            np.array(
                [
                    [0.0, 0.0, 0.0, 1, 0],
                    [0.05, 0.0, 0.0, 0, 0],
                    [0.5, 0.5, 0.0, 1, 1],
                    [0.55, 0.5, 0.0, 0, 1],
                ]
            ),
            columns=["x", "y", "z", "is_in_downsampled", "voxel_index"],
            identifier="point_cloud_full_resolution",
        )
        point_cloud["is_in_downsampled"] = point_cloud["is_in_downsampled"].astype(bool)
        point_cloud["voxel_index"] = point_cloud["voxel_index"].astype(np.int64)
        file_path = cache_dir / "point_cloud_full_resolution.h5"
        point_cloud.to(file_path)

        loader = PanopticSegmentationLoader(
            [file_path],
            ["point_cloud_full_resolution"],
            task="panoptic_segmentation",
            input_tile_width=2.0,
            input_buffer_width=0.0,
            batch_size=1,
            stage="predict",
            cache_dir=cache_dir,
            id_to_class={0: "test_0", 1: "test_1"},
            mask_column="is_in_downsampled",
        )

        assert loader.dataset_size("point_cloud_full_resolution") == len(point_cloud)

        tile = loader[0]
        sort_indices = np.argsort(tile["indices"])
        sort_indices_not_selected = np.argsort(tile["indices_not_selected"])

        np.testing.assert_array_equal(np.array([0, 2]), tile["indices"][sort_indices])
        np.testing.assert_array_equal(np.array([0, 1]), tile["downsampled_indices"][sort_indices])
        np.testing.assert_array_equal(np.array([1, 3]), tile["indices_not_selected"][sort_indices_not_selected])
        np.testing.assert_array_equal(
            np.array([0, 1]), tile["downsampled_indices_not_selected"][sort_indices_not_selected]
        )

    def test_datasets_without_instances_are_not_tree_mixing_targets(self, cache_dir: Path):
        # the first point cloud contains no instance labels at all, the second one contains two instances
        columns = ["x", "y", "z", "intensity", "classification", "instance_id"]
        point_clouds = {
            "no_instances": np.array(
                [
                    [0, 0, 0, 1, 0, -2],
                    [0, 1.1, 0, 2, 1, -2],
                ],
                dtype=np.float64,
            ),
            "multi_instance": np.array(
                [
                    [0, 0, 0, 1, 0, 0],
                    [0, 1.1, 0, 2, 0, 0],
                    [10.1, 10.9, 0, 1, 1, -1],
                    [10.1, 11.1, 0, 2, 1, 1],
                ],
                dtype=np.float64,
            ),
        }

        file_paths = []
        for name, data in point_clouds.items():
            point_cloud = PointCloud(data, columns=columns, identifier=name)
            point_cloud["classification"] = point_cloud["classification"].astype(int)
            point_cloud["instance_id"] = point_cloud["instance_id"].astype(int)
            file_path = cache_dir / f"{name}.h5"
            point_cloud.to(file_path)
            file_paths.append(file_path)
        file_ids = list(point_clouds.keys())

        loader = PanopticSegmentationLoader(
            file_paths,
            file_ids,
            task="panoptic_segmentation",
            input_tile_width=30,
            input_buffer_width=0,
            batch_size=1,
            stage="train",
            cache_dir=cache_dir,
            class_distribution=np.array([4, 4], dtype=np.int64),
            id_to_class={0: "background", 1: "tree"},
            unlabeled_instance_id=-2,
            tree_mixing_config=TreeMixingConfig(replace_probability_per_instance=1),
        )

        # the tree mixer is only applied to the point cloud with instances
        dataset_has_tree_mixer = {
            dataset.dataset_id: dataset.tree_mixer is not None
            for dataset in loader._datasets  # pylint: disable=protected-access
        }
        assert dataset_has_tree_mixer == {"no_instances": False, "multi_instance": True}

        # loading tiles from the point cloud without instances must not fail, i.e., it must not be a tree mixing target
        index = 0
        while True:
            try:
                loader[index]
            except KeyError:
                break
            index += 1
        assert index > 0

        del loader
        gc.collect()
