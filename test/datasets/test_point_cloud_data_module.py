"""Tests for the pointtorch.datasets.PointCloudDataModule class."""

import os
from pathlib import Path
import re
import shutil
from typing import Dict, List, Literal, Optional

import mock
import numpy as np
import numpy.typing as npt
import pytest
from pytest_httpserver import HTTPServer

from pointtorch import PointCloud, read
from pointtorch_dev.datasets import ForInstanceV1DataModule


class TestPointCloudDataModule:  # pylint: disable=too-many-public-methods
    """
    Tests for the pointtorch.datasets.PointCloudDataModule class. Since this class is an abstract class the tests are
    done using the pointtorch.datasets.ForInstanceV1DataModule class derived from it.
    """

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/datasets/TestPointCloudDataModule"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("for_instance_data_module", [{"seed": 0}], indirect=["for_instance_data_module"])
    def test_unprocessed_file_paths(self, unprocessed_dir: str, for_instance_data_module: ForInstanceV1DataModule):
        unprocessed_train_file_paths = [
            Path(path)
            for path in for_instance_data_module._unprocessed_train_file_paths()  # pylint: disable=protected-access
        ]
        unprocessed_val_file_paths = [
            Path(path)
            for path in for_instance_data_module._unprocessed_val_file_paths()  # pylint: disable=protected-access
        ]
        unprocessed_test_file_paths = [
            Path(path)
            for path in for_instance_data_module._unprocessed_test_file_paths()  # pylint: disable=protected-access
        ]

        assert Path(unprocessed_dir) / "subset1/file_1_train_75.laz" in unprocessed_train_file_paths
        assert Path(unprocessed_dir) / "subset1/file_1_val_25.laz" in unprocessed_val_file_paths
        assert Path(unprocessed_dir) / "subset1/file_2.laz" in unprocessed_test_file_paths

        assert Path(unprocessed_dir) / "subset2/file_1.laz" in unprocessed_train_file_paths
        assert Path(unprocessed_dir) / "subset2/file_2.laz" in unprocessed_val_file_paths
        assert Path(unprocessed_dir) / "subset2/file_3.laz" in unprocessed_test_file_paths

    def test_unlabeled_classes_are_removed_from_instance_label_metadata(
        self, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer
    ):
        with mock.patch.object(
            ForInstanceV1DataModule,
            "_unprocessed_classes_with_instance_labels",
            return_value={
                "Tree": ["Unclassified", "Stem", "Out points", "Live branches", "Woody branches"],
                "Unlabeled": ["Unclassified", "Out points"],
            },
        ):
            for_instance_data_module = ForInstanceV1DataModule(
                unprocessed_dir,
                preprocessed_dir,
                url=file_server.url_for("/dataset.zip"),
                buffer_width=0.5,
            )

            classes_with_instance_labels = for_instance_data_module.classes_with_instance_labels()

        assert classes_with_instance_labels == {"Tree": ["Stem", "Live branches", "Woody branches"]}

    @pytest.mark.parametrize("for_instance_data_module", [{"seed": 0}], indirect=["for_instance_data_module"])
    @pytest.mark.parametrize("resolution", ["full_resolution", "downsampled"])
    def test_preprocessed_file_ids_and_file_paths(
        self, for_instance_data_module: ForInstanceV1DataModule, resolution: str
    ):
        downsampled = resolution == "downsampled"
        train_file_ids = for_instance_data_module.file_ids(subset="train")
        val_file_ids = for_instance_data_module.file_ids(subset="val")
        test_file_ids = for_instance_data_module.file_ids(subset="test")

        preprocessed_train_file_paths = [
            Path(path).as_posix()
            for path in for_instance_data_module.file_paths(subset="train", downsampled=downsampled)
        ]
        preprocessed_val_file_paths = [
            Path(path).as_posix() for path in for_instance_data_module.file_paths(subset="val", downsampled=downsampled)
        ]
        preprocessed_test_file_paths = [
            Path(path).as_posix()
            for path in for_instance_data_module.file_paths(subset="test", downsampled=downsampled)
        ]

        assert sorted(train_file_ids) == ["subset1/file_1_train_75", "subset2/file_1"]
        assert sorted(val_file_ids) == ["subset1/file_1_val_25", "subset2/file_2"]
        assert sorted(test_file_ids) == ["subset1/file_2", "subset2/file_3"]

        r = re.compile(f".*/{resolution}/subset1/file_1_train_75.h5")
        assert len(list(filter(r.match, preprocessed_train_file_paths))) == 1
        r = re.compile(f".*/{resolution}/subset2/file_1.h5")
        assert len(list(filter(r.match, preprocessed_train_file_paths))) == 1
        r = re.compile(f".*/{resolution}/subset1/file_1_val_25.h5")
        assert len(list(filter(r.match, preprocessed_val_file_paths))) == 1
        r = re.compile(f".*/{resolution}/subset2/file_2.h5")
        assert len(list(filter(r.match, preprocessed_val_file_paths))) == 1
        r = re.compile(f".*/{resolution}/subset1/file_2.h5")
        assert len(list(filter(r.match, preprocessed_test_file_paths))) == 1
        r = re.compile(f".*/{resolution}/subset2/file_3.h5")
        assert len(list(filter(r.match, preprocessed_test_file_paths))) == 1

    def test_custom_preprocessing(self, mocker, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer):
        spy = mocker.spy(ForInstanceV1DataModule, "_custom_preprocessing")
        data_module = ForInstanceV1DataModule(
            unprocessed_dir,
            preprocessed_dir,
            url=file_server.url_for("/dataset.zip"),
            num_processes=1,
        )
        assert spy.call_count == len(data_module.file_paths())

    @pytest.mark.parametrize(
        "for_instance_data_module",
        [
            {"drop_unlabeled_instances": False},
            {
                "drop_unlabeled_instances": False,
                "class_order": [
                    "Unclassified",
                    "Low vegetation",
                    "Terrain",
                    "Out points",
                    "Stem",
                    "Live branches",
                    "Woody branches",
                ],
            },
        ],
        indirect=["for_instance_data_module"],
    )
    def test_unlabeled_classes_are_excluded_from_class_map(self, for_instance_data_module: ForInstanceV1DataModule):
        assert "Unclassified" not in for_instance_data_module.class_map().values()
        assert "Out points" not in for_instance_data_module.class_map().values()
        assert for_instance_data_module.unlabeled_class_id() not in for_instance_data_module.class_map()

        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])
        assert (preprocessed_point_cloud["classification"] == for_instance_data_module.unlabeled_class_id()).any()

    @pytest.mark.parametrize(
        "for_instance_data_module, expected_class_map, expected_classification, expected_renamed_tree_class_name",
        [
            (
                {"remap_classes": None},
                {
                    0: "Low vegetation",
                    1: "Terrain",
                    2: "Stem",
                    3: "Live branches",
                    4: "Woody branches",
                },
                np.array([-1, 0, 2, 3, 4, -1, 2, 2, 2]),
                "Tree",
            ),
            (
                {"classes_to_drop": ["Low vegetation", "Stem"]},
                {
                    0: "Terrain",
                    1: "Live branches",
                    2: "Woody branches",
                },
                np.array([-1, 1, 2, -1]),
                "Tree",
            ),
            (
                {"classes_to_drop": ["Stem", "Live branches", "Woody branches"], "drop_unlabeled_instances": False},
                {
                    0: "Low vegetation",
                    1: "Terrain",
                },
                np.array([-1, 0, -1]),
                None,
            ),
            (
                {
                    "remap_classes": {
                        "Other": ["Unclassified", "Low vegetation"],
                        "TreeRenamed": ["Stem", "Live branches", "Woody branches", "Tree"],
                    }
                },
                {
                    0: "Other",
                    1: "Terrain",
                    2: "TreeRenamed",
                },
                np.array([-1, 0, 2, 2, 2, -1, 2, 2, 2]),
                "TreeRenamed",
            ),
            (
                {
                    "remap_classes": {
                        "Tree": ["Stem", "Live branches", "Woody branches"],
                        "Non-Tree": ["Terrain", "Low vegetation"],
                    },
                    "class_order": ["Non-Tree", "Tree"],
                    "classes_to_drop": ["Unclassified", "Out points"],
                },
                {
                    0: "Non-Tree",
                    1: "Tree",
                },
                np.array([0, 1, 1, 1, 1, 1, 1]),
                "Tree",
            ),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_class_remapping_and_dropping(
        self,
        for_instance_data_module: ForInstanceV1DataModule,
        expected_class_map: Dict[int, str],
        expected_classification: npt.NDArray,
        expected_renamed_tree_class_name: Optional[str],
    ):
        assert expected_class_map == for_instance_data_module.class_map()
        assert list(expected_class_map.keys())[-1] == for_instance_data_module.class_to_id(
            list(expected_class_map.values())[-1]
        )
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])
        remapped_classification = preprocessed_point_cloud["classification"].to_numpy()
        np.testing.assert_array_equal(expected_classification, remapped_classification)

        if expected_renamed_tree_class_name is not None:
            assert f"{expected_renamed_tree_class_name}Instances" in for_instance_data_module.statistics("unprocessed")
            assert f"{expected_renamed_tree_class_name}Instances" in for_instance_data_module.statistics(
                "preprocessed_full_resolution"
            )
            assert f"{expected_renamed_tree_class_name}Instances" in for_instance_data_module.statistics(
                "preprocessed_downsampled"
            )
        else:
            assert (
                len(
                    [
                        col
                        for col in for_instance_data_module.statistics("preprocessed_full_resolution").columns
                        if "Instances" in col
                    ]
                )
                == 0
            )
            assert (
                len(
                    [
                        col
                        for col in for_instance_data_module.statistics("preprocessed_downsampled").columns
                        if "Instances" in col
                    ]
                )
                == 0
            )

    @pytest.mark.parametrize("point_cloud", [{"remap_classes": {0: 100}}], indirect=["point_cloud"])
    def test_class_remapping_unknown_class(self, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer):
        with pytest.raises(KeyError):
            ForInstanceV1DataModule(
                unprocessed_dir,
                preprocessed_dir,
                url=file_server.url_for("/dataset.zip"),
            )

    def test_class_dropping_empty(self, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer):
        with pytest.raises(KeyError):
            ForInstanceV1DataModule(
                unprocessed_dir,
                preprocessed_dir,
                instance_segmentation_target_column="instance_id",
                val_size=0.5,
                url=file_server.url_for("/dataset.zip"),
                columns_to_normalize=["unknown_column"],
                classes_to_drop=[
                    "Unclassified",
                    "Low vegetation",
                    "Terrain",
                    "Out points",
                    "Stem",
                    "Live branches",
                    "Woody branches",
                ],
            )

    @pytest.mark.parametrize("for_instance_data_module", [{}], indirect=["for_instance_data_module"])
    def test_class_to_id_valid(self, for_instance_data_module: ForInstanceV1DataModule):
        assert 1 == for_instance_data_module.class_to_id("Terrain")
        assert for_instance_data_module.id_to_class(1) == "Terrain"

    @pytest.mark.parametrize("for_instance_data_module", [{}], indirect=["for_instance_data_module"])
    def test_id_class_to_id_invalid(self, for_instance_data_module: ForInstanceV1DataModule):
        with pytest.raises(KeyError):
            for_instance_data_module.class_to_id("Unknown class")

        with pytest.raises(KeyError):
            for_instance_data_module.id_to_class(10)

    @pytest.mark.parametrize(
        "for_instance_data_module, expected_points_downsampled, expected_voxel_indices",
        [
            (
                {"downsampling_voxel_size": 1},
                np.array(
                    [
                        (0.5, 0, 0, 1, -1, -2, 0),
                        (5, 0.5, 0, 5, 3, 0, 3),
                        (5, 8, 1, 5, -1, -2, 5),
                        (0.5, 10, 0, 5, 2, 1, 6),
                        (5, 10, 0, 5, 2, 2, 7),
                    ],
                    dtype=np.dtype(
                        [
                            ("x", np.float64),
                            ("y", np.float64),
                            ("z", np.float64),
                            ("intensity", np.uint16),
                            ("classification", np.int64),
                            ("instance_id", np.int64),
                            ("full_resolution_index", np.int64),
                        ]
                    ),
                ),
                np.array([0, 0, 1, 1, 3, 2, 3, 4, 4]),
            ),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_downsampling(
        self,
        for_instance_data_module: ForInstanceV1DataModule,
        expected_points_downsampled: npt.NDArray,
        expected_voxel_indices: npt.NDArray,
        point_cloud: PointCloud,
    ):
        # drop unlabeled tree instances
        tree_ids = [4, 5, 6]
        point_cloud = point_cloud.loc[
            ~np.logical_and(point_cloud["classification"].isin(tree_ids), point_cloud["treeID"] == 0)
        ]

        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])
        assert len(point_cloud) == len(preprocessed_point_cloud)
        assert preprocessed_point_cloud["is_in_downsampled"].sum() == len(expected_points_downsampled)
        np.testing.assert_array_equal(preprocessed_point_cloud["voxel_index"].to_numpy(), expected_voxel_indices)

        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=True)[1])
        np.testing.assert_array_equal(preprocessed_point_cloud.to_structured_array(), expected_points_downsampled)

    @pytest.mark.parametrize(
        "for_instance_data_module, expected_columns",
        [
            (
                {"semantic_segmentation_target_column": "semantic_target"},
                [
                    "x",
                    "y",
                    "z",
                    "intensity",
                    "semantic_target",
                    "instance_id",
                    "is_in_downsampled",
                    "voxel_index",
                ],
            ),
            (
                {"instance_segmentation_target_column": "segment_id"},
                [
                    "x",
                    "y",
                    "z",
                    "intensity",
                    "classification",
                    "segment_id",
                    "is_in_downsampled",
                    "voxel_index",
                ],
            ),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_column_renaming(self, for_instance_data_module: ForInstanceV1DataModule, expected_columns: List[str]):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])

        assert expected_columns == list(preprocessed_point_cloud.columns)

    @pytest.mark.parametrize(
        "point_cloud", [{"add_columns": {"semantic_seg": np.zeros(12, dtype=np.int64)}}], indirect=["point_cloud"]
    )
    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{"semantic_segmentation_target_column": "semantic_seg", "drop_unlabeled_instances": False}],
        indirect=["for_instance_data_module"],
    )
    def test_column_renaming_overwrite_semantic_seg_column(self, for_instance_data_module: ForInstanceV1DataModule):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])

        expected_semantic_segmentation_column = np.array([-1, 0, 2, 3, 4, -1, 2, 2, 2, 2, 3, 4])

        assert "semantic_seg" in preprocessed_point_cloud.columns
        assert "classification" not in preprocessed_point_cloud.columns
        np.testing.assert_array_equal(
            expected_semantic_segmentation_column,
            preprocessed_point_cloud["semantic_seg"].to_numpy(),
        )

    @pytest.mark.parametrize(
        "point_cloud", [{"add_columns": {"tree_instance": np.zeros(12, dtype=np.int64)}}], indirect=["point_cloud"]
    )
    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{"instance_segmentation_target_column": "tree_instance", "drop_unlabeled_instances": False}],
        indirect=["for_instance_data_module"],
    )
    def test_column_renaming_overwrite_instance_seg_column(self, for_instance_data_module: ForInstanceV1DataModule):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])

        assert "tree_instance" in preprocessed_point_cloud.columns
        assert "treeID" not in preprocessed_point_cloud.columns
        assert (preprocessed_point_cloud["tree_instance"] > 0).any()

    @pytest.mark.parametrize(
        "for_instance_data_module, expected_columns",
        [
            (
                {"columns": None},
                ["x", "y", "z", "intensity", "classification", "instance_id", "is_in_downsampled", "voxel_index"],
            ),
            (
                {"columns": ["intensity"]},
                ["x", "y", "z", "intensity", "classification", "instance_id", "is_in_downsampled", "voxel_index"],
            ),
            (
                {"columns": ["x", "y", "z"]},
                ["x", "y", "z", "classification", "instance_id", "is_in_downsampled", "voxel_index"],
            ),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_column_selection(self, for_instance_data_module: ForInstanceV1DataModule, expected_columns: List[str]):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])

        assert expected_columns == list(preprocessed_point_cloud.columns)

    @pytest.mark.parametrize(
        "for_instance_data_module, expected_instance_ids",
        [
            (
                {"invalid_instance_id": -2, "unlabeled_instance_id": -3, "drop_unlabeled_instances": False},
                np.array([-3, -2, 0, 0, 1, -3, 1, 2, 2, -3, -3, -3]),
            ),
            (
                {"invalid_instance_id": -2, "unlabeled_instance_id": -3, "drop_unlabeled_instances": True},
                np.array([-3, -2, 0, 0, 1, -3, 1, 2, 2]),
            ),
            (
                {"invalid_instance_id": 0, "unlabeled_instance_id": -1, "drop_unlabeled_instances": True},
                np.array([-1, 0, 1, 1, 2, -1, 2, 3, 3]),
            ),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_instance_id_remapping(
        self, for_instance_data_module: ForInstanceV1DataModule, expected_instance_ids: npt.NDArray
    ):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])

        np.testing.assert_array_equal(preprocessed_point_cloud["instance_id"].to_numpy(), expected_instance_ids)

    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{"features_to_add": ["verticality"]}],
        indirect=["for_instance_data_module"],
    )
    def test_feature_computation(self, for_instance_data_module: ForInstanceV1DataModule):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])

        assert "verticality" in preprocessed_point_cloud.columns

    @pytest.mark.parametrize(
        "for_instance_data_module, expected_intensity",
        [
            (
                {"columns_to_normalize": ["intensity"]},
                np.array([0, 1 / 4, 1, 1, 1, 1, 1, 1, 1]),
            ),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_column_normalization(
        self, for_instance_data_module: ForInstanceV1DataModule, expected_intensity: npt.NDArray
    ):
        preprocessed_point_cloud = read(for_instance_data_module.file_paths(subset="train", downsampled=False)[1])
        np.testing.assert_array_equal(expected_intensity, preprocessed_point_cloud["intensity"].to_numpy())

    def test_get_min_max_column_values_invalid_column(
        self, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer
    ):
        with pytest.raises(KeyError):
            ForInstanceV1DataModule(
                unprocessed_dir,
                preprocessed_dir,
                instance_segmentation_target_column="instance_id",
                val_size=0.5,
                url=file_server.url_for("/dataset.zip"),
                columns_to_normalize=["unknown_column"],
            )

    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{}],
        indirect=["for_instance_data_module"],
    )
    def test_column_normalization_invalid_column(
        self, for_instance_data_module: ForInstanceV1DataModule, point_cloud: PointCloud
    ):
        for_instance_data_module._columns_to_normalize = ["unknown_column"]  # pylint: disable=protected-access

        with pytest.raises(KeyError):
            for_instance_data_module._normalize_columns(point_cloud, {})  # pylint: disable=protected-access

        with pytest.raises(KeyError):
            for_instance_data_module._normalize_columns(  # pylint: disable=protected-access
                point_cloud, {"unknown_column": {"min": 0, "max": 1}}
            )

    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{"invalid_instance_id": -2, "unlabeled_instance_id": -3}],
        indirect=["for_instance_data_module"],
    )
    def test_invalid_instance_id(self, for_instance_data_module: ForInstanceV1DataModule):
        assert for_instance_data_module.invalid_instance_id() == -2

    @pytest.mark.parametrize(
        (
            "for_instance_data_module",
            "expected_preprocessed_total",
            "expected_preprocessed_live_branches",
            "expected_preprocessed_woody_branches",
            "expected_preprocessed_stem",
        ),
        [
            ({}, 9, 1, 1, 4),
            ({"drop_unlabeled_instances": False}, 12, 2, 2, 5),
        ],
        indirect=["for_instance_data_module"],
    )
    @pytest.mark.parametrize("processing", ["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"])
    def test_statistics(
        self,
        for_instance_data_module: ForInstanceV1DataModule,
        expected_preprocessed_total: int,
        expected_preprocessed_live_branches: int,
        expected_preprocessed_woody_branches: int,
        expected_preprocessed_stem: int,
        processing: Literal["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"],
        unprocessed_dir: str,
    ):
        stats = for_instance_data_module.statistics(processing=processing)

        stats_subset_2_file_1 = stats[(stats["File"] == "subset2/file_1.laz")].iloc[0]

        if processing == "unprocessed":
            assert stats_subset_2_file_1["Total"] == 12
            assert stats_subset_2_file_1["Live branches"] == 2
            assert stats_subset_2_file_1["Woody branches"] == 2
            assert stats_subset_2_file_1["Stem"] == 5
        else:
            assert stats_subset_2_file_1["Total"] == expected_preprocessed_total
            assert stats_subset_2_file_1["Live branches"] == expected_preprocessed_live_branches
            assert stats_subset_2_file_1["Woody branches"] == expected_preprocessed_woody_branches
            assert stats_subset_2_file_1["Stem"] == expected_preprocessed_stem
        if processing == "unprocessed":
            assert stats_subset_2_file_1["Unclassified"] == 2
        else:
            assert "Unclassified" not in stats.columns
            assert stats_subset_2_file_1["Unlabeled"] == 2
        assert stats_subset_2_file_1["Low vegetation"] == 1
        assert stats_subset_2_file_1["TreeInstances"] == 3

        # test that the statistics are recalculated when the cached statistics file is deleted
        if processing == "unprocessed":
            stats_path = Path(unprocessed_dir) / "summary_statistics.csv"
        else:
            resolution_specifier = "full_resolution" if "full_resolution" in processing else "downsampled"
            stats_path = (
                for_instance_data_module._preprocessed_dir  # pylint: disable=protected-access
                / for_instance_data_module._hash_preprocess_settings()  # pylint: disable=protected-access
                / resolution_specifier
                / "summary_statistics.csv"
            )
        os.remove(stats_path)
        stats = for_instance_data_module.statistics(processing=processing)
        stats_subset_2_file_1 = stats[(stats["File"] == "subset2/file_1.laz")].iloc[0]

        if processing == "unprocessed":
            assert stats_subset_2_file_1["Total"] == 12
        else:
            assert stats_subset_2_file_1["Total"] == expected_preprocessed_total

    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{"val_size": 0.5, "buffer_width": 0, "seed": 0}],
        indirect=["for_instance_data_module"],
    )
    @pytest.mark.parametrize("processing", ["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"])
    def test_class_distribution(
        self,
        for_instance_data_module: ForInstanceV1DataModule,
        processing: Literal["unprocessed", "preprocessed_full_resolution", "preprocessed_downsampled"],
    ):
        class_distribution = for_instance_data_module.class_distribution(processing=processing)

        if processing == "unprocessed":
            expected_class_distribution_per_point_cloud = np.array([1, 0, 5, 2, 2])
        else:
            expected_class_distribution_per_point_cloud = np.array([1, 0, 4, 1, 1])

        num_point_clouds = 5
        np.testing.assert_array_equal(
            class_distribution, expected_class_distribution_per_point_cloud * num_point_clouds
        )

        test_class_distribution = for_instance_data_module.class_distribution(processing=processing, subset="test")

        expected_val_class_distribution = expected_class_distribution_per_point_cloud * 2
        np.testing.assert_array_equal(test_class_distribution, expected_val_class_distribution)

    @pytest.mark.parametrize("for_instance_data_module", [{}], indirect=["for_instance_data_module"])
    def test_statistics_invalid_key(self, for_instance_data_module: ForInstanceV1DataModule):
        with pytest.raises(KeyError):
            for_instance_data_module.statistics(processing="invalid_key")  # type: ignore[arg-type]

    @pytest.mark.parametrize("for_instance_data_module", [{}], indirect=["for_instance_data_module"])
    def test_string_representation(self, for_instance_data_module: ForInstanceV1DataModule):
        assert isinstance(str(for_instance_data_module), str)

    def test_caching(self, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer):
        args = [unprocessed_dir, preprocessed_dir]
        kwargs = {
            "instance_segmentation_target_column": "instance_id",
            "val_size": 0.5,
            "url": file_server.url_for("/dataset.zip"),
            "downsampling_voxel_size": 0.5,
            "columns_to_normalize": ["intensity"],
        }
        with mock.patch("pointtorch_dev.datasets._point_cloud_data_module.read", wraps=read) as patched_read:
            for_instance_data_module_1 = ForInstanceV1DataModule(*args, **kwargs)  # type: ignore[arg-type]
            read_call_count_1 = patched_read.call_count

            for_instance_data_module_2 = ForInstanceV1DataModule(*args, **kwargs)  # type: ignore[arg-type]
            for_instance_data_module_2.statistics()

            read_call_count_2 = patched_read.call_count

            assert str(for_instance_data_module_1) == str(for_instance_data_module_2)
            assert read_call_count_1 > 0
            assert read_call_count_1 == read_call_count_2

            ForInstanceV1DataModule(*args, overwrite_cache=True, **kwargs)  # type: ignore[arg-type, misc]
            read_call_count_3 = patched_read.call_count

            assert read_call_count_3 > read_call_count_2

            kwargs["downsampling_voxel_size"] = 1
            ForInstanceV1DataModule(*args, **kwargs)  # type: ignore[arg-type]
            read_call_count_4 = patched_read.call_count

            assert read_call_count_4 > read_call_count_3

            kwargs["columns_to_normalize"] = None
            ForInstanceV1DataModule(*args, **kwargs)  # type: ignore[arg-type]
            read_call_count_5 = patched_read.call_count

            assert read_call_count_5 > read_call_count_4

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"invalid_instance_id": -1, "unlabeled_instance_id": -1},
            {"invalid_instance_id": 1},
            {"unlabeled_instance_id": 0},
            {"unlabeled_class_id": 0},
        ],
    )
    def test_constructor_invalid_ids(
        self, kwargs: Dict[str, int], unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer
    ):
        with pytest.raises(ValueError):
            ForInstanceV1DataModule(
                unprocessed_dir,
                preprocessed_dir,
                url=file_server.url_for("/dataset.zip"),
                **kwargs,
            )
