"""Tests for the pointtorch.datasets.NibioMlsDataModule class."""

from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
import pytest
from pytest_httpserver import HTTPServer

from pointtorch import PointCloud, read
from pointtorch_dev.datasets import NibioMlsDataModule


class TestNibioMlsDataModule:
    """Tests for the pointtorch.datasets.NibioMlsDataModule class."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestNibioMlsDataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def point_cloud_1(self) -> PointCloud:
        point_cloud = PointCloud(
            np.array(
                [
                    [0.5, 0, 0, 1, 1, 0],
                    [0, 0, 0, 2, 1, 0],
                    [5, 0, 0, 5, 4, 1],
                    [5, 0.5, 0, 5, 2, 2],
                    [0, 10, 0, 5, 3, 3],
                    [5, 8, 0, 5, 1, 0],
                    [0.5, 10, 0, 2, 4, 3],
                    [5, 10, 0, 5, 4, 2],
                    [5, 10, 0, 5, 4, 2],
                    [6, 10, 0, 5, 2, 0],
                ]
            ),
            columns=["x", "y", "z", "intensity", "label", "treeID"],
        )

        point_cloud["label"] = point_cloud["label"].astype(np.int64)
        point_cloud["treeID"] = point_cloud["treeID"].astype(np.int64)

        return point_cloud

    @pytest.fixture
    def point_cloud_2(self) -> PointCloud:
        point_cloud = PointCloud(
            np.array(
                [
                    [0.5, 0, 0, 1, 1, 0],
                    [0, 0, 0, 2, 1, 0],
                    [5, 0, 0, 5, 4, 1],
                    [5, 0.5, 0, 5, 2, 1],
                    [0, 10, 0, 5, 3, 4],
                    [5, 8, 0, 5, 1, 0],
                    [0.5, 10, 0, 2, 4, 4],
                    [5, 10, 0, 5, 4, 1],
                    [5, 10, 0, 5, 4, 1],
                ]
            ),
            columns=["x", "y", "z", "intensity", "label", "treeID"],
        )

        point_cloud["label"] = point_cloud["label"].astype(np.int64)
        point_cloud["treeID"] = point_cloud["treeID"].astype(np.int64)

        return point_cloud

    @pytest.fixture
    def zip_file_path(self, cache_dir: Path, point_cloud_1: PointCloud, point_cloud_2):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        file_path = zip_dir / "NIBIO_MLS/train/plot1_train.ply"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        point_cloud_1.to(file_path)

        file_path = zip_dir / "NIBIO_MLS/val/plot1_val.ply"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        point_cloud_2.to(file_path)

        file_path = zip_dir / "NIBIO_MLS/test/plot1_test.ply"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        point_cloud_2.to(file_path)

        zip_file_path = cache_dir / "NIBIO_MLS.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    def test_download_urls(self, monkeypatch, unprocessed_dir: str, preprocessed_dir: str):
        monkeypatch.setattr("pointtorch_dev.datasets.NibioMlsDataModule._prepare_dataset", lambda _: None)
        monkeypatch.setattr("pointtorch_dev.datasets.NibioMlsDataModule._unprocessed_train_file_paths", lambda _: [])
        monkeypatch.setattr("pointtorch_dev.datasets.NibioMlsDataModule._unprocessed_val_file_paths", lambda _: [])
        monkeypatch.setattr("pointtorch_dev.datasets.NibioMlsDataModule._unprocessed_test_file_paths", lambda _: [])
        data_module = NibioMlsDataModule(unprocessed_dir, preprocessed_dir)

        with urlopen(data_module._url) as conn:  # pylint: disable=protected-access
            assert conn is not None

    def test_download_and_splitting(
        self,
        monkeypatch,
        unprocessed_dir: str,
        preprocessed_dir: str,
        file_server: HTTPServer,
    ):

        monkeypatch.setattr(
            "pointtorch_dev.datasets.NibioMlsDataModule._file_sizes",
            lambda _: {
                "train/plot1_train.ply": 1,
                "val/plot1_val.ply": 2,
                "test/plot1_test.ply": 3,
            },
        )

        data_module = NibioMlsDataModule(
            unprocessed_dir,
            preprocessed_dir,
            url=file_server.url_for("/dataset.zip"),
            num_processes=1,
        )

        assert len(data_module.file_paths(subset="train")) == 1
        assert len(data_module.file_paths(subset="val")) == 1
        assert len(data_module.file_paths(subset="test")) == 1

    @pytest.mark.parametrize("exclude_partial_instances_threshold", [None, 0.6])
    def test_instance_filtering(
        self,
        monkeypatch,
        exclude_partial_instances_threshold: float,
        unprocessed_dir: str,
        preprocessed_dir: str,
        file_server: HTTPServer,
    ):

        monkeypatch.setattr(
            "pointtorch_dev.datasets.NibioMlsDataModule._file_sizes",
            lambda _: {
                "train/plot1_train.ply": 1,
                "val/plot1_val.ply": 2,
                "test/plot1_test.ply": 3,
            },
        )

        data_module = NibioMlsDataModule(
            unprocessed_dir,
            preprocessed_dir,
            url=file_server.url_for("/dataset.zip"),
            exclude_partial_instances_subsets=["train"],
            exclude_partial_instances_threshold=exclude_partial_instances_threshold,
            num_processes=1,
        )

        train_point_cloud = read(data_module.file_paths(subset="train")[0])
        if exclude_partial_instances_threshold is not None:
            assert len(train_point_cloud["instance_id"].to_numpy()) == 9
        else:
            assert len(train_point_cloud["instance_id"].to_numpy()) == 10

        val_point_cloud = read(data_module.file_paths(subset="val")[0])
        assert len(val_point_cloud["instance_id"].to_numpy()) == 9
        assert 1 in val_point_cloud["instance_id"].to_numpy()

        test_point_cloud = read(data_module.file_paths(subset="test")[0])
        assert len(test_point_cloud["instance_id"].to_numpy()) == 9
        assert 1 in test_point_cloud["instance_id"].to_numpy()

    @pytest.mark.parametrize("split_vegetation_class", (True, False))
    def test_class_splitting(
        self,
        monkeypatch,
        split_vegetation_class: bool,
        unprocessed_dir: str,
        preprocessed_dir: str,
        file_server: HTTPServer,
    ):
        monkeypatch.setattr(
            "pointtorch_dev.datasets.NibioMlsDataModule._file_sizes",
            lambda _: {
                "train/plot1_train.ply": 1,
                "val/plot1_val.ply": 2,
                "test/plot1_test.ply": 3,
            },
        )

        data_module = NibioMlsDataModule(
            unprocessed_dir,
            preprocessed_dir,
            url=file_server.url_for("/dataset.zip"),
            num_processes=1,
            split_vegetation_class=split_vegetation_class,
            exclude_partial_instances_threshold=None,
        )

        point_cloud = read(data_module.file_paths(subset="train")[0])

        semantic_segmentation_target = point_cloud["classification"]

        if split_vegetation_class:
            expected_semantic_segmentation_target = np.array([0, 0, 3, 4, 2, 0, 3, 3, 3, 1], dtype=np.int64)
        else:
            expected_semantic_segmentation_target = np.array([0, 0, 3, 1, 2, 0, 3, 3, 3, 1], dtype=np.int64)

        np.testing.assert_array_equal(semantic_segmentation_target, expected_semantic_segmentation_target)
