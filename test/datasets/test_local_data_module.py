"""Tests for the pointtorch.dataset.LocalDataModule class."""

from pathlib import Path
import os
import shutil

import pytest

from pointtorch import PointCloud
from pointtorch_dev.datasets import LocalDataModule


class TestLocalDataModule:
    """Tests for the pointtorch.dataset.LocalDataModule class."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/datasets/TestLocalDataModuleDataModule"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def no_valid_files(self, unprocessed_dir: str):
        unprocessed_dir = Path(unprocessed_dir)

        train_dir = unprocessed_dir / "train"
        train_dir.mkdir(parents=True)
        (train_dir / "point_cloud.pdf").touch()

    @pytest.fixture
    def valid_dataset_dir(self, unprocessed_dir: str, point_cloud: PointCloud):
        unprocessed_dir = Path(unprocessed_dir)

        for split in ["train", "val", "test"]:
            split_dir = unprocessed_dir / split
            split_dir.mkdir(parents=True)
            file_path = split_dir / f"{split}_cloud.csv"
            point_cloud.to(str(file_path))

    def test_missing_file(self, unprocessed_dir: str, preprocessed_dir: str):
        with pytest.raises(FileNotFoundError):
            LocalDataModule(unprocessed_dir=str(unprocessed_dir), preprocessed_dir=str(preprocessed_dir))

    def test_no_valid_files(
        self, no_valid_files, unprocessed_dir: str, preprocessed_dir: str
    ):  # pylint: disable=unused-argument
        with pytest.raises(FileNotFoundError):
            LocalDataModule(unprocessed_dir=str(unprocessed_dir), preprocessed_dir=str(preprocessed_dir))

    def test_valid_dataset_initialization(
        self, valid_dataset_dir, unprocessed_dir: str, preprocessed_dir: str
    ):  # pylint: disable=unused-argument, disable=protected-access
        local_dataset = LocalDataModule(
            unprocessed_dir=str(unprocessed_dir),
            preprocessed_dir=str(preprocessed_dir),
            id_to_class={idx: "class_{idx}" for idx in range(7)},
        )

        expected_train_file = Path(unprocessed_dir) / "train" / "train_cloud.csv"
        expected_val_file = Path(unprocessed_dir) / "val" / "val_cloud.csv"
        expected_test_file = Path(unprocessed_dir) / "test" / "test_cloud.csv"

        train_files = local_dataset._unprocessed_train_file_paths()
        val_files = local_dataset._unprocessed_val_file_paths()
        test_files = local_dataset._unprocessed_test_file_paths()

        assert len(train_files) == 1
        assert train_files[0] == expected_train_file

        assert len(val_files) == 1
        assert val_files[0] == expected_val_file

        assert len(test_files) == 1
        assert test_files[0] == expected_test_file
