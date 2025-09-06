"""Test for pointtorch_dev.datasets.EvoPointDataModule."""

import os
from pathlib import Path
import shutil

import numpy as np
from pointtorch import PointCloud, read
import pytest
from pytest_httpserver import HTTPServer

from pointtorch_dev.datasets import EvoDataModule


class TestEvoDataModule:
    """Test for pointtorch_dev.datasets.EvoPointDataModule."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestEvoDataModule")
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture(name="point_cloud")
    def point_cloud(self) -> PointCloud:
        point_cloud = PointCloud(
            np.array(
                [
                    [0, 0.5, 0, 1, 3, 0],
                    [1, 0.5, 0, 2, 3, 0],
                    [2, 0.5, 0, 5, 3, 0],
                    [3, 0.5, 0, 3, 5, 0],
                    [4, 0.5, 0, 3, 5, 0],
                    [5, 0.5, 0, 3, 5, 0],
                    [6, 0.5, 0, 3, 5, 1],
                    [7, 0.5, 0, 3, 5, 1],
                    [8, 0.5, 0, 3, 5, 1],
                    [9, 0.5, 0, 3, 5, 1],
                    [10, 0.5, 0, 3, 5, 1],
                    [0, 0.5, 0, 3, 5, 1],
                    [0, 0.5, 0, 5, 0, 2],
                    [3, 0.5, 0, 5, 2, 2],
                    [0.5, 0.5, 0, 5, 2, 2],
                    [7, 0.5, 0, 5, 18, 3],
                    [9, 0.5, 0, 5, 2, 3],
                ]
            ),
            columns=["x", "y", "z", "intensity", "gt_class", "data_split"],
        )

        point_cloud["gt_class"] = point_cloud["gt_class"].astype(np.int64)

        return point_cloud

    @pytest.fixture(name="zip_file_path")
    def zip_file_path(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        os.makedirs(zip_dir, exist_ok=True)

        file_path_a = zip_dir / "plot_a.ply"
        point_cloud.to(file_path_a)

        file_path_b = zip_dir / "plot_b.ply"
        point_cloud.to(file_path_b)

        zip_file_path = os.path.join(zip_dir, "evo.zip")
        shutil.make_archive(zip_file_path.rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.mark.parametrize("split", ["original", "plotwise"])
    def test_download_and_splitting(
        self,
        monkeypatch,
        split: str,
        point_cloud: PointCloud,
        unprocessed_dir: Path,
        preprocessed_dir: Path,
        file_server: HTTPServer,
    ):
        # mock user input of download URL
        monkeypatch.setattr("builtins.input", lambda _: file_server.url_for("/dataset.zip"))
        data_module = EvoDataModule(unprocessed_dir, preprocessed_dir, split=split, buffer_width=0.9, val_size=0.2)

        assert len(data_module.file_paths(subset="train")) == 1
        assert len(data_module.file_paths(subset="val")) == 1
        assert len(data_module.file_paths(subset="test")) == (2 if split == "original" else 1)

        train_point_cloud_1 = read(data_module.file_paths(subset="train")[0])
        val_point_cloud_1 = read(data_module.file_paths(subset="val")[0])

        if split == "original":
            test_point_cloud_1 = read(data_module.file_paths(subset="test")[0])

            assert len(train_point_cloud_1) == 6
            assert len(val_point_cloud_1) == 6
            assert len(test_point_cloud_1) == 3

        else:
            assert len(train_point_cloud_1) == 13
            # one point is in buffer
            assert len(val_point_cloud_1) == len(point_cloud) - len(train_point_cloud_1) - 1

            data_module = EvoDataModule(unprocessed_dir, preprocessed_dir, split=split, buffer_width=0.9, val_size=0.5)

            train_point_cloud_2 = read(data_module.file_paths(subset="train")[0])
            val_point_cloud_2 = read(data_module.file_paths(subset="val")[0])

            assert len(train_point_cloud_2) == 9
            assert len(val_point_cloud_2) == len(point_cloud) - len(train_point_cloud_2) - 1
