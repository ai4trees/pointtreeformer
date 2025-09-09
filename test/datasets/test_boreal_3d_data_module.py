"""Test for pointtorch_dev.datasets.Boreal3dDataModule."""

import os
from pathlib import Path
import shutil
from typing import List, Optional, Union

from pointtorch import PointCloud
import pytest
from pytest_httpserver import HTTPServer

from pointtorch_dev.datasets import Boreal3dDataModule


class TestBoreal3dDataModule:
    """Test for pointtorch_dev.datasets.Boreal3dDataModule."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestBoreal3dDataModule")
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def zip_file_path(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        for platform in ["TLS", "MLS", "ULS", "ALS"]:
            for difficulty in ["Easy", "Medium", "TwoLayer"]:
                for plot_id in range(10):
                    file_path = zip_dir / "Boreal3D" / f"{difficulty}Plot{plot_id}/{platform}.laz"
                    file_path.parent.mkdir(exist_ok=True, parents=True)
                    point_cloud.to(file_path)

        zip_file_path = cache_dir / "Boreal3D.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.mark.parametrize(
        "point_cloud",
        [
            {
                "rename_columns": {"classification": "semantic_id", "treeID": "instance_id"},
                "remap_classes": {4: 1, 5: 2, 6: 3},
            }
        ],
        indirect=["point_cloud"],
    )
    @pytest.mark.parametrize("platforms", [None, ["TLS"], ["MLS", "ULS", "ALS"]])
    @pytest.mark.parametrize("val_size, test_size", [(0.2, 0.2), (0.2, 0.3), (1, 2)])
    def test_download_and_splitting(  # pylint: disable=too-many-locals
        self,
        monkeypatch,
        platforms: Optional[List[str]],
        val_size: Union[float, int],
        test_size: Union[float, int],
        unprocessed_dir: Path,
        preprocessed_dir: Path,
        file_server: HTTPServer,
    ):
        file_sizes = {}
        num_plots_per_setting = 10
        for platform in ["TLS", "MLS", "ULS", "ALS"]:
            for difficulty in ["Easy", "Medium", "TwoLayer"]:
                for plot_id in range(num_plots_per_setting):
                    file_sizes[f"{difficulty}Plot{plot_id}/{platform}.laz"] = 1

        monkeypatch.setattr("pointtorch_dev.datasets.Boreal3dDataModule._file_sizes", lambda _: file_sizes)
        data_module = Boreal3dDataModule(
            unprocessed_dir,
            preprocessed_dir,
            platforms=platforms,
            val_size=val_size,
            test_size=test_size,
            url=file_server.url_for("/dataset.zip"),
        )

        num_platforms = 4 if platforms is None else len(platforms)
        num_difficulty_levels = 3
        if isinstance(val_size, float) and isinstance(test_size, float):
            expected_num_train_files = int(
                num_plots_per_setting * (1 - val_size - test_size) * num_platforms * num_difficulty_levels
            )
            expected_num_val_files = int(num_plots_per_setting * val_size * num_platforms * num_difficulty_levels)
            expected_num_test_files = int(num_plots_per_setting * test_size * num_platforms * num_difficulty_levels)
        elif isinstance(val_size, int) and isinstance(test_size, int):
            expected_num_train_files = (
                num_plots_per_setting * num_difficulty_levels - val_size - test_size
            ) * num_platforms
            expected_num_val_files = val_size * num_platforms
            expected_num_test_files = test_size * num_platforms
        else:
            raise NotImplementedError()

        # the number of training, validation, and test files can be slightly different due to rounding errors
        num_train_files = len(data_module.file_paths(subset="train"))
        assert num_train_files >= expected_num_train_files - 1
        assert num_train_files <= expected_num_train_files + 1

        num_val_files = len(data_module.file_paths(subset="val"))
        assert num_val_files >= expected_num_val_files - 1
        assert num_val_files <= expected_num_val_files + 1

        num_test_files = len(data_module.file_paths(subset="test"))
        assert num_test_files >= expected_num_test_files - 1
        assert num_test_files <= expected_num_test_files + 1

        for file in data_module.file_paths(subset="train"):
            plot = file.parent.stem
            for file in data_module.file_paths(subset="val"):
                other_plot = file.parent.stem
                assert plot != other_plot
            for file in data_module.file_paths(subset="test"):
                other_plot = file.parent.stem
                assert plot != other_plot

    def test_invalid_split_size(
        self, monkeypatch, unprocessed_dir: Path, preprocessed_dir: Path, file_server: HTTPServer
    ):

        file_sizes = {}
        num_plots_per_setting = 10
        for platform in ["TLS", "MLS", "ULS", "ALS"]:
            for difficulty in ["Easy", "Medium", "TwoLayer"]:
                for plot_id in range(num_plots_per_setting):
                    file_sizes[f"{difficulty}Plot{plot_id}/{platform}.laz"] = 1

        monkeypatch.setattr("pointtorch_dev.datasets.Boreal3dDataModule._file_sizes", lambda _: file_sizes)
        with pytest.raises(ValueError):
            Boreal3dDataModule(
                unprocessed_dir,
                preprocessed_dir,
                val_size=100,
                test_size=1,
                url=file_server.url_for("/dataset.zip"),
            )
