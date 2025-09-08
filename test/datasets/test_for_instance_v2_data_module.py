"""Tests for the pointtorch.datasets.ForInstanceDataV2Module class."""

from functools import partial
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
from pointtorch import PointCloud, read
import pytest
from pytest_httpserver import HTTPServer
import werkzeug

from pointtorch_dev.datasets import ForInstanceV2DataModule


class TestForInstanceV2DataModule:
    """Tests for the pointtorch.datasets.ForInstanceDataV2Module class."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestForInstanceV2DataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def zip_file_path_train_val(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        file_path = zip_dir / "train_val_data/plot_1_train.ply"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        point_cloud.to(file_path)

        file_path = zip_dir / "train_val_data/plot_2_val.ply"
        point_cloud.to(file_path)

        zip_file_path = zip_dir / "train_val_data.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def zip_file_path_test(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        file_path = zip_dir / "test_data/plot_3_test.ply"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        point_cloud.to(file_path)

        zip_file_path = zip_dir / "train_val_data.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def file_server(
        self,
        zip_file_path_train_val: Path,
        zip_file_path_test: Path,
        httpserver: HTTPServer,
    ):
        zip_file_paths = {
            "train_val": zip_file_path_train_val,
            "test": zip_file_path_test,
        }

        def send_zip_file(request: werkzeug.Request, plot: str) -> werkzeug.Response:
            return werkzeug.utils.send_file(
                zip_file_paths[plot], request.environ, mimetype="application/zip", as_attachment=True
            )

        httpserver.expect_request("/train_val_data.zip", method="GET").respond_with_handler(
            partial(send_zip_file, plot="train_val")
        )
        httpserver.expect_request("/test_data.zip", method="GET").respond_with_handler(
            partial(send_zip_file, plot="test")
        )

        yield httpserver

        httpserver.clear()

    def test_download_urls(self, monkeypatch, unprocessed_dir: str, preprocessed_dir: str):
        monkeypatch.setattr("pointtorch_dev.datasets.ForInstanceV2DataModule._prepare_dataset", lambda _: None)
        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForInstanceV2DataModule._unprocessed_train_file_paths", lambda _: []
        )
        monkeypatch.setattr("pointtorch_dev.datasets.ForInstanceV2DataModule._unprocessed_val_file_paths", lambda _: [])
        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForInstanceV2DataModule._unprocessed_test_file_paths", lambda _: []
        )
        data_module = ForInstanceV2DataModule(unprocessed_dir, preprocessed_dir)

        for url in data_module._urls.values():  # pylint: disable=protected-access
            with urlopen(url) as conn:
                assert conn is not None

    @pytest.mark.parametrize(
        "point_cloud",
        [{"remap_classes": {0: 1, 4: 2, 5: 3, 6: 2}, "rename_columns": {"classification": "semantic_seg"}}],
        indirect=["point_cloud"],
    )
    def test_download_and_splitting(
        self,
        monkeypatch,
        unprocessed_dir: str,
        preprocessed_dir: str,
        file_server: HTTPServer,
    ):

        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForInstanceV2DataModule._file_sizes",
            lambda _: {
                "train_val_data/plot_1_train.ply": 1,
                "train_val_data/plot_2_val.ply": 2,
                "test_data/plot_3_test.ply": 3,
            },
        )

        data_module = ForInstanceV2DataModule(
            unprocessed_dir,
            preprocessed_dir,
            url_train_val=file_server.url_for("/train_val_data.zip"),
            url_test=file_server.url_for("/test_data.zip"),
        )

        assert len(data_module.file_paths(subset="train")) == 1
        assert len(data_module.file_paths(subset="val")) == 1
        assert len(data_module.file_paths(subset="test")) == 1

    @pytest.mark.parametrize(
        "point_cloud",
        [{"remap_classes": {0: 1, 4: 2, 5: 3, 6: 2}, "rename_columns": {"classification": "semantic_seg"}}],
        indirect=["point_cloud"],
    )
    def test_class_remapping_to_consecutive_range(
        self,
        monkeypatch,
        point_cloud: PointCloud,
        unprocessed_dir: str,
        preprocessed_dir: str,
        file_server: HTTPServer,
    ):
        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForInstanceV2DataModule._file_sizes",
            lambda _: {
                "train_val_data/plot_1_train.ply": 1,
                "train_val_data/plot_2_val.ply": 2,
                "test_data/plot_3_test.ply": 3,
            },
        )

        data_module = ForInstanceV2DataModule(
            unprocessed_dir,
            preprocessed_dir,
            url_train_val=file_server.url_for("/train_val_data.zip"),
            url_test=file_server.url_for("/test_data.zip"),
        )

        train_file = data_module.file_paths()[0]
        point_cloud = read(train_file)

        class_ids = np.unique(point_cloud["classification"].to_numpy())

        np.testing.assert_array_equal(class_ids, np.arange(len(class_ids)))
