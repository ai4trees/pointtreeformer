"""Tests for pointtorch_dev.datasets.ForestSemanticDataModule."""

from functools import partial
from pathlib import Path
from urllib.request import urlopen
import shutil
from typing import Union, Dict, List

from pointtorch import PointCloud
import pytest
from pytest_httpserver import HTTPServer
import werkzeug

from pointtorch_dev.datasets import ForestSemanticDataModule


class TestForestSemanticDataModule:
    """Tests for pointtorch_dev.datasets.ForestSemanticDataModule."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestForestSemanticDataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def zip_file_path_plot_1(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        file_path = zip_dir / "Plot_1.las"
        point_cloud.to(file_path)

        zip_file_path = cache_dir / "ForestSemantic_Plot_1.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def zip_file_path_plot_3(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        file_path = zip_dir / "Plot_3.las"
        point_cloud.to(file_path)

        zip_file_path = cache_dir / "ForestSemantic_Plot_3.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def zip_file_path_plot_5(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        file_path = zip_dir / "Plot_5.las"
        point_cloud.to(file_path)

        zip_file_path = cache_dir / "ForestSemantic_Plot_5.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def file_server(
        self,
        zip_file_path_plot_1: Path,
        zip_file_path_plot_3: Path,
        zip_file_path_plot_5: Path,
        httpserver: HTTPServer,
    ):
        zip_file_paths = {
            "Plot_1": zip_file_path_plot_1,
            "Plot_3": zip_file_path_plot_3,
            "Plot_5": zip_file_path_plot_5,
        }

        def send_zip_file(request: werkzeug.Request, plot: str) -> werkzeug.Response:
            return werkzeug.utils.send_file(
                zip_file_paths[plot], request.environ, mimetype="application/zip", as_attachment=True
            )

        httpserver.expect_request("/Plot_1.zip", method="GET").respond_with_handler(
            partial(send_zip_file, plot="Plot_1")
        )
        httpserver.expect_request("/Plot_3.zip", method="GET").respond_with_handler(
            partial(send_zip_file, plot="Plot_3")
        )
        httpserver.expect_request("/Plot_5.zip", method="GET").respond_with_handler(
            partial(send_zip_file, plot="Plot_5")
        )

        yield httpserver

        httpserver.clear()

    def test_download_url(self, monkeypatch, unprocessed_dir: str, preprocessed_dir: str):
        monkeypatch.setattr("pointtorch_dev.datasets.ForestSemanticDataModule._prepare_dataset", lambda _: None)
        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForestSemanticDataModule._unprocessed_train_file_paths", lambda _: []
        )
        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForestSemanticDataModule._unprocessed_val_file_paths", lambda _: []
        )
        monkeypatch.setattr(
            "pointtorch_dev.datasets.ForestSemanticDataModule._unprocessed_test_file_paths", lambda _: []
        )

        data_module = ForestSemanticDataModule(unprocessed_dir, preprocessed_dir)

        for url in data_module._urls.values():  # pylint: disable=protected-access
            with urlopen(url) as conn:
                assert conn is not None

    @pytest.mark.parametrize("split", [None, {"train": ["Plot_1"], "val": ["Plot_3"], "test": ["Plot_5"]}])
    @pytest.mark.parametrize(
        "point_cloud",
        [{"remap_classes": {0: 2, 1: 3, 5: 2, 6: 3}, "rename_columns": {"treeID": "point_source_id"}}],
        indirect=["point_cloud"],
    )
    def test_download_and_splitting(
        self,
        split: str,
        unprocessed_dir: Path,
        preprocessed_dir: Path,
        file_server: HTTPServer,
    ):
        data_module = ForestSemanticDataModule(
            unprocessed_dir,
            preprocessed_dir,
            split=split,
            url_plot_1=file_server.url_for("/Plot_1.zip"),
            url_plot_3=file_server.url_for("/Plot_3.zip"),
            url_plot_5=file_server.url_for("/Plot_5.zip"),
        )

        if split is None:
            assert len(data_module.file_paths(subset="train")) == 0
            assert len(data_module.file_paths(subset="val")) == 0
            assert len(data_module.file_paths(subset="test")) == 3
        else:
            assert len(data_module.file_paths(subset="train")) == 1
            assert len(data_module.file_paths(subset="val")) == 1
            assert len(data_module.file_paths(subset="test")) == 1

    @pytest.mark.parametrize(
        "split",
        [
            {"invalid_key": ["Plot_1"], "val": ["Plot_3"], "test": ["Plot_5"]},
            {"train": ["invalid_file"], "val": ["Plot_3"], "test": ["Plot_5"]},
        ],
    )
    def test_invalid_split(self, split: Union[str, Dict[str, List[str]]], unprocessed_dir, preprocessed_dir):
        with pytest.raises(ValueError):
            ForestSemanticDataModule(unprocessed_dir, preprocessed_dir, split=split)
