"""Tests for pointtorch_dev.datasets.BenchmarkingDataModule"""

from functools import partial
from pathlib import Path
from urllib.request import urlopen
import shutil
from typing import Optional

from pointtorch import PointCloud
from pointtorch import read
import pytest
from pytest_httpserver import HTTPServer
import werkzeug

from pointtorch_dev.datasets import BenchmarkingDataModule


class TestBenchmarkingDataModule:
    """Tests for pointtorch_dev.datasets.BenchmarkingDataModule"""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestBenchmarkingDataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture
    def zip_file_path_litchfield(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        train_file_path = zip_dir / "litchfield_train.ply"
        point_cloud.to(train_file_path)

        val_file_path = zip_dir / "litchfield_val.ply"
        point_cloud.to(val_file_path)

        test_file_path = zip_dir / "litchfield_test.ply"
        point_cloud.to(test_file_path)

        zip_file_path = zip_dir / "Litchfield.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def zip_file_path_ofental(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        train_file_path = zip_dir / "ofental_train.ply"
        point_cloud.to(train_file_path)

        val_file_path = zip_dir / "ofental_val.ply"
        point_cloud.to(val_file_path)

        test_file_path = zip_dir / "ofental_test.ply"
        point_cloud.to(test_file_path)

        zip_file_path = zip_dir / "Ofental.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def zip_file_path_robsoncreek(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        train_file_path = zip_dir / "robsoncreek_train.ply"
        point_cloud.to(train_file_path)

        val_file_path = zip_dir / "robsoncreek_val.ply"
        point_cloud.to(val_file_path)

        test_file_path = zip_dir / "robsoncreek_test.ply"
        point_cloud.to(test_file_path)

        zip_file_path = zip_dir / "RobsonCreek.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def zip_file_path_wytham(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        train_file_path = zip_dir / "wytham_train.ply"
        point_cloud.to(train_file_path)

        val_file_path = zip_dir / "wytham_val.ply"
        point_cloud.to(val_file_path)

        test_file_path = zip_dir / "wytham_test.ply"
        point_cloud.to(test_file_path)

        zip_file_path = zip_dir / "Wytham.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    @pytest.fixture
    def file_server(
        self,
        zip_file_path_litchfield: Path,
        zip_file_path_ofental: Path,
        zip_file_path_robsoncreek: Path,
        zip_file_path_wytham: Path,
        httpserver: HTTPServer,
    ):
        zip_file_paths = {
            "litchfield": zip_file_path_litchfield,
            "ofental": zip_file_path_ofental,
            "robsoncreek": zip_file_path_robsoncreek,
            "wytham": zip_file_path_wytham,
        }

        def send_zip_file(request: werkzeug.Request, subset: str) -> werkzeug.Response:
            return werkzeug.utils.send_file(
                zip_file_paths[subset], request.environ, mimetype="application/zip", as_attachment=True
            )

        httpserver.expect_request("/litchfield.zip", method="GET").respond_with_handler(
            partial(send_zip_file, subset="litchfield")
        )
        httpserver.expect_request("/ofental.zip", method="GET").respond_with_handler(
            partial(send_zip_file, subset="ofental")
        )
        httpserver.expect_request("/robsoncreek.zip", method="GET").respond_with_handler(
            partial(send_zip_file, subset="robsoncreek")
        )
        httpserver.expect_request("/wytham.zip", method="GET").respond_with_handler(
            partial(send_zip_file, subset="wytham")
        )

        yield httpserver

        httpserver.clear()

    def test_download_url(self, monkeypatch, unprocessed_dir: str, preprocessed_dir: str):
        monkeypatch.setattr("pointtorch_dev.datasets.BenchmarkingDataModule._prepare_dataset", lambda _: None)
        monkeypatch.setattr(
            "pointtorch_dev.datasets.BenchmarkingDataModule._unprocessed_train_file_paths", lambda _: []
        )
        monkeypatch.setattr("pointtorch_dev.datasets.BenchmarkingDataModule._unprocessed_val_file_paths", lambda _: [])
        monkeypatch.setattr("pointtorch_dev.datasets.BenchmarkingDataModule._unprocessed_test_file_paths", lambda _: [])
        data_module = BenchmarkingDataModule(unprocessed_dir, preprocessed_dir)

        for url in data_module._urls.values():  # pylint: disable=protected-access
            with urlopen(url) as conn:
                assert conn is not None

    @pytest.mark.parametrize(
        "point_cloud",
        [{"remap_classes": {4: 0, 5: 1, 6: 1}, "rename_columns": {"classification": "semantic", "treeID": "instance"}}],
        indirect=["point_cloud"],
    )
    @pytest.mark.parametrize("subset", [None, "litchfield", "ofental", "robsoncreek", "wytham"])
    def test_download(
        self, subset: Optional[str], unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer
    ):
        data_module = BenchmarkingDataModule(
            unprocessed_dir,
            preprocessed_dir,
            litchfield_url=file_server.url_for("/litchfield.zip"),
            ofental_url=file_server.url_for("/ofental.zip"),
            robsoncreek_url=file_server.url_for("/robsoncreek.zip"),
            wytham_url=file_server.url_for("/wytham.zip"),
            subset=subset,
        )

        expected_files = 1 if subset is not None else 4
        assert len(data_module.file_paths(subset="train")) == expected_files
        assert len(data_module.file_paths(subset="val")) == expected_files
        assert len(data_module.file_paths(subset="test")) == expected_files

    def test_invalid_subset(
        self,
        unprocessed_dir: str,
        preprocessed_dir: str,
    ):
        with pytest.raises(ValueError):
            BenchmarkingDataModule(unprocessed_dir, preprocessed_dir, subset="invalid_subset")

    @pytest.mark.parametrize(
        "point_cloud",
        [{"remap_classes": {4: 1, 5: 1, 6: 1}, "rename_columns": {"classification": "semantic", "treeID": "instance"}}],
        indirect=["point_cloud"],
    )
    def test_non_tree_point_filtering(
        self,
        unprocessed_dir: str,
        preprocessed_dir: str,
        file_server: HTTPServer,
    ):

        data_module = BenchmarkingDataModule(
            unprocessed_dir,
            preprocessed_dir,
            litchfield_url=file_server.url_for("/litchfield.zip"),
            ofental_url=file_server.url_for("/ofental.zip"),
            robsoncreek_url=file_server.url_for("/robsoncreek.zip"),
            wytham_url=file_server.url_for("/wytham.zip"),
            subset="litchfield",
            filter_non_tree_points=True,
            terrain_model_classification_threshold=0.1,
            terrain_model_grid_resolution=100,
            terrain_model_k=100,
            terrain_model_power=1.0,
        )

        point_cloud = read(data_module.file_paths(subset="train", downsampled=False)[0])

        terrain_class_id = 0
        tree_class_id = 1

        assert point_cloud["classification"].to_list()[0] == terrain_class_id
        assert point_cloud["classification"].to_list()[5] == data_module.unlabeled_class_id()
        assert point_cloud["instance_id"].to_list()[5] == data_module.unlabeled_instance_id()
        assert (point_cloud["classification"].to_numpy()[[2, 3, 4, 6, 7, 8]] == tree_class_id).all()
