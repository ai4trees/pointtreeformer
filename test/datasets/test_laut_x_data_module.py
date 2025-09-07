"""Tests for pointtorch_dev.datasets.LautXDataModule."""

from pathlib import Path
from urllib.request import urlopen
import shutil
from typing import Union, Dict, List

from pointtorch import PointCloud
import pytest
from pytest_httpserver import HTTPServer

from pointtorch_dev.datasets import LautXDataModule


class TestLautXDataModule:
    """Tests for pointtorch_dev.datasets.LautXDataModule."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestLautXDataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.fixture(name="zip_file_path")
    def zip_file_path(self, cache_dir: Path, point_cloud: PointCloud):
        zip_dir = cache_dir / "zip-contents"
        zip_dir.mkdir(exist_ok=True, parents=True)

        for file_id in [1, 2, 4, 10, 12, 14]:
            file_path = zip_dir / "PLS_manual_segmentation_complete_point_clouds" / f"p{file_id}.laz"
            file_path.parent.mkdir(exist_ok=True, parents=True)
            point_cloud.to(file_path)

        zip_file_path = zip_dir / "LAUTx.zip"
        shutil.make_archive(str(zip_file_path).rstrip(".zip"), "zip", zip_dir)
        yield zip_file_path

    def test_download_url(self, monkeypatch, unprocessed_dir: str, preprocessed_dir: str):
        monkeypatch.setattr("pointtorch_dev.datasets.LautXDataModule._prepare_dataset", lambda _: None)
        monkeypatch.setattr("pointtorch_dev.datasets.LautXDataModule._unprocessed_train_file_paths", lambda _: [])
        monkeypatch.setattr("pointtorch_dev.datasets.LautXDataModule._unprocessed_val_file_paths", lambda _: [])
        monkeypatch.setattr("pointtorch_dev.datasets.LautXDataModule._unprocessed_test_file_paths", lambda _: [])

        data_module = LautXDataModule(unprocessed_dir, preprocessed_dir)

        with urlopen(data_module._url) as conn:  # pylint: disable=protected-access
            assert conn is not None

    @pytest.mark.parametrize(
        "split", ["all_test", "train_val_test", {"train": ["p1", "p2", "p4"], "val": ["p10"], "test": ["p12", "p14"]}]
    )
    @pytest.mark.parametrize(
        "point_cloud",
        [{"remap_classes": {0: 2, 1: 3, 5: 2, 6: 3}, "rename_columns": {"treeID": "treeIDv2"}}],
        indirect=["point_cloud"],
    )
    def test_download_and_splitting(
        self,
        split: str,
        unprocessed_dir: Path,
        preprocessed_dir: Path,
        file_server: HTTPServer,
    ):
        data_module = LautXDataModule(
            unprocessed_dir, preprocessed_dir, split=split, url=file_server.url_for("/dataset.zip")
        )

        if split == "all_test":
            assert len(data_module.file_paths(subset="train")) == 0
            assert len(data_module.file_paths(subset="val")) == 0
            assert len(data_module.file_paths(subset="test")) == 6
        elif split == "train_val_test":
            assert len(data_module.file_paths(subset="train")) == 2
            assert len(data_module.file_paths(subset="val")) == 2
            assert len(data_module.file_paths(subset="test")) == 2
        else:
            assert len(data_module.file_paths(subset="train")) == 3
            assert len(data_module.file_paths(subset="val")) == 1
            assert len(data_module.file_paths(subset="test")) == 2

    @pytest.mark.parametrize(
        "split",
        [
            "invalid_literal",
            {"invalid_key": ["p1", "p2", "p4"], "val": ["p10"], "test": ["p12", "p14"]},
            {"train": ["p1", "p2", "invalid_file"], "val": ["p10"], "test": ["p12", "p14"]},
        ],
    )
    def test_invalid_split(self, split: Union[str, Dict[str, List[str]]], unprocessed_dir, preprocessed_dir):
        with pytest.raises(ValueError):
            LautXDataModule(unprocessed_dir, preprocessed_dir, split=split)
