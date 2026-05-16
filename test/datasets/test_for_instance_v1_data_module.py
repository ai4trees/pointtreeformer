"""Tests for the pointtorch.datasets.ForInstanceV1DataModule class."""

from pathlib import Path
import shutil
from urllib.request import urlopen

import mock
import numpy as np
import pytest
from pytest_httpserver import HTTPServer


from pointtorch import read, PointCloud
from pointtorch.io import download_file
from pointtorch_dev.datasets import ForInstanceV1DataModule


class TestForInstanceV1DataModule:
    """Tests for the pointtorch.datasets.ForInstanceV1DataModule class."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/datasets/TestForInstanceV1DataModule")
        cache_dir.mkdir(exist_ok=True, parents=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    def test_download_url(self, monkeypatch, unprocessed_dir: str, preprocessed_dir: str):
        monkeypatch.setattr("pointtorch_dev.datasets.ForInstanceV1DataModule._prepare_dataset", lambda _: None)
        data_module = ForInstanceV1DataModule(unprocessed_dir, preprocessed_dir)

        with urlopen(data_module._url) as conn:  # pylint: disable=protected-access
            assert conn is not None

    @pytest.mark.parametrize(
        "for_instance_data_module",
        [{"val_size": 0.5, "buffer_width": 1, "seed": 0}],
        indirect=["for_instance_data_module"],
    )
    def test_file_splitting(
        self, unprocessed_dir: str, point_cloud: PointCloud, for_instance_data_module: ForInstanceV1DataModule
    ):
        del for_instance_data_module
        file_path_1_train = Path(unprocessed_dir, "subset1/file_1_train_50.laz")
        file_path_1_val = Path(unprocessed_dir, "subset1/file_1_val_50.laz")
        point_cloud_1_train = read(file_path_1_train)
        point_cloud_1_val = read(file_path_1_val)

        # check which part of the point cloud became the training set (this is random)
        if point_cloud_1_train.xyz()[0, 1] > 5:
            np.testing.assert_array_equal(point_cloud.xyz()[4:], point_cloud_1_train.xyz())
            np.testing.assert_array_equal(point_cloud.xyz()[:4], point_cloud_1_val.xyz())
        else:
            np.testing.assert_array_equal(point_cloud.xyz()[:4], point_cloud_1_train.xyz())
            np.testing.assert_array_equal(point_cloud.xyz()[4:], point_cloud_1_val.xyz())

    def test_caching(  # pylint: disable=too-many-locals
        self, unprocessed_dir: str, preprocessed_dir: str, file_server: HTTPServer
    ):
        args = [unprocessed_dir, preprocessed_dir]
        kwargs = {
            "instance_segmentation_target_column": "tree_id",
            "val_size": 0.5,
            "url": file_server.url_for("/dataset.zip"),
            "downsampling_voxel_size": 0.5,
            "columns_to_normalize": ["intensity"],
        }

        mocked_file_sizes = {
            "subset1/file_1.laz": 727,
            "subset1/file_2.laz": 727,
            "subset2/file_1.laz": 727,
            "subset2/file_2.laz": 727,
            "subset3/file_3.laz": 727,
        }

        with mock.patch("pointtorch_dev.datasets._point_cloud_data_module.read", wraps=read) as patched_read:
            with mock.patch(
                "pointtorch_dev.datasets._for_instance_v1_data_module.download_file", wraps=download_file
            ) as patched_download_file:
                with mock.patch.object(ForInstanceV1DataModule, "_file_sizes", return_value=mocked_file_sizes):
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

                    # test that files are downloaded again if their size is not correct
                    with open(Path(unprocessed_dir) / "subset1/file_1.laz", encoding="utf-8", mode="w") as f:
                        f.write("test")

                    ForInstanceV1DataModule(*args, **kwargs)  # type: ignore[arg-type]

                    assert patched_download_file.call_count > 0

    @pytest.mark.parametrize(
        "drop_unlabeled_instances, for_instance_data_module",
        [
            (True, {"drop_unlabeled_instances": True, "invalid_instance_id": -1, "unlabeled_instance_id": -2}),
            (False, {"drop_unlabeled_instances": False, "invalid_instance_id": -1, "unlabeled_instance_id": -2}),
        ],
        indirect=["for_instance_data_module"],
    )
    def test_drop_unlabeled_instances(
        self,
        drop_unlabeled_instances: bool,
        for_instance_data_module: ForInstanceV1DataModule,
    ):
        file_paths = for_instance_data_module.file_paths(downsampled=False)

        file_path = None
        for path in file_paths:
            if "subset2/file_1" in str(path):
                file_path = path
                break
        assert file_path is not None

        point_cloud = read(file_path)

        tree_class_ids = [
            for_instance_data_module.class_to_id(class_name)
            for class_name in ["Stem", "Live branches", "Woody branches"]
        ]

        unlabeled_instances_mask = np.logical_and(
            point_cloud["instance_id"] == -2, point_cloud["classification"].isin(tree_class_ids)
        )

        if drop_unlabeled_instances:
            assert unlabeled_instances_mask.sum() == 0
        else:
            assert unlabeled_instances_mask.sum() > 0
