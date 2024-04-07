""" Tests for the pointtorch.core.read method. """

import os
import shutil

import pandas
import pytest

from pointtorch.core import read
from pointtorch.io import PointCloudIoData, PointCloudWriter


class TestRead:
    """Tests for the pointtorch.core.read method."""

    @pytest.fixture
    def point_cloud_writer(self):
        return PointCloudWriter()

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/io/TestRead"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("file_format", ["csv", "txt", "las", "laz"])
    def test_read(
        self,
        point_cloud_writer: PointCloudWriter,
        cache_dir: str,
        file_format: str,
    ):
        point_cloud_df = pandas.DataFrame(
            [[0, 0, 0, 1, 122], [1, 1, 1, 0, 23]], columns=["x", "y", "z", "classification", "instance"]
        )
        point_cloud_data = PointCloudIoData(point_cloud_df)
        file_path = os.path.join(cache_dir, f"test_point_cloud.{file_format}")
        point_cloud_writer.write(point_cloud_data, file_path)

        read_point_cloud = read(file_path)

        assert (point_cloud_df.to_numpy() == read_point_cloud.to_numpy()).all()
