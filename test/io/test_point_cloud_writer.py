""" Tests for the pointtorch.io.PointCloudWriter class. """

import os
import shutil

import pytest

from pointtorch.core import PointCloud
from pointtorch.io import PointCloudWriter, PointCloudReader


class TestPointCloudWriter:
    """Tests for the pointtorch.io.PointCloudWriter class."""

    @pytest.fixture
    def point_cloud_reader(self):
        return PointCloudReader()

    @pytest.fixture
    def point_cloud_writer(self):
        return PointCloudWriter()

    @pytest.fixture
    def cache_dir(self):
        cache_dir = "./tmp/test/io/TestPointCloudWriter"
        os.makedirs(cache_dir, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("file_format", ["csv", "txt", "las", "laz"])
    def test_writer(
        self,
        point_cloud_reader: PointCloudReader,
        point_cloud_writer: PointCloudWriter,
        cache_dir: str,
        file_format: str,
    ):
        point_cloud = PointCloud(
            [[0, 0, 0, 1, 122], [1, 1, 1, 0, 23]], columns=["x", "y", "z", "classification", "instance"]
        )
        file_path = os.path.join(cache_dir, f"test_point_cloud.{file_format}")

        point_cloud_writer.write(point_cloud, file_path)

        read_point_cloud = point_cloud_reader.read(file_path)

        assert (point_cloud.to_numpy() == read_point_cloud.to_numpy()).all()

    def test_write_unsupported_format(self, point_cloud_writer: PointCloudWriter, cache_dir: str):
        point_cloud = PointCloud([[0, 0, 0]], columns=["x", "y", "z"])
        file_path = os.path.join(cache_dir, "test_file.invalid")

        with pytest.raises(ValueError):
            point_cloud_writer.write(point_cloud, file_path)

    @pytest.mark.parametrize("file_format", ["csv", "txt", "las", "laz"])
    def test_write_max_resolutions(
        self,
        point_cloud_reader: PointCloudReader,
        point_cloud_writer: PointCloudWriter,
        cache_dir: str,
        file_format: str,
    ):
        expected_x_max_resolution = 0.1
        expected_y_max_resolution = 0.01
        expected_z_max_resolution = 1

        point_cloud = PointCloud(
            [[0.1, 0, 0], [1, 1.06, 1]],
            columns=["x", "y", "z"],
            x_max_resolution=expected_x_max_resolution,
            y_max_resolution=expected_y_max_resolution,
            z_max_resolution=expected_z_max_resolution,
        )

        file_path = os.path.join(cache_dir, f"test_file.{file_format}")

        point_cloud_writer.write(point_cloud, file_path)

        read_point_cloud = point_cloud_reader.read(file_path)

        assert (point_cloud.to_numpy() == read_point_cloud.to_numpy()).all()
