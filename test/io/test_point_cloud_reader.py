""" Tests for the pointtorch.io.PointCloudReader class. """

import os
from pathlib import Path
import shutil
import unittest

import numpy
from parameterized import parameterized
import pandas

from pointtorch.core import PointCloud
from pointtorch.io import PointCloudReader, PointCloudWriter


class TestPointCloudReader(unittest.TestCase):
    """Tests for the pointtorch.io.PointCloudReader class."""

    def setUp(self) -> None:
        self.point_cloud_reader = PointCloudReader()
        self.point_cloud_writer = PointCloudWriter()
        self.cache_dir = "./tmp/test/io/TestPointCloudReader"
        os.makedirs(self.cache_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)

    @parameterized.expand([("csv",), ("txt",), ("las",), ("laz",)])
    def test_read(self, file_format: str):
        point_cloud_df = pandas.DataFrame(
            [[0, 0, 0, 1, 122], [1, 1, 1, 0, 23]], columns=["x", "y", "z", "classification", "instance"]
        )
        point_cloud = PointCloud(point_cloud_df, "test_point_cloud")
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")
        self.point_cloud_writer.write(point_cloud, file_path)

        read_point_cloud = self.point_cloud_reader.read(file_path)

        numpy.testing.assert_array_equal(point_cloud_df.to_numpy(), read_point_cloud.to_numpy())

    def test_read_unsupported_format(self):
        file_path = Path(self.cache_dir) / "test_file.invalid"
        file_path.touch()

        with self.assertRaises(ValueError):
            self.point_cloud_reader.read(str(file_path))

    @parameterized.expand(
        [
            ("csv",),
            ("txt",),
            ("las",),
            ("laz",),
        ]
    )
    def test_read_max_resolutions(self, file_format: str):
        point_cloud_df = pandas.DataFrame([[0.1, 0.0, 0.0], [1.0, 1.06, 1.0]], columns=["x", "y", "z"])

        expected_x_max_resolution = 0.1 if file_format in ["las", "laz"] else 0.01
        expected_y_max_resolution = 0.01
        expected_z_max_resolution = 1 if file_format in ["las", "laz"] else 0.01

        point_cloud = PointCloud(
            point_cloud_df,
            "test_point_cloud",
            x_max_resolution=expected_x_max_resolution,
            y_max_resolution=expected_y_max_resolution,
            z_max_resolution=expected_z_max_resolution,
        )
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")
        self.point_cloud_writer.write(point_cloud, file_path)

        read_point_cloud = self.point_cloud_reader.read(file_path)

        self.assertEqual(expected_x_max_resolution, read_point_cloud.x_max_resolution)
        self.assertEqual(expected_y_max_resolution, read_point_cloud.y_max_resolution)
        self.assertEqual(expected_z_max_resolution, read_point_cloud.z_max_resolution)
