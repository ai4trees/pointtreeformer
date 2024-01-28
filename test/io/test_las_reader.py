""" Tests for the pointtorch.io.LasReader class. """

import os
from pathlib import Path
import shutil
from typing import List, Optional
import unittest

import numpy
from parameterized import parameterized
import pandas

from pointtorch.core import PointCloud
from pointtorch.io import LasReader, LasWriter


class TestLasReader(unittest.TestCase):
    """Tests for the pointtorch.io.LasReader class."""

    def setUp(self) -> None:
        self.las_reader = LasReader()
        self.las_writer = LasWriter()
        self.cache_dir = "./tmp/test/io/TestLasReader"
        os.makedirs(self.cache_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)

    @parameterized.expand(
        [
            ("las", None),
            ("las", ["classification"]),
            ("las", ["x", "y", "z", "classification"]),
            ("laz", None),
            ("laz", ["classification"]),
            ("laz", ["x", "y", "z", "classification"]),
        ]
    )
    def test_read(self, file_format: str, columns: Optional[List[str]] = None):
        point_cloud_df = pandas.DataFrame(
            [[0, 0, 0, 1, 122], [1, 1, 1, 0, 23]], columns=["x", "y", "z", "classification", "instance"]
        )
        point_cloud = PointCloud(point_cloud_df, "test_point_cloud")
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")
        self.las_writer.write(point_cloud, file_path)

        if columns is not None:
            # Test that the x, y, and z columns are always read.
            for idx, coord in enumerate(["x", "y", "z"]):
                if coord not in columns:
                    columns.insert(idx, coord)
            point_cloud_df = point_cloud_df[columns]

        read_point_cloud = self.las_reader.read(file_path, columns=columns)

        numpy.testing.assert_array_equal(point_cloud_df.to_numpy(), read_point_cloud.to_numpy())

    def test_read_unsupported_format(self):
        file_path = Path(self.cache_dir) / "test_file.invalid"
        file_path.touch()

        with self.assertRaises(ValueError):
            self.las_reader.read(str(file_path))

    @parameterized.expand(
        [
            ("las",),
            ("laz",),
        ]
    )
    def test_read_max_resolutions(self, file_format: str):
        point_cloud_df = pandas.DataFrame([[0.1, 0.0, 0.0], [1.0, 1.06, 1.0]], columns=["x", "y", "z"])

        expected_x_max_resolution = 0.1
        expected_y_max_resolution = 0.01
        expected_z_max_resolution = 1

        point_cloud = PointCloud(
            point_cloud_df,
            "test_point_cloud",
            x_max_resolution=expected_x_max_resolution,
            y_max_resolution=expected_y_max_resolution,
            z_max_resolution=expected_z_max_resolution,
        )
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")
        self.las_writer.write(point_cloud, file_path)

        read_point_cloud = self.las_reader.read(file_path)

        self.assertEqual(expected_x_max_resolution, read_point_cloud.x_max_resolution)
        self.assertEqual(expected_y_max_resolution, read_point_cloud.y_max_resolution)
        self.assertEqual(expected_z_max_resolution, read_point_cloud.z_max_resolution)
