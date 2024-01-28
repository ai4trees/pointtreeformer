""" Tests for the pointtorch.io.CsvReader class. """

import os
from pathlib import Path
import shutil
from typing import List, Optional
import unittest

import numpy
from parameterized import parameterized
import pandas

from pointtorch.core import PointCloud
from pointtorch.io import CsvReader, CsvWriter


class TestCsvReader(unittest.TestCase):
    """Tests for the pointtorch.io.CsvReader class."""

    def setUp(self) -> None:
        self.csv_reader = CsvReader()
        self.csv_writer = CsvWriter()
        self.cache_dir = "./tmp/test/io/TestCsvReader"
        os.makedirs(self.cache_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)

    @parameterized.expand(
        [
            ("csv", None),
            ("csv", ["classification"]),
            ("csv", ["x", "y", "z", "classification"]),
            ("txt", None),
            ("txt", ["classification"]),
            ("txt", ["x", "y", "z", "classification"]),
        ]
    )
    def test_read(self, file_format: str, columns: Optional[List[str]] = None):
        point_cloud = pandas.DataFrame(
            [[0, 0, 0, 1, 122], [1, 1, 1, 0, 23]], columns=["x", "y", "z", "classification", "instance"]
        )
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")
        point_cloud.to_csv(file_path, index=False, sep="," if file_format == "csv" else " ")

        read_point_cloud = self.csv_reader.read(file_path, columns=columns)

        if columns is not None:
            # Test that the x, y, and z columns are always read.
            for idx, coord in enumerate(["x", "y", "z"]):
                if coord not in columns:
                    columns.insert(idx, coord)
            point_cloud = point_cloud[columns]

        numpy.testing.assert_array_equal(point_cloud.to_numpy(), read_point_cloud.to_numpy())

    def test_read_unsupported_format(self):
        file_path = Path(self.cache_dir) / "test_file.invalid"
        file_path.touch()

        with self.assertRaises(ValueError):
            self.csv_reader.read(str(file_path))

    @parameterized.expand(
        [
            ("csv",),
            ("txt",),
        ]
    )
    def test_read_max_resolutions(self, file_format: str):
        point_cloud_df = pandas.DataFrame([[0.1, 0.0, 0.0], [1.0, 1.06, 1.0]], columns=["x", "y", "z"])

        expected_x_max_resolution = 0.01
        expected_y_max_resolution = 0.01
        expected_z_max_resolution = 0.01

        point_cloud = PointCloud(
            point_cloud_df,
            "test_point_cloud",
            x_max_resolution=expected_x_max_resolution,
            y_max_resolution=expected_y_max_resolution,
            z_max_resolution=expected_z_max_resolution,
        )
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")
        self.csv_writer.write(point_cloud, file_path)

        read_point_cloud = self.csv_reader.read(file_path)

        self.assertEqual(expected_x_max_resolution, read_point_cloud.x_max_resolution)
        self.assertEqual(expected_y_max_resolution, read_point_cloud.y_max_resolution)
        self.assertEqual(expected_z_max_resolution, read_point_cloud.z_max_resolution)
