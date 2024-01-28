""" Tests for the pointtorch.io.CsvWriter class. """

import os
import shutil
from typing import List, Optional
import unittest

import numpy
from parameterized import parameterized
import pandas

from pointtorch.core import PointCloud
from pointtorch.io import CsvWriter


class TestCsvWriter(unittest.TestCase):
    """Tests for the pointtorch.io.CsvWriter class."""

    def setUp(self) -> None:
        self.csv_writer = CsvWriter()
        self.cache_dir = "./tmp/test/io/TestCsvWriter"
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
    def test_writer(self, file_format: str, columns: Optional[List[str]] = None):
        point_cloud_df = pandas.DataFrame(
            [[0, 0, 0, 1, 122], [1, 1, 1, 0, 23]], columns=["x", "y", "z", "classification", "instance"]
        )
        point_cloud = PointCloud(point_cloud_df, "test_point_cloud")
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")

        self.csv_writer.write(point_cloud, file_path, columns=columns)

        if columns is not None:
            # Test that the x, y, and z columns are always written.
            for idx, coord in enumerate(["x", "y", "z"]):
                if coord not in columns:
                    columns.insert(idx, coord)

            point_cloud_df = point_cloud_df[columns]

        read_point_cloud = pandas.read_csv(file_path, sep="," if file_format == "csv" else " ")

        numpy.testing.assert_array_equal(point_cloud_df.to_numpy(), read_point_cloud.to_numpy())

    def test_write_unsupported_format(self):
        point_cloud_df = pandas.DataFrame([[0, 0, 0]], columns=["x", "y", "z"])
        point_cloud = PointCloud(point_cloud_df, "test_point_cloud")
        file_path = os.path.join(self.cache_dir, "test_point_cloud.invalid")

        with self.assertRaises(ValueError):
            self.csv_writer.write(point_cloud, file_path)

    @parameterized.expand(
        [
            (
                "csv",
                ["classification"],
            ),
            (
                "txt",
                ["classification", "intensity"],
            ),
        ]
    )
    def test_write_missing_column(self, file_format: str, columns: Optional[List[str]]):
        point_cloud_df = pandas.DataFrame([[0, 0, 0]], columns=["x", "y", "z"])
        point_cloud = PointCloud(point_cloud_df, "test_point_cloud")
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")

        with self.assertRaises(ValueError):
            self.csv_writer.write(point_cloud, file_path, columns=columns)

    @parameterized.expand(
        [
            ("csv",),
            ("txt",),
        ]
    )
    def test_write_max_resolutions(self, file_format: str):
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
        self.csv_writer.write(point_cloud, file_path)

        read_point_cloud = pandas.read_csv(file_path, sep="," if file_format == "csv" else " ")

        numpy.testing.assert_array_equal(point_cloud_df.to_numpy(), read_point_cloud.to_numpy())

    @parameterized.expand(
        [
            ("csv",),
            ("txt",),
        ]
    )
    def test_write_max_resolutions_none(self, file_format: str):
        point_cloud_df = pandas.DataFrame([[0.1, 0.0, 0.0], [1.0, 1.06, 1.0]], columns=["x", "y", "z"])
        point_cloud = PointCloud(point_cloud_df, "test_point_cloud")
        file_path = os.path.join(self.cache_dir, f"test_point_cloud.{file_format}")

        self.csv_writer.write(point_cloud, file_path)

        read_point_cloud = pandas.read_csv(file_path, sep="," if file_format == "csv" else " ")

        numpy.testing.assert_array_equal(point_cloud_df.to_numpy(), read_point_cloud.to_numpy())
