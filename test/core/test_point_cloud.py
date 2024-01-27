""" Tests for the pointtorch.core.PointCloud class. """

import unittest

import numpy as np
import pandas as pd

from pointtorch.core import PointCloud


class TestPointCloud(unittest.TestCase):
    """
    Tests for the pointtorch.core.PointCloud class.
    """

    def setUp(self):
        self.data = pd.DataFrame([[0, 0, 0, 1], [1, 1, 1, 2]], columns=["x", "y", "z", "intensity"])
        self.point_cloud = PointCloud(self.data, "test_point_cloud")

    def test_len(self):
        self.assertEqual(len(self.data), len(self.point_cloud))

    def test_getitem(self):
        np.testing.assert_array_equal(self.data["x"].to_numpy(), self.point_cloud["x"].to_numpy())

    def test_setitem_valid(self):
        point_cloud = PointCloud(self.data, "test_point_cloud")

        new_x = np.full(len(point_cloud), fill_value=2)
        point_cloud["x"] = new_x

        np.testing.assert_array_equal(new_x, point_cloud["x"].to_numpy())

    def test_setitem_unsupported_column(self):
        with self.assertRaises(ValueError):
            self.point_cloud["unsupported_column"] = np.zeros(len(self.point_cloud))

    def test_update_data_valid(self):
        point_cloud = PointCloud(self.data, "test_point_cloud")
        new_data = pd.DataFrame(
            [[0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]],
            columns=["x", "y", "z", "r", "g", "b"],
        )
        point_cloud.update_data(new_data)
        np.testing.assert_array_equal(new_data, point_cloud.to_pandas())

    def test_update_data_invalid_point_cloud(self):
        new_data = pd.DataFrame([[0, 0], [1, 1]], columns=["x", "y"])
        with self.assertRaises(ValueError):
            self.point_cloud.update_data(new_data)

    def test_update_data_unsupported_column(self):
        new_data = pd.DataFrame([[0, 0, 0, 0], [1, 1, 1, 1]], columns=["x", "y", "z", "unsupported_column"])
        with self.assertRaises(ValueError):
            self.point_cloud.update_data(new_data)

    def test_xyz(self):
        np.testing.assert_array_equal(self.data[["x", "y", "z"]].to_numpy(), self.point_cloud.xyz())

    def test_to_numpy(self):
        np.testing.assert_array_equal(self.data.to_numpy(), self.point_cloud.to_numpy())

    def test_to_pandas(self):
        np.testing.assert_array_equal(self.data, self.point_cloud.to_pandas())

    def test_x_max_resolution(self):
        x_max_resolution = 0.1
        point_cloud = PointCloud(self.data, "test_point_cloud", x_max_resolution=x_max_resolution)
        self.assertEqual(x_max_resolution, point_cloud.x_max_resolution)

    def test_y_max_resolution(self):
        y_max_resolution = 0.1
        point_cloud = PointCloud(self.data, "test_point_cloud", y_max_resolution=y_max_resolution)
        self.assertEqual(y_max_resolution, point_cloud.y_max_resolution)

    def test_z_max_resolution(self):
        z_max_resolution = 0.1
        point_cloud = PointCloud(self.data, "test_point_cloud", z_max_resolution=z_max_resolution)
        self.assertEqual(z_max_resolution, point_cloud.z_max_resolution)
