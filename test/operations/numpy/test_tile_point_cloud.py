"""Tests for the :code:`pointtorch.operations.numpy.tile_point_cloud` method."""

import numpy as np
import numpy.typing as npt
import pytest

from pointtorch_dev.operations.numpy import tile_point_cloud


class TestTilePointCloud:
    """
    Tests for the :code:`pointtorch.operations.numpy.tile_point_cloud` method.
    """

    @pytest.fixture
    def point_cloud(self) -> npt.NDArray:
        return np.array(
            [
                [0.5, 0.5, 0.5],
                [1.1, 1.1, 1.1],
                [2.2, 2.2, 2.2],  # Tile (0, 0, 0)
                [3.3, 3.3, 3.3],
                [4.4, 4.4, 4.4],  # Tile (1, 1, 1)
                [9.9, 9.9, 9.9],  # Tile (4, 4, 4)
            ]
        )

    def test_2d_tiling_no_buffer(self, point_cloud: npt.NDArray):
        tile_indices, point_indices_per_tile, tile_centers = tile_point_cloud(
            point_cloud, tile_width=2.0, buffer_width=0.0, dim=2
        )

        expected_tile_indices = np.array([[0, 0], [1, 1], [4, 4]])
        np.testing.assert_array_equal(expected_tile_indices, tile_indices)

        expected_point_indices_per_tile = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for idx, point_indices in enumerate(point_indices_per_tile):
            np.testing.assert_array_equal(expected_point_indices_per_tile[idx], point_indices)

        expected_tile_centers = np.array([[1.5, 1.5], [3.5, 3.5], [9.5, 9.5]])
        np.testing.assert_array_equal(expected_tile_centers, tile_centers)

    def test_2d_tiling_with_buffer(self, point_cloud: npt.NDArray):
        tile_indices, point_indices_per_tile, tile_centers = tile_point_cloud(
            point_cloud, tile_width=2.0, buffer_width=1.0, dim=2
        )

        expected_tile_indices = np.array([[0, 0], [1, 1], [4, 4]])
        np.testing.assert_array_equal(expected_tile_indices, tile_indices)

        expected_point_indices_per_tile = [np.array([0, 1, 2, 3]), np.array([2, 3, 4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for idx, point_indices in enumerate(point_indices_per_tile):
            np.testing.assert_array_equal(expected_point_indices_per_tile[idx], point_indices)

        expected_tile_centers = np.array([[1.5, 1.5], [3.5, 3.5], [9.5, 9.5]])
        np.testing.assert_array_equal(expected_tile_centers, tile_centers)

    def test_3d_tiling(self, point_cloud: npt.NDArray):
        tile_indices, point_indices_per_tile, tile_centers = tile_point_cloud(
            point_cloud, tile_width=2.0, buffer_width=0.0, dim=3
        )

        expected_tile_indices = np.array([[0, 0, 0], [1, 1, 1], [4, 4, 4]])
        np.testing.assert_array_equal(expected_tile_indices, tile_indices)

        expected_point_indices_per_tile = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for idx, point_indices in enumerate(point_indices_per_tile):
            np.testing.assert_array_equal(expected_point_indices_per_tile[idx], point_indices)

        expected_tile_centers = np.array([[1.5, 1.5, 1.5], [3.5, 3.5, 3.5], [9.5, 9.5, 9.5]])
        np.testing.assert_array_equal(expected_tile_centers, tile_centers)

    def test_custom_origin(self, point_cloud: npt.NDArray):
        custom_origin = np.array([0.0, 0.0])
        tile_indices, point_indices_per_tile, tile_centers = tile_point_cloud(
            point_cloud, tile_width=2.0, buffer_width=0.0, dim=2, point_origin=custom_origin
        )

        expected_tile_indices = np.array([[0, 0], [1, 1], [2, 2], [4, 4]])
        np.testing.assert_array_equal(expected_tile_indices, tile_indices)

        expected_point_indices_per_tile = [np.array([0, 1]), np.array([2, 3]), np.array([4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for idx, point_indices in enumerate(point_indices_per_tile):
            np.testing.assert_array_equal(expected_point_indices_per_tile[idx], point_indices)

        expected_tile_centers = np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [9.0, 9.0]])
        np.testing.assert_array_equal(expected_tile_centers, tile_centers)

    def test_invalid_shapes(self, point_cloud: npt.NDArray):
        points = np.array([0.5, 0.5])
        with pytest.raises(ValueError):
            tile_point_cloud(points, tile_width=2.0, dim=2)

        custom_origin = np.array([[0.0, 0.0], [1.0, 1.0]])
        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=2.0, dim=2, point_origin=custom_origin)

    def test_invalid_dimensions(self, point_cloud: npt.NDArray):
        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=2.0, dim=4)

        points = np.array([[0.5, 0.5], [1.5, 1.5]])
        with pytest.raises(ValueError):
            tile_point_cloud(points, tile_width=2.0, dim=3)

        custom_origin = np.array([0.0, 0.0])
        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=2.0, dim=3, point_origin=custom_origin)

    def test_invalid_widths(self, point_cloud: npt.NDArray):
        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=0.0)

        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=2.0, buffer_width=-1.0)
