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

    @pytest.mark.parametrize("use_buffer", [True, False])
    @pytest.mark.parametrize("drop_redundant_tiles", (True, False))
    def test_2d_tiling(self, use_buffer: bool, drop_redundant_tiles: bool, point_cloud: npt.NDArray):
        result = tile_point_cloud(
            point_cloud,
            tile_width=2.0,
            buffer_width=1.0 if use_buffer else 0.0,
            dim=2,
            drop_redundant_tiles=drop_redundant_tiles,
        )

        tile_indices, tile_centers, point_indices_per_tile = result

        expected_tile_indices = np.array([[0, 0], [1, 1], [4, 4]])

        sorting_indices = np.lexsort((tile_indices[:, 0], tile_indices[:, 1]))

        np.testing.assert_array_equal(tile_indices[sorting_indices], expected_tile_indices)

        expected_tile_centers = np.array([[1.5, 1.5], [3.5, 3.5], [9.5, 9.5]])
        np.testing.assert_array_equal(tile_centers[sorting_indices], expected_tile_centers)

        if use_buffer:
            expected_point_indices_per_tile = [np.array([0, 1, 2, 3]), np.array([2, 3, 4]), np.array([5])]
        else:
            expected_point_indices_per_tile = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for sorting_idx, expected_point_indices in zip(sorting_indices, expected_point_indices_per_tile):
            np.testing.assert_array_equal(point_indices_per_tile[sorting_idx], expected_point_indices)

    @pytest.mark.parametrize("drop_redundant_tiles", (True, False))
    def test_3d_tiling(self, drop_redundant_tiles: bool, point_cloud: npt.NDArray):
        tile_indices, tile_centers, point_indices_per_tile = tile_point_cloud(
            point_cloud, tile_width=2.0, buffer_width=0.0, dim=3, drop_redundant_tiles=drop_redundant_tiles
        )

        expected_tile_indices = np.array([[0, 0, 0], [1, 1, 1], [4, 4, 4]])

        sorting_indices = np.lexsort((tile_indices[:, 0], tile_indices[:, 1]))

        np.testing.assert_array_equal(tile_indices[sorting_indices], expected_tile_indices)

        expected_tile_centers = np.array([[1.5, 1.5, 1.5], [3.5, 3.5, 3.5], [9.5, 9.5, 9.5]])
        np.testing.assert_array_equal(tile_centers[sorting_indices], expected_tile_centers)

        expected_point_indices_per_tile = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for sorting_idx, expected_point_indices in zip(sorting_indices, expected_point_indices_per_tile):
            np.testing.assert_array_equal(point_indices_per_tile[sorting_idx], expected_point_indices)

    def test_custom_origin(self, point_cloud: npt.NDArray):
        custom_origin = np.array([0.0, 0.0])
        tile_indices, tile_centers, point_indices_per_tile = tile_point_cloud(
            point_cloud, tile_width=2.0, buffer_width=0.0, dim=2, point_origin=custom_origin
        )

        expected_tile_indices = np.array([[0, 0], [1, 1], [2, 2], [4, 4]])

        sorting_indices = np.lexsort((tile_indices[:, 0], tile_indices[:, 1]))

        np.testing.assert_array_equal(tile_indices[sorting_indices], expected_tile_indices)

        expected_tile_centers = np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0], [9.0, 9.0]])
        np.testing.assert_array_equal(tile_centers[sorting_indices], expected_tile_centers)

        expected_point_indices_per_tile = [np.array([0, 1]), np.array([2, 3]), np.array([4]), np.array([5])]
        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for sorting_idx, expected_point_indices in zip(sorting_indices, expected_point_indices_per_tile):
            np.testing.assert_array_equal(point_indices_per_tile[sorting_idx], expected_point_indices)

    @pytest.mark.parametrize("use_buffer", (True, False))
    @pytest.mark.parametrize("drop_redundant_tiles", (True, False))
    @pytest.mark.parametrize("scaling_factor", (1.0, 2.0))
    def test_stride(  # pylint: disable=too-many-locals
        self, use_buffer: bool, drop_redundant_tiles: bool, scaling_factor: float
    ):
        point_cloud = (
            np.array(
                [
                    [0.4, 0, 0],
                    [1.1, 0, 0],
                    [2.2, 0, 0],
                    [3.3, 0, 0],
                    [4.4, 0, 0],
                    [9.9, 0, 0],
                ]
            )
            * scaling_factor
        )

        custom_origin = np.array([0.0, 0.0])
        tile_indices, tile_centers, point_indices_per_tile = tile_point_cloud(
            point_cloud,
            tile_width=2.0 * scaling_factor,
            buffer_width=0.5 * scaling_factor if use_buffer else 0.0,
            dim=2,
            drop_redundant_tiles=drop_redundant_tiles,
            point_origin=custom_origin,
            stride=1 * scaling_factor,
        )

        assert len(tile_indices) == len(tile_centers)

        # fmt: off
        expected_tile_indices = np.array(
            [
                [0, 0],  [0, -1], [-1, 0], [-1, -1],  # tiles containing point 0
                [1, 0], [1, -1], [0, 0], [0, -1],  # tiles containing point 1
                [2, 0], [2, -1], [1, 0], [1, -1],  # etc.
                [3, 0], [3, -1], [2, 0], [2, -1],
                [4, 0], [4, -1], [3, 0], [3, -1],
                [9, 0], [9, -1], [8, 0], [8, -1],
            ],
            dtype=np.int64,
        )
        # fmt: on

        # fmt: off
        expected_tile_centers = (
            np.array(
                [
                    [0, 0], [0, 1], [1, 0], [1, 1],
                    [2, 0], [2, 1], [3, 0], [3, 1],
                    [4, 0], [4, 1], [5, 0], [5, 1],
                    [9, 0], [9, 1], [10, 0], [10, 1],
                ]
            )
            * scaling_factor
        )
        # fmt: on
        expected_tile_indices = np.unique(expected_tile_indices, axis=0)

        if drop_redundant_tiles:
            expected_tile_indices = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [9, 0]], dtype=np.int64)

            expected_tile_centers = np.array([[1, 1], [2, 1], [3, 1], [4, 1], [10, 1]]) * scaling_factor

            if use_buffer:
                expected_point_indices_per_tile = [
                    np.array([0, 1, 2]),
                    np.array([1, 2, 3]),
                    np.array([2, 3, 4]),
                    np.array([3, 4]),
                    np.array([5]),
                ]
            else:
                expected_point_indices_per_tile = [
                    np.array([0, 1]),
                    np.array([1, 2]),
                    np.array([2, 3]),
                    np.array([3, 4]),
                    np.array([5]),
                ]

        elif use_buffer:
            expected_point_indices_per_tile = [
                np.array([0, 1]),
                np.array([0, 1]),
                np.array([0, 1, 2]),
                np.array([0, 1, 2]),
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
                np.array([2, 3, 4]),
                np.array([2, 3, 4]),
                np.array([3, 4]),
                np.array([3, 4]),
                np.array([4]),
                np.array([4]),
                np.array([5]),
                np.array([5]),
                np.array([5]),
                np.array([5]),
            ]
        else:
            expected_point_indices_per_tile = [
                np.array([0]),
                np.array([0]),
                np.array([0, 1]),
                np.array([0, 1]),
                np.array([1, 2]),
                np.array([1, 2]),
                np.array([2, 3]),
                np.array([2, 3]),
                np.array([3, 4]),
                np.array([3, 4]),
                np.array([4]),
                np.array([4]),
                np.array([5]),
                np.array([5]),
                np.array([5]),
                np.array([5]),
            ]

        sorting_indices = np.lexsort((tile_indices[:, 0], tile_indices[:, 1]))
        expected_sorting_indices = np.lexsort((expected_tile_indices[:, 0], expected_tile_indices[:, 1]))
        np.testing.assert_array_equal(tile_indices[sorting_indices], expected_tile_indices[expected_sorting_indices])
        np.testing.assert_array_equal(tile_centers[sorting_indices], expected_tile_centers[expected_sorting_indices])

        assert len(expected_point_indices_per_tile) == len(point_indices_per_tile)
        for sorting_idx, expected_sorting_idx in zip(sorting_indices, expected_sorting_indices):
            np.testing.assert_array_equal(
                point_indices_per_tile[sorting_idx], expected_point_indices_per_tile[expected_sorting_idx]
            )

    @pytest.mark.parametrize("drop_redundant_tiles", (True, False))
    @pytest.mark.parametrize("use_buffer", (True, False))
    def test_skip_empty_tiles(self, drop_redundant_tiles: bool, use_buffer: bool):
        point_cloud = np.array(
            [
                [1.4, 1.4, 0],
            ]
        )

        custom_origin = np.array([0.0, 0.0])

        tile_indices, tile_centers, point_indices_per_tile = tile_point_cloud(
            point_cloud,
            tile_width=2.0,
            buffer_width=1 if use_buffer else 0.0,
            dim=2,
            drop_redundant_tiles=drop_redundant_tiles,
            point_origin=custom_origin,
            stride=1.5,
        )

        expected_tile_indices = np.array([[0, 0]], dtype=np.int64)
        expected_tile_centers = np.array([[1, 1]], dtype=np.float64)

        np.testing.assert_array_equal(tile_indices, expected_tile_indices)
        np.testing.assert_array_equal(tile_centers, expected_tile_centers)
        np.testing.assert_array_equal(point_indices_per_tile[0], np.array([0], dtype=np.int64))

    def test_empty_input(self):
        points = np.empty((0, 2), dtype=np.float64)
        tile_indices, tile_centers, point_indices_per_tile = tile_point_cloud(points, tile_width=2.0, dim=2)

        assert len(tile_indices) == 0
        assert len(tile_centers) == 0
        assert len(point_indices_per_tile) == 0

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

    def test_invalid_strides(self, point_cloud: npt.NDArray):
        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=2.0, stride=-1.0)

        with pytest.raises(ValueError):
            tile_point_cloud(point_cloud, tile_width=2.0, stride=3.0)
