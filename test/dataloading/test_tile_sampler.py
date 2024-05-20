""" Tests for the pointtorch.dataloading.TileSampler class. """

import numpy as np
import pytest

from pointtorch.dataloading import TileSampler


class TestTileSampler:
    """Tests for the pointtorch.dataloading.TileSampler class."""

    def _create_point_grid(self, grid_size: int = 3) -> np.ndarray:
        """
        Creates a point cloud with the points being positioned on a regular grid. The created grid ranges from
        -grid_size to +grid_size along each axis.

        :param grid_size: Number of grid steps along each axis. Defaults to 3.
        :type grid_size: integer, optional
        :return: Point grid.
        :rtype: numpy.ndarray
        """

        x, y, z = np.meshgrid(
            np.arange(-grid_size, grid_size + 1),
            np.arange(-grid_size, grid_size + 1),
            np.arange(-grid_size, grid_size + 1),
        )
        coords = np.concatenate([np.expand_dims(x, -1), np.expand_dims(y, -1), np.expand_dims(z, -1)], axis=-1)
        coords = coords.reshape((-1, 3))

        return coords

    @pytest.mark.parametrize("dim", [2, 3, None])
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_simple_example(self, dim: int, shuffle: bool):
        """Tests the tile sampler with a small example."""

        tile_width = 2
        point_coords = np.array([[1, 0, 0], [1.5, 1, 0], [4.5, 0, 0], [7.5, 1, 0]])
        expected_tile_coords = np.array([[2, 1, 1], [4, 1, 1], [8, 1, 1]])

        tile_sampler = TileSampler(point_coords, tile_width, dim=dim, shuffle=shuffle)

        sampled_tile_coords = np.array(list(tile_sampler))

        if shuffle:
            sort_dims = dim if dim is not None else 3
            sort_indices = np.lexsort(tuple([sampled_tile_coords[:, d] for d in range(sort_dims)][::-1]))
            sampled_tile_coords = sampled_tile_coords[sort_indices]

        if dim is not None:
            expected_tile_coords = expected_tile_coords[:, :dim]

        np.testing.assert_array_equal(expected_tile_coords, sampled_tile_coords)

    @pytest.mark.parametrize("dim", [2, 3, None])
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_point_grid(self, dim: int, shuffle: bool):
        """Tests the tile sampler with a regular grid of points."""

        tile_width = 1
        point_coords = self._create_point_grid(grid_size=1)

        expected_tile_coords = self._create_point_grid(grid_size=1).astype(np.float32)

        if dim == 2:
            expected_tile_coords = expected_tile_coords[expected_tile_coords[:, 2] == 0]
        expected_tile_coords += tile_width / 2.0

        sort_dims = dim if dim is not None else 3
        sort_indices = np.lexsort(tuple([expected_tile_coords[:, d] for d in range(sort_dims)][::-1]))
        expected_tile_coords = expected_tile_coords[sort_indices]

        tile_sampler = TileSampler(point_coords, tile_width, dim=dim, shuffle=shuffle)

        sampled_tile_coords = np.array(list(tile_sampler))

        if shuffle:
            sort_indices = np.lexsort(tuple([sampled_tile_coords[:, d] for d in range(sort_dims)][::-1]))
            sampled_tile_coords = sampled_tile_coords[sort_indices]

        if dim is not None:
            expected_tile_coords = expected_tile_coords[:, :dim]

        assert len(expected_tile_coords) == len(tile_sampler)
        np.testing.assert_array_equal(expected_tile_coords, sampled_tile_coords)

    @pytest.mark.parametrize("dim", [2, 3, None])
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_invalid_tile_width(self, dim: int, shuffle: bool):
        point_coords = self._create_point_grid(grid_size=1)
        tile_width = -1
        with pytest.raises(ValueError):
            TileSampler(point_coords, tile_width, dim=dim, shuffle=shuffle)
