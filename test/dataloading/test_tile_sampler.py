"""Tests for the pointtorch.dataloading.TileSampler class."""

from typing import Optional

import numpy
import pytest
from scipy.spatial import KDTree

from pointtorch_dev.dataloading import TileSampler


class TestTileSampler:
    """Tests for the pointtorch.dataloading.TileSampler class."""

    def _create_point_grid(self, grid_size: int = 3) -> numpy.ndarray:
        """
        Creates a point cloud with the points being positioned on a regular grid. The created grid ranges from
        -grid_size to +grid_size along each axis.

        Args:
            grid_size: Number of grid steps along each axis. Defaults to 3.

        Returns:
            Point grid.
        """

        x, y, z = numpy.meshgrid(
            numpy.arange(-grid_size, grid_size + 1),
            numpy.arange(-grid_size, grid_size + 1),
            numpy.arange(-grid_size, grid_size + 1),
        )
        coords = numpy.concatenate(
            [numpy.expand_dims(x, -1), numpy.expand_dims(y, -1), numpy.expand_dims(z, -1)], axis=-1
        )
        coords = coords.reshape((-1, 3))

        return coords

    @pytest.mark.parametrize("dim", [2, 3, None])
    @pytest.mark.parametrize("random_shift", [True, False])
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_simple_example(self, dim: int, random_shift: bool, shuffle: bool):
        tile_width = 2
        max_shift = 0.5
        point_coords = numpy.array([[1, 0, 0], [1.5, 1, 0], [4.5, 0, 0], [7.5, 1, 0]])
        expected_tile_coords = numpy.array([[2, 1, 1], [4, 1, 1], [8, 1, 1]])

        tile_sampler = TileSampler(
            point_coords, tile_width, dim=dim, max_shift=max_shift, random_shift=random_shift, shuffle=shuffle
        )

        sampled_tile_coords = numpy.array(list(tile_sampler))

        if shuffle:
            sort_dims = dim if dim is not None else 3
            sort_indices = numpy.lexsort(tuple([sampled_tile_coords[:, d] for d in range(sort_dims)][::-1]))
            sampled_tile_coords = sampled_tile_coords[sort_indices]

        if dim is not None:
            expected_tile_coords = expected_tile_coords[:, :dim]

        if random_shift:
            assert (numpy.abs(expected_tile_coords - sampled_tile_coords) <= max_shift).all()
        else:
            numpy.testing.assert_array_equal(expected_tile_coords, sampled_tile_coords)

        kdtree = KDTree(point_coords[:, : (dim if dim is not None else 3)])
        indices_of_points_per_tile = kdtree.query_ball_point(sampled_tile_coords, tile_width, p=numpy.inf)
        num_points_per_tile = numpy.array([len(indices) for indices in indices_of_points_per_tile])

        assert (num_points_per_tile > 0).all()

    @pytest.mark.parametrize("coords_origin", [None, numpy.array([-1, -1, -1]), numpy.array([-1.5, -1.5, -1.5])])
    @pytest.mark.parametrize("dim", [2, 3, None])
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_point_grid(self, coords_origin: Optional[numpy.ndarray], dim: int, shuffle: bool):
        tile_width = 1
        point_coords = self._create_point_grid(grid_size=1)

        expected_tile_coords = self._create_point_grid(grid_size=1).astype(numpy.float32)

        if dim == 2:
            expected_tile_coords = expected_tile_coords[expected_tile_coords[:, 2] == 0]
        if coords_origin is not None:
            offset = (point_coords.min(axis=0) - coords_origin) % tile_width
            expected_tile_coords -= offset
        expected_tile_coords += tile_width / 2.0

        sort_dims = dim if dim is not None else 3
        sort_indices = numpy.lexsort(tuple([expected_tile_coords[:, d] for d in range(sort_dims)][::-1]))
        expected_tile_coords = expected_tile_coords[sort_indices]

        tile_sampler = TileSampler(point_coords, tile_width, coords_origin=coords_origin, dim=dim, shuffle=shuffle)

        sampled_tile_coords = numpy.array(list(tile_sampler))

        if shuffle:
            sort_indices = numpy.lexsort(tuple([sampled_tile_coords[:, d] for d in range(sort_dims)][::-1]))
            sampled_tile_coords = sampled_tile_coords[sort_indices]

        if dim is not None:
            expected_tile_coords = expected_tile_coords[:, :dim]

        assert len(expected_tile_coords) == len(tile_sampler)
        numpy.testing.assert_array_equal(expected_tile_coords, sampled_tile_coords)

    @pytest.mark.parametrize("dim", [2, 3, None])
    @pytest.mark.parametrize("shuffle", [True, False])
    def test_invalid_arguments(self, dim: int, shuffle: bool):
        point_coords = self._create_point_grid(grid_size=1)

        with pytest.raises(ValueError):
            TileSampler(point_coords, tile_width=-1, dim=dim, shuffle=shuffle)

        coords_origin = numpy.array(3)
        with pytest.raises(ValueError):
            TileSampler(point_coords, tile_width=2, coords_origin=coords_origin, dim=dim, shuffle=shuffle)

        coords_origin = numpy.array([[0, 1], [2, 3]])
        with pytest.raises(ValueError):
            TileSampler(point_coords, tile_width=2, coords_origin=coords_origin, dim=dim, shuffle=shuffle)

        coords_origin = numpy.array([3])
        with pytest.raises(ValueError):
            TileSampler(point_coords, tile_width=2, coords_origin=coords_origin, dim=dim, shuffle=shuffle)
