"""PyTorch sampler that divides a point cloud into tiles and yields the center point of each tile."""

__all__ = ["TileSampler"]

from typing import Optional, Tuple

import numpy
import torch
from torch.utils.data import Sampler
from torch_scatter import scatter_max, scatter_min


class TileSampler(Sampler):
    r"""
    PyTorch sampler that divides a point cloud into a set of 2D or 3D tiles and yields the center point of each tile
    that contains at least one point.

    Args:
        coords: Coordinates of the points from which to sample.
        tile_width: Tile width.
        coords_origin: A custom point to use as the origin of tiling. Defaults to :code:`None`, which means that
            the lower left corner of :code:`coords` bounding box is computed and used as origin.
        dim: Must be set to :code:`2` if 2D tiles are to be generated, and set to :code:`3` if 3D tiles are to be
            generated.
            Defaults to `None`, which means that `dim` is set to `min(point_coords.shape[1], 3)`.
        generator: Numpy random generator to be used for shuffling the tiles if `shuffle` is set to :code:`True`.
            Defaults to :code:`None`, which means that the default numpy random generator is used.
        max_shift: Maximum shift value to be used when :code:`random_shift` is :code:`True`. Defaults to :code:`None`,
            which means that the maximum shift value is set to :code:`tile_width/2`.
        shuffle: Whether the tiles should be shuffled. Defaults to :code:`False`.
        random_shift: Whether random offsets should be added to the tile center positions. If set to :code:`True`,
            random offset vectors are generated for each tile position by randomly sampling elements from
            :code:`[-max_shift, max_shift)`. The random offsets are clipped so that for each tile, at least one of the
            points in the tile before the shift remains in the tile after the shift. For training it is recommended to
            enable this option.

    Raises:
        ValueError: If `tile_width` is not a positive number.
        ValueError: If `coords_origin` is given, but does not consist of one dimension and at least two coordinates.

    Shape:
        - :attr:`coords`: :math:`(N, D)`
        - :attr:`coords_origin`: :math:`(D)`

          | where
          |
          | :math:`N = \text{ number of points}`
          | :math:`D = \text{ number of coordinate dimensions}`
    """

    def __init__(
        self,
        coords: numpy.ndarray,
        tile_width: float,
        *,
        coords_origin: Optional[numpy.ndarray] = None,
        dim: Optional[int] = None,
        generator: Optional[numpy.random.Generator] = None,
        max_shift: Optional[float] = None,
        shuffle: bool = False,
        random_shift: bool = False,
    ) -> None:
        super().__init__(data_source=coords)

        if tile_width <= 0:
            raise ValueError("The tile width must be a positive value.")

        if coords_origin is not None and (coords_origin.ndim != 1 or len(coords_origin) < 2):
            raise ValueError("The specified origin must be one point of at least two coordinates.")

        if generator is None:
            generator = numpy.random.default_rng()

        self.tile_width = tile_width

        if dim is None:
            dim = min(coords.shape[1], 3)
            if coords_origin is not None:
                dim = min(len(coords_origin), dim)

        coords = coords[:, :dim]
        coords_origin = coords_origin[:dim] if coords_origin is not None else coords.min(axis=0)

        tile_indices = numpy.floor((coords - coords_origin) / self.tile_width)
        tile_indices, flat_index = numpy.unique(tile_indices, axis=0, return_inverse=True)
        self._tile_coords = tile_indices * self.tile_width + coords_origin + self.tile_width / 2

        if random_shift:
            sorting_index = numpy.argsort(flat_index)
            flat_index = flat_index[sorting_index]
            coords = coords[sorting_index]

            lower_bound_shift, upper_bound_shift = self._compute_shift_limits(
                coords, flat_index, self._tile_coords, tile_width, max_shift
            )

            offsets = generator.uniform(lower_bound_shift, upper_bound_shift, self._tile_coords.shape)
            self._tile_coords += offsets

        if shuffle:
            generator.shuffle(self._tile_coords)
        else:
            self._tile_coords = self._tile_coords[numpy.lexsort(self._tile_coords.T[::-1])]

        self._current_idx = 0

    @staticmethod
    def _compute_shift_limits(
        coords: numpy.ndarray,
        tile_index: numpy.ndarray,
        tile_centers: numpy.ndarray,
        tile_width: float,
        max_shift: Optional[float] = None,
    ) -> Tuple[numpy.ndarray, numpy.ndarray]:
        r"""
        Computes the minimum and maximum shift that can be applied to each tile center so that at least one of the
        points in the tile before the shift remains in it after the shift.

        Args:
            coords: Coordinates of the points.
            tile_index: 1D tile index of each point.
            tile_centers: Coordinates of each tile center.
            tile_width: Tile width.
            max_shift: Maximum shift value to be used when :code:`random_shift` is :code:`True`. Defaults to
                :code:`None`, which means that the maximum shift value is set to :code:`tile_width/2`.

        Shape:
            - :attr:`coords`: :math:`(N, D)`
            - :attr:`tile_index`: :math:`(N)`
            - :attr:`tile_centers`: :math:`(N', D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`N' = \text{ number of tiles}`
            | :math:`D = \text{ number of coordinate dimensions}`
        """
        min_coords_per_tile, _ = scatter_min(torch.from_numpy(coords), torch.from_numpy(tile_index), dim=0)
        max_coords_per_tile, _ = scatter_max(torch.from_numpy(coords), torch.from_numpy(tile_index), dim=0)

        max_shift = max_shift if max_shift is not None else tile_width / 2

        lower_bound_shift = min_coords_per_tile.numpy() - (tile_centers + tile_width / 2)
        lower_bound_shift = numpy.maximum(lower_bound_shift, -1 * max_shift)
        upper_bound_shift = max_coords_per_tile.numpy() - (tile_centers - tile_width / 2)
        upper_bound_shift = numpy.minimum(upper_bound_shift, max_shift)

        return lower_bound_shift, upper_bound_shift

    def __iter__(self):
        self._current_idx = 0
        return self

    def __next__(self) -> numpy.ndarray:
        if self._current_idx == len(self._tile_coords):
            raise StopIteration()

        sample = self._tile_coords[self._current_idx]
        self._current_idx += 1
        return sample

    def __len__(self):
        """
        Returns:
            Number of samples.
        """

        return len(self._tile_coords)
