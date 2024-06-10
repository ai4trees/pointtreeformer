""" PyTorch sampler that divides a point cloud into tiles and yields the center point of each tile. """

__all__ = ["TileSampler"]

from typing import Optional

import numpy
from torch.utils.data import Sampler


class TileSampler(Sampler):
    r"""
    PyTorch sampler that divides a point cloud into a set of 2D or 3D tiles and yields the center point of each tile
    that contains at least one point.

    Args:
        coords: Coordinates of the points from which to sample.
        tile_width: Tile width.
        dim: Must be set to :code:`2` if 2D tiles are to be generated, and set to :code:`3` if 3D tiles are to be
            generated.
            Defaults to `None`, which means that `dim` is set to `min(point_coords.shape[1], 3)`.
        generator: Numpy random generator to be used for shuffling the tiles if `shuffle` is set to :code:`True`.
            Defaults to :code:`None`, which means that the default numpy random generator is used.
        max_shift: Maximum shift value to be used when :code:`random_shift` is :code:`True`. Defaults to :code:`None`,
            which means that the maximum shift value is set to :code:`tile_width/2`.
        shuffle: Whether the tiles should be shuffled. Defaults to :code:`False`.
        random_shift: Wether random offsets should be added to the tile center positions. If set to :code:`True`, random
            offset vectors are generated for each tile position by randomly sampling elements from
            :code:`[-max_shift, max_shift)`. Defaults to :code:`False`. For training it is recommended, to enable this
            option.

    Raises:
        ValueError: If `tile_width` is not a positive number.

    Shape:
        - :attr:`coords`: :math:`(N, D)`

          | where
          |
          | :math:`N = \text{ number of points}`
          | :math:`D = \text{ number of coordinate dimensions}`
    """

    def __init__(
        self,
        coords: numpy.ndarray,
        tile_width: float,
        dim: Optional[int] = None,
        generator: Optional[numpy.random.Generator] = None,
        max_shift: Optional[float] = None,
        shuffle: bool = False,
        random_shift: bool = False,
    ) -> None:
        super().__init__()

        if tile_width <= 0:
            raise ValueError("The tile width must be a positive value.")

        if generator is None:
            generator = numpy.random.default_rng()

        self.tile_width = tile_width

        if dim is None:
            dim = min(coords.shape[1], 3)

        coords = coords[:, :dim]
        start_coords = coords.min(axis=0)

        self._tile_coords = numpy.floor((coords - start_coords) / self.tile_width) * self.tile_width
        self._tile_coords = numpy.unique(self._tile_coords, axis=0)
        self._tile_coords += start_coords

        if shuffle:
            generator.shuffle(self._tile_coords)
        if random_shift:
            max_shift = max_shift if max_shift is not None else tile_width / 2
            offsets = generator.uniform(-1 * max_shift, max_shift, self._tile_coords.shape)
            self._tile_coords += offsets

        self._current_idx = 0

    def __iter__(self):
        self._current_idx = 0
        return self

    def __next__(self) -> numpy.ndarray:
        if self._current_idx == len(self._tile_coords):
            raise StopIteration()

        sample = self._tile_coords[self._current_idx] + self.tile_width / 2
        self._current_idx += 1
        return sample

    def __len__(self):
        """
        Returns:
            Number of samples.
        """

        return len(self._tile_coords)
