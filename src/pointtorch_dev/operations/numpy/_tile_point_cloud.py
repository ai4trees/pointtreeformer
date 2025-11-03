"""Regularly divides a point cloud into 2D or 3D tiles."""

__all__ = ["tile_point_cloud"]

from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt


def tile_point_cloud(  # pylint: disable=too-many-locals
    points: npt.NDArray,
    tile_width: float,
    *,
    buffer_width: float = 0.0,
    dim: int = 2,
    point_origin: Optional[npt.NDArray] = None,
) -> Tuple[npt.NDArray, List[npt.NDArray], npt.NDArray]:
    r"""
    Regularly divides a point cloud into 2D or 3D tiles.

    Args:
        points: The points comprising the point cloud to be tiled.
        tile_width: The width of each resulting tile (equal in all :code:`dim` dimensions considered for tiling).
        buffer_width: The size of an additional buffer around each resulting tile. Defaults to 0.
        dim: The number of coordinate dimensions to consider for tiling. Must be either 2 or 3.
        point_origin: A custom point to use as the origin of tiling. Defaults to :code:`None`, which means that
            the lower left corner of the point cloud's bounding box is computed and used as origin.

    Returns:
        :A tuple of three elements:
            - Grid coordinates of each tile
            - A list of the indices of the points contained in each tile
            - Center coordinates of each tile

    Raises:
        ValueError:
            | If :code:`points` or :code:`point_origin` have invalid shapes or too few dimensions.
            | If :code:`dim` is set to a value other than 2 or 3.
            | If :code:`tile_width` is not positive.
            | If :code:`buffer_width` is negative.

    Shape:
        - | :code:`points`: :math:`(N, 2)` or :math:`(N, 3)`
        - | :code:`point_origin`: :math:`(2)` or :math:`(3)`
        - | Output: :math:`(T, 2)` or :math:`(T, 3)`, list of length :math:`T` where each element is a numpy array of
          | length :math:`N_i`, :math:`(T, 2)` or :math:`(T, 3)`
          |
          | where
          |
          | :math:`N = \text{ number of points }`
          | :math:`N_i = \text{ number of points contained in the i-th tile }`
          | :math:`T = \text{ number of tiles }`
    """

    if dim not in [2, 3]:
        raise ValueError(f"Only 2- or 3-dimensional tiles can be created, requested {dim}.")

    if tile_width <= 0.0:
        raise ValueError(f"Tile width must be a positive number: {tile_width}.")

    if buffer_width < 0.0:
        raise ValueError(f"Buffer width must be a non-negative number: {buffer_width}.")

    if points.ndim != 2 or points.shape[-1] < dim:
        raise ValueError(f"Points array must have shape (N, D) with D >= {dim} per point.")

    if point_origin is not None and (point_origin.ndim != 1 or len(point_origin) < dim):
        raise ValueError(f"If given, the one point origin must consist of at least {dim} coordinates.")

    points = points[:, :dim]
    origin = points.min(axis=0) if point_origin is None else point_origin[:dim]
    points = points - origin

    tile_indices_per_point = np.floor(points / tile_width).astype(np.int64)
    point_indices = np.arange(len(points), dtype=np.int64)

    if buffer_width == 0.0:
        unique_tile_indices, inverse_indices, points_per_tile = np.unique(
            tile_indices_per_point, return_inverse=True, return_counts=True, axis=0
        )

        sorting_indices = np.argsort(inverse_indices)
        point_indices_per_tile = np.split(point_indices[sorting_indices], np.cumsum(points_per_tile[:-1]))
    else:
        unique_tile_indices = np.unique(tile_indices_per_point, axis=0)
        point_indices_per_tile = []
        for tile_idx in unique_tile_indices:
            tile_lower_left = tile_idx * tile_width
            tile_mask = np.logical_and(
                (points >= tile_lower_left - buffer_width).all(axis=1),
                (points < tile_lower_left + tile_width + buffer_width).all(axis=1),
            )
            point_indices_per_tile.append(point_indices[tile_mask])

    tile_centers = origin + unique_tile_indices * tile_width + tile_width / 2

    return unique_tile_indices, point_indices_per_tile, tile_centers
