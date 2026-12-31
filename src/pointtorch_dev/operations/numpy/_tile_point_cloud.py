"""Regularly divides a point cloud into 2D or 3D tiles."""

__all__ = ["tile_point_cloud"]

from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree


def tile_point_cloud(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    points: npt.NDArray,
    tile_width: float,
    *,
    buffer_width: float = 0.0,
    dim: int = 2,
    point_origin: Optional[npt.NDArray] = None,
    stride: Optional[float] = None,
    return_points_per_tile: bool = True,
) -> Tuple[npt.NDArray, npt.NDArray, Optional[List[npt.NDArray]]]:
    r"""
    Regularly divides a point cloud into 2D or 3D tiles. All tiles that contain at least one point in their non-buffer
    area are returned.

    The tile origins correspond to :code:`tile_index * stride + origin` and the tile centers to
    :code:`tile_origin + stride / 2`. If :code:`stride` is :code:`None`, the stride is set to :code:`tile_width`.

    Args:
        points: The points comprising the point cloud to be tiled.
        tile_width: The width of each resulting tile (equal in all :code:`dim` dimensions considered for tiling).
        buffer_width: The size of an additional buffer around each resulting tile. Defaults to 0.
        dim: The number of coordinate dimensions to consider for tiling. Must be either 2 or 3.
        point_origin: A custom point to use as the origin of tiling. Defaults to :code:`None`, which means that
            the lower left corner of the point cloud's bounding box is computed and used as origin.
        stride: Stride of the tiles. Must be a positive number that is <= :code:`tile_width`. If not specified, the
            stride is set to :code:`tile_width`.
        return_points_per_tile: Wether the indices of the points contained in each tile should be returned.

    Returns:
        :A tuple with the following elements:
            - :code:`tile_indices`: Grid coordinates of each tile
            - :code:`tile_centers`: Center coordinates of each tile
            - :code:`point_indices_per_tile`: A list of the indices of the points contained in each tile if
              :code:`return_points_per_tile` is :code:`True` and :code:`None` otherwise.

    Raises:
        ValueError:
            | If :code:`points` or :code:`point_origin` have invalid shapes or too few dimensions.
            | If :code:`dim` is set to a value other than 2 or 3.
            | If :code:`tile_width` is not positive.
            | If :code:`buffer_width` is negative.
            | If :code:`stride` is not a positive number or greater than :code:`tile_width`.

    Shape:
        - :code:`points`: :math:`(N, 2)` or :math:`(N, 3)`
        - :code:`point_origin`: :math:`(2)` or :math:`(3)`
        - Output:
            - :code:`tile_indices`: :math:`(T, 2)` or :math:`(T, 3)`
            - :code:`tile_centers`: :math:`(T, 2)` or :math:`(T, 3)`
            - :code:`point_indices_per_tile`: List of length :math:`T` where each element is a numpy array of
              length :math:`N_i`
          |
          | where
          |
          | :math:`N` = number of points
          | :math:`N_i` = number of points contained in the i-th tile
          | :math:`T` = number of tiles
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

    if stride is not None and (stride <= 0 or stride > tile_width):
        raise ValueError(
            f"Stride must be a positive number and <= tile_width: stride = {stride}, tile_width = {tile_width}"
        )

    if stride is None:
        stride = tile_width

    if len(points) == 0:
        point_indices_per_tile: Optional[List[npt.NDArray]] = [] if return_points_per_tile else None
        return np.empty((0, dim), dtype=np.int64), np.empty((0, dim), dtype=points.dtype), point_indices_per_tile

    points = points[:, :dim]
    origin = points.min(axis=0) if point_origin is None else point_origin[:dim]
    points = points - origin

    tile_indices = np.floor(points / stride)

    tile_idx_min = tile_indices.min(axis=0)
    tile_idx_max = tile_indices.max(axis=0)
    # trim redundant tiles

    tile_index_ranges = [
        np.arange(min_idx, max_idx + 1, dtype=np.int64) for min_idx, max_idx in zip(tile_idx_min, tile_idx_max)
    ]
    tile_indices_per_dim = np.meshgrid(*tile_index_ranges)
    possible_tile_indices = np.column_stack([idx.ravel() for idx in tile_indices_per_dim])
    possible_tile_centers = possible_tile_indices.astype(np.float64) * stride + stride / 2

    kd_tree = KDTree(points)

    distances, _ = kd_tree.query(possible_tile_centers, k=1, p=np.inf)
    neighbor_distances: npt.NDArray[np.float64] = np.asarray(distances, dtype=np.float64)

    occupied_indices = np.flatnonzero(neighbor_distances <= tile_width / 2)
    tile_indices = possible_tile_indices[occupied_indices]
    tile_centers = possible_tile_centers[occupied_indices]

    # when the closest point is exactly on the tile border, we have to check on which border the point is located
    # to see if the tile is filled
    refine_indices = np.flatnonzero(neighbor_distances[occupied_indices] == (tile_width / 2))

    if len(refine_indices) > 0:
        point_indices_per_tile_lists = kd_tree.query_ball_point(
            tile_centers[refine_indices], r=tile_width / 2, p=np.inf
        )
        occupied_mask = np.ones(len(tile_centers), dtype=bool)

        for idx, tile_center, point_indices in zip(
            refine_indices, tile_centers[refine_indices], point_indices_per_tile_lists
        ):
            point_indices_np = np.asarray(point_indices)
            mask = (points[point_indices] < tile_center + tile_width / 2).all(axis=-1)
            occupied_mask[idx] = mask.sum() > 0
        tile_indices = tile_indices[occupied_mask]
        tile_centers = tile_centers[occupied_mask]

    tile_radius = tile_width / 2 + buffer_width

    if return_points_per_tile:
        point_indices_per_tile_lists = kd_tree.query_ball_point(tile_centers, r=tile_radius, p=np.inf)
        point_indices_per_tile = []

        for tile_center, point_indices in zip(tile_centers, point_indices_per_tile_lists):
            point_indices_np = np.asarray(point_indices)
            mask = (points[point_indices] < tile_center + tile_radius).all(axis=-1)
            point_indices_per_tile.append(point_indices_np[mask])
    else:
        point_indices_per_tile = None

    return tile_indices, tile_centers + origin, point_indices_per_tile
