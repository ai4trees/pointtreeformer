"""Regularly divides a point cloud into 2D or 3D tiles."""

__all__ = ["tile_point_cloud"]

from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt


def _is_subset_sorted(a: npt.NDArray, b: npt.NDArray) -> bool:
    """
    Tests whether :code:`a` is a subset of :code:`b`, assuming that both arrays are already sorted in ascending order.

    Returns:
        :code:`True` if :code:`a` is a subset of :code:`b`, and :code:`False` otherwise.
    """
    if a.size > b.size:
        return False
    if a.size == 0:
        return True
    if a[0] < b[0] or a[-1] > b[-1]:
        return False
    pos = np.searchsorted(b, a, side="left")

    return np.all((pos < b.size) & (b[pos] == a))  # type: ignore[return-value]


def tile_point_cloud(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    points: npt.NDArray,
    tile_width: float,
    *,
    buffer_width: float = 0.0,
    drop_redundant_tiles: bool = True,
    dim: int = 2,
    point_origin: Optional[npt.NDArray] = None,
    stride: Optional[float] = None,
) -> Tuple[npt.NDArray, npt.NDArray, List[npt.NDArray]]:
    r"""
    Regularly divides a point cloud into 2D or 3D tiles.

    Args:
        points: The points comprising the point cloud to be tiled.
        tile_width: The width of each resulting tile (equal in all :code:`dim` dimensions considered for tiling).
        buffer_width: The size of an additional buffer around each resulting tile. Defaults to 0.
        drop_redundant_tiles: If :code:`True`, tiles whose points are fully contained in another tile are dropped.
        dim: The number of coordinate dimensions to consider for tiling. Must be either 2 or 3.
        point_origin: A custom point to use as the origin of tiling. Defaults to :code:`None`, which means that
            the lower left corner of the point cloud's bounding box is computed and used as origin.
        stride: Stride of the tiles. Must be a positive number that is <= :code:`tile_width`. If not specified, the
            stride is set to :code:`tile_width`.

    Returns:
        :A tuple with the following elements:
            - Grid coordinates of each tile
            - Center coordinates of each tile
            - A list of the indices of the points contained in each tile

    Raises:
        ValueError:
            | If :code:`points` or :code:`point_origin` have invalid shapes or too few dimensions.
            | If :code:`dim` is set to a value other than 2 or 3.
            | If :code:`tile_width` is not positive.
            | If :code:`buffer_width` is negative.
            | If :code:`stride` is not a positive number or greater than :code:`tile_width`.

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

    if stride is not None and (stride <= 0 or stride > tile_width):
        raise ValueError(
            f"Stride must be a positive number and <= tile_width: stride = {stride}, tile_width = {tile_width}"
        )

    if stride is None:
        stride = tile_width

    if len(points) == 0:
        return np.empty((0, dim), dtype=np.int64), np.empty((0, dim), dtype=points.dtype), []

    points = points[:, :dim]
    origin = points.min(axis=0) if point_origin is None else point_origin[:dim]
    shifted_points = points - origin

    tile_indices_per_point = np.floor(shifted_points / stride).astype(np.int64)

    # sort points by tile membership
    sorting_indices = np.lexsort([tile_indices_per_point[:, d] for d in range(dim - 1, -1, -1)])
    tile_indices_per_point = tile_indices_per_point[sorting_indices]
    border_indices = np.flatnonzero(np.any(np.diff(tile_indices_per_point, axis=0) != 0, axis=1)) + 1
    start_indices = np.concatenate([np.zeros(1, dtype=np.int64), border_indices])
    end_indices = np.concatenate([border_indices, [len(sorting_indices)]])
    unique_tile_indices = tile_indices_per_point[start_indices]
    tile_idx_to_point_indices = {
        tuple(tile_idx): sorting_indices[start_idx:end_ix]
        for tile_idx, start_idx, end_ix in zip(unique_tile_indices, start_indices, end_indices)
    }
    del sorting_indices, tile_indices_per_point, border_indices, start_indices, end_indices

    buffer_offset = buffer_width / stride
    stride_offset = tile_width / stride

    # up to now, unique_tile_indices only includes tiles which contain points in their lower left region of size
    # stride x stride
    # to also include tiles that contain points in other parts of the tile width x tile width area, we compute
    # offset and add the offset tile indices to unique_tile_indices
    stride_offset_max = int(np.ceil(stride_offset))

    stride_offsets_per_dim = np.meshgrid(*[np.arange(stride_offset_max) for _ in range(dim)])
    stride_offsets = np.column_stack([idx.flatten() for idx in stride_offsets_per_dim])

    num_offsets = len(stride_offsets)

    stride_offsets = np.tile(stride_offsets, (len(unique_tile_indices), 1))

    unique_tile_indices = np.repeat(unique_tile_indices, num_offsets, axis=0)
    unique_tile_indices = unique_tile_indices - stride_offsets
    unique_tile_indices = np.unique(unique_tile_indices, axis=0)

    # to be able to select all points within each tile and its buffer, we compute offsets that also include the buffer
    # region
    offset_min = int(np.floor(-buffer_offset))
    offset_max = int(np.ceil(stride_offset + buffer_offset))
    buffer_and_stride_offsets_per_dim = np.meshgrid(
        *[np.arange(offset_min, offset_max, dtype=np.int64) for _ in range(dim)]
    )
    buffer_and_stride_offsets = np.column_stack([idx.flatten() for idx in buffer_and_stride_offsets_per_dim])

    point_indices_per_tile = []
    point_indices_per_tile_without_buffer = []
    unique_tile_indices_list = []
    tile_sizes_list = []

    # gather candidate points from neighboring cells
    for tile_idx in unique_tile_indices:
        candidate_point_indices_in_tile_list = []
        for offset in buffer_and_stride_offsets:
            point_indices = tile_idx_to_point_indices.get(tuple(tile_idx + offset))
            if point_indices is not None:
                candidate_point_indices_in_tile_list.append(point_indices)

        candidate_point_indices_in_tile = np.concatenate(candidate_point_indices_in_tile_list)
        candidate_points = points[candidate_point_indices_in_tile]
        tile_lower_left = origin + tile_idx * stride

        is_in_tile = np.logical_and(
            candidate_points >= tile_lower_left - buffer_width,
            candidate_points < tile_lower_left + tile_width + buffer_width,
        ).all(axis=1)
        point_indices_in_tile_with_buffer = candidate_point_indices_in_tile[is_in_tile]
        if len(point_indices_in_tile_with_buffer) == 0:
            continue

        tile_points = points[point_indices_in_tile_with_buffer]
        is_in_center = np.logical_and(tile_points >= tile_lower_left, tile_points < tile_lower_left + tile_width).all(
            axis=1
        )
        point_indices_in_tile_without_buffer = point_indices_in_tile_with_buffer[is_in_center]
        if len(point_indices_in_tile_without_buffer) == 0:
            continue

        unique_tile_indices_list.append(tile_idx)
        point_indices_per_tile.append(point_indices_in_tile_with_buffer)
        point_indices_per_tile_without_buffer.append(point_indices_in_tile_without_buffer)
        tile_sizes_list.append(len(point_indices_in_tile_without_buffer))

    unique_tile_indices = np.array(unique_tile_indices_list)
    tile_centers = origin + unique_tile_indices * stride + tile_width / 2

    if drop_redundant_tiles and stride < tile_width and len(unique_tile_indices) > 0:
        point_indices_per_tile_without_buffer = [np.sort(indices) for indices in point_indices_per_tile_without_buffer]
        tile_idx_to_row_idx = {tuple(tile_idx): idx for idx, tile_idx in enumerate(unique_tile_indices)}

        tile_offsets_per_dim = np.meshgrid(
            *[np.arange(-stride_offset_max + 1, stride_offset_max, dtype=np.int64) for _ in range(dim)],
            indexing="ij",
        )
        tile_offsets = np.column_stack([a.ravel() for a in tile_offsets_per_dim])
        tile_offsets = tile_offsets[(tile_offsets != 0).any(axis=1)]

        # process from small to large in order to prefer large tiles over small ones
        sorting_indices = np.argsort(np.asarray(tile_sizes_list, dtype=np.int64), kind="stable")
        filter_mask = np.ones(len(unique_tile_indices), dtype=bool)

        for i in sorting_indices:
            point_indices_in_tile = point_indices_per_tile_without_buffer[i]
            tile_idx = unique_tile_indices[i]

            for offset in tile_offsets:
                j = tile_idx_to_row_idx.get(tuple(tile_idx + offset))
                if j is None or not filter_mask[j]:
                    continue

                if _is_subset_sorted(point_indices_in_tile, point_indices_per_tile_without_buffer[j]):
                    filter_mask[i] = False
                    break

        return (
            unique_tile_indices[filter_mask],
            tile_centers[filter_mask],
            [x for x, keep in zip(point_indices_per_tile, filter_mask) if keep],
        )

    return unique_tile_indices, tile_centers, point_indices_per_tile
