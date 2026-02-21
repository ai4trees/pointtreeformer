"""Merging of instance IDs from a point cloud tile with a the instance IDs from other tiles."""

__all__ = ["overlap_based_tile_merging"]

from typing import Literal

import numpy as np
import numpy.typing as npt


def overlap_based_tile_merging(  # pylint: disable=too-many-locals
    full_instance_ids: npt.NDArray,
    tile_instance_ids: npt.NDArray,
    point_indices: npt.NDArray,
    is_in_center: npt.NDArray,
    *,
    invalid_instance_id: int = -1,
    merging_criterion: Literal["iou", "overlap_smaller"] = "overlap_smaller",
    merging_threshold: float = 0.1,
) -> npt.NDArray:
    r"""
    Merges the instance IDs of a point cloud tile with existing instance IDs for the point cloud. If the instances in
    the point cloud tile overlap with already segmented instances, these are merged. If the tile contains new instances
    for previously unsegmented areas, these are added.

    Args:
        full_instance_ids: Instance IDs of the full point cloud. Must be consecutive and start with 0.
        tile_instance_ids: Instance IDs of the new tile, including its buffer region.
        point_indices: Indices of the points in the new tile with respect to the full point cloud.
        is_in_center: Boolean masking indicating which points are in the center region of the tile (i.e., not the buffer
            region).
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Must be either zero or a negative
            number. Defaults to `-1`.
        merging_criterion: Criterion that should be used to decide whether to merge two instances: `"iou"`: the
            intersection over union of two instances is considered | `"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered.
        merging_threshold: Threshold value for the overlap of instances from which the instances are to be merged.

    Returns:
        Merged instance IDs.

    Shape:
        - :attr:`full_instance_ids`: :math:`(N)`
        - :attr:`tile_instance_ids`: :math:`(N_i)`
        - :attr:`point_indices`: :math:`(N_i)`
        - :attr:`is_in_center`: :math:`(N_i)`

        | where
        |
        | :math:`N` = number of points in the full point cloud
        | :math:`N_i` = number of points in the point cloud tile
    """

    max_id = full_instance_ids.max()
    instance_sizes = np.bincount(full_instance_ids[full_instance_ids != invalid_instance_id], minlength=max_id + 1)
    unique_instance_ids = np.arange(len(instance_sizes), dtype=np.int64)

    if len(unique_instance_ids) > 0:
        next_instance_id = unique_instance_ids.max() + 1
    else:
        next_instance_id = invalid_instance_id + 1

    for instance_id in np.unique(tile_instance_ids):
        if instance_id == invalid_instance_id:
            continue
        instance_mask = tile_instance_ids == instance_id
        instance = point_indices[instance_mask]

        previous_instance_ids = full_instance_ids[instance]

        if not is_in_center[instance_mask].any():
            continue

        # all points of the instance are already assingned
        if (previous_instance_ids != invalid_instance_id).all():
            continue

        if (previous_instance_ids == invalid_instance_id).all():
            full_instance_ids[instance] = next_instance_id
            next_instance_id += 1
            continue

        overlapping_instance_ids, intersections = np.unique(previous_instance_ids, return_counts=True)
        intersections = intersections[overlapping_instance_ids != invalid_instance_id]
        overlapping_instance_ids = overlapping_instance_ids[overlapping_instance_ids != invalid_instance_id]
        intersections = intersections.astype(np.float32)

        current_instance_size = len(instance)
        previous_instance_sizes = instance_sizes[overlapping_instance_ids].astype(np.float32)

        if merging_criterion == "overlap_smaller":
            overlap = intersections / np.minimum(previous_instance_sizes, current_instance_size)
        else:
            overlap = intersections / (previous_instance_sizes + current_instance_size - intersections)

        best_match = np.argmax(overlap)
        overlap = overlap[best_match]

        unassigned_indices = instance[previous_instance_ids == invalid_instance_id]

        if overlap > merging_threshold:
            full_instance_ids[unassigned_indices] = overlapping_instance_ids[best_match]
        else:
            full_instance_ids[unassigned_indices] = next_instance_id
            next_instance_id += 1

    return full_instance_ids
