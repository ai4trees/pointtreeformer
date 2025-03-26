"""Merging of instance IDs from a point cloud tile with a the instance IDs from other tiles."""

__all__ = ["merge_tiles"]

from typing import Literal

import numpy


def merge_tiles(  # pylint: disable=too-many-locals
    full_instance_ids: numpy.ndarray,
    tile_instance_ids: numpy.ndarray,
    point_indices: numpy.ndarray,
    *,
    invalid_instance_id: int = -1,
    matching_criterion: Literal["iou", "overlap_smaller"] = "overlap_smaller",
    matching_threshold: float = 0.1,
) -> numpy.ndarray:
    """
    Merges instance IDs from a point cloud tile with a the instance IDs from other tiles.

    Args:
        full_instance_ids: Instance IDs of the previous tiles.
        tile_instances: Instances of the new tile. Each instance is expected to be represented by a set of point
            indices.
        point_indices: Indices of the points in the new tile.
        invalid_instance_id: ID assigned to points not belonging to any instance. Defaults to `-1`.
        matching_criterion: Criterion that should be used to decide whether to merge two instances: `"iou"`: the
            intersection over union of two instances is considered | `"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered.
        matching_threshold: Threshold value for the overlap of instances from which the instances are to be merged.

    Returns:
        Merged instance IDs.
    """

    unique_instance_ids, instance_sizes = numpy.unique(full_instance_ids, return_counts=True)
    mask = unique_instance_ids != invalid_instance_id
    instance_sizes = instance_sizes[mask]
    unique_instance_ids = unique_instance_ids[mask]
    del mask

    if len(unique_instance_ids) > 0:
        next_instance_id = unique_instance_ids.max() + 1
    else:
        next_instance_id = invalid_instance_id + 1

    for instance_id in numpy.unique(tile_instance_ids):
        if instance_id == invalid_instance_id:
            continue
        instance = point_indices[tile_instance_ids == instance_id]

        previous_instance_ids = full_instance_ids[instance]

        if (previous_instance_ids == invalid_instance_id).all():
            full_instance_ids[instance] = next_instance_id
            next_instance_id += 1
        elif (previous_instance_ids != invalid_instance_id).all():
            continue
        else:
            overlapping_instance_ids, intersections = numpy.unique(previous_instance_ids, return_counts=True)
            intersections = intersections[overlapping_instance_ids != invalid_instance_id]
            overlapping_instance_ids = overlapping_instance_ids[overlapping_instance_ids != invalid_instance_id]
            intersections = intersections.astype(numpy.float32)

            current_instance_size = len(instance)
            previous_instance_sizes = instance_sizes[overlapping_instance_ids].astype(numpy.float32)

            if matching_criterion == "overlap_smaller":
                overlap = intersections / numpy.minimum(previous_instance_sizes, current_instance_size)
            else:
                overlap = intersections / (previous_instance_sizes + current_instance_size - intersections)

            best_match = numpy.argmax(overlap)
            overlap = overlap[best_match]

            if overlap > matching_threshold:
                full_instance_ids[instance] = overlapping_instance_ids[best_match]
            else:
                unassigned_indices = instance[previous_instance_ids == invalid_instance_id]
                full_instance_ids[unassigned_indices] = next_instance_id
                next_instance_id += 1

    return full_instance_ids
