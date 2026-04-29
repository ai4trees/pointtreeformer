"""Merging of instance IDs from a point cloud tile with a the instance IDs from other tiles."""

__all__ = ["overlap_based_tile_merging"]

from typing import cast, Literal, Optional

import numpy as np
import numpy.typing as npt

from pointtorch.operations.numpy import make_labels_consecutive


def _write_instance_ids(
    indices: npt.NDArray,
    instance_id: int,
    full_instance_ids: npt.NDArray,
    invalid_instance_id: int = -1,
    *,
    instance_probabilities: Optional[npt.NDArray] = None,
    full_instance_probabilities: Optional[npt.NDArray] = None,
) -> bool:
    """
    Writes a new instance to the instance labels for the full point cloud.

    If instance probabilities are not provided, the instance ID is written only for points that are still marked with
    the invalid instance ID. If probabilities are provided, the instance ID is written only where the new instance has
    a higher probability than the currently stored one.

    Args:
        indices: Indices of the points of the new instance in the full point cloud.
        instance_id: Instance ID to write.
        full_instance_ids: Per-point instance IDs of the full point cloud.
        invalid_instance_id: ID assigned to points not yet assigned to any instance.
        instance_probabilities: Probabilities of the new instance for the points specified by :code:`indices`.
        full_instance_probabilities: Per-point probabilities of the existing instances currently stored in
            :code:`full_instance_ids`.

    Returns:
        Whether at least one point was updated.

    Shape:
        - :attr:`indices`: :math:`(N_i)`
        - :attr:`full_instance_ids`: :math:`(N)`
        - :attr:`instance_probabilities`: :math:`(N_i)`
        - :attr:`full_instance_probabilities`: :math:`(N)`

        | where
        |
        | :math:`N` = number of points in the full point cloud
        | :math:`N_i` = number of points belonging to the new instance
    """

    if full_instance_probabilities is None or instance_probabilities is None:
        update_mask = full_instance_ids[indices] == invalid_instance_id
        update_indices = indices[update_mask]
        full_instance_ids[update_indices] = instance_id
        return len(update_indices) > 0

    update_mask = instance_probabilities > full_instance_probabilities[indices]
    update_indices = indices[update_mask]
    full_instance_ids[update_indices] = instance_id
    full_instance_probabilities[update_indices] = instance_probabilities[update_mask]

    return len(update_indices) > 0


def overlap_based_tile_merging(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    full_instance_ids: npt.NDArray,
    tile_instance_ids: npt.NDArray,
    point_indices: npt.NDArray,
    is_in_overlap: npt.NDArray,
    *,
    full_instance_probabilities: Optional[npt.NDArray] = None,
    tile_instance_probabilities: Optional[npt.NDArray] = None,
    compute_overlap_only_for_overlapping_area: bool = True,
    drop_instances_in_overlap: bool = False,
    instance_write_resolution: Literal["preserve_existing", "probability"] = "preserve_existing",
    invalid_instance_id: int = -1,
    merging_criterion: Literal["iou", "overlap_smaller"] = "overlap_smaller",
    merging_threshold: float = 0.1,
    use_soft_overlap: bool = False,
) -> npt.NDArray:
    r"""
    Merges the instance IDs of a point cloud tile with existing instance IDs for the point cloud. If the instances in
    the point cloud tile overlap with already segmented instances, these are merged. If the tile contains new instances
    for previously unsegmented areas, these are added. Overlaps between tile instances and already stored instances are
    computed based on binary masks or, optionally, a soft overlaps derived from mask probabilities. The write policy for
    points that already have an assigned instance ID can either preserve the existing assignment or update it based on
    higher mask probability.
    
    The merging approach is an extended version of the approach of the ForAINet pipeline described in `Xiang, Binbin, \
    et al. "Automated Forest Inventory: Analysis of High-Density Airborne LiDAR Point Clouds With 3D Deep Learning." \
    Remote Sensing of Environment 305 (2024): 114078. <https://doi.org/10.1016/j.rse.2024.114078>.`__

    Args:
        full_instance_ids: Instance IDs of the full point cloud. Must be consecutive and start with 0.
        tile_instance_ids: Instance IDs of the new tile, including its buffer region.
        point_indices: Indices of the points in the new tile with respect to the full point cloud.
        is_in_overlap: Boolean masking indicating which points are in regions of the tile that overlap with neighboring
            tiles.
        full_instance_probabilities: Per-point probabilities of the instances stored in :code:`full_instance_ids`. Must
            be provided if :code:`use_soft_overlap` is :code:`True`, or :code:`instance_write_resolution` is set to 
            :code:`"probability"`.
        tile_instance_probabilities: Per-point probabilities of the instances stored in :code:`tile_instance_ids`. Must
            be provided if :code:`use_soft_overlap` is :code:`True`, or :code:`instance_write_resolution` is set to 
            :code:`"probability"`.
        compute_overlap_only_for_overlapping_area: Whether the overlap between instances should be computed only for the
            area in which the point cloud tile overlaps with the existing predictions (:code:`is_in_overlap`) instead of
            for the entire point cloud. Setting this option to :code:`False` corresponds to the setting used in the
            ForAINet pipeline. Defaults to :code:`True`.
        drop_instances_in_overlap: Whether instances should be discarded if they are fully contained in the area where
            the tile overlaps with neighboring tiles. Defaults to :code:`False`.
        instance_write_resolution: Strategy for writing instance IDs to points that are already assigned to an instance
            in :code:`full_instance_ids`. :code:`"preserve_existing"`: writes only to previously unassigned points |
            :code:`"probability"`: updates points whose new instance probability is higher than the stored probability.
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Must be either zero or a negative
            number. Defaults to `-1`.
        merging_criterion: Criterion that should be used to decide whether to merge two instances: `"iou"`: the
            intersection over union of two instances is considered | `"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered. This corresponds to the setting used in the ForAINet pipeline.
        merging_threshold: Threshold value for the overlap of instances from which the instances are to be merged.
        use_soft_overlap: Whether to compute instance overlaps using mask probabilities instead of binary masks.
            Requires :code:`full_instance_probabilities` and :code:`tile_instance_probabilities`.

    Returns:
        Updated instance IDs of the full point cloud.

    Shape:
        - :attr:`full_instance_ids`: :math:`(N)`
        - :attr:`tile_instance_ids`: :math:`(N_i)`
        - :attr:`point_indices`: :math:`(N_i)`
        - :attr:`is_in_overlap`: :math:`(N_i)`
        - :attr:`full_instance_probabilities`: :math:`(N)`
        - :attr:`tile_instance_probabilities`: :math:`(N_i)`

        | where
        |
        | :math:`N` = number of points in the full point cloud
        | :math:`N_i` = number of points in the point cloud tile

    Raises:
        ValueError: If :code:`use_soft_overlap` is :code:`True` or :code:`instance_write_resolution` is
            :code:`"probability"` but :code:`full_instance_probabilities` or :code:`tile_instance_probabilities` is
            :code:`None`.
    """

    if (use_soft_overlap or instance_write_resolution == "probability") and (
        full_instance_probabilities is None or tile_instance_probabilities is None
    ):
        raise ValueError(
            "Instance probabilities must be provided when using soft overlap or probabilistic instance overlap "
            + "resolution."
        )

    max_id = full_instance_ids.max()

    if compute_overlap_only_for_overlapping_area:
        buffer_point_indices = point_indices[is_in_overlap]
        previous_instance_ids_overlap = full_instance_ids[buffer_point_indices]
        previous_instance_mask = previous_instance_ids_overlap != invalid_instance_id
        instance_size_weights = None
        if use_soft_overlap:
            instance_size_weights = cast(npt.NDArray, full_instance_probabilities)[buffer_point_indices][
                previous_instance_mask
            ]
        instance_sizes = np.bincount(
            previous_instance_ids_overlap[previous_instance_mask],
            weights=instance_size_weights,
            minlength=max_id + 1,
        )
    else:
        previous_instance_mask = full_instance_ids != invalid_instance_id
        instance_size_weights = None
        if use_soft_overlap:
            instance_size_weights = cast(npt.NDArray, full_instance_probabilities)[previous_instance_mask]
        instance_sizes = np.bincount(
            full_instance_ids[previous_instance_mask],
            weights=instance_size_weights,
            minlength=max_id + 1,
        )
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
        instance_probabilities = None
        if tile_instance_probabilities is not None:
            instance_probabilities = tile_instance_probabilities[instance_mask]

        previous_instance_ids = full_instance_ids[instance]
        if compute_overlap_only_for_overlapping_area:
            merge_area_mask = is_in_overlap[instance_mask]
            previous_instance_ids_merge_area = previous_instance_ids[merge_area_mask]
        else:
            merge_area_mask = np.ones(len(instance), dtype=bool)
            previous_instance_ids_merge_area = previous_instance_ids

        if drop_instances_in_overlap and is_in_overlap[instance_mask].all():
            continue

        # all points of the instance are already assingned
        if (previous_instance_ids != invalid_instance_id).all() and instance_write_resolution != "probability":
            continue

        if (previous_instance_ids_merge_area == invalid_instance_id).all():
            if _write_instance_ids(
                instance,
                next_instance_id,
                full_instance_ids,
                invalid_instance_id=invalid_instance_id,
                instance_probabilities=instance_probabilities if instance_write_resolution == "probability" else None,
                full_instance_probabilities=full_instance_probabilities,
            ):
                next_instance_id += 1
            continue

        merge_area_valid_mask = previous_instance_ids_merge_area != invalid_instance_id
        if use_soft_overlap:
            previous_instance_probabilities_merge_area = cast(npt.NDArray, full_instance_probabilities)[instance][
                merge_area_mask
            ]
            instance_probabilities_merge_area = instance_probabilities[merge_area_mask]  # type: ignore[index]
            intersection_weights = (
                previous_instance_probabilities_merge_area[merge_area_valid_mask]
                * instance_probabilities_merge_area[merge_area_valid_mask]
            )
            intersections = np.bincount(
                previous_instance_ids_merge_area[merge_area_valid_mask],
                weights=intersection_weights,
                minlength=max_id + 1,
            )
            overlapping_instance_ids = np.unique(previous_instance_ids_merge_area[merge_area_valid_mask])
            intersections = intersections[overlapping_instance_ids]
        else:
            overlapping_instance_ids, intersections = np.unique(previous_instance_ids_merge_area, return_counts=True)
            intersections = intersections[overlapping_instance_ids != invalid_instance_id]
            overlapping_instance_ids = overlapping_instance_ids[overlapping_instance_ids != invalid_instance_id]
            intersections = intersections.astype(np.float32)

        if compute_overlap_only_for_overlapping_area:
            if use_soft_overlap:
                current_instance_size = cast(npt.NDArray, instance_probabilities)[merge_area_mask].sum()
            else:
                current_instance_size = merge_area_mask.sum()
        else:
            if use_soft_overlap:
                current_instance_size = cast(npt.NDArray, instance_probabilities).sum()
            else:
                current_instance_size = len(instance)

        previous_instance_sizes = instance_sizes[overlapping_instance_ids].astype(np.float32)

        if merging_criterion == "overlap_smaller":
            overlap = intersections / np.minimum(previous_instance_sizes, current_instance_size)
        else:
            overlap = intersections / (previous_instance_sizes + current_instance_size - intersections)

        best_match = np.argmax(overlap)
        overlap = overlap[best_match]

        if overlap > merging_threshold:
            _write_instance_ids(
                instance,
                overlapping_instance_ids[best_match],
                full_instance_ids,
                invalid_instance_id=invalid_instance_id,
                instance_probabilities=instance_probabilities if instance_write_resolution == "probability" else None,
                full_instance_probabilities=full_instance_probabilities,
            )
        else:
            if _write_instance_ids(
                instance,
                next_instance_id,
                full_instance_ids,
                invalid_instance_id=invalid_instance_id,
                instance_probabilities=instance_probabilities if instance_write_resolution == "probability" else None,
                full_instance_probabilities=full_instance_probabilities,
            ):
                next_instance_id += 1

    full_instance_ids = cast(
        npt.NDArray,
        make_labels_consecutive(
            full_instance_ids, start_id=invalid_instance_id + 1, ignore_id=invalid_instance_id, inplace=True
        ),
    )

    return full_instance_ids
