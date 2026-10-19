"""Merging of instance IDs from a point cloud tile with a the instance IDs from other tiles."""

__all__ = ["overlap_based_tile_merging"]

from typing import cast, Dict, Literal, Optional

import numpy as np
import numpy.typing as npt


def _write_instance_ids(
    indices: npt.NDArray,
    instance_id: int,
    full_instance_ids: npt.NDArray,
    is_new_instance: bool,
    invalid_instance_id: int = -1,
    *,
    discard_fragment_threshold: Optional[float] = 0.5,
    instance_write_resolution: Literal["preserve_existing", "probability"] = "preserve_existing",
    instance_probabilities: Optional[npt.NDArray] = None,
    full_instance_probabilities: Optional[npt.NDArray] = None,
) -> bool:
    """
    Writes a new instance to the instance labels for the full point cloud.

    If :code:`instance_write_resolution` is :code:`"preserve_existing"`, the instance ID is written only for points
    that are still marked with the invalid instance ID. If probabilities are additionally provided, the corresponding
    probability state is updated for these newly assigned points. If :code:`instance_write_resolution` is
    :code:`"probability"`, the instance ID is written only where the new instance has a higher probability than the
    currently stored one.

    Args:
        indices: Indices of the points of the new instance in the full point cloud.
        instance_id: Instance ID to write.
        full_instance_ids: Per-point instance IDs of the full point cloud.
        invalid_instance_id: ID assigned to points not yet assigned to any instance.
        discard_fragment_threshold: If not :code:`None`, discard new instances when more than this fraction of their
            points cannot be written because those points remain assigned to existing instances.
        instance_write_resolution: Strategy for writing the new instance to already assigned points.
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

    min_remaining_fragment_fraction = None if discard_fragment_threshold is None else 1 - discard_fragment_threshold

    if instance_write_resolution == "preserve_existing":
        update_mask = full_instance_ids[indices] <= invalid_instance_id
        update_indices = indices[update_mask]

        if (
            is_new_instance
            and min_remaining_fragment_fraction is not None
            and len(update_indices) < len(indices) * min_remaining_fragment_fraction
        ):
            return False

        full_instance_ids[update_indices] = instance_id
        if full_instance_probabilities is not None and instance_probabilities is not None:
            full_instance_probabilities[update_indices] = instance_probabilities[update_mask]
        return len(update_indices) > 0

    if full_instance_probabilities is None or instance_probabilities is None:
        raise ValueError("Instance probabilities must be provided for probability-based instance writing.")

    update_mask = instance_probabilities > full_instance_probabilities[indices]
    update_indices = indices[update_mask]

    if (
        is_new_instance
        and min_remaining_fragment_fraction is not None
        and len(update_indices) < len(indices) * min_remaining_fragment_fraction
    ):
        return False

    full_instance_ids[update_indices] = instance_id
    full_instance_probabilities[update_indices] = instance_probabilities[update_mask]

    return len(update_indices) > 0


def _compute_existing_instance_sizes(  # pylint: disable=too-many-positional-arguments
    full_instance_ids: npt.NDArray,
    full_instance_probabilities: npt.NDArray,
    point_indices: npt.NDArray,
    is_in_overlap: npt.NDArray,
    scope: Literal["overlap", "tile", "full"],
    use_soft_overlap: bool,
    max_instance_id: int,
    invalid_instance_id: int,
) -> npt.NDArray:
    """
    Computes instance sizes for already stored instances in the full point cloud.

    Args:
        full_instance_ids: Per-point instance IDs of the full point cloud.
        full_instance_probabilities: Per-point probabilities of the instances stored in
            :code:`full_instance_ids`. Used only when :code:`use_soft_overlap` is :code:`True`.
        point_indices: Indices of the points of the current tile with respect to the full point cloud.
        is_in_overlap: Boolean mask indicating which tile points in the current tile lie in regions overlapping with
            other tiles.
        scope: Point scope for the size computation: :code:`"overlap"` uses only points in regions of the current that
            overlap with other points, :code:`"tile"` uses all points of the current tile, and :code:`"full"` uses the
            whole point cloud.
        use_soft_overlap: Whether to use instance probabilities as weights instead of counting points.
        max_instance_id: Maximum valid instance ID currently expected in :code:`full_instance_ids`. Determines the
            length of the returned size array.
        invalid_instance_id: ID assigned to points that do not belong to a valid instance.

    Returns:
        Array containing the size of each existing instance ID from :code:`0` to :code:`max_instance_id`. If
        :code:`invalid_instance_id` >= 0, invalid entries up to and including :code:`invalid_instance_id` are present as
        zero-valued bins.
    """

    if scope == "overlap":
        relevant_point_indices = point_indices[is_in_overlap]
    elif scope == "full":
        relevant_point_indices = np.arange(len(full_instance_ids), dtype=np.int64)
    else:
        relevant_point_indices = point_indices

    # exclude points
    relevant_instance_ids = full_instance_ids[relevant_point_indices]
    valid_mask = relevant_instance_ids > invalid_instance_id

    instance_size_weights = None
    if use_soft_overlap:
        instance_size_weights = cast(npt.NDArray, full_instance_probabilities)[relevant_point_indices][valid_mask]

    return np.bincount(
        relevant_instance_ids[valid_mask],
        weights=instance_size_weights,
        minlength=max_instance_id + 1,
    ).astype(np.float32)


def _restrict_multiple_match_scores(
    overlap_scores: npt.NDArray,
    previous_instance_sizes_total: npt.NDArray,
    current_instance_total_size: float,
    current_containment: float,
    multiple_matches_max_containment: float,
) -> npt.NDArray:
    """
    Restricts matching scores for a local instance, potentially matching multiple global instances. The best match is
    always retained. Additional matches are kept only if the local instance is larger than its best match and only a
    sufficiently small fraction of the local instance lies in the overlap area.

    Args:
        overlap_scores: Matching score for each overlapping global instance.
        previous_instance_sizes_total: Total size of each overlapping global instance in the full point cloud.
        current_instance_total_size: Total size of the local instance.
        current_containment: Fraction of the local instance that lies in the overlap region.
        multiple_matches_max_containment: Maximum containment that still allows multiple matches.

    Returns:
        Copy of :code:`overlap_scores` with scores suppressed according to the multiple-match restrictions.
    """

    if len(overlap_scores) == 0:
        return overlap_scores

    best_idx = np.argmax(overlap_scores)
    best_score = overlap_scores[best_idx]
    is_larger_instance = current_instance_total_size > previous_instance_sizes_total[best_idx]
    restricted_scores = overlap_scores.copy()

    if is_larger_instance and current_containment <= multiple_matches_max_containment:
        restricted_scores[previous_instance_sizes_total > current_instance_total_size] = 0
        return restricted_scores

    restricted_scores[:] = 0
    restricted_scores[best_idx] = best_score
    return restricted_scores


def overlap_based_tile_merging(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements, too-many-arguments
    full_instance_ids: npt.NDArray,
    tile_instance_ids: npt.NDArray,
    point_indices: npt.NDArray,
    is_in_overlap: npt.NDArray,
    *,
    is_in_buffer: Optional[npt.NDArray] = None,
    full_instance_probabilities: Optional[npt.NDArray] = None,
    tile_instance_probabilities: Optional[npt.NDArray] = None,
    discard_buffer_threshold: Optional[float] = 0.8,
    discard_fragment_threshold: Optional[float] = 0.5,
    compute_overlap_only_for_overlapping_area: bool = True,
    min_points_per_instance: Optional[int] = None,
    instance_write_resolution: Literal["preserve_existing", "probability"] = "preserve_existing",
    invalid_instance_id: int = -1,
    merging_criterion: Literal["iou", "overlap_smaller", "iou_overlap_smaller"] = "iou",
    merging_threshold_iou: float = 0.5,
    merging_threshold_overlap_smaller: float = 0.8,
    allow_multiple_matches: bool = True,
    multiple_matches_max_containment: float = 0.7,
    overlap_smaller_use_global_size: bool = True,
    overlap_smaller_containment_attenuation: bool = True,
    overlap_smaller_containment_threshold: Optional[float] = None,
    use_soft_overlap: bool = False,
) -> npt.NDArray:
    r"""
    Merges the instance IDs of a point cloud tile with existing instance IDs for the point cloud. If the instances in
    the point cloud tile overlap with already segmented instances, these are merged. If the tile contains new instances
    for previously unsegmented areas, these are added. Overlaps between tile instances and already stored instances are
    computed based on binary masks or, optionally, a soft overlaps derived from mask probabilities. The write policy for
    points that already have an assigned instance ID can either preserve the existing assignment or update it based on
    higher mask probability. Merge decisions for a tile are evaluated against a frozen snapshot of the current full
    instance IDs and are applied afterward, so intermediate writes within the same tile do not affect later matching
    decisions from that tile.
    
    The merging approach is an extended and optimized version of the approach of the ForAINet pipeline described in
    `Xiang, Binbin, et al. "Automated Forest Inventory: Analysis of High-Density Airborne LiDAR Point Clouds With 3D \
    Deep Learning." Remote Sensing of Environment 305 (2024): 114078. <https://doi.org/10.1016/j.rse.2024.114078>.`__

    Args:
        full_instance_ids: Instance IDs of the full point cloud. Valid instance IDs must be strictly greater than
            :code:`invalid_instance_id`. Initially, the array should be filled with :code:`invalid_instance_id` to
            indicate that all points are unlabeled. Final instance IDs are not guaranteed to remain consecutive.
        tile_instance_ids: Instance IDs of the new tile, including its buffer region.
        point_indices: Indices of the points in the new tile with respect to the full point cloud.
        is_in_overlap: Boolean masking indicating which points are in regions of the tile that overlap with neighboring
            tiles.
        is_in_buffer: Boolean mask indicating which tile points belong to the tile buffer region. Must be provided if
            :code:`discard_buffer_threshold` is used.
        full_instance_probabilities: Per-point probabilities of the instances stored in :code:`full_instance_ids`. Must
            be provided if :code:`use_soft_overlap` is :code:`True`, or :code:`instance_write_resolution` is set to 
            :code:`"probability"`.
        tile_instance_probabilities: Per-point probabilities of the instances stored in :code:`tile_instance_ids`. Must
            be provided if :code:`use_soft_overlap` is :code:`True`, or :code:`instance_write_resolution` is set to 
            :code:`"probability"`.
        discard_buffer_threshold: If not :code:`None` and a positive number, buffer points are discarded before
            merging. Before discarding them, any tile instance for which more than :code:`discard_buffer_threshold` of
            its points lie in the buffer is entirely set to :code:`invalid_instance_id`. If set to :code:`None`, the
            buffer is kept. Defaults to 0.8.
        discard_fragment_threshold: If not :code:`None`, discard newly added instances when more than this fraction of
            their points cannot be written because those points are assigned to other instances during conflict
            resolution. Defaults to :code:`0.5`.
        compute_overlap_only_for_overlapping_area: Whether the overlap between instances should be computed only for the
            area in which the point cloud tile overlaps with the existing predictions (:code:`is_in_overlap`) instead of
            for the entire point cloud. Setting this option to :code:`False` corresponds to the setting used in the
            ForAINet pipeline. Defaults to :code:`True`.
        min_points_per_instance: If specified, instances with fewer than this many points are discarded after all
            merging operations of the current tile have been applied. Defaults to :code:`None`.
        instance_write_resolution: Strategy for writing instance IDs to points that are already assigned to an instance
            in :code:`full_instance_ids`. :code:`"preserve_existing"`: writes only to previously unassigned points |
            :code:`"probability"`: updates points whose new instance probability is higher than the stored probability.
        merging_criterion: Criterion that should be used to decide whether to merge two instances: `"iou"`: the
            intersection over union of two instances is considered | `"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered. This corresponds to the setting used in the ForAINet pipeline. |
            :code:`"iou_overlap_smaller"`: The maximum of the results from :code:`"iou"` and :code:`"overlap_smaller"`
            is used as the criterion.
        merging_threshold_iou: Threshold value for IoU-based matches.
        merging_threshold_overlap_smaller: Threshold value for overlap-smaller-based matches.
        allow_multiple_matches: Whether the matching should allow a new instance to merge with multiple existing
            instances if the respective values for the active merging criteria are above their thresholds. When
            multiple merge operations from the same tile touch the same original existing instances, they are
            consolidated during the deferred write stage so they end up in one shared final instance.
        multiple_matches_max_containment: Maximum containment of the current tile instances within the overlap
            computation area for which a larger tile instance is still allowed to merge with multiple smaller existing
            instances. If the current larger instance exceeds this containment, only the best single merge is kept.
        overlap_smaller_use_global_size: Whether the :code:`"overlap_smaller"` criterion should determine the
            smaller instance based on total instance size instead of only the size within the region used for overlap
            computation. If set to :code:`False`, the smaller instance is determined from the instance sizes within the
            overlap computation area, i.e. within :code:`is_in_overlap` if
            :code:`compute_overlap_only_for_overlapping_area` is :code:`True`, or otherwise within the current tile.
        overlap_smaller_containment_attenuation: Whether containment-based attenuation should be applied when
            :code:`merging_criterion` includes :code:`"overlap_smaller"`. If enabled, the
            :code:`"overlap_smaller"` score is multiplied with the containment fraction of the instance that appears
            in the denominator of that score. Only relevant if :code:`compute_overlap_only_for_overlapping_area` is
            :code:`True`. Defaults to :code:`True`.
        overlap_smaller_containment_threshold: Optional minimum containment required before an
            :code:`"overlap_smaller"` score is kept. If set to :code:`None`, no hard cutoff is applied.
        use_soft_overlap: Whether to compute instance overlaps using mask probabilities instead of binary masks.
            Requires :code:`full_instance_probabilities` and :code:`tile_instance_probabilities`.

    Returns:
        Updated instance IDs of the full point cloud.

    Shape:
        - :attr:`full_instance_ids`: :math:`(N)`
        - :attr:`tile_instance_ids`: :math:`(N_i)`
        - :attr:`point_indices`: :math:`(N_i)`
        - :attr:`is_in_overlap`: :math:`(N_i)`
        - :attr:`is_in_buffer`: :math:`(N_i)`
        - :attr:`full_instance_probabilities`: :math:`(N)`
        - :attr:`tile_instance_probabilities`: :math:`(N_i)`

        | where
        |
        | :math:`N` = number of points in the full point cloud
        | :math:`N_i` = number of points in the point cloud tile

    Raises:
        ValueError: If :code:`discard_buffer_threshold` is not :code:`None` but :code:`is_in_buffer` is :code:`None`.
        ValueError: If :code:`use_soft_overlap` is :code:`True` or :code:`instance_write_resolution` is
            :code:`"probability"` but :code:`full_instance_probabilities` or :code:`tile_instance_probabilities` is
            :code:`None`.
        ValueError: If :code:`full_instance_ids` already contains instance masks in areas that should only be covered
            by the new tile.
    """

    if (use_soft_overlap or instance_write_resolution == "probability") and (
        full_instance_probabilities is None or tile_instance_probabilities is None
    ):
        raise ValueError(
            "Instance probabilities must be provided when using soft overlap or probabilistic instance overlap "
            + "resolution."
        )
    if discard_buffer_threshold is not None and discard_buffer_threshold > 0 and is_in_buffer is None:
        raise ValueError("is_in_buffer must be provided when setting discard_buffer_threshold.")

    if discard_buffer_threshold is not None and discard_buffer_threshold > 0:
        is_in_buffer = cast(npt.NDArray, is_in_buffer)
        valid_instance_mask = tile_instance_ids != invalid_instance_id

        # discard instance masks of instances mainly contained in the buffer
        if valid_instance_mask.any():
            unique_instance_ids, instance_inverse_indices, instance_sizes = np.unique(
                tile_instance_ids[valid_instance_mask],
                return_inverse=True,
                return_counts=True,
            )
            buffer_counts = np.bincount(
                instance_inverse_indices[is_in_buffer[valid_instance_mask]],
                minlength=len(unique_instance_ids),
            )
            mainly_in_buffer_ids = unique_instance_ids[buffer_counts > discard_buffer_threshold * instance_sizes]
            tile_instance_ids[np.isin(tile_instance_ids, mainly_in_buffer_ids)] = invalid_instance_id

    reference_full_instance_ids = full_instance_ids.copy()

    max_instance_id = max(invalid_instance_id, full_instance_ids.max())

    instance_size_kwargs = {
        "full_instance_ids": reference_full_instance_ids,
        "full_instance_probabilities": full_instance_probabilities,
        "point_indices": point_indices,
        "is_in_overlap": is_in_overlap,
        "use_soft_overlap": use_soft_overlap,
        "max_instance_id": max_instance_id,
        "invalid_instance_id": invalid_instance_id,
    }

    score_scope: Literal["overlap", "tile"] = "overlap" if compute_overlap_only_for_overlapping_area else "tile"
    instance_sizes_for_score = _compute_existing_instance_sizes(
        scope=score_scope,
        **instance_size_kwargs,
    )
    if score_scope == "overlap":
        instance_sizes_overlap = instance_sizes_for_score
    else:
        instance_sizes_overlap = _compute_existing_instance_sizes(
            scope="overlap",
            **instance_size_kwargs,
        )
    instance_sizes_full = _compute_existing_instance_sizes(
        scope="full",
        **instance_size_kwargs,
    )

    next_instance_id = max_instance_id + 1

    pending_write_operations = []

    # precompute indices belonging to each instance to avoid masking inside the loop
    sorted_instance_order = np.argsort(tile_instance_ids)
    instance_start_indices = np.flatnonzero(np.diff(tile_instance_ids[sorted_instance_order])) + 1

    # if not np.logical_or(is_in_overlap, reference_full_instance_ids[point_indices] <= invalid_instance_id).all():
    #     raise ValueError("Encountered existing instances in non-overlapping areas of the tile.")

    for instance_indices in np.split(sorted_instance_order, instance_start_indices):
        instance_id = tile_instance_ids[instance_indices[0]]
        if instance_id == invalid_instance_id:
            continue
        instance = point_indices[instance_indices]
        instance_is_in_overlap = is_in_overlap[instance_indices]
        instance_probabilities = None
        if tile_instance_probabilities is not None:
            instance_probabilities = tile_instance_probabilities[instance_indices]

        previous_instance_ids = reference_full_instance_ids[instance]
        if compute_overlap_only_for_overlapping_area:
            # all points in the tile overlap region are considered for overlap computation
            merge_area_mask = np.logical_and(instance_is_in_overlap, previous_instance_ids >= invalid_instance_id)
            previous_instance_ids_merge_area = previous_instance_ids[merge_area_mask]
        else:
            merge_area_mask = np.ones(len(instance), dtype=bool)
            previous_instance_ids_merge_area = previous_instance_ids

        # all points of the instance are already assigned
        if (
            (previous_instance_ids > invalid_instance_id).all()
            and instance_write_resolution != "probability"
            and not allow_multiple_matches
        ):
            continue

        # no points of the instance are already assigned
        if (previous_instance_ids <= invalid_instance_id).all():
            pending_write_operations.append(
                {
                    "indices": instance,
                    "instance_id": next_instance_id,
                    "merge_existing_ids": np.empty((0,), dtype=np.int64),
                    "instance_probabilities": instance_probabilities,
                    "is_new_instance": True,
                }
            )
            next_instance_id += 1
            continue

        merge_area_valid_mask = previous_instance_ids_merge_area > invalid_instance_id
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
                minlength=max_instance_id + 1,
            )
            overlapping_instance_ids = np.unique(previous_instance_ids_merge_area[merge_area_valid_mask])
            intersections = intersections[overlapping_instance_ids]
        else:
            overlapping_instance_ids, intersections = np.unique(previous_instance_ids_merge_area, return_counts=True)
            intersections = intersections[overlapping_instance_ids > invalid_instance_id]
            overlapping_instance_ids = overlapping_instance_ids[overlapping_instance_ids > invalid_instance_id]
            intersections = intersections.astype(np.float32)

        if use_soft_overlap:
            current_instance_total_size = cast(npt.NDArray, instance_probabilities).sum()
            current_instance_overlap_size = cast(npt.NDArray, instance_probabilities)[instance_is_in_overlap].sum()
        else:
            current_instance_total_size = float(len(instance))
            current_instance_overlap_size = float(instance_is_in_overlap.sum())

        current_instance_size = (
            current_instance_overlap_size if compute_overlap_only_for_overlapping_area else current_instance_total_size
        )
        previous_instance_sizes = instance_sizes_for_score[overlapping_instance_ids]
        previous_instance_sizes_overlap = instance_sizes_overlap[overlapping_instance_ids]
        previous_instance_sizes_total = instance_sizes_full[overlapping_instance_ids]
        current_containment = current_instance_overlap_size / current_instance_total_size

        iou: Optional[npt.NDArray] = None
        overlap_smaller: Optional[npt.NDArray] = None
        if "overlap_smaller" in merging_criterion:
            if overlap_smaller_use_global_size:
                reference_mask = previous_instance_sizes_total > current_instance_total_size
            else:
                reference_mask = previous_instance_sizes > current_instance_size

            overlap_smaller = intersections / np.where(reference_mask, current_instance_size, previous_instance_sizes)

            if overlap_smaller_containment_threshold is not None or (
                overlap_smaller_containment_attenuation and compute_overlap_only_for_overlapping_area
            ):
                existing_containment = previous_instance_sizes_overlap / previous_instance_sizes_total
                containment = np.where(reference_mask, current_containment, existing_containment)

                if overlap_smaller_containment_threshold is not None:
                    overlap_smaller[containment < overlap_smaller_containment_threshold] = 0.0

                if overlap_smaller_containment_attenuation and compute_overlap_only_for_overlapping_area:
                    overlap_smaller = overlap_smaller * containment

            if allow_multiple_matches:
                overlap_smaller = _restrict_multiple_match_scores(
                    overlap_smaller,
                    previous_instance_sizes_total,
                    current_instance_total_size,
                    current_containment,
                    multiple_matches_max_containment,
                )

        if "iou" in merging_criterion:
            iou = intersections / (previous_instance_sizes + current_instance_size - intersections)
            if allow_multiple_matches:
                iou = _restrict_multiple_match_scores(
                    iou,
                    previous_instance_sizes_total,
                    current_instance_total_size,
                    current_containment,
                    multiple_matches_max_containment,
                )

        best_match_iou = -1
        best_match_overlap_smaller = -1

        if "overlap_smaller" in merging_criterion:
            overlap_smaller = cast(npt.NDArray, overlap_smaller)
            if len(overlap_smaller) > 0:
                matching_idx = int(np.argmax(overlap_smaller))
                if overlap_smaller[matching_idx] > merging_threshold_overlap_smaller:
                    best_match_overlap_smaller = matching_idx

        if "iou" in merging_criterion:
            iou = cast(npt.NDArray, iou)
            if len(iou) > 0:
                matching_idx = int(np.argmax(iou))
                if iou[matching_idx] > merging_threshold_iou:
                    best_match_iou = matching_idx

        if best_match_iou >= 0 or best_match_overlap_smaller >= 0:
            if best_match_iou >= 0 and best_match_overlap_smaller >= 0:
                if (
                    cast(npt.NDArray, iou)[best_match_iou]
                    >= cast(npt.NDArray, overlap_smaller)[best_match_overlap_smaller]
                ):
                    best_match = best_match_iou
                else:
                    best_match = best_match_overlap_smaller
            elif best_match_iou >= 0:
                best_match = best_match_iou
            else:
                best_match = best_match_overlap_smaller

            merged_instance_id = overlapping_instance_ids[best_match]

            merge_existing_ids = np.empty((0,), dtype=np.int64)
            if allow_multiple_matches:
                if iou is not None:
                    merge_existing_ids = np.append(
                        merge_existing_ids, overlapping_instance_ids[iou > merging_threshold_iou]
                    )
                if overlap_smaller is not None:
                    merge_existing_ids = np.append(
                        merge_existing_ids,
                        overlapping_instance_ids[overlap_smaller > merging_threshold_overlap_smaller],
                    )

                merge_existing_ids = np.unique(merge_existing_ids)

            pending_write_operations.append(
                {
                    "indices": instance,
                    "instance_id": merged_instance_id,
                    "merge_existing_ids": merge_existing_ids,
                    "instance_probabilities": instance_probabilities,
                    "is_new_instance": False,
                }
            )
        else:
            pending_write_operations.append(
                {
                    "indices": instance,
                    "instance_id": next_instance_id,
                    "merge_existing_ids": np.empty((0,), dtype=np.int64),
                    "instance_probabilities": instance_probabilities,
                    "is_new_instance": True,
                }
            )
            next_instance_id += 1

    # mapping of original instance IDs in full_instance_ids to updated instance IDs after merging
    existing_ids_to_updated_ids: Dict[int, int] = {}
    for operation in pending_write_operations:
        merge_existing_ids = cast(npt.NDArray, operation["merge_existing_ids"])
        merged_instance_id = cast(int, operation["instance_id"])

        claimed_existing_ids = merge_existing_ids
        if invalid_instance_id < merged_instance_id <= max_instance_id:
            claimed_existing_ids = np.append(claimed_existing_ids, merged_instance_id)
        claimed_existing_ids = np.unique(claimed_existing_ids)

        if len(claimed_existing_ids) > 0:
            current_updated_ids = {
                existing_ids_to_updated_ids.get(int(existing_id), int(existing_id))
                for existing_id in claimed_existing_ids
            }
            new_merged_id = min(current_updated_ids)

            for existing_id, updated_id in list(existing_ids_to_updated_ids.items()):
                if updated_id in current_updated_ids:
                    existing_ids_to_updated_ids[existing_id] = new_merged_id

            for existing_id in claimed_existing_ids:  # type: ignore[assignment]
                existing_ids_to_updated_ids[existing_id] = new_merged_id

            current_updated_ids_array = np.fromiter(current_updated_ids, dtype=np.int64)
            full_instance_ids[np.isin(full_instance_ids, current_updated_ids_array)] = new_merged_id
            merged_instance_id = new_merged_id

        _write_instance_ids(
            cast(npt.NDArray, operation["indices"]),
            merged_instance_id,
            full_instance_ids,
            operation["is_new_instance"],
            invalid_instance_id=invalid_instance_id,
            discard_fragment_threshold=discard_fragment_threshold,
            instance_write_resolution=instance_write_resolution,
            instance_probabilities=cast(Optional[npt.NDArray], operation["instance_probabilities"]),
            full_instance_probabilities=full_instance_probabilities,
        )

    if min_points_per_instance is not None:
        unique_instance_ids, instance_sizes = np.unique(
            full_instance_ids[full_instance_ids > invalid_instance_id],
            return_counts=True,
        )
        too_small_ids = unique_instance_ids[instance_sizes < min_points_per_instance]
        full_instance_ids[np.isin(full_instance_ids, too_small_ids)] = invalid_instance_id

    processed_indices_without_instances = point_indices[full_instance_ids[point_indices] < invalid_instance_id]
    full_instance_ids[processed_indices_without_instances] = invalid_instance_id

    return full_instance_ids
