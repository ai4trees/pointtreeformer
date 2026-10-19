"""Merging of instance IDs from a point cloud tile with a the instance IDs from other tiles."""  # pylint: disable=too-many-lines

__all__ = ["overlap_based_tile_merging", "InstanceMergeIndex"]

from typing import Any, cast, Dict, Literal, Optional, Set

import numpy as np
import numpy.typing as npt


class InstanceMergeIndex:
    """
    Tracks, for each active instance ID currently present in a full-point-cloud instance array, the indices and size of
    the points assigned to it.

    Without this index, computing the total size of an existing instance or relabeling points of instances that are
    consolidated during merging requires scanning the entire point cloud. Since :func:`overlap_based_tile_merging` is
    called once per tile, such scans make merging cost grow with both the number of tiles and the point cloud size.
    This index instead keeps track of exactly which points belong to which instance, so that those operations only
    touch the (much smaller) set of points that actually belong to the instances involved.

    The two backing dictionaries are typically owned by the caller (e.g. as part of a tile merger's per-point-cloud
    state) so that the index persists across repeated calls to :func:`overlap_based_tile_merging` for the same point
    cloud as new tiles are merged in. The index must be kept in sync with the instance array it describes.

    Args:
        point_indices: Mapping from instance ID to the indices (w.r.t. the full point cloud) of the points currently
            assigned to it. Typically starts out empty and is populated as instances are written.
        weighted_sizes: Mapping from instance ID to its size, weighted by per-point probabilities, as used for soft
            overlap computations. Only populated when weights are passed to :meth:`apply_write`.
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Defaults to `-1`.
    """

    def __init__(
        self,
        point_indices: Dict[int, npt.NDArray],
        weighted_sizes: Dict[int, float],
        invalid_instance_id: int = -1,
    ):
        self._point_indices = point_indices
        self._weighted_sizes = weighted_sizes
        self._invalid_instance_id = invalid_instance_id

    def point_count(self, instance_id: int) -> int:
        """
        Returns:
            The current number of points assigned to :code:`instance_id` (`0` if it does not exist).
        """

        return len(self._point_indices.get(int(instance_id), ()))

    def instance_sizes(self, instance_ids: npt.NDArray, use_soft_overlap: bool) -> npt.NDArray:
        """
        Args:
            instance_ids: Instance IDs for which to look up the current size.
            use_soft_overlap: Whether to return the probability-weighted size instead of the raw point count.

        Returns:
            The current size of each of the given instance IDs (`0` for instance IDs that do not exist).

        Shape:
            - :attr:`instance_ids`: :math:`(I)`
            - Output: :math:`(I)`
        """

        if use_soft_overlap:
            return np.array(
                [self._weighted_sizes.get(int(instance_id), 0.0) for instance_id in instance_ids], dtype=np.float32
            )
        return np.array([self.point_count(instance_id) for instance_id in instance_ids], dtype=np.float32)

    def apply_write(
        self,
        update_indices: npt.NDArray,
        previous_owner_ids: npt.NDArray,
        new_instance_id: int,
        *,
        previous_weights: Optional[npt.NDArray] = None,
        new_weights: Optional[npt.NDArray] = None,
    ) -> Set[int]:
        """
        Updates the index for a set of points that has just been (re-)written to :code:`new_instance_id`.

        Args:
            update_indices: Indices (w.r.t. the full point cloud) of the points that were written.
            previous_owner_ids: Instance IDs that :code:`update_indices` were assigned to before the write (may include
                :code:`invalid_instance_id` or smaller for previously unassigned points).
            new_instance_id: New instance ID that was written to :code:`update_indices`.
            previous_weights: Per-point probabilities of :code:`update_indices` before the write. Only needed when
                weighted sizes are tracked.
            new_weights: Per-point probabilities of :code:`update_indices` after the write. Only needed when weighted
                sizes are tracked.

        Returns:
            Instance IDs whose size may have changed because of this write. This includes :code:`new_instance_id` plus,
            in probability-based write resolution, any instance IDs that lost points to it. Callers that need to detect
            instances that dropped below a minimum size (e.g. :code:`min_points_per_instance`) must check these IDs.

        Shape:
            - :attr:`update_indices`: :math:`(N)`
            - :attr:`previous_owner_ids`: :math:`(N)`
            - :attr:`previous_weights`: :math:`(N)`
            - :attr:`new_weights`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points written
        """

        if len(update_indices) == 0:
            return set()

        affected_instance_ids = {int(new_instance_id)}

        valid_previous_owner_mask = previous_owner_ids > self._invalid_instance_id
        if valid_previous_owner_mask.any():
            previously_owned_indices = update_indices[valid_previous_owner_mask]
            previous_owner_ids_valid = previous_owner_ids[valid_previous_owner_mask]
            previously_owned_weights = (
                previous_weights[valid_previous_owner_mask] if previous_weights is not None else None
            )

            for owner_id in np.unique(previous_owner_ids_valid):
                owner_mask = np.flatnonzero(previous_owner_ids_valid == owner_id)
                self._remove(
                    int(owner_id),
                    previously_owned_indices[owner_mask],
                    previously_owned_weights[owner_mask] if previously_owned_weights is not None else None,
                )
                affected_instance_ids.add(int(owner_id))

        self._add(int(new_instance_id), update_indices, new_weights)

        return affected_instance_ids

    def merge(self, instance_ids: npt.NDArray, new_id: int) -> npt.NDArray:
        """
        Consolidates the given instance IDs into one, keyed by :code:`new_id`.

        Args:
            instance_ids: Instance IDs to consolidate. May or may not include :code:`new_id` itself.
            new_id: Instance ID under which the consolidated instance is kept.

        Returns:
            Indices (w.r.t. the full point cloud) of the points that were previously assigned to an instance ID
            other than :code:`new_id` and therefore need to be relabeled to :code:`new_id` in the full-point-cloud
            instance array.

        Shape:
            - :attr:`instance_ids`: :math:`(I)`
            - Output: :math:`(N)`

            | where
            |
            | :math:`I` = number of instances
            | :math:`N` = number of points that need to be relabeled
        """

        new_id = int(new_id)
        point_index_parts = [self._point_indices.pop(new_id, np.empty((0,), dtype=np.int64))]
        weighted_size = self._weighted_sizes.pop(new_id, 0.0)
        to_relabel = []

        for raw_id in instance_ids:
            instance_id = int(raw_id)
            if instance_id == new_id:
                continue

            indices = self._point_indices.pop(instance_id, None)
            weighted_size += self._weighted_sizes.pop(instance_id, 0.0)

            if indices is not None and len(indices) > 0:
                point_index_parts.append(indices)
                to_relabel.append(indices)

        merged_indices = point_index_parts[0] if len(point_index_parts) == 1 else np.concatenate(point_index_parts)

        if len(merged_indices) > 0:
            self._point_indices[new_id] = merged_indices
            self._weighted_sizes[new_id] = weighted_size

        return np.concatenate(to_relabel) if len(to_relabel) > 0 else np.empty((0,), dtype=np.int64)

    def discard(self, instance_ids: npt.NDArray) -> npt.NDArray:
        """
        Removes the given instance IDs from the index.

        Args:
            instance_ids: Instance IDs to discard.

        Returns:
            Indices (w.r.t. the full point cloud) of the points that were assigned to the discarded instance IDs and
            therefore need to be reset (e.g. to :code:`invalid_instance_id`) in the full-point-cloud instance array.

        Shape:
            - :attr:`instance_ids`: :math:`(I)`
            - Output: :math:`(N)`

            | where
            |
            | :math:`N` = number of points belonging to the discarded instances
        """

        all_indices = []
        for raw_id in instance_ids:
            instance_id = int(raw_id)
            indices = self._point_indices.pop(instance_id, None)
            self._weighted_sizes.pop(instance_id, None)
            if indices is not None and len(indices) > 0:
                all_indices.append(indices)

        return np.concatenate(all_indices) if len(all_indices) > 0 else np.empty((0,), dtype=np.int64)

    def _add(self, instance_id: int, indices: npt.NDArray, weights: Optional[npt.NDArray]) -> None:
        """
        Adds points to an instance, creating it if it does not exist yet.

        Args:
            instance_id: Instance ID to add the points to.
            indices: Indices (w.r.t. the full point cloud) of the points to add.
            weights: Per-point probabilities of :code:`indices`, used to update the weighted size. If :code:`None`,
                the weighted size is left untouched.

        Shape:
            - :attr:`indices`: :math:`(N)`
            - :attr:`weights`: :math:`(N)`

            | where
            |
            | :math:`N` = number of points added
        """

        if len(indices) == 0:
            return

        existing = self._point_indices.get(instance_id)
        self._point_indices[instance_id] = indices.copy() if existing is None else np.concatenate([existing, indices])

        if weights is not None:
            self._weighted_sizes[instance_id] = self._weighted_sizes.get(instance_id, 0.0) + float(weights.sum())

    def _remove(self, instance_id: int, indices: npt.NDArray, weights: Optional[npt.NDArray]) -> None:
        """
        Removes points from an instance, dropping it from the index entirely once it has no points left.

        Args:
            instance_id: Instance ID to remove the points from. If it does not exist (or has no points), this is a
                no-op.
            indices: Indices (w.r.t. the full point cloud) of the points to remove.
            weights: Per-point probabilities of :code:`indices` right before removal, used to update the weighted
                size. If :code:`None`, the weighted size is left untouched.

        Shape:
            - :attr:`indices`: :math:`(N_r)`
            - :attr:`weights`: :math:`(N_r)`

            | where
            |
            | :math:`N_r` = number of points removed
        """

        existing = self._point_indices.get(instance_id)
        if existing is None or len(existing) == 0 or len(indices) == 0:
            return

        remaining = existing[~np.isin(existing, indices)]

        if weights is not None and instance_id in self._weighted_sizes:
            self._weighted_sizes[instance_id] = max(0.0, self._weighted_sizes[instance_id] - float(weights.sum()))

        if len(remaining) == 0:
            self._point_indices.pop(instance_id, None)
            self._weighted_sizes.pop(instance_id, None)
        else:
            self._point_indices[instance_id] = remaining


def _write_instance_ids(  # pylint: disable=too-many-arguments, too-many-locals
    indices: npt.NDArray,
    instance_id: int,
    full_instance_ids: npt.NDArray,
    is_new_instance: bool,
    invalid_instance_id: int = -1,
    *,
    discard_fragment_threshold: Optional[float] = 0.7,
    instance_write_resolution: Literal["preserve_existing", "probability"] = "preserve_existing",
    instance_probabilities: Optional[npt.NDArray] = None,
    full_instance_probabilities: Optional[npt.NDArray] = None,
    instance_index: Optional[InstanceMergeIndex] = None,
) -> Optional[Set[int]]:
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
        is_new_instance: Boolean indicating whether the indices represent a new instance or a fragment added to an
            existing instance.
        invalid_instance_id: ID assigned to points not yet assigned to any instance.
        discard_fragment_threshold: If not :code:`None`, discard new instances when more than this fraction of their
            points cannot be written because those points remain assigned to existing instances.
        instance_write_resolution: Strategy for writing the new instance to already assigned points.
        instance_probabilities: Probabilities of the new instance for the points specified by :code:`indices`.
        full_instance_probabilities: Per-point probabilities of the existing instances currently stored in
            :code:`full_instance_ids`.
        instance_index: If given, is updated in place to reflect the write, so that it stays in sync with
            :code:`full_instance_ids`.

    Returns:
        If :code:`instance_index` is given, the instance IDs whose size may have changed because of this write
        (empty if nothing was written). :code:`None` if :code:`instance_index` is :code:`None`.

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
            return set() if instance_index is not None else None

        previous_owner_ids = full_instance_ids[update_indices]
        previous_weights = (
            full_instance_probabilities[update_indices] if full_instance_probabilities is not None else None
        )
        new_weights = instance_probabilities[update_mask] if instance_probabilities is not None else None

        full_instance_ids[update_indices] = instance_id
        if full_instance_probabilities is not None and new_weights is not None:
            full_instance_probabilities[update_indices] = new_weights

        if instance_index is not None:
            return instance_index.apply_write(
                update_indices,
                previous_owner_ids,
                instance_id,
                previous_weights=previous_weights,
                new_weights=new_weights,
            )

        return None

    if full_instance_probabilities is None or instance_probabilities is None:
        raise ValueError("Instance probabilities must be provided for probability-based instance writing.")

    update_mask = instance_probabilities > full_instance_probabilities[indices]
    update_indices = indices[update_mask]

    if (
        is_new_instance
        and min_remaining_fragment_fraction is not None
        and len(update_indices) < len(indices) * min_remaining_fragment_fraction
    ):
        return set() if instance_index is not None else None

    previous_owner_ids = full_instance_ids[update_indices]
    previous_weights = full_instance_probabilities[update_indices]
    new_weights = instance_probabilities[update_mask]

    full_instance_ids[update_indices] = instance_id
    full_instance_probabilities[update_indices] = new_weights

    if instance_index is not None:
        return instance_index.apply_write(
            update_indices, previous_owner_ids, instance_id, previous_weights=previous_weights, new_weights=new_weights
        )

    return None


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
        scope: Point scope for the size computation: :code:`"overlap"` uses only points in regions of the current tile
            that overlap with existing neighboring tiles, :code:`"tile"` uses all points of the current tile, and
            :code:`"full"` uses the whole point cloud.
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
    Restricts matching scores for a local instance, potentially matching multiple global instances. The best match
    is always retained. Additional matches are kept only if the local instance is larger than its best match and only a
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


def _initialize_instance_merge_state(
    full_instance_ids: npt.NDArray,
    full_instance_probabilities: Optional[npt.NDArray],
    invalid_instance_id: int,
) -> Dict[str, Any]:
    """
    Builds an :code:`instance_merge_state` dict (see :func:`overlap_based_tile_merging`) that reflects the instances
    already present in :code:`full_instance_ids`.

    Args:
        full_instance_ids: Instance IDs of the full point cloud to build the state from.
        full_instance_probabilities: Per-point probabilities of the instances stored in :code:`full_instance_ids`.
            If :code:`None`, the returned :code:`"weighted_sizes"` mapping is left empty.
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Instance IDs less than or
            equal to this value are not included in the returned state.

    Returns:
        An :code:`instance_merge_state` dict with the following keys:

        - :code:`"point_indices"` (:code:`Dict[int, npt.NDArray]`): Maps each instance ID present in
          :code:`full_instance_ids` to the indices (w.r.t. the full point cloud) of the points assigned to it.
        - :code:`"weighted_sizes"` (:code:`Dict[int, float]`): Maps each instance ID to the sum of its per-point
          probabilities from :code:`full_instance_probabilities`. Empty if :code:`full_instance_probabilities` is
          :code:`None`.

    Shape:
        - :attr:`full_instance_ids`: :math:`(N)`
        - :attr:`full_instance_probabilities`: :math:`(N)`

        | where
        |
        | :math:`N` = number of points in the full point cloud
    """

    point_indices: Dict[int, npt.NDArray] = {}
    weighted_sizes: Dict[int, float] = {}
    for instance_id in np.unique(full_instance_ids):
        if instance_id <= invalid_instance_id:
            continue
        instance_indices = np.flatnonzero(full_instance_ids == instance_id)
        point_indices[int(instance_id)] = instance_indices
        if full_instance_probabilities is not None:
            weighted_sizes[int(instance_id)] = float(full_instance_probabilities[instance_indices].sum())

    return {"point_indices": point_indices, "weighted_sizes": weighted_sizes}


def overlap_based_tile_merging(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements, too-many-arguments
    full_instance_ids: npt.NDArray,
    tile_instance_ids: npt.NDArray,
    point_indices: npt.NDArray,
    is_in_overlap: npt.NDArray,
    *,
    is_in_buffer: Optional[npt.NDArray] = None,
    full_instance_probabilities: Optional[npt.NDArray] = None,
    tile_instance_probabilities: Optional[npt.NDArray] = None,
    compute_overlap_only_for_overlapping_area: bool = True,
    discard_buffer_threshold: Optional[float] = 0.5,
    discard_fragment_threshold: Optional[float] = 0.7,
    instance_write_resolution: Literal["preserve_existing", "probability"] = "preserve_existing",
    invalid_instance_id: int = -1,
    merging_criterion: Literal["iou", "overlap_smaller", "iou_overlap_smaller"] = "overlap_smaller",
    merging_threshold_iou: float = 0.5,
    merging_threshold_overlap_smaller: float = 0.7,
    min_points_per_instance: Optional[int] = None,
    allow_multiple_matches: bool = True,
    multiple_matches_max_containment: float = 0.7,
    overlap_smaller_use_global_size: bool = True,
    overlap_smaller_containment_attenuation: bool = False,
    overlap_smaller_containment_threshold: Optional[float] = 0.2,
    use_soft_overlap: bool = False,
    instance_merge_state: Optional[Dict[str, Any]] = None,
) -> npt.NDArray:
    r"""
    Merges the local instance IDs of a point cloud tile with existing global instance IDs for the point cloud. If the
    local instances in the tile overlap with existing global instances, these are merged. If the tile contains new
    instances for previously unsegmented areas, these are added to the set of global instances. Overlaps between local
    and global instances are computed based on binary masks or, optionally, soft overlaps derived from mask
    probabilities. The write policy for points that already have an assigned global instance ID can either preserve the
    existing assignment or update it based on higher mask probability. Merge decisions for a tile are evaluated against
    a frozen snapshot of the global instance IDs and are applied afterward, so matching decisions for instances with the
    same tile are independent.
    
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
        compute_overlap_only_for_overlapping_area: Whether the overlap between local and global instances should be
            computed only for the area in which the point cloud tile overlaps with the existing predictions
            (:code:`is_in_overlap`) instead of for the entire tile. Setting this option to :code:`False` corresponds to
            the setting used in the ForAINet pipeline. Defaults to :code:`True`.
        discard_buffer_threshold: If not :code:`None` and a positive number, local instances for which more than
            :code:`discard_buffer_threshold` of are discarded. If set to :code:`None`, all local instances in the buffer
            are kept. Defaults to :code:`0.5`.
        discard_fragment_threshold: If not :code:`None` and a positive number, instances newly added to the set of
            global instances are discarded when more than this fraction of their points cannot be written because those
            points are assigned to other instances during conflict resolution. Defaults to :code:`0.7`.
        instance_write_resolution: Strategy for writing instance IDs to points that are already assigned to an instance
            in :code:`full_instance_ids`. :code:`"preserve_existing"`: writes only to previously unassigned points |
            :code:`"probability"`: updates points whose new instance probability is higher than the stored probability.
            Defaults to :code:`"preserve_existing"`.
        merging_criterion: Criterion that should be used to decide whether to merge two instances: `"iou"`: the
            intersection over union of two instances is considered | `"overlap_smaller"`: the overlap with the
            smaller of the two instances is considered. This corresponds to the setting used in the ForAINet pipeline. |
            :code:`"iou_overlap_smaller"`: The maximum of the results from :code:`"iou"` and :code:`"overlap_smaller"`
            is used as the criterion. Defaults to :code:`"overlap_smaller"`.
        merging_threshold_iou: Threshold value for IoU-based matches. Defaults to :code:`0.5`.
        merging_threshold_overlap_smaller: Threshold value for overlap-smaller-based matches. Defaults to
            :code:`0.7`.
        min_points_per_instance: If specified, instances with fewer than this many points are discarded after all
            merging operations of the current tile have been applied. Defaults to :code:`None`.
        allow_multiple_matches: Whether the matching should allow a local instance to merge with multiple global
            instances if the respective values for the active merging criteria are above their thresholds. A local
            instance in the current tile is only allowed to match multiple global instances if it is larger than its
            best-matching global instance. When multiple merge operations from the same tile touch the same global
            instances, they are consolidated during the deferred write stage so they end up in one shared instance.
        multiple_matches_max_containment: Maximum containment to allow a local instance to match with multiple global
            instances. The containment refers to the fraction of a local instance contained in the overlap area. If the
            local instance exceeds this containment, only the best single merge is kept. The idea behind this criterion
            is to allow multiple matches only when the local instance introduces sufficiently new spatial context.
        overlap_smaller_use_global_size: Whether the :code:`"overlap_smaller"` criterion should determine the
            smaller instance based on total instance size instead of only the size within the overlap region. If set to
            :code:`False`, the smaller instance is determined from the instance sizes within the overlap region,
            determined by :code:`is_in_overlap`.
        overlap_smaller_containment_attenuation: Whether containment-based attenuation should be applied when
            :code:`merging_criterion` includes :code:`"overlap_smaller"`. If enabled, the
            :code:`"overlap_smaller"` score is multiplied with the containment fraction of the instance that appears
            in the denominator of that score. Only relevant if :code:`compute_overlap_only_for_overlapping_area` is
            :code:`True`. Defaults to :code:`False`.
        overlap_smaller_containment_threshold: Minimum containment of the smaller instance required for matches based on
            the :code:`"overlap_smaller"` criterion. The containment refers to the fraction of instance points contained
            in the overlap region of the current tile. This criterion prevents spurios matches when only a small
            fragment of an instance is contained in the overlap region. Defaults to :code:`0.2`.
        use_soft_overlap: Whether to compute instance overlaps using mask probabilities instead of binary masks.
            Requires :code:`full_instance_probabilities` and :code:`tile_instance_probabilities`. Defaults to
            :code:`False`.
        instance_merge_state: If given, is used to build (and is updated in place with) an :class:`InstanceMergeIndex`
            that avoids scanning the entire point cloud for instance sizes and for relabeling instances that get
            consolidated during merging. Passing the same dictionary across repeated calls for the same point cloud
            (e.g. once per tile) lets the index persist and keeps merging cost independent of the point cloud size. If
            an empty dictionary is passed, the dictionary is initialized from the instances already present in
            :code:`full_instance_ids`. From then on, it holds the following keys, owned and mutated by
            :class:`InstanceMergeIndex` (callers should not modify them between calls):

            - :code:`"point_indices"` (:code:`Dict[int, npt.NDArray]`): Maps each instance ID to the indices (w.r.t.
              the full point cloud) of the points currently assigned to it.
            - :code:`"weighted_sizes"` (:code:`Dict[int, float]`): Maps each instance ID to its probability-weighted
              size, as used when :code:`use_soft_overlap` is :code:`True`. Populated only in that case.

            Defaults to :code:`None`, which means that instance sizes are recomputed from :code:`full_instance_ids`
            on every call.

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

    instance_index: Optional[InstanceMergeIndex] = None
    if instance_merge_state is not None:
        if "point_indices" not in instance_merge_state:
            instance_merge_state.update(
                _initialize_instance_merge_state(full_instance_ids, full_instance_probabilities, invalid_instance_id)
            )
        instance_index = InstanceMergeIndex(
            instance_merge_state["point_indices"],
            instance_merge_state.setdefault("weighted_sizes", {}),
            invalid_instance_id=invalid_instance_id,
        )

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
    # when an instance index is available, per-instance total sizes are looked up from it (O(1) per instance)
    # instead of being recomputed from the full point cloud on every call
    instance_sizes_full: Optional[npt.NDArray] = None
    touched_instance_ids: Optional[Set[int]] = None
    if instance_index is None:
        instance_sizes_full = _compute_existing_instance_sizes(
            scope="full",
            **instance_size_kwargs,
        )
    else:
        touched_instance_ids = set()

    next_instance_id = max_instance_id + 1

    pending_write_operations = []

    # precompute indices belonging to each instance to avoid masking inside the loop
    sorted_instance_order = np.argsort(tile_instance_ids)
    instance_start_indices = np.flatnonzero(np.diff(tile_instance_ids[sorted_instance_order])) + 1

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
            merge_area_mask = instance_is_in_overlap
        else:
            merge_area_mask = np.ones(len(instance), dtype=bool)
        previous_instance_ids_merge_area = previous_instance_ids[merge_area_mask]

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

        if use_soft_overlap:
            merge_area_valid_mask = previous_instance_ids_merge_area > invalid_instance_id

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

        iou: Optional[npt.NDArray] = None
        overlap_smaller: Optional[npt.NDArray] = None
        if instance_index is not None:
            previous_instance_sizes_total = instance_index.instance_sizes(overlapping_instance_ids, use_soft_overlap)
        else:
            previous_instance_sizes_total = cast(npt.NDArray, instance_sizes_full)[overlapping_instance_ids]
        current_containment = current_instance_overlap_size / current_instance_total_size

        if "overlap_smaller" in merging_criterion:
            if overlap_smaller_use_global_size:
                reference_mask = previous_instance_sizes_total >= current_instance_total_size
            else:
                reference_mask = previous_instance_sizes >= current_instance_size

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
            if instance_index is not None:
                relabel_indices = instance_index.merge(current_updated_ids_array, new_merged_id)
                full_instance_ids[relabel_indices] = new_merged_id
            else:
                full_instance_ids[np.isin(full_instance_ids, current_updated_ids_array)] = new_merged_id
            merged_instance_id = new_merged_id

        affected_instance_ids = _write_instance_ids(
            cast(npt.NDArray, operation["indices"]),
            merged_instance_id,
            full_instance_ids,
            operation["is_new_instance"],
            invalid_instance_id=invalid_instance_id,
            discard_fragment_threshold=discard_fragment_threshold,
            instance_write_resolution=instance_write_resolution,
            instance_probabilities=cast(Optional[npt.NDArray], operation["instance_probabilities"]),
            full_instance_probabilities=full_instance_probabilities,
            instance_index=instance_index,
        )
        if affected_instance_ids is not None:
            touched_instance_ids = cast(Set[int], touched_instance_ids)
            touched_instance_ids.update(affected_instance_ids)

    if min_points_per_instance is not None:
        if instance_index is not None:
            touched_instance_ids = cast(Set[int], touched_instance_ids)
            too_small_ids = np.array(
                [
                    instance_id
                    for instance_id in touched_instance_ids
                    if instance_index.point_count(instance_id) < min_points_per_instance
                ],
                dtype=np.int64,
            )
            reset_indices = (
                instance_index.discard(too_small_ids) if len(too_small_ids) > 0 else np.empty((0,), dtype=np.int64)
            )
        else:
            unique_instance_ids, instance_sizes = np.unique(
                full_instance_ids[full_instance_ids > invalid_instance_id],
                return_counts=True,
            )
            too_small_ids = unique_instance_ids[instance_sizes < min_points_per_instance]
            reset_indices = np.flatnonzero(np.isin(full_instance_ids, too_small_ids))

        full_instance_ids[reset_indices] = invalid_instance_id
        if full_instance_probabilities is not None:
            full_instance_probabilities[reset_indices] = 0

    processed_indices_without_instances = point_indices[full_instance_ids[point_indices] < invalid_instance_id]
    full_instance_ids[processed_indices_without_instances] = invalid_instance_id

    return full_instance_ids
