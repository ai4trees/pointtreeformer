"""Overlap-based tile merging approach from ForAINet."""

__all__ = ["for_ai_net_overlap_based_tile_merging"]

import numpy as np
import numpy.typing as npt

from pointtorch.operations.numpy import make_labels_consecutive


def for_ai_net_overlap_based_tile_merging(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    full_instance_ids: npt.NDArray,
    tile_instance_ids: npt.NDArray,
    point_indices: npt.NDArray,
    *,
    invalid_instance_id: int = -1,
    merging_threshold: float = 0.3,
) -> npt.NDArray:
    r"""
    Merges the instance IDs of a point cloud tile with existing instance IDs using the overlap-based approach from the
    ForAINet pipeline. The approach is described in |xiang2024|_.

    .. |xiang2024| replace:: Xiang, Binbin, et al. "Automated Forest Inventory: Analysis of High-Density Airborne LiDAR
        Point Clouds With 3D Deep Learning." Remote Sensing of Environment 305 (2024): 114078.
    .. _xiang2024: https://doi.org/10.1016/j.rse.2024.114078

    An instance :math:`I_\mathrm{tile}` in the new tile is matched to with an existing instance :math:`I_\mathrm{full}`
    if the following merging score is greater than :code:`merging_threshold`:

    .. math::
        IoS = \frac{|I_\mathrm{tile} \cap I_\mathrm{full}|}{\left(\min |I_\mathrm{tile}|, |I_\mathrm{full}|\right)}

    Args:
        full_instance_ids: Instance IDs of the full point cloud. The array is modified in place.
        tile_instance_ids: Instance IDs of the new tile.
        point_indices: Indices of the points in the new tile with respect to the full point cloud.
        invalid_instance_id: ID assigned to points not yet assigned to any instance. Defaults to :code:`-1`.
        merging_threshold: Threshold value for the IoS score from which a tile instance is merged with an
            existing instance. Defaults to :code:`0.3`.

    Returns:
        Updated instance IDs of the full point cloud.

    Shape:
        - :attr:`full_instance_ids`: :math:`(N)`
        - :attr:`tile_instance_ids`: :math:`(N_i)`
        - :attr:`point_indices`: :math:`(N_i)`

        | where
        |
        | :math:`N` = number of points in the full point cloud
        | :math:`N_i` = number of points in the point cloud tile
    """

    unique_instance_ids = np.unique(tile_instance_ids[tile_instance_ids != invalid_instance_id])
    mask_valid = tile_instance_ids != invalid_instance_id
    next_instance_id = max(invalid_instance_id + 1, full_instance_ids.max() + 1)

    # All valid tile points have no full-cloud label yet.
    if (full_instance_ids[point_indices[mask_valid]] <= invalid_instance_id).all():
        full_instance_ids[point_indices[mask_valid]] = (
            make_labels_consecutive(tile_instance_ids[mask_valid], start_id=0) + next_instance_id
        )
        next_instance_id += len(unique_instance_ids)
    else:
        for instance_id in unique_instance_ids:
            instance_indices = point_indices[tile_instance_ids == instance_id]
            indices_with_existing_ids = instance_indices[full_instance_ids[instance_indices] > invalid_instance_id]
            indices_without_existing_ids = instance_indices[full_instance_ids[instance_indices] <= invalid_instance_id]

            if len(indices_with_existing_ids) == 0:
                full_instance_ids[indices_without_existing_ids] = next_instance_id
                next_instance_id += 1
            elif len(indices_without_existing_ids) == 0:
                continue
            else:
                old_instance_ids = full_instance_ids[indices_with_existing_ids]
                unique_old_instance_ids = np.unique(old_instance_ids)
                max_overlap = 0.0
                matched_old_id = 0
                for old_instance_id in unique_old_instance_ids:
                    old_instance_indices = point_indices[full_instance_ids[point_indices] == old_instance_id]
                    intersection_indices = np.intersect1d(old_instance_indices, instance_indices)
                    overlap_1 = float(len(intersection_indices)) / float(len(old_instance_indices))
                    overlap_2 = float(len(intersection_indices)) / float(len(instance_indices))
                    iou = max(overlap_1, overlap_2)

                    if iou > max_overlap:
                        max_overlap = iou
                        matched_old_id = old_instance_id

                if max_overlap > merging_threshold:
                    full_instance_ids[indices_without_existing_ids] = matched_old_id
                else:
                    full_instance_ids[indices_without_existing_ids] = next_instance_id
                    next_instance_id += 1

    return full_instance_ids
