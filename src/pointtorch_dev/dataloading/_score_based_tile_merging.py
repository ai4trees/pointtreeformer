"""Score-based merging of instance IDs from a point cloud tile with a the instance IDs from other tiles."""

__all__ = ["score_based_tile_merging"]

import logging
from typing import Dict, Literal, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
from pointtorch.operations.numpy import make_labels_consecutive, resolve_instance_overlaps
import torch

from pointtorch_dev.operations.torch import mask_matrix_nms

logger = logging.getLogger(__name__)


def score_based_tile_merging(  # pylint: disable=too-many-positional-arguments, too-many-locals, too-many-statements, too-many-branches
    full_instance_ids: npt.NDArray,
    tile_instance_ids: npt.NDArray,
    point_indices: npt.NDArray,
    is_in_buffer: npt.NDArray,
    existing_instance_scores: Dict[int, float],
    tile_instance_scores: Dict[int, float],
    min_instance_score: float,
    *,
    discard_fragment_threshold: Optional[float] = 0.3,
    invalid_instance_id: int = -1,
    matrix_nms_kernel: Literal["linear", "gaussian"] = "linear",
    device: Union[str, torch.device] = "cpu",
    resolve_overlaps: bool = True,
) -> Tuple[npt.NDArray, Dict[int, float]]:
    """
    Score-based merging of the instance IDs of a point cloud tile with existing instance IDs for the point cloud,
    similar to the approach proposed in `Xiang, Binbin, et al. "ForestFormer3D: A Unified Framework for End-to-End \
    Segmentation of Forest LiDAR 3D Point Clouds." arXiv preprint arXiv:2506.16991 (2025). \
    <https://doi.org/10.48550/arXiv.2506.16991>`__

    This merging approach works as follows: (1) Instances in the new tile that overlap with the buffer area of the tile,
    according to :code:`is_in_buffer`, are discarded. (2) Matrix-based non-maximum suppression is applied to the
    remaining instances from the new tile and the existing instances that potentially overlap with them. (3) If after
    non-maximum suppression points remain assigned to multiple instances, they are assigned to the instance with the
    highest quality score if :code:`resolve_overlaps` is :code:`True`. Newly added instances can optionally be
    discarded afterward if too much of their area is lost during this overlap resolution.

    Args:
        full_instance_ids: Existing instance IDs of the full point cloud. Must be consecutive (modified in place).
        tile_instance_ids: Instance IDs of the new tile, including its buffer region.
        point_indices: Indices of the points in the new tile with respect to the full point cloud.
        is_in_buffer: Boolean mask indicating which points are in the buffer region of the tile.
        existing_instance_scores: Quality scores of the existing instances in :code:`full_instance_ids`.
        tile_instance_scores: Quality scores of the new instances in :code:`tile_instance_ids`.
        min_instance_score: Minimum confidence score of the instances to keep after non-maximum suppression.
        discard_fragment_threshold: If not :code:`None`, newly added instances are discarded when more than this
            fraction of their points is lost during overlap resolution after merging.
        invalid_instance_id: ID assigned to points not (yet) assigned to any instance. Must be either zero or a negative
            number. Defaults to `-1`.
        matrix_nms_kernel: Kernel to be used for matrix-based non-maximum suppression: :code:`"linear"` |
            :code:`"gaussian"`.
        device: PyTorch device on which to run the matrix-based non-maximum suppression.
        resolve_overlaps: If :code:`True`, any points that remain assigned to multiple instances after non-maximum
            suppression are assigned to the instance with the highest quality score. If :code:`False`, overlapping
            points are assigned arbitrarily among the instances that contain them.

    Returns: :Tuple with the following elements:
        - Updated instance IDs for the full point cloud.
        - Dictionary containing the quality scores of the instances after merging.
    """

    min_remaining_fragment_fraction = None if discard_fragment_threshold is None else 1 - discard_fragment_threshold

    instance_ids_in_buffer = np.unique(tile_instance_ids[is_in_buffer], sorted=False)

    # consider only new instances that do not overlap with the tile buffer
    valid_mask = tile_instance_ids != invalid_instance_id
    non_buffer_valid_mask = np.logical_and(np.logical_not(is_in_buffer), valid_mask)
    instance_ids_in_tile = np.unique(tile_instance_ids[non_buffer_valid_mask])

    instance_sizes_np = np.bincount(tile_instance_ids[non_buffer_valid_mask])

    # consider only new instances that do not overlap with the tile buffer
    instance_ids_in_tile = instance_ids_in_tile[np.logical_not(np.isin(instance_ids_in_tile, instance_ids_in_buffer))]
    instance_sizes_np = instance_sizes_np[instance_ids_in_tile]

    filter_mask = np.isin(tile_instance_ids, instance_ids_in_tile)
    point_indices_filtered = point_indices[filter_mask]
    tile_instance_ids_filtered = tile_instance_ids[filter_mask]
    original_instance_sizes = {
        int(instance_id): int(size)
        for instance_id, size in zip(instance_ids_in_tile.tolist(), instance_sizes_np.tolist())
    }

    del filter_mask, valid_mask, non_buffer_valid_mask, instance_ids_in_buffer, instance_sizes_np

    new_instance_scores = existing_instance_scores.copy()

    if len(instance_ids_in_tile) == 0:
        return full_instance_ids, new_instance_scores

    overlapping_instance_ids = np.unique(full_instance_ids[point_indices_filtered])
    overlapping_instance_ids = overlapping_instance_ids[overlapping_instance_ids != invalid_instance_id]

    next_instance_id = full_instance_ids.max() + 1

    # for the merging, we consider all points that either belong to a newly predicted instance in the tile
    # or to an existing instance that overlaps with any of the new instances
    relevant_points_mask = np.zeros(len(full_instance_ids), dtype=bool)
    relevant_points_mask[point_indices_filtered] = True
    relevant_points_mask[np.isin(full_instance_ids, overlapping_instance_ids)] = True
    relevant_point_indices = np.nonzero(relevant_points_mask)[0]
    del relevant_points_mask

    instance_scores = []
    instance_sizes = []

    binary_instance_masks_1 = full_instance_ids[relevant_point_indices] == overlapping_instance_ids.reshape(-1, 1)

    for instance_id in overlapping_instance_ids:
        instance_scores.append(existing_instance_scores[instance_id])
    instance_sizes.extend(binary_instance_masks_1.sum(axis=-1))

    binary_instance_masks_2 = []

    for instance_id in instance_ids_in_tile:
        binary_mask = np.zeros(len(relevant_point_indices), dtype=bool)

        instance_point_indices = point_indices_filtered[tile_instance_ids_filtered == instance_id]
        binary_mask[np.isin(relevant_point_indices, instance_point_indices)] = True

        binary_instance_masks_2.append(torch.from_numpy(binary_mask).to(device))
        instance_scores.append(tile_instance_scores[instance_id])
        instance_sizes.append(len(instance_point_indices))

    binary_instance_masks = torch.row_stack(
        (torch.from_numpy(binary_instance_masks_1).to(device), *binary_instance_masks_2)
    )

    selected_indices_torch = None
    try:
        _, _, selected_indices_torch = mask_matrix_nms(
            binary_instance_masks,
            torch.tensor(instance_scores, dtype=torch.float, device=device),
            filter_threshold=min_instance_score,
            kernel=matrix_nms_kernel,
        )
    except torch.cuda.OutOfMemoryError:
        # the fallback is run outside the except block since the traceback keeps the GPU tensors allocated in
        # mask_matrix_nms alive
        pass

    if selected_indices_torch is None:
        logger.warning(
            "Matrix NMS for %d instances and %d points ran out of GPU memory. Falling back to CPU.",
            len(binary_instance_masks),
            len(relevant_point_indices),
        )
        binary_instance_masks = binary_instance_masks.cpu()
        torch.cuda.empty_cache()
        _, _, selected_indices_torch = mask_matrix_nms(
            binary_instance_masks,
            torch.tensor(instance_scores, dtype=torch.float),
            filter_threshold=min_instance_score,
            kernel=matrix_nms_kernel,
        )
    selected_indices = selected_indices_torch.cpu().numpy()

    resolved_overlaps = False
    # we only need to resolve overlaps if some of the new instances were accepted in non-maximum suppression
    if resolve_overlaps and (selected_indices >= len(overlapping_instance_ids)).any():
        resolved_overlaps = True
        sorting_indices = np.argsort(selected_indices)
        selected_indices = selected_indices[sorting_indices]
        instances = np.nonzero(binary_instance_masks.cpu().numpy()[selected_indices])[1]

        instances, instance_batch_indices, _, remaining_indices = resolve_instance_overlaps(
            instances, np.array(instance_sizes)[selected_indices], np.array(instance_scores)[selected_indices]
        )
        selected_indices = selected_indices[remaining_indices]

        first_index_of_new_instances = np.argmax(selected_indices >= len(overlapping_instance_ids))

    selected_mask = np.zeros(len(binary_instance_masks), dtype=bool)
    selected_mask[selected_indices] = True

    discard_existing_instance_ids = overlapping_instance_ids[~selected_mask[: len(overlapping_instance_ids)]]

    full_instance_ids[np.isin(full_instance_ids, discard_existing_instance_ids)] = invalid_instance_id
    for instance_id in discard_existing_instance_ids:
        new_instance_scores.pop(instance_id)

    selected_new_instance_ids = instance_ids_in_tile[selected_mask[len(overlapping_instance_ids) :]]

    if len(selected_new_instance_ids) == 0:
        return full_instance_ids, new_instance_scores

    if len(selected_new_instance_ids) <= len(discard_existing_instance_ids):
        new_instance_output_ids = discard_existing_instance_ids[: len(selected_new_instance_ids)]
    else:
        ids_to_add = len(selected_new_instance_ids) - len(discard_existing_instance_ids)
        new_instance_output_ids = np.concatenate(
            (
                discard_existing_instance_ids,
                np.arange(next_instance_id, next_instance_id + ids_to_add, dtype=np.int64),
            )
        )

    local_new_instance_indices_to_insert: npt.NDArray
    if resolved_overlaps:
        overwrite_mask = (
            instance_batch_indices >= first_index_of_new_instances  # pylint: disable=possibly-used-before-assignment
        )
        overwrite_indices = relevant_point_indices[instances[overwrite_mask]]
        local_new_instance_indices_to_insert = instance_batch_indices[overwrite_mask] - first_index_of_new_instances
    else:
        overwrite_mask = np.isin(tile_instance_ids_filtered, selected_new_instance_ids)
        overwrite_indices = point_indices_filtered[overwrite_mask]

        local_new_instance_indices_to_insert = make_labels_consecutive(  # type: ignore[assignment]
            tile_instance_ids_filtered[overwrite_mask], start_id=0
        )

    if min_remaining_fragment_fraction is not None and len(local_new_instance_indices_to_insert) > 0:
        inserted_instance_sizes = np.bincount(
            local_new_instance_indices_to_insert,
            minlength=len(selected_new_instance_ids),
        )
        original_sizes = np.array(
            [original_instance_sizes[int(instance_id)] for instance_id in selected_new_instance_ids],
            dtype=np.int64,
        )
        kept_new_instance_mask = inserted_instance_sizes >= original_sizes * min_remaining_fragment_fraction

        if not kept_new_instance_mask.all():
            keep_point_mask = kept_new_instance_mask[local_new_instance_indices_to_insert]

            overwrite_indices = overwrite_indices[keep_point_mask]
            local_new_instance_indices_to_insert = make_labels_consecutive(  # type: ignore[assignment]
                local_new_instance_indices_to_insert[keep_point_mask], start_id=0
            )
            selected_new_instance_ids = selected_new_instance_ids[kept_new_instance_mask]
            new_instance_output_ids = new_instance_output_ids[kept_new_instance_mask]

    full_instance_ids[overwrite_indices] = new_instance_output_ids[local_new_instance_indices_to_insert]

    for new_instance_id, old_instance_id in zip(new_instance_output_ids, selected_new_instance_ids):
        new_instance_scores[new_instance_id] = tile_instance_scores[old_instance_id]

    return full_instance_ids, new_instance_scores
