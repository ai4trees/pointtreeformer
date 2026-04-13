"""Matrix non-maximum suppression for instance segmentation masks."""

__all__ = ["mask_matrix_nms"]

from typing import Literal, Optional, Tuple

import torch


def mask_matrix_nms(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    masks: torch.Tensor,
    scores: torch.Tensor,
    *,
    filter_threshold: Optional[float] = None,
    max_instances_before_nms: Optional[int] = None,
    max_instances_after_nms: Optional[int] = None,
    kernel: Literal["linear", "gaussian"] = "gaussian",
    sigma: float = 2.0,
    mask_areas: Optional[torch.Tensor] = None,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Matrix non-maximum suppression (NMS) for instance masks.

    This function implements a matrix-based non-maximum suppression algorithm for instance segmentation tasks. It
    processes overlapping instance masks by computing an IoU (Intersection over Union) matrix and applying score decay
    to redundant predictions.

    The method works by:
    1. Computing the IoU between all pairs of masks
    2. For overlapping masks, a decay factor based on the IoU is computed
    3. Using the decay factor to reduce scores of lower confidence predictions that overlap with higher confidence ones
    4. Filtering and sorting the results based on the updated scores

    Args:
        masks: Predicted mask for each instance.
        scores: Confidence scores for each instance.
        filter_threshold: Score threshold to filter masks after matrix NMS. Defaults to :code:`None` (no filtering).
        max_instances_before_nms: Maximum number of instances to keep before matrix NMS. Defaults to :code:`None` (no
            limit). If specified, only the top-k scoring instances are considered for NMS.
        max_instances_after_nms: Maximum number of instances to keep after NMS. Defaults to :code:`None` (no limit).
            If specified, only the top-k scoring instances are returned after NMS.
        kernel: Type of decay kernel to use: :code:`"linear"` or `"gaussian"`.
        sigma: Standard deviation parameter for Gaussian kernel. Defaults to :math:`2.0`.
        mask_areas: Pre-computed sum of each mask. If set to :code:`None`, will be computed from masks.
        eps: Small value to avoid divisions by zero.

    Returns: A tuple with the following elements:
        - scores: Updated confidence scores after NMS
        - masks: Remaining masks after NMS
        - selected_mask_indices: Indices of the remaining masks in input masks

    Shape:
        - :attr:`masks`: :math:`(I, N)`
        - :attr:`scores`: :math:`(I)`
        - :attr:`mask_areas`: :math:`(I)`
        - Output:
            - :attr:`scores`: :math:`(I')`
            - :attr:`masks`: :math:`(I', N)`
            - :attr:`selected_mask_indices`: :math:`(I')`
          | where
          |
          | :math:`I` = number of input instances
          | :math:`I'` = number of remaining instances after NMS
          | :math:`N` = number of points

    Raises:
        ValueError: If lengths of :code:`masks` and :code:`scores` do not match.
        ValueError: If lengths of :code:`masks` and :code:`mask_areas` do not match.
        ValueError: If an unsupported kernel type is specified.
    """
    if not len(masks) == len(scores):
        raise ValueError("Length of masks and scores must match.")

    if len(masks) == 0:
        return (scores, masks, torch.tensor([], dtype=torch.long, device=masks.device))

    if mask_areas is not None and len(masks) != len(mask_areas):
        raise ValueError("Length of masks and mask_areas must match.")

    previous_matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    masks = masks.float()
    scores = scores.float()

    non_empty_mask_indices = torch.nonzero(masks.sum(1) > 0, as_tuple=False).flatten()

    if len(non_empty_mask_indices) == 0:
        return (
            torch.empty((0,), device=scores.device, dtype=scores.dtype),
            torch.empty((0, masks.shape[1]), device=masks.device, dtype=masks.dtype),
            torch.tensor([], dtype=torch.long, device=masks.device),
        )

    masks = masks[non_empty_mask_indices]
    scores = scores[non_empty_mask_indices]

    if mask_areas is None:
        mask_areas = masks.sum(1).float()
    else:
        mask_areas = mask_areas[non_empty_mask_indices]

    scores, sorting_indices = torch.sort(scores, descending=True)
    selected_mask_indices = sorting_indices

    # Apply pre-NMS instance limit if specified
    if max_instances_before_nms is not None and len(sorting_indices) > max_instances_before_nms:
        sorting_indices = sorting_indices[:max_instances_before_nms]
        selected_mask_indices = selected_mask_indices[:max_instances_before_nms]
        scores = scores[:max_instances_before_nms]

    masks = masks[sorting_indices]
    mask_areas = mask_areas[sorting_indices]

    num_masks = len(masks)
    flatten_masks = masks.reshape(num_masks, -1).float()
    intersection_matrix = torch.mm(flatten_masks, flatten_masks.t())

    # Calculate IoU matrix (upper triangle only)
    expanded_mask_areas = mask_areas.expand(num_masks, num_masks)

    intersection_matrix = torch.minimum(intersection_matrix, expanded_mask_areas)
    intersection_matrix = torch.minimum(intersection_matrix, expanded_mask_areas.t())

    union_area = expanded_mask_areas + expanded_mask_areas.t() - intersection_matrix

    iou_matrix = torch.clamp(intersection_matrix / (union_area + eps), 0, 1).triu(diagonal=1)

    # Calculate IoU compensation (consider all pairwise overlaps)
    max_iou_per_instance = iou_matrix.amax(0)
    compensate_iou = max_iou_per_instance.expand(num_masks, num_masks).t()

    # Calculate decay based on kernel type
    if kernel == "gaussian":
        decay_matrix = torch.exp(-sigma * (iou_matrix**2))
        compensate_matrix = torch.exp(-sigma * (compensate_iou**2))
        decay_coefficient = (decay_matrix / compensate_matrix).amin(0)
    elif kernel == "linear":
        decay_matrix = (1 - iou_matrix) / (1 - compensate_iou + eps)
        decay_coefficient = decay_matrix.amin(0)
    else:
        raise ValueError(f"Unsupported kernel type: {kernel}. Use 'gaussian' or 'linear'.")

    # Apply decay coefficient to scores
    scores = scores * decay_coefficient

    # Filter by score threshold if specified
    if filter_threshold is not None:
        above_threshold_mask = scores >= filter_threshold
        selected_mask_indices = selected_mask_indices[above_threshold_mask]

        if not above_threshold_mask.any():
            return (
                scores.new_zeros(0),
                masks.new_zeros(0, *masks.shape[-1:]),
                torch.tensor([], dtype=torch.long, device=masks.device),
            )

        masks = masks[above_threshold_mask]
        scores = scores[above_threshold_mask]

    # Final sorting and instance limiting
    scores, sorting_indices = torch.sort(scores, descending=True)
    selected_mask_indices = selected_mask_indices[sorting_indices]

    # Apply post-NMS instance limit if specified
    if max_instances_after_nms is not None and len(sorting_indices) > max_instances_after_nms:
        sorting_indices = sorting_indices[:max_instances_after_nms]
        selected_mask_indices = selected_mask_indices[:max_instances_after_nms]
        scores = scores[:max_instances_after_nms]

    masks = masks[sorting_indices]
    torch.set_float32_matmul_precision(previous_matmul_precision)

    return scores, masks, non_empty_mask_indices[selected_mask_indices]
