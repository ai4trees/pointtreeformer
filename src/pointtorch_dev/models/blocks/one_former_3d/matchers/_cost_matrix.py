"""Cost matrix computation for instance matching."""

__all__ = ["cost_matrix"]

import torch
import torch.nn.functional as F


def cost_matrix(
    predicted_mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    bce_cost_weight: float = 1.0,
    dice_cost_weight: float = 1.0,
) -> torch.Tensor:
    """
    Computes a cost matrix for instance matching.

    Args:
        predicted_mask_logits: Predicted binary instance masks befor sigmoid normalization.
        target_masks: Ground-truth binary instance masks.

    Returns: Cost matrix.

    Raises:
        ValueError: If the number of points/voxels in :code:`predicted_mask_logits` and :code:`target_masks` do not
            match.

    Shape:
        - :code:`predicted_mask_logits`: :math:`(Q, N)`
        - :code:`target_masks`: :math:`(I, N)`
        - Output tuple: :math:`(Q, I)`
        |
        | where
        |
        | :math:`I` = number of ground-truth instances
        | :math:`N` = number of points
        | :math:`Q` = number of instance queries
    """

    if predicted_mask_logits.shape[1] != target_masks.shape[1]:
        raise ValueError(
            f"Predicted mask logits and target masks must have the same number of points/voxels. "
            f"Got {predicted_mask_logits.shape[1]} and {target_masks.shape[1]}."
        )

    cost_values = []

    # Mask BCE cost
    pos = F.binary_cross_entropy_with_logits(
        predicted_mask_logits, torch.ones_like(predicted_mask_logits), reduction="none"
    )  # (Q, N)
    neg = F.binary_cross_entropy_with_logits(
        predicted_mask_logits, torch.zeros_like(predicted_mask_logits), reduction="none"
    )  # (Q, N)
    target_masks_float = target_masks.to(predicted_mask_logits.dtype)

    pos_loss = torch.einsum("nc,mc->nm", pos, target_masks_float)  # (Q, I)
    neg_loss = torch.einsum("nc,mc->nm", neg, (1 - target_masks_float))  # (Q, I)
    cost = (pos_loss + neg_loss) / predicted_mask_logits.shape[1]  # (Q, I)
    cost_values.append(cost * bce_cost_weight)

    # Mask Dice cost
    predicted_masks = predicted_mask_logits.sigmoid()
    numerator = 2 * torch.einsum("nc,mc->nm", predicted_masks, target_masks_float)
    denominator = predicted_masks.sum(-1)[:, None] + target_masks_float.sum(-1)[None, :]
    cost = 1 - (numerator + 1) / (denominator + 1)
    cost_values.append(cost * dice_cost_weight)

    cost_value = torch.stack(cost_values)  # (2, Q, I)
    cost_value = cost_value.sum(dim=0)  # (Q, I)

    # Replace any remaining inf/nan values with a large finite number
    cost_value = torch.nan_to_num(cost_value, nan=1e6, posinf=1e6, neginf=-1e6)

    return cost_value
