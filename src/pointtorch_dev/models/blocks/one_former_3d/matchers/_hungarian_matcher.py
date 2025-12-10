"""Hungarian matcher."""

__all__ = ["HungarianMatcher"]

from typing import Tuple

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ._cost_matrix import cost_matrix


class HungarianMatcher:
    """
    Operator that matches predicted and ground-truth instance masks using a Hungarian matcher.

    Args:
        bce_cost_weight: Weight of the binary cross-entropy loss term in the cost function of the matcher. Defaults to
            1.
        dice_cost_weight: Weight of the Dice loss term in the cost function of the matcher. Defaults to 1.
    """

    def __init__(self, bce_cost_weight: float = 1.0, dice_cost_weight: float = 1.0):
        self.bce_cost_weight = bce_cost_weight
        self.dice_cost_weight = dice_cost_weight

    @torch.no_grad()
    def __call__(  # pylint: disable=too-many-locals
        self,
        predicted_mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Performs the matching.

        Args:
            predicted_mask_logits: Predicted binary instance masks befor sigmoid normalization.
            target_masks: Ground-truth binary instance masks.

        Returns: A tuple with the following elements:
            index_queries: Indices of the instance queries that were matched to a ground-truth instance. Multiple
                queries may be matched with the same ground-truth instance.
            index_target: Indices of matched ground-truth instances that were matched to an instance query.

        Shape:
            - :code:`predicted_mask_logits`: :math:`(Q, N)`
            - :code:`target_masks`: :math:`(I, N)`
            - Output tuple:
                - :code:`index_queries`: :math:`(M,)`
                - :code:`index_target`: :math:`(M,)`
            |
            | where
            |
            | :math:`I` = number of ground-truth instances
            | :math:`M` = number of matched pairs of instance queries and ground-truth instances
            | :math:`N` = number of points
            | :math:`Q` = number of instance queries

        Raises:
            ValueError: If the number of points/voxels in :code:`predicted_mask_logits` and :code:`target_masks` do
                not match.
        """
        device = target_masks.device

        if len(target_masks) == 0 or len(predicted_mask_logits) == 0:
            return torch.tensor([], dtype=torch.long, device=device), torch.tensor([], dtype=torch.long, device=device)

        cost_value = cost_matrix(
            predicted_mask_logits,
            target_masks,
            bce_cost_weight=self.bce_cost_weight,
            dice_cost_weight=self.dice_cost_weight,
        )

        query_indices, target_indices = linear_sum_assignment(cost_value.cpu().numpy())

        return torch.from_numpy(query_indices).to(device), torch.from_numpy(target_indices).to(device)
