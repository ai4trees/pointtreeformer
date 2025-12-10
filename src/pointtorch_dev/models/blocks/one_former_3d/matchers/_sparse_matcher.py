"""Sparse matcher."""

__all__ = ["SparseMatcher"]

from typing import Tuple

import torch
import torch.nn.functional as F

from ._cost_matrix import cost_matrix


class SparseMatcher:
    """
    Operator that matches predicted instance masks to the corresponding ground-truth instance masks. This matcher
    implements the disentangled matching approach presented in the OneFormer3D paper. In this approach, each instance
    query is part of a ground-truth instance (e.g., a voxel or a superpoint), so only that instance is considered for
    matching. Each ground-truth instance is matched with the top k masks of the corresponding queries, based on a cost
    function.

    Args:
        topk: Number of queries to match with each ground-truth instance.
        bce_cost_weight: Weight of the binary cross-entropy loss term in the cost function of the matcher. Defaults to
            1.
        dice_cost_weight: Weight of the Dice loss term in the cost function of the matcher. Defaults to 1.
    """

    def __init__(
        self,
        topk: int,
        bce_cost_weight: float = 1.0,
        dice_cost_weight: float = 1.0,
    ):
        self.topk = topk
        self.bce_cost_weight = bce_cost_weight
        self.dice_cost_weight = dice_cost_weight
        self._inf = 1e8

    @torch.no_grad()
    def __call__(  # pylint: disable=too-many-locals
        self,
        predicted_mask_logits: torch.Tensor,
        target_masks: torch.Tensor,
        matching_masks: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""
        Performs the matching.

        Args:
            predicted_mask_logits: Predicted binary instance masks befor sigmoid normalization.
            target_masks: Ground-truth binary instance masks.
            matching_masks: Boolean mask indicating valid (ground-truth, query) pairs. True means the query is allowed
                to match the ground-truth instance. Defaults to :code:`None`, meaning all pairs are valid.

        Returns: A tuple with the following elements:
            index_queries: Indices of the instance queries that were matched to a ground-truth instance. Multiple
                queries may be matched with the same ground-truth instance.
            index_target: Indices of matched ground-truth instances that were matched to an instance query.

        Shape:
            - :code:`predicted_mask_logits`: :math:`(Q, N)`
            - :code:`target_masks`: :math:`(I, N)`
            - :code:`matching_masks`: :math:`(I, Q)`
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

        # mask cost for queries belonging to different instances
        if matching_masks is not None:
            valid_pairs = matching_masks.T
        else:
            valid_pairs = torch.ones_like(cost_value, dtype=torch.bool)

        cost_value = torch.where(valid_pairs, cost_value, self._inf)

        query_indices = torch.topk(cost_value, self.topk, dim=0, sorted=True, largest=False).indices.T.flatten()
        target_indices = (
            torch.arange(cost_value.shape[1], dtype=torch.long, device=device)
            .unsqueeze(-1)
            .repeat(1, self.topk)
            .flatten()
        )
        mask = cost_value[query_indices, target_indices] < self._inf
        query_indices = query_indices[mask]
        target_indices = target_indices[mask]

        return query_indices, target_indices
