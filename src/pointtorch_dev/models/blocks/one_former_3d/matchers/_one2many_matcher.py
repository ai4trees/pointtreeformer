"""One2Many matcher."""

import torch

__all__ = ["One2ManyMatcher"]


class One2ManyMatcher:
    """
    Operator that matches predicted and ground-truth instances using pre-computed matching masks. Multiple predicted
    instances may be matched to the same ground-truth instance.
    """

    @torch.no_grad()
    def __call__(self, matching_masks: torch.Tensor):
        """
        Performs the matching.

        Args:
            matching_masks: Boolean mask indicating valid (ground-truth, query) pairs. True means the query is allowed
                to match the ground-truth instance. Each query must match one ground-truth instance at maximum.

        Returns: A tuple with the following elements:
            index_queries: Indices of the instance queries that were matched to a ground-truth instance. Multiple
                queries may be matched with the same ground-truth instance.
            index_target: Indices of matched ground-truth instances that were matched to an instance query.

        Shape:
            - :code:`matching_masks`: :math:`(I, Q)`
            - Output tuple:
                - :code:`index_queries`: :math:`(M,)`
                - :code:`index_target`: :math:`(M,)`
            |
            | where
            |
            | :math:`I` = number of ground-truth instances
            | :math:`M` = number of matched pairs of instance queries and ground-truth instances
            | :math:`Q` = number of instance queries

        Raises:
            RuntimeError: If a query matches multiple ground-truth instances.
        """
        num_targets, num_queries = matching_masks.shape
        device = matching_masks.device

        if num_targets == 0:
            return torch.tensor([], dtype=torch.long, device=device), torch.tensor([], dtype=torch.long, device=device)

        query_indices = torch.arange(num_queries, dtype=torch.long, device=device)

        matched_queries = torch.any(matching_masks, dim=0)
        query_indices = query_indices[matched_queries]

        if (matching_masks[:, matched_queries].sum(dim=0) != 1).any():
            raise RuntimeError(
                "One2ManyMatcher expects each matched query to correspond to exactly one ground-truth instance."
            )

        target_indices = torch.argmax(matching_masks[:, matched_queries].int(), dim=0)

        return query_indices, target_indices
