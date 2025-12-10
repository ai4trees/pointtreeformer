"""Query initialiaztion for Oneformer3D based on learned query embeddings."""

__all__ = ["LearnedQueriesInitializer"]

from typing import List

import torch
from torch import nn


class LearnedQueriesInitializer(nn.Module):
    """
    Query initialiaztion for Oneformer3D based on learned query embeddings.

    Args:
        embedding_dim: Number of feature channels of the query embeddings to learn.
        num_classes: Number of semantic classes for which to generate queries.
        num_instance_queries: Number of instances queries to generate.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        num_instance_queries: int,
    ) -> None:
        super().__init__()

        self.query_embedding = nn.Embedding(num_instance_queries + num_classes, embedding_dim)

    def forward(self, point_cloud_sizes: torch.Tensor) -> List[torch.Tensor]:
        """
        Returns learned query vectors.

        Args:
            point_cloud_sizes: Number of points/voxels contained in each input point cloud.

        Returns:
            Learned query vectors.

        Shape:
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: List of length :math:`B` where each element is a tensor of shape :math:`(Q, D_{emb})`.
            |
            | where
            |
            | :math:`B` = batch size
            | :math:`Q` = number of queries per batch item (= sum of :code:`num_instance_queries` and
            | :code:`num_classes`)
            | :math:`D_{emb}` = number of embedding feature channels used for the queries
        """

        batch_size = len(point_cloud_sizes)
        return [self.query_embedding.weight for _ in range(batch_size)]
