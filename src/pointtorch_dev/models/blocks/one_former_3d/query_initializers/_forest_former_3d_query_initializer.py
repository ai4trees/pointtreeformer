"""Query initialiaztion for Oneformer3D as used in the Forestformer3D architecture."""

__all__ = ["ForestFormer3DQueryInitializer"]

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch_cluster import fps


class ForestFormer3DQueryInitializer(nn.Module):
    """
    Query initializer used in the Forestformer3D architecture proposed in `Xiang, Binbin, et al. "ForestFormer3D: A \
    Unified Framework for End-to-End Segmentation of Forest LiDAR 3D Point Clouds." arXiv preprint arXiv:2506.16991 \
    (2025). <https://doi.org/10.48550/arXiv.2506.16991>`__

    Args:
        input_channels: Number of input feature channels.
        embedding_dim: Number of feature channels of the query embeddings to learn.
        num_classes: Number of semantic classes for which to generate queries.
        num_instance_queries: Number of instances queries to generate.
        class_to_id: Mapping of class names to numeric class IDs as used the input semantic labels.
        ignore_classes: Names of the semantic classes (referring to the input semantic labels) of classes whose
            points/voxels should be excluded from the query generation.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        num_instance_queries: int,
        class_to_id: Dict[str, int],
        *,
        ignore_classes: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__()

        self.ignore_class_ids: Optional[torch.Tensor]
        if ignore_classes is not None:
            ignore_class_ids = [class_to_id[class_name] for class_name in ignore_classes]
            self.register_buffer("ignore_class_ids", torch.tensor(ignore_class_ids, dtype=torch.long))
        else:
            self.ignore_class_ids = None

        self.num_instance_queries = num_instance_queries
        self.query_projection = nn.Sequential(
            nn.Linear(input_channels, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    def forward(  # pylint: disable=too-many-locals, too-many-positional-arguments
        self,
        backbone_features: torch.Tensor,
        instance_embeddings: torch.Tensor,
        semantic_labels: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Args:
            backbone_features: Features of the input points/voxels.
            instance_embeddings: Instance embeddings of the input points/voxels.
            semantic_labels: Semantic labels to be used to exclude certain classes from the query generation.
            batch_indices: Indices indicating to which input point cloud each point/voxel in the batch belongs.
            point_cloud_sizes: Number of points/voxels contained in each input point cloud.

        Returns: Tuple consisting of the following elements:
            - Query embedding vectors. The last
            - Indices of the points/voxels that were selected as instance queries.
            - Instance embedding vectors that were computed for each point.
            - Binary semantic segmentation logits that were predicted for each point.
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)

        queries: List[torch.Tensor] = []

        if self.ignore_class_ids is not None:
            filtered_indices = torch.where(~torch.isin(semantic_labels, self.ignore_class_ids))[0]
            filtered_batch_indices = batch_indices[filtered_indices]
            filtered_point_cloud_sizes = torch.bincount(filtered_batch_indices, minlength=batch_size)
        else:
            filtered_indices = torch.arange(len(batch_indices), dtype=torch.long, device=device)
            filtered_batch_indices = batch_indices
            filtered_point_cloud_sizes = point_cloud_sizes

        sampling_ratios = torch.minimum(
            self.num_instance_queries / filtered_point_cloud_sizes,
            torch.ones(batch_size, dtype=torch.float, device=device),
        )

        selected_indices = fps(
            instance_embeddings[filtered_indices],
            filtered_batch_indices,
            ratio=sampling_ratios,
        )
        selected_indices = filtered_indices[selected_indices]
        num_samples_per_batch_item = torch.bincount(batch_indices[selected_indices], minlength=batch_size)

        instance_queries = self.query_projection(backbone_features[selected_indices])
        instance_queries_list = list(torch.split(instance_queries, num_samples_per_batch_item.cpu().tolist()))

        selected_indices_list = list(torch.split(selected_indices, num_samples_per_batch_item.cpu().tolist()))
        batch_boundaries = torch.cumsum(point_cloud_sizes, dim=0)

        for batch_idx in range(batch_size):
            queries.append(torch.cat((instance_queries_list[batch_idx], self.query_embedding.weight), dim=0))
            if batch_idx > 0:
                selected_indices_list[batch_idx] = selected_indices_list[batch_idx] - batch_boundaries[batch_idx - 1]

        return queries, selected_indices_list
