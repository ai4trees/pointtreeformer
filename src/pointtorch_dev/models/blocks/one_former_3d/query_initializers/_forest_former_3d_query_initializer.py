"""Query initialiaztion for Oneformer3D as used in the Forestformer3D architecture."""

__all__ = ["ForestFormer3DQueryInitializer"]

from typing import cast, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch_cluster import fps

from pointtorch.operations.torch import make_labels_consecutive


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
        class_to_id: Mapping of class names to numeric class IDs as used the input semantic labels. Must be provided
            if :code:`target_classes` is not :code:`None`.
        target_classes: Names of the semantic classes (referring to the input semantic labels) of classes whose
            points/voxels should be used for the query generation. If not specified, all points/voxels are considered
            for query generation.

    Raises:
        ValueError: If :code:`target_classes` is not :code:`None` but :code:`id_to_class` is :code:`None`.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        num_instance_queries: int,
        *,
        class_to_id: Optional[Dict[str, int]] = None,
        target_classes: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__()

        self.target_class_ids: Optional[torch.Tensor]
        if target_classes is not None:
            if class_to_id is None:
                raise ValueError("class_to_id must be provided if target_classes is set.")

            target_class_ids = [class_to_id[class_name] for class_name in target_classes]
            self.register_buffer("target_class_ids", torch.tensor(target_class_ids, dtype=torch.long))
        else:
            self.target_class_ids = None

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
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
        semantic_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Generate queries using the ForestFormer3D initializer.

        Args:
            backbone_features: Features of the input points/voxels.
            instance_embeddings: Instance embeddings of the input points/voxels.
            batch_indices: Indices indicating to which input point cloud each point/voxel in the batch belongs.
            point_cloud_sizes: Number of points/voxels contained in each input point cloud.
            semantic_labels: Semantic labels to be used to exclude certain classes from the query generation. Required
                if :code:`target_classes` (constructor argument) is set.

        Returns: A tuple with the following elements:
            - :code:`queries`: Query embedding vectors. The last :code:`num_classes` queries are semantic queries.
            - :code:`selected_indices_list`: Indices of selected points for instance queries.

        Shape:
            - :code:`backbone_features`: :math:`(N, D_{in})`
            - :code:`instance_embeddings`: :math:`(N, D_{emb})`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`semantic_labels`: :math:`(N)`
            - Output:
                - :code:`queries`: List of length :math:`B` where each element has shape :math:`(Q_i + C, D_q)`,
                - :code:`selected_indices_list`: List of length :math:`B` where each element has shape :math:`(Q_i)`

            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of points
            | :math:`Q_i` = number of instance queries in the i-th batch item
            | :math:`C` = number of semantic classes
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_{emb}` = number of instance embedding channels
            | :math:`D_q` = number of query embedding channels

        Raises:
            ValueError: If :code:`semantic_segmentation` is :code:`None` and :code:`target_classes` (constructor
                argument) is not :code:`None`.
        """
        device = backbone_features.device
        batch_size = len(point_cloud_sizes)

        queries: List[torch.Tensor] = []

        if self.target_class_ids is not None:
            if semantic_labels is None:
                raise ValueError("Semantic segmentation labels must be provided if target class IDs are specified.")

            filtered_indices = torch.where(torch.isin(semantic_labels, self.target_class_ids))[0]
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
        sampling_ratios = sampling_ratios[filtered_point_cloud_sizes != 0]

        if len(filtered_indices) > 0:
            selected_indices = fps(
                instance_embeddings[filtered_indices],
                cast(torch.Tensor, make_labels_consecutive(filtered_batch_indices)),
                ratio=sampling_ratios,
            )
            selected_indices = filtered_indices[selected_indices]
        else:
            selected_indices = filtered_indices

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
