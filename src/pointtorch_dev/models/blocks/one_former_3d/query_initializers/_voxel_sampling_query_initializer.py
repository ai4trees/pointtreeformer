"""Query initialiaztion for Oneformer3D based on voxel sampling."""

__all__ = ["VoxelSamplingQueryInitializer"]

from typing import List, Literal, Optional, Tuple

import torch
from torch import nn

from pointtorch.operations.torch import random_sampling


class VoxelSamplingQueryInitializer(nn.Module):
    """
    Creates instances queries by sampling voxels from the input and creating embeddings for the sampled voxels. Semantic
    queries are set to fixed learned query embeddings.

    Args:
        input_channels: Number of input feature channels.
        embedding_dim: Number of feature channels of the query embeddings to create.
        num_classes: Number of semantic classes for which to generate queries.
        method: Method for sampling input voxels as instance queries: :code:`"random"` | :code:`"stratified"`.
            :code:`"random"`: Input voxels are sampled randomly. :code:`"stratified"`: The input voxels are grouped
            into larger blocks of width :code:`voxel_stride` and one voxel is sampled from each block. Defaults to
            :code:`"stratified"`.
        query_threshold: Threshold for choosing the number of queries to sample when :code:`method` is :code:`"random"`.
            In this case, the number of queries to sample is uniformly sampled from the interval
            :math:`[T * N, N)` where :code:`T` is the threshold and :math:`N` is the number of voxels.
        voxel_stride: Stride for grouping the voxels into larger blocks when :code:`method` is :code:`"stratified"`.

    Raises:
        ValueError: If :code:`method` is set to an invalid value.
    """

    def __init__(
        self,
        input_channels: int,
        embedding_dim: int,
        num_classes: int,
        *,
        method: Literal["random", "stratified"] = "stratified",
        query_threshold: float = 0.5,
        voxel_stride: int = 10,
    ) -> None:
        super().__init__()
        if method not in ["random", "stratified"]:
            raise ValueError(f"Invalid method: {method}")

        self._method = method
        self._query_threshold = query_threshold
        self._voxel_stride = voxel_stride

        self.query_projection = nn.Sequential(
            nn.Linear(input_channels, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.query_embedding = nn.Embedding(num_classes, embedding_dim)

    @torch.no_grad()
    def _random_sampling(
        self, point_cloud_sizes: torch.Tensor, batch_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Randomly samples input voxels. The number of input voxels to samples is uniformly sampled from the interval
        :math:`[T * N, N)` where :code:`T` is :code:`query_threshold` (constructor argument) and :math:`N` is the number
        of input voxels.

        Args:
            point_cloud_sizes: Number of input voxels in each batch item.
            batch_indices: Indices indicating to which batch item each voxel in the batch belongs.

        Returns: Indices of the sampled voxels and number of samples drawn from each batch item.

        Shape:
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`batch_indices`: :math:`(N)`
            - Output: :math:`Q` and :math:`B`
            |
            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of input voxels
            | :math:`Q` = number of sampled queries
        """
        device = point_cloud_sizes.device
        indices = torch.arange(int(point_cloud_sizes.sum().item()), dtype=torch.long, device=device)

        if self._query_threshold == 1:
            return indices, point_cloud_sizes

        fractions_to_sample = self._query_threshold + (1 - self._query_threshold) * torch.rand(
            len(point_cloud_sizes), device=device
        )
        num_samples = (fractions_to_sample * point_cloud_sizes).to(torch.long)

        selected_indices = random_sampling(indices, batch_indices, point_cloud_sizes, num_samples)

        return selected_indices, num_samples

    @torch.no_grad()
    def _stratified_sampling(
        self, voxel_indices: torch.Tensor, point_cloud_sizes: torch.Tensor, batch_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Groups the input voxels into larger blocks of width :code:`voxel_stride` (constructor argument) and randomly
        samples one voxel from each block (stratified sampling).

        Args:
            voxel_indices: Integer coordinates of the input voxels from which to sample.
            point_cloud_sizes: Number of input voxels in each batch item.
            batch_indices: Indices indicating to which batch item each voxel in the batch belongs.

        Returns: Indices of the sampled voxels and number of samples drawn from each batch item.

        Shape:
            - :code:`voxel_indices`: :math:`(N, 3)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - :code:`batch_indices`: :math:`(N)`
            - Output: :math:`Q` and :math:`B`
            |
            | where
            |
            | :math:`B` = batch size
            | :math:`N` = number of input voxels
            | :math:`Q` = number of sampled queries
        """

        device = voxel_indices.device

        # Map voxels to coarse grid cells (integer division by stride)
        # Add batch indices as first coordinate dimension to distinguish voxels from different batch items
        coarse_blocks = torch.column_stack((batch_indices, voxel_indices // self._voxel_stride))
        indices = torch.arange(len(coarse_blocks), dtype=torch.long, device=device)

        unique_coarse_blocks, block_indices, voxel_counts_per_block = torch.unique(
            coarse_blocks, dim=0, return_inverse=True, return_counts=True, sorted=True
        )

        sorting_indices = torch.argsort(block_indices)
        block_indices = block_indices[sorting_indices]

        new_point_cloud_sizes = torch.ones(len(unique_coarse_blocks), dtype=torch.long, device=device)

        selected_indices = random_sampling(
            indices[sorting_indices], block_indices, voxel_counts_per_block, new_point_cloud_sizes
        )

        num_samples = torch.bincount(unique_coarse_blocks[:, 0], minlength=len(point_cloud_sizes))

        return selected_indices, num_samples

    def forward(
        self,
        backbone_features: torch.Tensor,
        backbone_voxel_indices: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]]]:
        """
        Samples voxels as queries and creates query embeddings from them.

        Args:
            backbone_features: Features of the input voxels from which to sample the queries.
            backbone_voxel_indices: Integer coordinates of the voxels from which to sample the queries.
            batch_indices: Indices indicating to which input point cloud each voxel in the batch belongs.
            point_cloud_sizes: Number voxels contained in each input point cloud.

        Returns: Tuple with two elements:
            - Embedding vectors of the sampled queries.
            - Indices of the voxels chosen as queries.

        Shape:
            - :code:`backbone_features`: :math:`(N, D_{in})`
            - :attr:`backbone_voxel_indices`: :math:`(N, 3)`
            - :attr:`batch_indices`: :math:`(N)`
            - Output: The embedding vectors are a list of length :math:`B` where each element is a tensor of shape
              :math:`(Q_i, D_{emb})`. The indices are a list of length :math:`B` where each element is a tensor of shape
              :math:`(Q_i)`.
            |
            | where
            |
            | :math:`B` = batch size
            | :math:`N_i` = number of input voxels in the i-th batch item
            | :math:`Q_i` = number of queries sampled for the i-th batch item
            | :math:`D_{in}` = number of input feature channels
            | :math:`D_{emb}` = number of embedding feature channels used for the queries
        """

        batch_size = len(point_cloud_sizes)

        queries: List[torch.Tensor] = []

        if batch_size == 0:
            return queries, []

        if self._method == "random":
            selected_indices, num_samples_per_batch_item = self._random_sampling(point_cloud_sizes, batch_indices)
        else:
            selected_indices, num_samples_per_batch_item = self._stratified_sampling(
                backbone_voxel_indices, point_cloud_sizes, batch_indices
            )

        features_selected = backbone_features[selected_indices]

        instance_queries = self.query_projection(features_selected)

        instance_queries = list(torch.split(instance_queries, num_samples_per_batch_item.cpu().tolist()))
        voxel_query_indices = list(torch.split(selected_indices, num_samples_per_batch_item.cpu().tolist()))

        batch_boundaries = torch.cumsum(point_cloud_sizes, dim=0)

        for batch_idx in range(batch_size):
            queries.append(torch.cat((instance_queries[batch_idx], self.query_embedding.weight)))
            if batch_idx > 0:
                voxel_query_indices[batch_idx] = voxel_query_indices[batch_idx] - batch_boundaries[batch_idx - 1]

        return queries, voxel_query_indices
