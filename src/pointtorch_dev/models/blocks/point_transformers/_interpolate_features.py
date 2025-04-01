"""Interpolation function."""

__all__ = ["interpolate_features"]

from typing import Optional

import torch
from pointtorch.operations.torch import knn_search

from .utils import gather_neighbor_features


def interpolate_features(  # pylint: disable=too-many-locals, disable=too-many-positional-arguments
    low_res_coords: torch.Tensor,
    target_coords: torch.Tensor,
    low_res_batch_indices: torch.Tensor,
    target_batch_indices: torch.Tensor,
    low_res_point_cloud_sizes: torch.Tensor,
    target_point_cloud_sizes: torch.Tensor,
    low_res_features: torch.Tensor,
    k: int = 3,
    eps: Optional[float] = 1e-8,
) -> torch.Tensor:
    r"""
    Interpolates point features for a point cloud from the features of a lower resolution point cloud. For each
    point in the target point cloud, the :math:`k` nearest neighbors are retrieved from the lower resolution point cloud
    and the features of these points are weighted according to their distance.

    Args:
        low_res_coords: Coordinates of the lower resolution point clouds.
        target_coords: Coordinates of the target point clouds.
        low_res_batch_indices: Indices indicating to which of the lower resolution point clouds each point in the
            batch belongs.
        target_batch_indices: Indices indicating to which of the target point clouds each point in the batch
            belongs.
        low_res_point_cloud_sizes: Number of points in each of the lower resolution point clouds in the batch.
        target_point_cloud_sizes: Number of points in each of the target point clouds in the batch.
        low_res_features: Features of the lower resolution point cloud.
        k: Number of nearest neighbors to use for interpolation. Defaults to 3.
        eps: Small value to avoid division by zero. Defaults to :code:`1e-8`.

    Returns:
        Interpolated features.

    Shape:
        - :code:`low_res_coords`: :math:`(N, 3)`
        - :code:`target_coords`: :math:`(N', 3)`
        - :code:`low_res_batch_indices`: :math:`(N)`
        - :code:`target_batch_indices`: :math:`(N')`
        - :code:`low_res_point_cloud_sizes`: :math:`(B)`
        - :code:`target_point_cloud_sizes`: :math:`(B)`
        - :code:`low_res_features`: :math:`(N, D)`
        - Output: `(N', D)`

        | where
        |
        | :math:`N = \text{ number of points in the lower resolution point clouds}`
        | :math:`N' = \text{ number of points in the target point clouds}`
        | :math:`B = \text{ batch size}`
        | :math:`D = \text{ number of feature channels}`
    """

    # Find k nearest neighbors of each target point in low-resolution point cloud
    neighbor_indices, neighbor_distances = knn_search(
        low_res_coords,
        target_coords,
        low_res_batch_indices,
        target_batch_indices,
        low_res_point_cloud_sizes,
        target_point_cloud_sizes,
        k=k,
        return_sorted=False,
    )

    reciprocal_distances = 1.0 / (neighbor_distances + eps)  # (N', k)

    # Normalize distances to get interpolation weights
    norm = torch.sum(reciprocal_distances, dim=-1, keepdim=True)  # (N', 1)
    weight = reciprocal_distances / norm  # (N', k)

    # Interpolate features, (N', k, D)
    neighbor_features = gather_neighbor_features(low_res_features, neighbor_indices)  # (N', k, D)
    interpolated_features = neighbor_features * weight.unsqueeze(dim=-1)
    interpolated_features = interpolated_features.sum(dim=-2)  # (N', D)

    return interpolated_features
