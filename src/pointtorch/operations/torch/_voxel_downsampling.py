""" Voxel-based downsampling of a point cloud. """

__all__ = ["voxel_downsampling"]

from typing import Literal, Optional, Tuple

import torch
from torch_scatter import segment_csr

from ._knn_search import knn_search
from ._ravel_index import ravel_multi_index, unravel_flat_index


def voxel_downsampling(  # pylint: disable=too-many-locals
    coords: torch.Tensor,
    batch_indices: torch.Tensor,
    point_cloud_sizes: torch.Tensor,
    voxel_size: float,
    features: Optional[torch.Tensor] = None,
    feature_aggregation: Literal["max", "mean", "min", "nearest_neighbor"] = "mean",
    point_aggregation: Literal["mean", "nearest_neighbor"] = "mean",
    start: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    Voxel-based downsampling of a batch of point clouds.

    Args:
        coords: Coordinates of the points to be downsampled.
        batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
        point_cloud_sizes: Number of points contained in each input point cloud.
        voxel_size: The size of the voxels used for downsampling.
        features: The features of the points to be downsampled. Defaults to `None`.
        feature_aggregation: Method to be used to aggregate features of points within the same voxel: `"max"` | \
            `"mean"` | `"min"` | `"nearest_neighbor"`. `"nearest_neighbor"` means that the features of the point \
            closest to the voxel center are selected.
        point_aggregation: Method to be used to aggregate the point coordinates within the same voxel: `"mean"` |
            `"nearest_neighbor"`. `"nearest_neighbor"` means that the coordinates of the point closest to the voxel
            center are selected.
        start: Coordinates of a point at which the voxel grid is to be aligned, i.e., the grid is placed so that it
            starts at a corner point of a voxel.

    Returns:
        Tuple of five tensors. The first contains the coordinates of the downsampled points. The second tensor contains
        the features of the downsampled points and is `None` if no input features are provided. The third contains
        indices indicating to which point cloud each downsampled point belongs. The fourth contains the size of each
        downsampled point cloud. The fifth contains indices indicating in which voxel each point from the original point
        clouds is located.

    Shape:
        - :attr:`coords`: :math:`(N, 3)`
        - :attr:`batch_indices`: :math:`(N)`
        - :attr:`point_cloud_sizes`: :math:`(B)`
        - :attr:`features`: :math:`(N, D)`
        - :attr:`start`: :math:`(B, 3)`
        - Output: Tuple of five tensors. The first has shape :math:`(N', 3)`. The second has shape :math:`(N', D)`. \
          The third has shape :math:`(N')`. The fourth has shape :math:`(B)`. The fifth has shape :math:`(N)`.

          | where
          |
          | :math:`N = \text{ number of points before downsampling}`
          | :math:`N' = \text{ number of points after downsampling}`
          | :math:`B = \text{ batch size}`
          | :math:`D = \text{ number of feature channels}`
    """

    if start is None:
        # Compute start and end index of each point cloud in the batch
        point_cloud_ranges = torch.cat([point_cloud_sizes.new_zeros(1), torch.cumsum(point_cloud_sizes, dim=0)])

        # Compute the start coordinate of each batch item
        start_coords = segment_csr(coords, point_cloud_ranges, reduce="min")  # (B, 3)
    else:
        if start.ndim != 2 or len(start) != len(point_cloud_sizes):
            raise ValueError(f"The shape of the 'start' tensor is invalid: {start.shape}. ")

        start_coords = start

    voxel_indices = torch.floor((coords - start_coords[batch_indices]) / voxel_size).long()  # (N, 3)

    # add batch index as additional coordinate dimension so that points from different batch items are put into
    # different voxels
    voxel_indices = torch.column_stack([batch_indices.unsqueeze(-1), voxel_indices]).transpose(1, 0)  # (4, N)
    voxel_indices = voxel_indices - voxel_indices.amin(dim=1, keepdim=True)

    dimensions = voxel_indices.amax(1) + 1  # (4)
    flattened_indices = ravel_multi_index(voxel_indices, dimensions)  # (N)

    unqiue_cluster_indices, cluster, counts = torch.unique(
        flattened_indices, sorted=True, return_inverse=True, return_counts=True
    )

    # sort points by voxel index
    sorted_voxel_indices = torch.argsort(cluster)
    # compute the number of points in each voxel
    voxel_ranges = torch.cat([counts.new_zeros(1), torch.cumsum(counts, dim=0)])

    # compute the batch index of each voxel
    batch_indices = batch_indices[sorted_voxel_indices][voxel_ranges[:-1]]
    _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)

    if point_aggregation == "nearest_neighbor" or features is not None and feature_aggregation == "nearest_neighbor":
        # compute center point of each voxel
        cluster_centers = unravel_flat_index(unqiue_cluster_indices, dimensions).transpose(1, 0)
        cluster_centers = cluster_centers[:, 1:].float() * voxel_size + 0.5 * voxel_size

        point_cloud_sizes_cluster_centers = torch.ones(len(cluster_centers), dtype=torch.long, device=coords.device)
        selected_indices = knn_search(
            coords,
            cluster_centers,
            flattened_indices,
            unqiue_cluster_indices,
            counts,
            point_cloud_sizes_cluster_centers,
            k=1,
        )[0].flatten()

    if point_aggregation == "nearest_neighbor":
        coords = coords[selected_indices]
    else:
        coords = segment_csr(coords[sorted_voxel_indices], voxel_ranges, reduce="mean")

    if features is not None:
        if feature_aggregation == "nearest_neighbor":
            features = features[selected_indices]
        else:
            # compute the features of each voxel
            features = segment_csr(features[sorted_voxel_indices], voxel_ranges, reduce=feature_aggregation)

    return (coords, features, batch_indices, point_cloud_sizes, cluster)
