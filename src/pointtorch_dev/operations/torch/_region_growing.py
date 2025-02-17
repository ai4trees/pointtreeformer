"""Region growing based on radius search."""

__all__ = ["region_growing"]

from typing import List, Optional, Union, cast

import torch

from pointtorch.operations.torch import make_labels_consecutive
from pointtorch.operations.torch import radius_search

import pointtorch_dev.operations.torch._grow_proximity_core_cpp as grow_proximity_core_cpp  # pylint: disable=import-error, no-name-in-module


def grow_proximity_core(
    neighbor_indices: torch.Tensor, point_cloud_sizes: torch.Tensor, min_cluster_size: int = 32
) -> List[List[int]]:
    r"""
    Proximity-based clustering algorithm as proposed in `Jiang, Li, et al. \
    "Pointgroup: Dual-Set Point Grouping for 3D Instance Segmentation." Proceedings of the IEEE/CVF Conference on \
    Computer Vision and Pattern recognition. 2020. <https://doi.org/10.1109/CVPR42600.2020.00492>`__
    This method is a wrapper of a C++ module that parallizes the
    clustering for different batch items using OpenMP.

    Args:
        neigbor_indices: Indices of the k nearest neighbors of every point.
        point_cloud_sizes: Number of points contained in each input point cloud.
        min_cluster_size: Minimum cluster size, clusters with less points are discarded. Defaults to 32.

    Shape:
        - :attr:`neighbor_indices`: :math:`(N, k)`
        - :attr:`point_cloud_sizes`: :math:`(B)`

          | where
          |
          | :math:`N = \text{ number of points}`
          | :math:`k = \text{ max number of neighbors}`
          | :math:`B = \text{ batch size}`
    """

    return grow_proximity_core_cpp.grow_proximity_core(
        neighbor_indices.cpu().numpy(), point_cloud_sizes.cpu().numpy(), min_cluster_size
    )


def grow_proximity(
    coords: torch.Tensor,
    batch_indices: torch.Tensor,
    k: int = 16,
    radius: float = 0.02,
    min_cluster_size: int = 32,
) -> List[List[int]]:
    r"""
    Clusters points using a region growing approach based on radius search. The radius search is done on device, while
    the cluster assignement is done on CPU.

    Args:
        coords: Point coordinates.
        batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
        k: Maximum number of neighbors to consider for each point. Defaults to 16.
        radius: Radius for the neighbor search. Defaults to 0.02.
        min_cluster_size: Minimum cluster size, clusters with less points are discarded. Defaults to 32.

    Shape:
        - :attr:`coords`: :math:`(N, 3)`
        - :attr:`batch_indices`: :math:`(N)`

          | where
          |
          | :math:`N = \text{ number of points}`
    """

    _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
    neighbor_indices = radius_search(
        coords,
        coords,
        batch_indices,
        batch_indices,
        point_cloud_sizes,
        point_cloud_sizes,
        radius,
        k=k,
    )
    neighbor_indices[neighbor_indices == len(coords)] = -1

    return grow_proximity_core(neighbor_indices, point_cloud_sizes, min_cluster_size)


def region_growing(  # pylint: disable=too-many-locals
    coords: torch.Tensor,
    batch_indices: torch.Tensor,
    *,
    labels: Optional[torch.Tensor] = None,
    ignore_labels: Optional[Union[torch.Tensor, List[int]]] = None,
    k: int = 16,
    radius: float = 0.02,
    min_cluster_size: int = 32,
) -> List[torch.Tensor]:
    r"""
    Region growing clustering algorithm as proposed in `Li Jiang, Hengshuang Zhao, Shaoshuai Shi, Shu Liu, Chi-Wing \
    Fu, Jiaya Jia. "Pointgroup: Dual-set point grouping for 3d instance segmentation." Proceedings of the IEEE/CVF \
    Conference on Computer Vision and Pattern Recognition. 2020. <https://doi.org/10.1109/CVPR42600.2020.00492>`__.
    Points with different labels are clustered separately. The implementation is based on the `torch-points3d\
    <https://github.com/torch-points3d/torch-points-kernels/blob/401531936524c64beb8ee75dc468ed3427f3ad0b/\
    torch_points_kernels/cluster.py#L48>`__ package.

    Args:
        coords: Point coordinates.
        batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
        labels: Labels of each point.
        ignore_labels: Labels that should be ignored, no region growing will be performed on those.
        k: Maximum number of neighbors to consider for each point. Defaults to 16.
        radius: Radius for the neighbor search. Defaults to 0.02.
        min_cluster_size: Minumum cluster size, clusters with less points are discarded. Defaults to 32.

    Returns:
        List of tensors where each tensor represents one cluster and contains the indices of the point belonging to that
        cluster.

    Shape:
        - :attr:`coords`: :math:`(N, 3)`
        - :attr:`labels`: :math:`(N)`
        - :attr:`batch_indices`: :math:`(N)`

          | where
          |
          | :math:`N = \text{ number of points}`
    """

    if labels is not None and len(coords) != len(labels):
        raise ValueError("Coordinates and labels must have the same length.")

    if labels is None:
        labels = torch.zeros_like(batch_indices)
    if ignore_labels is None:
        ignore_labels = []

    unique_labels = torch.unique(labels)
    clusters = []
    indices = torch.arange(0, len(coords), device=coords.device)
    for label in unique_labels:
        if label in ignore_labels:
            continue

        # Build clusters for a given label (ignore other points)
        label_mask = labels == label
        local_indices = indices[label_mask]

        # Remap batch to a continuous sequence
        local_batch_indices = batch_indices[label_mask]
        remaped_batch_indices = cast(torch.Tensor, make_labels_consecutive(local_batch_indices))

        label_clusters = grow_proximity(
            coords[label_mask, :],
            remaped_batch_indices,
            k=k,
            radius=radius,
            min_cluster_size=min_cluster_size,
        )

        # Remap indices to original coordinates
        if len(label_clusters) > 0:
            for cluster in label_clusters:
                clusters.append(local_indices[torch.tensor(cluster).to(coords.device)])

    return clusters
