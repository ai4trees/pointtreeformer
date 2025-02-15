"""Utilities for generating test data."""

__all__ = ["generate_random_sparse_conv_tensor"]

import random
from typing import List

import spconv.pytorch as spconv
import torch


def generate_random_sparse_conv_tensor(
    features: int, batch_size: int, points_per_batch: int, spatial_shape: List[int], device: torch.device
) -> spconv.SparseConvTensor:
    r"""
    Creates a :code:`SparseConvTensor` filled with random values based on the parameters.

    Args:
        features: Number of features each voxel has.
        batch_size: Number of batches the tensor should consist of.
        points_per_batch: Number of points each batch from the tensor should have.
        spatial_shape: The extends that the voxel grid should have. Must be three-dimensional.
        device: The device the individual tensors should be stored on.

    Returns:
        A tensor with the following properties:
        - The batch size is the same as :code:`batch_size`.
        - The spatial shape is the same as :code: `spatial_shape`.
        - The features have the shape :code:`(points_per_batch * batch_size, features)`
        - The indices have the shape :code:`(points_per_batch * batch_size, 4)`
        - For each voxel :code:`v = (x, y, z, b)` the expressions :code:`0 <= x < spatial_shape[0]`,
          :code:`0 <= y < spatial_shape[1]`, :math:`0 <= z < spatial_shape[2]`, and
          :code:`0 <= b < batch_size` hold.
    """
    voxel_coords_list = []
    for _ in range(batch_size):
        voxel_coords_list.extend(
            random.sample(
                [
                    (x, y, z, 0)
                    for x in range(spatial_shape[0])
                    for y in range(spatial_shape[1])
                    for z in range(spatial_shape[2])
                ],
                points_per_batch,
            )
        )

    voxel_coords = torch.tensor(voxel_coords_list, dtype=torch.long, device=device)
    voxel_features = torch.randn(points_per_batch * batch_size, features).to(device)
    voxel_coords[points_per_batch:, 3] = 1
    tensor = spconv.SparseConvTensor(voxel_features, voxel_coords.int(), spatial_shape, batch_size)
    return tensor
