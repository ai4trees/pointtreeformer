"""Module for extraction of the feature tensor of SparseConvTensors for the PointTransformerV3 architecture."""

__all__ = ["SparseFeatureExtractor"]

import torch
import spconv.pytorch as spconv
from torch import nn


class SparseFeatureExtractor(nn.Module):
    r"""
    The sparse feature extractor is an auxiliary module for the PointTransformerV3. It allows defining
    :code:`torch.nn.Sequentials` with a sparse convolutional layer as the first layer: It takes the output of the sparse
    convolutional layer, which is a SparseConvTensor, and extracts the feature tensor, which can then be used as input
    for subsequent layers.
    """

    def forward(self, sparse_conv_points: spconv.SparseConvTensor) -> torch.Tensor:
        r"""
        Forward pass of the sparse feature extractor.

        Args:
            sparse_conv_points: Representation of the point cloud voxels as a SparseConvTensor.

        Returns:
            Output features.

        Shape:
            - :code:`sparse_conv_points`: :math:`(V, D)`
            - Output: :math:`(V, D)`

            | where
            |
            | :math:`V = \text{ number of voxels}`
            | :math:`D = \text{ number of feature channels}`
        """
        return sparse_conv_points.features
