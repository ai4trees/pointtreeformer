"""Voxel-wise MLP layer of the U-Net architecture."""

__all__ = ["SparseVoxelMLP"]

import torch
import spconv.pytorch as spconv


class SparseVoxelMLP(spconv.SparseConv3d):
    """
    1x1 convolution for sparse tensors. This module can be used to implement voxel-wise MLP layers, e.g., layers that
    map the input channels of each voxel to a different number of output channels.
    """

    def forward(self, x: spconv.SparseConvTensor, _=None):  # pylint: disable=arguments-renamed
        r"""
        Forward pass of the SparseVoxelMLP module.

        Args:
            x: Input tensor.

        Returns:
            Transformed features.

        Shape:
            - :code:`x`: :math:`(V, D)`
            - Output: :math:`(V, D')`

            | where
            |
            | :math:`V = \text{ number of filled voxels}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`D' = \text{ number of output feature channels}`
        """

        features = torch.mm(x.features, self.weight.view(self.out_channels, self.in_channels).T)
        if self.bias is not None:
            features += self.bias
        out_tensor = spconv.SparseConvTensor(features, x.indices, x.spatial_shape, x.batch_size)
        out_tensor.indice_dict = x.indice_dict
        out_tensor.grid = x.grid
        return out_tensor
