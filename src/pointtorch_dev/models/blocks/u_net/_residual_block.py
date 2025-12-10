"""Residual block of the U-Net architecture."""

__all__ = ["ResidualBlock"]

import functools
from typing import List, Optional

from torch import nn
import spconv.pytorch as spconv
from spconv.pytorch.modules import SparseModule


class ResidualBlock(SparseModule):
    """
    Residual block of the U-Net architecture. It consists of two convolutions and applies a residual connection.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        kernel_size: The kernel size of the two convolutions.
        indice_key: Key for indexing in sparse convolution operations. Defaults to :code:`None`.
        norm_fn: The function that should be used for normalizing the values before each convolutional layer. By
            default, batch normalization is used.
        normalize_before_conv: Whether to apply :code:`norm_fn` before the first convolution layer.
            Defaults to :code:`True`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        indice_key: Optional[str] = None,
        norm_fn: functools.partial = functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1),
        normalize_before_conv: bool = True,
    ):
        super().__init__()

        # residual connection either for unchanged number of channels or for increased number of channels
        if in_channels == out_channels:
            self.identity = nn.Identity()
        else:
            self.identity = spconv.SubMConv3d(in_channels, out_channels, kernel_size=1, bias=False)

        modules: List[nn.Module] = []
        if normalize_before_conv:
            modules.extend(
                [
                    norm_fn(in_channels),
                    nn.ReLU(),
                ]
            )
        modules.extend(
            [
                spconv.SubMConv3d(
                    in_channels,
                    out_channels,
                    kernel_size=int(kernel_size),
                    padding=int((kernel_size - 1) / 2),
                    bias=False,
                    indice_key=indice_key,
                ),
                norm_fn(out_channels),
                nn.ReLU(),
                spconv.SubMConv3d(
                    out_channels,
                    out_channels,
                    kernel_size=int(kernel_size),
                    padding=int((kernel_size - 1) / 2),
                    bias=False,
                    indice_key=indice_key,
                ),
            ]
        )

        # 2 subsequent conv blocks, RF = 3x3x3 each
        self.conv = spconv.SparseSequential(*modules)

    def forward(self, x: spconv.SparseConvTensor):
        r"""
        Forward pass of the residual block.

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
        identity = spconv.SparseConvTensor(x.features, x.indices, x.spatial_shape, x.batch_size)
        output = self.conv(x)
        out_feats = output.features + self.identity(identity).features
        output = output.replace_feature(out_feats)

        return output
