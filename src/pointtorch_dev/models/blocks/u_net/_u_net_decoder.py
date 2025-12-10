"""Decoder block of the U-Net architecture."""

__all__ = ["UNetDecoder"]

from collections import OrderedDict
import functools
from typing import Type

import torch
from torch import nn
import spconv.pytorch as spconv


class UNetDecoder(nn.Module):
    """
    Decoder block of the U-Net architecture. It applies a deconvolution to its input features from the previous
    encoder or decoder block. By default, the number of feature channels is halfed in the upsampling step. There is
    also a skip connection to the corresponding encoder block, realized by a concatenation and two consecutive
    convolutions.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        norm_fn: The function that should be used for normalizing the values after each convolutional layer.
        num_blocks: The number of times the :code:`block` module should be applied after the deconvolution.
        block: The type of block module that should be applied after the deconvolution.
        kernel_size: The kernel size that is used in the executions of :code:`block`.
        indice_key: The id used for indexing the `block` instances. It is 1 per default. It should be set to the index
            of the decoder block.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        in_channels: int,
        out_channels: int,
        norm_fn: functools.partial,
        num_blocks: int,
        block: Type[nn.Module],
        kernel_size: int,
        *,
        indice_key_id: int = 1,
    ) -> None:

        super().__init__()

        deconvolution_block = OrderedDict(
            {
                "bn": norm_fn(in_channels),
                "relu": nn.ReLU(),
                "conv": spconv.SparseInverseConv3d(
                    in_channels, out_channels, kernel_size=2, bias=False, indice_key=f"spconv{indice_key_id}"
                ),
            }
        )

        self.deconvolution = spconv.SparseSequential(deconvolution_block)

        residual_connection_blocks = OrderedDict(
            {
                f"block_{rep}": block(
                    2 * out_channels if rep == 0 else out_channels,
                    out_channels,
                    kernel_size,
                    indice_key=f"subm{indice_key_id}",
                    norm_fn=norm_fn,
                )
                for rep in range(num_blocks)
            }
        )

        self.conv = spconv.SparseSequential(residual_connection_blocks)

    def forward(self, x: spconv.SparseConvTensor, skip_tensor: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        r"""
        Forward pass of the U-Net decoder block.

        Args:
            x: Input tensor.
            skip_tensor: The features from the skip connection to the corresponding encoder block.

        Returns:
            Transformed features.

        Shape:
            - :code:`x`: :math:`(V, D)`
            - :code:`skip_tensor`: :math:`(V', D')`
            - Output: :math:`(V', D')`

            | where
            |
            | :math:`V = \text{ number of filled voxels before the deconvolution}`
            | :math:`V' = \text{ number of filled voxels after the deconvolution}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`D' = \text{ number of output feature channels}`
        """

        output: spconv.SparseConvTensor = self.deconvolution(x)

        out_feats = torch.cat((skip_tensor.features, output.features), dim=1)
        output = output.replace_feature(out_feats)
        output = self.conv(output)

        return output
