"""Encoder block of the U-Net architecture."""

__all__ = ["UNetEncoder"]

from collections import OrderedDict
import functools
from typing import Tuple, Type, Union

from torch import nn
import spconv.pytorch as spconv


class UNetEncoder(nn.Module):
    """
    Encoder block of the U-Net architecture. It applies a specified number of consecutive convolutions. If
    :code:`downsample` is :code:`True`, the the feature are downsampled afterwards with a strided convolution with a
    stride of 2.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        norm_fn: The function that should be used for normalizing the values after each convolutional layer.
        num_blocks: The number of times the :code:`block` module should be applied after the convolution.
        block: The type of block module that should be applied after the downsampling.
        kernel_size: The kernel size that is used in the executions of :code:`block`.
        indice_key: The id used for indexing the `block` instances. It is 1 per default. It should be set to the index
            of the encoder block.
        downsample: Whether the encoder block should downsample its input. Defaults to :code:`True`.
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
        downsample: bool = True,
    ) -> None:

        super().__init__()
        self._downsample = downsample

        blocks = []
        for i in range(num_blocks):
            if not downsample and i == num_blocks - 1:
                current_out_channels = out_channels
            else:
                current_out_channels = in_channels
            blocks.append(
                (
                    f"block_{i}",
                    block(
                        in_channels,
                        current_out_channels,
                        kernel_size,
                        indice_key=f"subm{indice_key_id}",
                        norm_fn=norm_fn,
                    ),
                )
            )
        # 2 residual blocks with RF 5x5x5 each; RF += 8 ()
        self.blocks = spconv.SparseSequential(OrderedDict(blocks))

        if downsample:
            strided_convolution_block = OrderedDict(
                [
                    ("bn", norm_fn(in_channels)),
                    ("relu", nn.ReLU()),
                    (
                        "conv",
                        spconv.SparseConv3d(
                            in_channels,
                            out_channels,
                            kernel_size=2,
                            padding=1,
                            stride=2,
                            bias=False,
                            indice_key=f"spconv{indice_key_id}",
                        ),
                    ),
                ]
            )

            self.strided_conv = spconv.SparseSequential(strided_convolution_block)

    def forward(
        self, x: spconv.SparseConvTensor
    ) -> Union[spconv.SparseConvTensor, Tuple[spconv.SparseConvTensor, spconv.SparseConvTensor]]:
        r"""
        Forward pass of the U-Net encoder block.

        Args:
            x: Input tensor.

        Returns:
            If :code:`downsample` is :code:`None`, a single tensor containing the transformed features is returned.
            Otherwise, a tuple of two tensors is returned where the first tensor contains the transformed features
            before downsampling and the second tensor the transformed features after downsampling.

        Shape:
            - :code:`x`: :math:`(V, D)`
            - Output: :math:`(V, D')` if :code:`downsample` is :code:`None`. Otherwise a tuple of two tensors is
              returned where the first has shape :math:`(V', D')` and the second :math:`(V, D)`.

            | where
            |
            | :math:`V = \text{ number of filled voxels before downsampling}`
            | :math:`V' = \text{ number of filled voxels after downsampling}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`D' = \text{ number of output feature channels}`
        """

        output = self.blocks(x)

        if self._downsample:
            downsampled_output: spconv.SparseConvTensor = self.strided_conv(output)

            return downsampled_output, output

        return output
