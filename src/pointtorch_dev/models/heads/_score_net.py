"""ScoreNet architecture."""

__all__ = ["ScoreNet"]

from typing import List, Optional, Union

from pointtorch.operations.torch import max_pooling
import torch

from pointtorch_dev.models.backbones._u_net import UNet
from pointtorch_dev.models.blocks._point_mlp import PointMLP


class ScoreNet(torch.nn.Module):
    """
    ScoreNet architecture that can predict the quality of instance proposals in instance segmentation tasks. The
    architecture was proposed in `Jiang, Li, et al. "Pointgroup: Dual-Set Point Grouping for 3D Instance \
    Segmentation." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern recognition. 2020. \
    <https://doi.org/10.1109/CVPR42600.2020.00492>`__.

    Args:
        input_channels: Number of input channels.
        blocks: The number of encoder blocks including the bottlneck block. The number of decoder blocks is
            :code:`blocks - 1`. Defaults to 2.
        encoder_channels: The number of feature channels to be output by each encoder block including the bottleneck
            block. Either a single integer value or a list of integers can be specified. If a single value is provided,
            the number of feature channels is increased by the number of feature channels of the first encoder block in
            each subsequent encoder block. The number of feature channels for the first encoder block defaults to 32. If
            a list of values is provided and :code:`blocks` is not :code:`None`, it must have :code:`blocks` entries.
        kernel_size: The kernel size of the convolution kernels. Defaults to 3.
            
    Raises:
        ValueError: if :code:`blocks` is not :code:`None` and :code:`encode_channels` is not :code:`None` and the length
            of :code:`encoder_channels` is not equal to :code:`blocks`. 
    """

    def __init__(
        self,
        input_channels: int,
        blocks: Optional[int] = None,
        encoder_channels: Optional[Union[List[int], int]] = None,
        kernel_size: Optional[int] = None,
        **kwargs,  # pylint: disable=unused-argument
    ):
        super().__init__()

        if blocks is not None:
            if isinstance(encoder_channels, list) and blocks != len(encoder_channels):
                raise ValueError(
                    "The specified number of layers per encoder block is not equal to the number of encoder blocks."
                )
            self._blocks = blocks
        elif encoder_channels is not None and isinstance(encoder_channels, list):
            self._blocks = len(encoder_channels)
        else:
            self._blocks = 2

        if encoder_channels is None:
            encoder_channels = [input_channels * (2**i) for i in range(self._blocks)]
        elif isinstance(encoder_channels, int):
            encoder_channels = [encoder_channels * (i + 1) for i in range(self._blocks)]

        self.u_net = UNet(
            input_channels,
            blocks=blocks,
            encoder_channels=encoder_channels,
            use_input_conv=False,
            kernel_size=kernel_size,
        )
        self.head = PointMLP([input_channels, 1], last_layer_with_activation=False)

    def forward(
        self, instance_features: torch.Tensor, instance_indices: torch.Tensor, instance_sizes: torch.Tensor
    ) -> torch.Tensor:
        r"""
        Forward pass of the ScoreNet model.

        Args:
            cluster_features: Coordinates and backbone features of the points of all instance proposals.
            cluster_indices: Indices indicating to which instance proposal each input point belongs.
            point_cloud_sizes: Number of points contained in each input instance proposal.

        Returns:
            Predicted quality score for each instance proposal.

        Shape:
            - :code:`instance_features`: :math:`(N, D)`
            - :code:`instance_indices`: :math:`(N)`
            - :code:`instance_sizes`: :math:`(I)`
            - Output: :math:`(I)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`I = \text{ number of instance proposals}`
        """

        instance_features = self.u_net(instance_features, instance_indices, instance_sizes)
        instance_features = max_pooling(instance_features, instance_indices)

        return self.head(instance_features).view(-1)
