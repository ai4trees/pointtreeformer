""" UNet architecture based on sparse convolutions. """

__all__ = ["PointBasedMLP", "ResidualBlock", "SparseVoxelMLP", "UNet", "UNetEncoder", "UNetDecoder"]

from collections import OrderedDict
import functools
from typing import Dict, Optional, Tuple, List, Type, Union

import torch
from torch import nn
import spconv.pytorch as spconv
from spconv.pytorch.modules import SparseModule
from spconv.pytorch.utils import PointToVoxel


class SparseVoxelMLP(spconv.SparseConv3d):
    """
    1x1 convolution for sparse tensors. This module can be used to implement point-wise MLP layers, e.g., layers that
    map the input channels of each point to a different number of output channels.
    """

    def forward(self, x: spconv.SparseConvTensor, _=None):  # pylint: disable=arguments-renamed
        r"""
        Forward pass of the SparseMLP module.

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


class ResidualBlock(SparseModule):
    """
    Residual block of the UNet architecture. It consists of two convolutions and applies a residual connection.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        norm_fn: The function that should be used for normalizing the values before each convolutional layer.
        kernel_size: The kernel size of the two convolutions.
        indice_key: Key for indexing in sparse convolution operations. Defaults to :code:`None`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_fn: functools.partial,
        kernel_size: int,
        *,
        indice_key: Optional[str] = None,
    ):
        super().__init__()

        # residual connection either for unchanged number of channels or for increased number of channels
        if in_channels == out_channels:
            self.identity = nn.Identity()
        else:
            self.identity = SparseVoxelMLP(in_channels, out_channels, kernel_size=1, bias=False)
        # 2 subsequent conv blocks, RF = 3x3x3 each
        self.conv = spconv.SparseSequential(
            norm_fn(in_channels),
            nn.ReLU(),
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
        )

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


class PointBasedMLP(nn.Sequential):
    """
    Point-based multi-layer perceptron.

    Args:
        in_channels: The number of input channels.
        out_channels: The number of output channels.
        norm_fn: The function that should be used for normalizing the values after each linear layer. If no function is
            provided, no normalization will be done. Defaults to :code:`None`.
        num_layers: The number of linear layers for this module. Defaults to 2.
    """

    def __init__(
        self, in_channels: int, out_channels: int, norm_fn: Optional[functools.partial] = None, num_layers: int = 2
    ) -> None:
        modules: List[Tuple[str, nn.Module]] = []
        for layer in range(num_layers - 1):
            modules.append((f"linear_{layer}", nn.Linear(in_channels, in_channels)))
            if norm_fn:
                modules.append((f"norm_{layer}", norm_fn(in_channels)))
            modules.append((f"relu_{layer}", nn.ReLU()))
        modules.append((f"linear_{num_layers - 1}", nn.Linear(in_channels, out_channels)))

        module_sequence = OrderedDict(modules)

        super().__init__(module_sequence)

    def init_weights(self) -> None:
        """
        Initalizes weights and biases to pre-determined values for itself and its sub modules.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        nn.init.normal_(self[-1].weight, 0, 0.01)
        nn.init.constant_(self[-1].bias, 0)


class UNetEncoder(nn.Module):
    """
    An encoder blocks of the U-Net architecture. It applies a specified number of consecutive convolutions. If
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

        blocks = OrderedDict(
            [
                (f"block_{i}", block(in_channels, in_channels, norm_fn, kernel_size, indice_key=f"sumb{indice_key_id}"))
                for i in range(num_blocks)
            ]
        )
        # 2 residual blocks with RF 5x5x5 each; RF += 8 ()
        self.blocks = spconv.SparseSequential(blocks)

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
            - Output: :math:`(V, D)` if :code:`downsample` is :code:`None`. Otherwise a tuple of two tensors is returned
                where the first has shape :math:`(V', D')` and the second :math:`(V, D)`.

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


class UNetDecoder(nn.Module):
    """
    A decoder block of the U-Net architecture. It applies a deconvolution to its input features from the previous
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
                    norm_fn,
                    kernel_size,
                    indice_key=f"subm{indice_key_id}",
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


# The following calculations do not account for the input convolutions which further increase the receptive field.
# receptive field of ublock with n = len(nPlanes): (1 + block_reps * ((kernel_size - 1) * 2) * 2^(n-1)) + block_reps *
# ((kernel_size - 1) * 2) * (2^(n-1) - 1) (proof by induction)

# derivation for block_reps = 2 and kernel_size = 3
# derivation: 9 * 2 + 8
# derivation: (9 * 2 + 8) * 2 + 8
# derivation: ((9 * 2 + 8) * 2 + 8) * 2 + 8
# derivation: (((9 * 2 + 8) * 2 + 8) * 2 + 8) * 2 + 8
# etc ...


# for standard configuration of n = 7, it follows that RF = 9 * 2^6 + 8 * (2^6 - 1) = 1080x1080x1080
# for kernel size of 5 instead of 3 it follows for standard configuration that RF = 17 * 2^6 + 16 * (2^6 - 1)
# for kernel size of 3 and n = 2, it follows that RF = 9 * 2^1 + 8 * (2^1 - 1) = 26
class UNet(torch.nn.Module):
    r"""
    U-Net architecture. The implementation is based on that from `Henrich, Jonathan, et al. "TreeLearn: A \
    Comprehensive Deep Learning Method for Segmenting Individual Trees from Forest Point Clouds." arXiv preprint \
    arXiv:2309.08471 (2023). <https://arxiv.org/abs/2309.08471>`__. It uses voxelization and sparse convolutions to
    deal with high resolution point clouds with many empty voxels. After the U-Net operations, the features from each
    voxel are mapped back to the individual points and the final segmentation logits are obtained by a pointwise MLP.
    This module consists of a contracting and expansive path with skip connections between corresponding encoder and
    decoder blocks.

    The implementation currently only supports devices with a CUDA GPU.

    Args:
        input_dim: Number of feature dimensions of the input points.
        blocks: The number of encoder blocks including the bottlneck block. The number of decoder blocks is
            :code:`blocks - 1`. Defaults to 4.
        encoder_layers: The number of residual blocks per encoder block. Defaults to :math:`(2, 2, 2, 2)`.
        encoder_channels: The number of feature channels to be output by each encoder block including the bottleneck
            block. Either a single integer value or a list of integers can be specified. If a single value is provided,
            the number of feature channels is increased by the number of feature channels of the first encoder block in
            each subsequent encoder block. The number of feature channels for the first encoder block defaults to 32. If
            a list of values is provided and :code:`blocks` is not :code:`None`, it must have :code:`blocks` entries.
        decoder_layers: The number of residual blocks per decoder block. Defaults to :math:`(2, 2, 2, 2)`.
        decoder_channels: The number of feature channels to be output by each decoder block. By default, the number of
            feature channels is set to the same name of feature channels as for the corresponding encoder block.
        kernel_size: The kernel size used for the initial input convolution and intermediate convolution steps. Defaults
            to 3.
        spatial_shape: Default spatial shape of batches.
        maximum_number_of_points_per_voxel: Number of points that are sampled from each voxel to compute its mean
            features.
        use_input_conv: Whether a convolution should be applied before passing the model inputs to the first encoder
            block. This can be used to map input feature channels to the number of input feature channels expected by
            the first encoder block. This option must be enabled when the number of input features and the number of
            feature channels used in the first encoder block are different. Defaults to :code:`True`.
        voxel_size: The size of each voxel for the voxelization. Defaults to 0.1 m.
    """

    def __init__(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        input_columns: Union[int, List[str]],
        *,
        blocks: Optional[int] = None,
        encoder_layers: Optional[List[int]] = None,
        encoder_channels: Optional[Union[List[int], int]] = None,
        decoder_layers: Optional[List[int]] = None,
        decoder_channels: Optional[List[int]] = None,
        kernel_size: Optional[int] = None,
        spatial_shape: Optional[Tuple[float, ...]] = None,
        maximum_number_of_points_per_voxel: Optional[int] = None,
        use_input_conv: bool = True,
        voxel_size: Optional[float] = None,
    ) -> None:

        super().__init__()
        self.voxel_size = 0.1 if voxel_size is None else voxel_size

        if blocks is not None:
            self._blocks = blocks
        elif encoder_layers is not None:
            self._blocks = len(encoder_layers)
        elif encoder_channels is not None and isinstance(encoder_channels, list):
            self._blocks = len(encoder_channels)
        elif decoder_layers is not None:
            self._blocks = len(decoder_layers)
        elif decoder_channels is not None:
            self._blocks = len(decoder_channels)
        else:
            self._blocks = 4

        if encoder_layers is None:
            encoder_layers = [2] * self._blocks
        if encoder_channels is None:
            encoder_channels = [32 * (i + 1) for i in range(self._blocks)]
        elif isinstance(encoder_channels, int):
            encoder_channels = [encoder_channels * (i + 1) for i in range(self._blocks)]

        if decoder_layers is None:
            decoder_layers = list(reversed(encoder_layers[:-1]))
        if decoder_channels is None:
            decoder_channels = list(reversed(encoder_channels))

        if len(encoder_layers) != self._blocks:
            raise ValueError(
                "The specified number of layers per encoder block is not equal to the number of encoder blocks."
            )
        if len(encoder_channels) != self._blocks:
            raise ValueError(
                "The specified number of channels per encoder block is not equal to the number of encoder blocks."
            )
        # the bottleneck block is included in the encoder blocks, so the number of entries for the decoder blocks is 1
        # less
        if len(decoder_layers) != self._blocks - 1:
            raise ValueError(
                "The specified number of layers per decoder block is not equal to the number of decoder blocks."
            )
        if len(decoder_channels) != self._blocks:
            raise ValueError(
                "The specified number of channels per decoder block is not equal to the number of decoder blocks."
            )

        if maximum_number_of_points_per_voxel is None:
            self.max_num_points_per_voxel = 3
        else:
            self.max_num_points_per_voxel = maximum_number_of_points_per_voxel
        kernel_size = 3 if kernel_size is None else kernel_size
        self.input_dim = input_columns if isinstance(input_columns, int) else len(input_columns)

        self.spatial_shape = spatial_shape

        norm_fn = functools.partial(nn.LayerNorm, eps=1e-4)

        self.input_conv: Optional[torch.nn.Module] = None
        if use_input_conv:
            self.input_conv = spconv.SparseSequential(
                spconv.SubMConv3d(
                    self.input_dim,
                    encoder_channels[0],
                    kernel_size=kernel_size,
                    padding=(int((kernel_size - 1) / 2)),
                    bias=False,
                    indice_key="subm1",
                )
            )
        else:
            if self.input_dim != encoder_channels[0]:
                raise ValueError(
                    "The input dimensionality must be equal to the number of channels of the first \
                                 encoder layer if 'use_input_conv' is set to False."
                )

        encoder_blocks: OrderedDict[str, nn.Module] = OrderedDict()
        decoder_blocks: OrderedDict[str, nn.Module] = OrderedDict()

        for i in range(self._blocks - 1):
            encoder_blocks[f"layer_{i}"] = UNetEncoder(
                encoder_channels[i],
                encoder_channels[i + 1],
                norm_fn,
                encoder_layers[i],
                ResidualBlock,
                kernel_size,
                indice_key_id=i + 1,
            )
        self.encoder = spconv.SparseSequential(encoder_blocks)

        self.bottleneck = UNetEncoder(
            encoder_channels[-1],
            encoder_channels[-1],
            norm_fn,
            encoder_layers[-1],
            ResidualBlock,
            kernel_size,
            indice_key_id=self._blocks,
            downsample=False,
        )

        for i in range(self._blocks - 1):
            decoder_blocks[f"layer_{i}"] = UNetDecoder(
                decoder_channels[i],
                decoder_channels[i + 1],
                norm_fn,
                decoder_layers[i],
                ResidualBlock,
                kernel_size,
                indice_key_id=self._blocks - i - 1,
            )
        self.decoder = spconv.SparseSequential(decoder_blocks)

        self._output_channels = decoder_channels[-1]
        self.output_layer = spconv.SparseSequential(norm_fn(decoder_channels[-1]), nn.ReLU())

        self.init_weights()

    def output_channels(self) -> int:
        """Returns the number of feature channels output by the model."""

        return self._output_channels

    def init_weights(self) -> None:
        """
        Initalizes weights and biases to pre-determined values for normalization and PointBasedMLP modules.
        """
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, PointBasedMLP):
                m.init_weights()

    def forward(  # pylint: disable=too-many-locals
        self, x: torch.Tensor, batch_indices: torch.Tensor, point_cloud_sizes: torch.Tensor
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        r"""
        Forward pass of U.Net architecture.

        Args:
            x: Input tensor.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.

        Returns:
            Task-specific segmentation outputs as returned by the task-specific segmentation head.

        Shape:
            - :code:`x`: :math:`(N, D)`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`B = \text{ batch size}`
        """

        batch_size = len(point_cloud_sizes)
        voxel_feats, voxel_coords, v2p_map, spatial_shape = self.voxelize(
            x, batch_indices, batch_size, k=self.max_num_points_per_voxel
        )

        sparse_x: spconv.SparseConvTensor = spconv.SparseConvTensor(
            voxel_feats, voxel_coords.int(), spatial_shape, batch_size
        )

        if self.input_conv is not None:
            sparse_x = self.input_conv(sparse_x)

        skip_connections: List[spconv.SparseConvTensor] = []

        # encoder
        for i in range(self._blocks - 1):
            sparse_x, skip_features = self.encoder[i](sparse_x)
            skip_connections.append(
                spconv.SparseConvTensor(
                    skip_features.features, skip_features.indices, skip_features.spatial_shape, skip_features.batch_size
                )
            )

        sparse_x = self.bottleneck(sparse_x)

        # decoder
        for i in range(self._blocks - 1):
            skip_features = skip_connections.pop()
            sparse_x = self.decoder[i](sparse_x, skip_features)

        sparse_x = self.output_layer(sparse_x)

        output_feats = sparse_x.features[v2p_map]

        return output_feats

    def voxelize(  # pylint: disable=too-many-locals
        self, feats: torch.Tensor, batch_indices: torch.Tensor, batch_size: int, k: int, *, epsilon: float = 1.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""
        Assigns each point to a voxel.

        Args:
            feats: Input features.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            batch_size: Batch size.
            k: The number of points per voxel that represent its features.
            epsilon: Small offset value to be used to extend the range of the voxel grid so that no new voxel cells are
                created for points that lie exactly on the boundary of the voxel grid.

        Returns:
            A tuple consisting of four tensors: The first tensor are the features of the voxels. The second tensor are
                the corresponding grid cells of the voxels. The third tensor are the grid cell indices of each point
                in the input tensor. The fourth tensor are the number of grid cells in each dimension.

        Shape:
            - :code:`feats`: :math:`(N, D)`
            - :code:`batch_indices`: :math:`(N)`
            - Output: The first element of the tuple has shape :math:`(V, k, D)`. The second has shape :math:`(V, 4)`
              where the first entry of each row is the batch index, and the last three entries are the grid cell
              positions. The third has shape :math:`(N)`. The fourth has shape :math:`(3)`.

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`V = \text{ number of filled voxels}`
        """
        voxel_coords: List[torch.Tensor] = []
        voxel_feats: List[torch.Tensor] = []
        v2p_maps: List[torch.Tensor] = []
        total_len_voxels = 0
        for batch_idx in range(batch_size):
            feats_one_element = feats[batch_indices == batch_idx]
            min_range = torch.min(feats_one_element[:, :3], dim=0).values
            max_range = torch.max(feats_one_element[:, :3], dim=0).values + epsilon

            voxelizer = PointToVoxel(
                vsize_xyz=[self.voxel_size, self.voxel_size, self.voxel_size],
                coors_range_xyz=min_range.tolist() + max_range.tolist(),
                num_point_features=feats.shape[1],
                max_num_voxels=len(feats),
                max_num_points_per_voxel=k,
                device=feats.device,
            )
            voxel_feat, voxel_coord, _, v2p_map = voxelizer.generate_voxel_with_id(feats_one_element)
            assert torch.sum(v2p_map == -1) == 0
            voxel_coord[:, [0, 2]] = voxel_coord[:, [2, 0]]
            voxel_coord = torch.cat(
                (torch.full((len(voxel_coord), 1), fill_value=batch_idx, device=feats.device), voxel_coord), dim=1
            )
            # get mean feature of voxel
            zero_rows = torch.sum(voxel_feat == 0, dim=2) == voxel_feat.shape[2]
            voxel_feat[zero_rows] = float("nan")
            voxel_feat = torch.nanmean(voxel_feat, dim=1)

            # the approach of setting values to nan fails, if a there is a voxel containing only
            # the point at the position (0, 0, 0). So the following code checks if there is at most
            # one voxel containing only the point at position (0, 0, 0), and if so, resets the
            # voxel feature value at the according position.
            nan_voxels = torch.where(torch.isnan(torch.sum(voxel_feat, dim=1)))[0]
            if len(nan_voxels) > 0:
                assert (
                    len(nan_voxels) == 1
                ), "only one voxel with features as nan (the voxel containing the point with \
                    the position (0, 0, 0)) should be able to exist"

                nan_voxel = nan_voxels[0]
                nan_voxel_point = feats_one_element[torch.where(v2p_map == nan_voxel)[0]]
                zero_point = torch.tensor([0] * feats.shape[1], device=feats_one_element.device)
                assert (
                    torch.sum(nan_voxel_point == zero_point) == feats.shape[1]
                ), "the voxel containing a nan value \
                    may only contain point with the position (0, 0, 0)"

                voxel_feat[nan_voxel] = zero_point

            voxel_feat = torch.hstack([voxel_feat[:, 3:], voxel_feat[:, :3]])

            voxel_coords.append(voxel_coord)
            voxel_feats.append(voxel_feat)
            v2p_maps.append(v2p_map + total_len_voxels)
            total_len_voxels += len(voxel_coord)
        voxel_coords_tensor = torch.cat(voxel_coords, dim=0)
        voxel_feats_tensor = torch.cat(voxel_feats, dim=0)
        point_to_voxel_maps_tensor = torch.cat(v2p_maps, dim=0)
        spatial_shape = voxel_coords_tensor.max(dim=0).values + 1

        return voxel_feats_tensor, voxel_coords_tensor, point_to_voxel_maps_tensor, spatial_shape[1:]
