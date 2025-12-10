"""U-Net architecture based on sparse convolutions."""

__all__ = ["UNet"]

from collections import OrderedDict
import functools
from typing import List, Optional, Tuple, Union

import spconv.pytorch as spconv
from spconv.pytorch.utils import PointToVoxel
import torch
from torch import nn

from pointtorch_dev.models.blocks.u_net import ResidualBlock, UNetDecoder, UNetEncoder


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
        input_columns: Number of feature dimensions of the input points or list of input column names.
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
        min_spatial_shape: Optional[int] = None,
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
        self.min_spatial_shape = min_spatial_shape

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
        """Returns: The number of feature channels output by the model."""

        return self._output_channels

    def init_weights(self) -> None:
        """
        Initalizes weights and biases to pre-determined values for normalization and PointBasedMLP modules.
        """
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(  # pylint: disable=too-many-locals
        self, x: torch.Tensor, batch_indices: torch.Tensor, point_cloud_sizes: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[List[torch.Tensor], torch.Tensor]]:
        r"""
        Forward pass of U.Net architecture.

        Args:
            x: Input tensor.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud.

        Returns:
            Output features of the last decoder layer.

        Shape:
            - :code:`x`: :math:`(N_1 + ... + N_B, D_{int})`
            - :code:`batch_indices`: :math:`(N_1 + ... + N_B)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: :math:`(N_1 + ... + N_B, D_{out})`.

            | where
            |
            | :math:`B = \text{ batch size}`
            | :math:`N_i = \text{ number of points in the i-th input point cloud}`
            | :math:`D_{in} = \text{ number of input feature channels}`
            | :math:`D_{out} = \text{ number of output feature channels}`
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
                    skip_features.features,
                    skip_features.indices,
                    skip_features.spatial_shape,
                    skip_features.batch_size,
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
        self,
        feats: torch.Tensor,
        batch_indices: torch.Tensor,
        batch_size: int,
        k: int,
        *,
        epsilon: float = 1.0,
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
                (torch.full((len(voxel_coord), 1), fill_value=batch_idx, device=feats.device), voxel_coord),
                dim=1,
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
        spatial_shape = spatial_shape[1:]
        if self.min_spatial_shape is not None:
            spatial_shape = torch.clip(spatial_shape, self.min_spatial_shape)

        return (
            voxel_feats_tensor,
            voxel_coords_tensor,
            point_to_voxel_maps_tensor,
            spatial_shape,
        )
