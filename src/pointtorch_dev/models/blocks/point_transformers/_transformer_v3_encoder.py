"""Encoder block of the PointTransformerV3 architecture."""

# pylint: disable=duplicate-code

from collections import OrderedDict
from typing import Callable, List, Optional, Type, Union

import torch
from torch import nn

from ._serialized_pooling import SerializedPooling
from ._transformer_blocks import SerializedBlock
from .utils import get_padding_and_inverse, get_relative_positions


class TransformerV3Encoder(nn.Module):
    r"""
    Encoder Module of the PointTransformerV3.

    Args:
        num_layers: The number of serialized attention blocks.
        input_dim: The number of input feature channels.
        output_dim: The number of output feature channels.
        num_heads: The number of attention heads used.
        stride: The factor that is used to determine the voxel size in the downsampled point cloud: Groups of
            :math:`stride^3` voxels of the input point clouds are clustered to a voxel of the downsampled output point
            cloud. Must be a power of two due to the way voxels are clustered using the serialization code. 
            Defaults to 2.
        patch_size: The number of neighboring points considered together for the attention mechanism.
            Defaults to 1024.
        norm_layer: Type of the normalization layer used in the serialized pooling module.
            Defaults to :code:`torch.nn.LayerNorm`.
        block_norm_layer: Type of the normalization layer in the MLP of serialized blocks.
            Defaults to :code:`torch.nn.LayerNorm`.
        activation_layer: Type of the activation layer used in the serialized pooling module and the
            serialized blocks. Defaults to :code:`torch.nn.GELU`.
        mlp_ratio: Expansion ratio that determines the hidden dimension of the MLP in the serialized blocks:
            The hidden dimension of the MLP is :code:`mlp_ratio * feature_dim`. Defaults to 4.0.
        qkv_bias: Whether to use biases in the linear layers of the serialized attention that compute the attention
            query, key, and value. Defaults to :code:`True`.
        qk_scale: Factor to scale the query and key tensor by during the self attention mechanism. See `Ashish \
            Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia \
            Polosukhin. "Attention Is All You Need." 31st Conference on Neural Information Processing Systems \
            (NIPS 2017). <https://doi.org/10.48550/arXiv.1706.03762>`__ for an explanation of scaled dot-product
            attention. If set to :code:`None`, the default scaling factor for scaled dot-product attention is used.
            Defaults to :code:`None`.
        p_dropout_attention: Dropout probability for the attention layers. Defaults to 0.
        p_dropout_projection: Dropout probability for the feature projection layers in the serialized attention.
            Defaults to 0.
        p_drop_paths: Drop path rate for stochastic depth during each serialized block. Can either be provided as a
            single value that is used for all blocks or as a list that contains one value for each block. 
            Defaults to 0.
        pre_norm: Whether to apply the first normalization layer before the serialized attention module in the
            serialized blocks instead of after it. Defaults to :code:`True`.
        order_count: Number of different serialization orders. Defaults to 0.
        cpe_indice_key: Key that indicates the current layer in the Point Transformer V3 and is used by the sparse
            convolution in the enhanced conditional positional encoding (xCPE) in the serialized blocks. It allows the
            module to detect whether point indices have already been computed to avoid recomputations. 
            Defaults to :code:`None`.
        enable_rpe: Whether to use relative positional encoding (RPE). When flash attention is used, RPE is not used
            and the xCPE in the serialized blocks is the only form of positional encoding used. 
            Therefore, this parameter has to be set to :code:`False` when flash attention is used. Defaults to
            :code:`False`.
        enable_flash: Whether to use flash attention. It is recommended to use flash attention when using serialized
            attention, but in case flash attention is not installed, this option allows disabling it. 
            Defaults to :code:`True`.
        enable_checkpointing: Whether to enable checkpointing for the grouped vector attention module. Defaults to
            :code:`False`.
        upcast_attention: Whether to upcast the query and key tensors to 32-bit float precision before computing the
            attention. Since flash attention only works with 16-bit float precision, this has to be set to :code:`False`
            when flash attention is used. Defaults to :code:`False`.
        upcast_softmax: Whether to upcast the attention tensor to 32-bit float precision before applying the
            softmax function to it. Since flash attention only works with 16-bit float precision, this has to be set to
            :code:`False` when flash attention is used. Defaults to :code:`False`.
    """

    def __init__(  # pylint: disable=too-many-arguments, disable=too-many-locals
        self,
        num_layers: int,
        input_dim: int,
        output_dim: int,
        num_heads: int,
        *,
        stride: int = 2,
        patch_size: int = 1024,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        block_norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        activation_layer: Union[Type[nn.GELU], Type[nn.ReLU]] = nn.GELU,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        p_dropout_attention: float = 0.0,
        p_dropout_projection: float = 0.0,
        p_drop_paths: Optional[List[float]] = None,
        pre_norm: bool = True,
        order_count: int = 0,
        cpe_indice_key: Optional[str] = None,
        enable_rpe: bool = False,
        enable_flash: bool = True,
        enable_checkpointing: bool = False,
        upcast_attention: bool = False,
        upcast_softmax: bool = False,
    ) -> None:
        super().__init__()
        p_drop_paths = [0.0] * num_layers if p_drop_paths is None else p_drop_paths
        self.enable_rpe = enable_rpe
        self.order_count = order_count
        self.patch_size = patch_size
        self.down = SerializedPooling(
            input_dim=input_dim,
            output_dim=output_dim,
            stride=stride,
            norm_layer=norm_layer,
            activation_layer=activation_layer,
        )

        blocks = []
        for layer in range(num_layers):
            block = SerializedBlock(
                feature_dim=output_dim,
                num_heads=num_heads,
                patch_size=patch_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                p_dropout_attention=p_dropout_attention,
                p_dropout_projection=p_dropout_projection,
                p_drop_path=p_drop_paths[layer],
                norm_layer=block_norm_layer,
                activation_layer=activation_layer,
                pre_norm=pre_norm,
                order_index=layer % order_count,
                cpe_indice_key=cpe_indice_key,
                enable_rpe=enable_rpe,
                enable_flash=enable_flash,
                enable_checkpointing=enable_checkpointing,
                upcast_attention=upcast_attention,
                upcast_softmax=upcast_softmax,
            )
            blocks.append((f"block_{layer}", block))
        self.blocks = torch.nn.Sequential(OrderedDict(blocks))

    def forward(  # pylint: disable=too-many-positional-arguments, disable=too-many-locals
        self,
        features: torch.Tensor,
        batch_indices: torch.Tensor,
        grid_coords: torch.Tensor,
        serialization_depth: int,
        serialization_code: torch.Tensor,
    ):
        r"""
        Forward pass of the encoder module.

        Args:
            features: Input features.
            batch_indices: Indices indicating to which input point cloud each voxel in the batch belongs.
            grid_coords: Coordinates of the voxels on the grid. Grid coordinates must be normalized so that the
                minimum coordinates are :math:`(0, 0, 0)`.
            serialization_depth: Number of bits the serialization code is encoded in. Since downsampling is achieved
                by shifting bits out of the serialization code, this determines the maximum possible stride the
                point clouds can still be downsampled by.
            serialization_code: Encoded serializations of the point clouds. For each space-filling curve used to
                serialize the point clouds, this tensor includes the index of each voxel in the point clouds in the
                enumeration of all voxels on the grid (including empty voxels that are not part of the point clouds)
                along that curve. This is used to determine the order of voxels in the serialization of the
                downsampled point cloud without recomputing the serialization.

        Returns:
            Tuple of ten tensors, a SparseConvTensor, an int, and a tuple of tensors.

            - The first tensor contains the encoded features of the downsampled point cloud.
            - The second tensor contains indices indicating to which downsampled point clouds each point belongs.
            - The third tensor contains the coordinates of the voxels on the grid in the downsampled point clouds.
            - The SparseConvTensor is a representation of the downsampled output voxels as an SparseConvTensor. \
              It does not contain the current features and must be updated before being used.
            - The int represents the remaining serialization depth in the downsampled point clouds (see input).
            - The fourth tensor contains the encoded serializations of the downsampled point clouds (see input).
            - The fifth tensor contains the order of the voxels in the downsampled point cloud in the serialization \
              for each curve used to serialize the point clouds.
            - The sixth tensor contains the inverse of the order of the voxels in the downsampled point cloud in the \
              serialization for each curve used to serialize the point clouds.
            - The seventh tensor contains the indices of the voxels in the input point clouds each voxel in the \
              downsampled point clouds belongs to.
            - The eighth tensor contains the indices to be applied to the downsampled point clouds to pad them to \
              multiples of the patch size.
            - The ninth tensor contains the indices to be applied to the padded downsampled point clouds to obtain the\ 
              original downsampled point clouds.
            - The tenth tensor contains offsets of the patches of the downsampled point clouds after padding.
            - The tuple contains a number of tensors equal to the number of curves used to serialize the point cloud. \
              For each patch, these tensors contain the positions of all voxels in the patch relative to each voxel in \
              the patch. They are only provided if relative positional encoding (RPE) is used. \
              Otherwise, the tuple is `None`.

        Shape:
            - :code:`features`: :math:`(V, D)`
            - :code:`batch_indices`: :math:`(V)`
            - :code:`grid_coords`: :math:`(V, 3)`
            - :code:`serialization_code`: :math:`(S, V)`
            - Output: :math:`((V', D), (V'), (V', 3), (V', 3), \text{ Integer}, (S, V'), (S, V'), (S, V'), (S, V'),\
              (V'), (V'_{pad}), (V'), (P' + 1), (S, P', K, K, 3))`

            | where
            |
            | :math:`V = \text{ number of voxels}`
            | :math:`V' = \text{ number of voxels after downsampling}`
            | :math:`D = \text{ number of input feature channels}`
            | :math:`S = \text{ number of curves used for serialization}`
            | :math:`V'_{pad} = \text{ number of points in the downsampled point cloud after padding}`
            | :math:`P' = \text{ number of patches in the downsampled point cloud}`
            | :math:`K = \text{ patch size}`

        """
        (
            features,
            batch_indices,
            point_cloud_sizes,
            grid_coords,
            sparse_conv_points,
            serialization_depth,
            serialization_code,
            serialization_order,
            serialization_inverse,
            voxel_indices,
        ) = self.down(
            features=features,
            batch_indices=batch_indices,
            grid_coords=grid_coords,
            serialization_depth=serialization_depth,
            serialization_code=serialization_code,
        )

        # While flash attention can handle point clouds that are smaller than a single patch,
        # the relative positional encoding (RPE) can only handle point clouds with a size that is a multiple of the
        # patch size. Therefore, small point clouds have to be padded when using RPE.
        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            self.patch_size,
            point_cloud_sizes,
            pad_small_point_clouds=self.enable_rpe,
        )
        relative_positions = (
            [
                get_relative_positions(
                    self.patch_size,
                    grid_coords,
                    serialization_order[i][padding_indices],
                )
                for i in range(self.order_count)
            ]
            if self.enable_rpe
            else None
        )

        for block in self.blocks:
            features = block(
                features,
                sparse_conv_points,
                serialization_order,
                serialization_inverse,
                padding_indices,
                unpadding_indices,
                patch_offsets,
                relative_positions,
            )

        return (
            features,
            batch_indices,
            grid_coords,
            sparse_conv_points,
            serialization_depth,
            serialization_code,
            serialization_order,
            serialization_inverse,
            voxel_indices,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        )
