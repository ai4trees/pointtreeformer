"""Serialized embedding module of the PointTransformerV3 architecture."""

__all__ = ["SerializedEmbedding"]

from collections import OrderedDict
from typing import Callable, List, Optional, Type, Union

import spconv.pytorch as spconv
import torch
from torch import nn

from ._transformer_blocks import SerializedBlock
from ._sparse_feature_extractor import SparseFeatureExtractor


class SerializedEmbedding(nn.Module):
    r"""
    SerializedEmbedding module for the PointTransformerV3. It performs serialized embedding by projecting the input
    features into a higher-dimensional space using a convolutional layer, optionally applying normalization and
    activation functions, and then processing the data through a series of serialized attention blocks. It provides a
    way to extract meaningful a representation of the input data for further processing in the Point Transformer V3.

    Args:
        input_dim: The number of input feature channels.
        output_dim: The number of output feature channels.
        num_layers: The number of serialized attention blocks.
        num_heads: The number of attention heads used.
        norm_layer: Type of the normalization layer used in the feature projection. Defaults to :code:`None`.
        activation_layer: Type of the activation layer used in the feature projection. Defaults to :code:`None`.
        patch_size: The number of neighboring points considered together for the attention mechanism.
            Defaults to 1024.
        mlp_ratio: Expansion ratio that determines the hidden dimension of the MLP in the serialized blocks:
            The hidden dimension of the MLP is `mlp_ratio * feature_dim`. Defaults to `4.0`.
        qkv_bias: Whether to use biases in the linear layers of the serialized attention that compute the attention
            query, key, and value. Defaults to `True`.
        qk_scale: Factor to scale the query and key tensor by during the self attention mechanism. See `Ashish \
            Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia \
            Polosukhin. "Attention Is All You Need." 31st Conference on Neural Information Processing Systems 
            (NIPS 2017). <https://doi.org/10.48550/arXiv.1706.03762>`__ for an explanation of scaled dot-product
            attention. If set to :code:`None`, the default scaling factor for scaled dot-product attention is used.
            Defaults to `None`.
        p_dropout_attention: Dropout probability for the attention layers. Defaults to 0.
        p_dropout_projection: Dropout probability for the feature projection layers in the serialized attention.
            Defaults to 0.
        p_drop_paths: Drop path rate for stochastic depth during each serialized block. Can either be provided as a
            single value that is used for all blocks or as a list that contains one value for each block. Defaults to
            0.
        block_norm_layer: Type of the normalization layer in the MLP of serialized blocks.
            Defaults to :code:`torch.nn.LayerNorm`.
        block_activation_layer: Type of the activation layer used in the serialized blocks. Defaults to `nn.GELU`.
        pre_norm: Whether to apply the first normalization layer before the serialized attention module in the
            serialized blocks instead of after it. Defaults to `True`.
        order_count: Number of different serialization orders. Defaults to `0`
        cpe_indice_key: Key that indicates the current layer in the Point Transformer V3 and is used by the sparse
            convolution in the enhanced conditional positional encoding (xCPE) in the serialized blocks. It allows the
            module to detect whether point indices have already been computed to avoid recomputations. 
            Defaults to :code:`None`.
        enable_rpe: Whether to use relative positional encoding (RPE). When flash attention is used, RPE is not used
            and the xCPE in the serialized blocks is the only form of positional encoding used. 
            Therefore, this parameter has to be set to `False` when flash attention is used. Defaults to :code:`False`.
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
        input_dim: int,
        output_dim: int,
        num_layers: int,
        num_heads: int,
        *,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        activation_layer: Union[Type[nn.GELU], Type[nn.ReLU]] = nn.GELU,
        patch_size: int = 1024,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        p_dropout_attention: float = 0.0,
        p_dropout_projection: float = 0.0,
        p_drop_paths: Optional[List[float]] = None,
        block_norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        block_activation_layer: Union[Type[nn.GELU], Type[nn.ReLU]] = nn.GELU,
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
        self.feature_projection = nn.Sequential(
            OrderedDict(
                [
                    (
                        "convolution_layer",
                        spconv.SubMConv3d(
                            input_dim,
                            output_dim,
                            kernel_size=5,
                            padding=1,
                            bias=False,
                            indice_key="stem",
                        ),
                    ),
                    ("sparse_extractor", SparseFeatureExtractor()),
                ]
            )
        )
        if norm_layer is not None:
            self.feature_projection.add_module("norm_layer", norm_layer(output_dim))
        if activation_layer is not None:
            self.feature_projection.add_module("activation_layer", activation_layer())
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
                activation_layer=block_activation_layer,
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

    def forward(  # pylint: disable=too-many-positional-arguments
        self,
        features: torch.Tensor,
        sparse_conv_points: spconv.SparseConvTensor,
        serialization_order: torch.Tensor,
        serialization_inverse: torch.Tensor,
        padding_indices: torch.Tensor,
        unpadding_indices: torch.Tensor,
        patch_offsets: torch.Tensor,
        relative_positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        r"""
        Forward pass of the serialized embedding.

        Args:
            features: Input features.
            sparse_conv_points: Representation of the input voxels as a SparseConvTensor. This is used for the
                enhanced conditional positional encoding (xCPE). The features in the SparseConvTensor are not
                expected to be provided correctly since they are updated from the input features on demand.
            serialization_order: Order of the voxels in the serialization.
            serialization_inverse: Inverse of the order of the voxels in the serialization.
            padding_indices: Indices to be applied into :code:`features` (or other tensors of length :math:`V`) to
                obtain a padded version of the point clouds to multiples of the patch size.
            unpadding_indices: Indices to be applied into padded tensors of length :math:`V_{pad}` to get back the
                unpadded version of the tensor.
            patch_offsets: Offsets of the patches after padding.
            relative_positions: Tuple for each serialization curve.
                For each patch, these tensors contain the positions of all voxels in the patch
                relative to each voxel in the patch. Since this is only needed for the relative positional
                encoding (RPE), it can be set to `None` if RPE is not enabled.

        Returns:
            Output features.

        Shape:
            - :code:`features`: :math:`(V, D)`
            - :code:`sparse_conv_points`: :math:`(V, D)`
            - :code:`serialization_order`: :math:`(S, V)`
            - :code:`serialization_inverse`: :math:`(S, V)`
            - :code:`padding_indices`: :math:`(V_{pad})`
            - :code:`unpadding_indices`: :math:`(V)`
            - :code:`patch_offsets`: :math:`(O)`
            - :code:`relative_positions`: tuple of size :math:`S`, each element is tensor of shape :math:`(P, K, K, 3)`
            - Output: :math:`(V, D)`

            | where
            |
            | :math:`V = \text{ number of voxels}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`S = \text{ number of curves used for serialization}`
            | :math:`(V_{pad}) = \text{ number of voxels after padding}`
            | :math:`(O) = \text{ sum[ceil(point cloud size / patch_size) for all point clouds]}`
            | :math:`P = \text{ number of patches}`
            | :math:`K = \text{ patch size}`
        """
        features = self.feature_projection(sparse_conv_points.replace_feature(features.float()))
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
        return features
