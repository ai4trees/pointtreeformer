"""Attention block modules for Point Transformer architectures."""

__all__ = ["Block", "BlockSequence", "SerializedBlock"]

from collections import OrderedDict
from typing import Any, Callable, List, Optional, Type, Tuple, Union

import spconv.pytorch as spconv
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from pointtorch.operations.torch import knn_search
from .._batch_norm import BatchNorm
from .._drop_path import DropPath
from ._grouped_vector_attention import GroupedVectorAttentionV1, GroupedVectorAttentionV2
from ._serialized_attention import SerializedAttention
from ._sparse_feature_extractor import SparseFeatureExtractor


class Block(nn.Module):
    r"""
    Block for Point Transformers with Grouped Vector Attention.

    Args:
        feature_dim: The number of input and output feature channels.
        groups: The number of groups for grouped vector attention.
        use_attention_v2: Whether to use Grouped Vector Attention V1 or Grouped Vector Attention V2. Defaults to
            :code:`False`.
        p_drop_path: Drop path rate for stochastic depth. Defaults to 0.
        enable_checkpointing: Whether to enable gradient checkpointing for the grouped vector attention module.
            Checkpointing works by trading compute for memory. Rather than storing the intermediate activations of the
            grouped vector attention module for computing backward, they are instead recomputed in backward pass.
            Defaults to :code:`False`.
        attention_parameters: Parameters to be forwarded to the used attention type. Should be empty for Grouped
            Vector Attention V1 and can include :code:`p_dropout: float`, :code:`value_bias: bool`,
            :code:`pos_encoding_multiplier: bool`, :code:`pos_encoding_bias: bool`, and :code:`use_grouped_linear: bool`
            for Grouped Vector Attention V2.
    """

    def __init__(
        self,
        feature_dim: int,
        groups: int,
        *,
        use_attention_v2: bool = False,
        p_drop_path: float = 0.0,
        enable_checkpointing: bool = False,
        **attention_parameters: Any,
    ) -> None:
        super().__init__()
        self.grouped_attention: nn.Module
        if use_attention_v2:
            self.grouped_attention = GroupedVectorAttentionV2(feature_dim, groups, **attention_parameters)
        else:
            self.grouped_attention = GroupedVectorAttentionV1(feature_dim, groups)

        self.feature_projection = nn.Sequential(
            OrderedDict(
                [
                    ("linear", nn.Linear(feature_dim, feature_dim, bias=False)),
                    ("bn", BatchNorm(feature_dim)),
                    ("relu", nn.ReLU(inplace=True)),
                ]
            )
        )

        self.bn_1 = BatchNorm(feature_dim)
        self.bn_2 = BatchNorm(feature_dim)
        self.linear = nn.Linear(feature_dim, feature_dim, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.enable_checkpointing = enable_checkpointing
        self.drop_path = DropPath(p_drop_path)

    def forward(
        self,
        coords: torch.Tensor,
        features: torch.Tensor,
        neighbor_indices: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Forward pass of the block.

        Args:
            coords: Input coordinates.
            features: Input features.
            neighbor_indices: Indices of the neighbors of each point.

        Returns:
            Output features.

        Shape:
            - :code:`coords`: :math:`(N, 3)`
            - :code:`features`: :math:`(N, D)`
            - :code:`neighbor_indices`: :math:`(N, K)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`K = \text{ number of neighbors}`

        """
        # Save the identity tensor for the skip connection.
        identity = features

        # Pass the input through the first fully-connected layer.
        features = self.feature_projection(features)

        # Pass the input through the attention layer.
        if not self.enable_checkpointing:
            # If checkpointing is not enabled, apply the attention layer directly.
            features = self.grouped_attention(coords, features, neighbor_indices)
        else:
            # If checkpointing is enabled, apply the attention layer using checkpointing.
            features = checkpoint(self.grouped_attention, coords, features, neighbor_indices)

        features = self.relu(self.bn_1(features))

        # Pass the input through the second fully-connected layer.
        features = self.bn_2(self.linear(features))

        # Apply the skip connection and the dropout layer.
        features = identity + self.drop_path(features)
        features = self.relu(features)

        return features


class BlockSequence(nn.Module):
    r"""
    Block Sequence for Point Transformers.

    Args:
        num_layers: Number of grouped vector attention (GVA) blocks.
        feature_dim: The number of input and output feature channels.
        groups: The number of groups for grouped vector attention.
        use_attention_v2: Whether to use Grouped Vector Attention V1 or Grouped Vector Attention V2. Defaults to
            :code:`False`.
        num_neighbors: The number of neighbors for grouped vector attention. Defaults to 16.
        enable_checkpointing: Whether to enable checkpointing for the grouped vector attention module. Defaults to
            :code:`False`.
        p_drop_path: Drop path rate for stochastic depth. A list of values can be provided to specify different drop
            path rates for each block of the sequence. Defaults to 0.
        attention_parameters: Parameters to be forwarded to the used attention type. Should be empty for Grouped
            Vector Attention V1 and can include :code:`p_dropout: float`, :code:`value_bias: bool`,
            :code:`pos_encoding_multiplier: bool`, :code:`pos_encoding_bias: bool`, and :code:`use_grouped_linear: bool`
            for Grouped Vector Attention V2.

    Raises: ValueError if :code:`p_drop_paths` is a list whose length is not equal to the number of layers.
    """

    def __init__(
        self,
        num_layers: int,
        feature_dim: int,
        groups: int,
        *,
        use_attention_v2: bool = False,
        num_neighbors: int = 16,
        enable_checkpointing: bool = False,
        p_drop_path: Union[float, List[float], Tuple[float]] = 0.0,
        **attention_parameters: Any,
    ) -> None:
        super().__init__()
        self.num_neighbors = num_neighbors
        if isinstance(p_drop_path, (list, tuple)):
            p_drop_paths = p_drop_path
            if len(p_drop_paths) != num_layers:
                raise ValueError("The number of drop path rates must be equal to the number of layers.")
        elif isinstance(p_drop_path, float):
            p_drop_paths = [p_drop_path for _ in range(num_layers)]

        blocks = []
        for layer in range(num_layers):
            block = Block(
                feature_dim,
                groups,
                use_attention_v2=use_attention_v2,
                p_drop_path=p_drop_paths[layer],
                enable_checkpointing=enable_checkpointing,
                **attention_parameters,
            )
            blocks.append((f"block_{layer}", block))
        self.blocks = torch.nn.Sequential(OrderedDict(blocks))

    def forward(
        self,
        coords: torch.Tensor,
        features: torch.Tensor,
        batch_indices: torch.Tensor,
        point_cloud_sizes: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Forward pass of the block sequence.

        Args:
            coords: Input coordinates.
            features: Input features.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points in each point cloud in the batch.

        Returns:
            Output features.

        Shape:
            - :code:`coords`: :math:`(N, 3)`
            - :code:`features`: :math:`(N, D)`
            - :code:`batch_indices`: :math:`(N)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: :math:`(N, D)`

            | where
            |
            | :math:`N = \text{ number of points}`
            | :math:`D = \text{ number of feature channels}`
            | :math:`B = \text{ batch size}`
        """
        neighbor_indices, _ = knn_search(
            coords,
            coords,
            batch_indices,
            batch_indices,
            point_cloud_sizes,
            point_cloud_sizes,
            k=self.num_neighbors,
            return_sorted=False,
        )

        for block in self.blocks:
            features = block(coords, features, neighbor_indices)

        return features


class SerializedBlock(nn.Module):
    r"""
    Block for the PointTransformerV3 (PTV3) with Serialized Attention.
    This block includes enhanced conditional positional encoding (xCPE) which consists of a sparse convolutional layer
    with a skip connection that is prepended before the attention layer.

    Args:
        feature_dim: The number of input and output feature channels.
        num_heads: The number of attention heads used.
        patch_size: The number of neighboring points considered together for the attention mechanism. Defaults to 1024.
        mlp_ratio: Expansion ratio that determines the hidden dimension of the MLP: The hidden dimension of the MLP
            is :code:`mlp_ratio * feature_dim`. Defaults to 4.0.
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
        p_drop_path: Drop path rate for stochastic depth. Defaults to 0.
        norm_layer: Type of the normalization layer in the MLP. Defaults to :code:`torch.nn.LayerNorm`.
        activation_layer: Type of the activation layer in the MLP. Defaults to :code:`torch.nn.GELU`.
        pre_norm: Whether to apply the first normalization layer before the serialized attention module instead of
            after it. Defaults to :code:`True`.
        order_index: Index of the serialization oder to be used in the list of serialization orders. Defaults to `0`.
        cpe_indice_key: Key that indicates the current layer in the PointTransformerV3 and is used by the sparse
            convolution in the enhanced conditional positional encoding (xCPE) in the serialized blocks. It allows the
            module to detect whether point indices have already been computed to avoid recomputations. 
            Defaults to :code:`None`.
        enable_rpe: Whether to use relative positional encoding (RPE). When flash attention is used, RPE is not used
            and the xCPE in the `SerializedBlock` is the only form of positional encoding used. 
            Therefore, this parameter has to be set to `False` when flash attention is used. Defaults to :code:`False`.
        enable_flash: Whether to use flash attention. It is recommended to use flash attention when using serialized
            attention, but in case flash attention is not installed, this option allows disabling it. Defaults to
            :code:`True`.
        enable_checkpointing: Whether to enable gradient checkpointing for the serialized attention module and the MLP.
            If enabled, the intermediate activations of these modules are not stored during the forward pass but
            recomputed during the backward pass. The normalization layers are not checkpointed so that the running
            statistics of batch normalization layers are not updated twice. Defaults to :code:`False`.
        upcast_attention: Whether to upcast the query and key tensors to 32-bit float precision before computing the
            attention. Since flash attention only works with 16-bit float precision, this has to be set to :code:`False`
            when flash attention is used. Defaults to :code:`False`.
        upcast_softmax: Whether to upcast the attention tensor to 32-bit float precision before applying the
            softmax function to it. Since flash attention only works with 16-bit float precision, this has to be set to
            :code:`False` when flash attention is used. Defaults to :code:`False`.
    """

    def __init__(  # pylint: disable=too-many-arguments, disable=too-many-locals
        self,
        feature_dim: int,
        num_heads: int,
        *,
        patch_size: int = 1024,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        p_dropout_attention: float = 0.0,
        p_dropout_projection: float = 0.0,
        p_drop_path: float = 0.0,
        norm_layer: Callable[[int], nn.Module] = nn.LayerNorm,
        activation_layer: Union[Type[nn.GELU], Type[nn.ReLU]] = nn.GELU,
        pre_norm: bool = True,
        order_index: int = 0,
        cpe_indice_key: Optional[str] = None,
        enable_rpe: bool = False,
        enable_flash: bool = True,
        enable_checkpointing: bool = False,
        upcast_attention: bool = False,
        upcast_softmax: bool = False,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.pre_norm = pre_norm
        self.enable_checkpointing = enable_checkpointing

        self.cpe = nn.Sequential(
            spconv.SubMConv3d(
                feature_dim,
                feature_dim,
                kernel_size=3,
                bias=True,
                indice_key=cpe_indice_key,
            ),
            SparseFeatureExtractor(),
            nn.Linear(feature_dim, feature_dim),
            norm_layer(feature_dim),
        )

        self.norm1 = norm_layer(feature_dim) if norm_layer is not None else None
        self.attention = SerializedAttention(
            feature_dim=feature_dim,
            num_heads=num_heads,
            patch_size=patch_size,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            p_dropout_attention=p_dropout_attention,
            p_dropout_projection=p_dropout_projection,
            order_index=order_index,
            enable_rpe=enable_rpe,
            enable_flash=enable_flash,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
        )
        self.norm2 = norm_layer(feature_dim) if norm_layer is not None else None

        hidden_dim = int(feature_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            OrderedDict(
                [
                    ("linear_layer_1", nn.Linear(feature_dim, hidden_dim)),
                    ("activation_layer", activation_layer()),
                    ("dropout_1", nn.Dropout(p_dropout_projection)),
                    ("linear_layer_2", nn.Linear(hidden_dim, feature_dim)),
                    ("dropout_2", nn.Dropout(p_dropout_projection)),
                ]
            )
        )

        self.drop_path = DropPath(p_drop_path) if p_drop_path > 0.0 else nn.Identity()

    def forward(  # pylint: disable=too-many-positional-arguments
        self,
        features: torch.Tensor,
        sparse_conv_points: spconv.SparseConvTensor,
        serialization_order: torch.Tensor,
        serialization_inverse: torch.Tensor,
        padding_indices: torch.Tensor,
        unpadding_indices: torch.Tensor,
        patch_offsets: torch.Tensor,
        relative_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""
        Forward pass of the serialized block.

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
            relative_positions: Tuple for each serialization curve. For each patch, these tensors contain the
                positions of all voxels in the patch relative to each voxel in the patch. Since this is only needed for
                the relative positional encoding (RPE), it can be set to :code:`None` if RPE is not enabled.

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
            - :code:`relative_positions`: tuple of size :math:`S`, each element is a tensor: :math:`(P, K, K, 3)`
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
        # enhanced conditional positional encoding
        shortcut = features
        features = self.cpe(sparse_conv_points.replace_feature(features.float()))
        features += shortcut

        shortcut = features
        if self.pre_norm and self.norm1 is not None:
            features = self.norm1(features)
        use_checkpointing = self.enable_checkpointing and self.training and torch.is_grad_enabled()
        attention_inputs = (
            features,
            serialization_order,
            serialization_inverse,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        )
        if not use_checkpointing:
            features = self.attention(*attention_inputs)
        else:
            features = checkpoint(self.attention, *attention_inputs, use_reentrant=False)
        features = self.drop_path(features)
        features += shortcut
        if not self.pre_norm and self.norm1 is not None:
            features = self.norm1(features)

        shortcut = features
        if self.pre_norm and self.norm2 is not None:
            features = self.norm2(features)
        if not use_checkpointing:
            features = self.mlp(features)
        else:
            features = checkpoint(self.mlp, features, use_reentrant=False)
        features = self.drop_path(features)
        features += shortcut
        if not self.pre_norm and self.norm2 is not None:
            features = self.norm2(features)
        return features
