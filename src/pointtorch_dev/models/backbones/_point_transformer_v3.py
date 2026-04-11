"""PointTransformerV3 architecture."""

__all__ = ["PointTransformerV3"]

from collections import OrderedDict
from typing import Any, Dict, Callable, List, Literal, Optional, Tuple, Type, Union, cast
from functools import partial

import torch
from torch import nn

from pointtorch_dev.models.blocks.point_transformers import (
    PDNorm,
    SerializedEmbedding,
    TransformerV3Decoder,
    TransformerV3Encoder,
    utils,
)


class PointTransformerV3(nn.Module):
    r"""
    This class implements the attention-based PointTransformerV3 architecture, as described in
    `Xiaoyang Wu, Li Jiang, Peng-Shuai Wang, Zhijian Liu, Xihui Liu, Yu Qiao, Wanli Ouyang, Tong He, and Hengshuang \
    Zhao. "Point Transformer V3: Simpler, Faster, Stronger." 2024. <https://doi.org/10.48550/arXiv.2312.10035>`__.
    The original implementation can be found at `<https://github.com/Pointcept/PointTransformerV3>`__.
    It takes a batch of point clouds as input, and transforms this unstructured data into a structured representation:
    First, the point clouds are divided into voxels using a regular grid. Then, space-filling curves such as the Z-order
    curve and the Hilbert curve are used to serialize the point clouds by enumerating the voxels according to the order
    in which they are traversed by these curves.

    The backbone is an encoder-decoder-architecture with a configurable number of attention blocks per layer. In all
    encoder layers, the point clouds are downsampled by given strides. Using the encoding of the serialization, the
    serialization of the downsampled point cloud is obtained via bit shifts from the serialization of the original point
    cloud without recomputing it from scratch. The point clouds are later upsampled in the decoder layers. The
    serialized attention blocks use patch attention: the point clouds are divided into patches containing a fixed number
    of voxels and the attention operation is applied to each patch.

    The PointTransformerV3 first embeds the input features to the initial feature dimension with a basic block. Then, it
    increases (per default doubles) the number of feature channels in each encoder layer and decreases it (per default
    halves) in each decoder layer.

    To prevent limiting the receptive field of the attention layers to a single pattern, the :code:`shuffle_orders`
    mechanism can be used. That means that the different serialization orders that have been generated using different
    space-filling curves are shuffled between the encoder / decoder stages.

    The positional encoding of the PointTransformerV3 is not part of the serialized attention module, but is applied
    in the serialized attention blocks. Enhanced conditional positional encoding (xCPE) is used, which consists of a
    sparse convolutional layer with a skip connection.

    By default, the serialized attention mechanism relies on the
    `flash attention package <https://github.com/Dao-AILab/flash-attention>`. In case flash attention is not available
    on your system, the PointTransformerV3 provides a fallback implementation. This fallback attention mechanism
    uses relative positional encoding (RPE) in addition to xCPE and requires that all patches contain
    at least as many voxels as the patch size. In the original implementation, this was ensured by reducing the patch
    size to the lowest point cloud size whenever a point cloud was too small. This approach changes the sets of point
    that are considered together in each patch, and it crashes for specific inputs. To fix these issues, this
    implementation uses a different approach: small point clouds are now padded by repeating the voxels that are
    present. This way, the intended patch size can still be used.

    Args:
        input_columns: Number of feature dimensions of the input points or list of input column names.
        pdnorm_conditions: Conditions for decoupled normalization. It is recommended to use the names of the
            input datasets as conditions to allow dataset-specific learning. Defaults to an empty tuple.
        orders: Names of the space-filling curves to be used to serialize the point clouds. Defaults to
            :code:`('z', 'z-trans', 'hilbert', 'hilbert-trans')`.
        strides: Stride for downsampling the voxels in each encoder layer: Groups of :math:`\text{stride}^3` voxels of
            the input point clouds are aggregated into a single voxel of the downsampled output point cloud. The strides
            must be powers of two due to the bit shifting operation that is used to aggregate voxels using the
            serialization code. Per default, the strides are set to 2.
        encoder_layers: Number of serialized attention blocks to use in each encoder stage. The list includes the
            initial patch embedding stage, which is represented by the first entry of the list. Defaults to
            :code:`(2, 2, 2, 6, 2)`.
        encoder_channels: Number of output feature channels of the encoder layers. The list includes the
            initial patch embedding stage, which is represented by the first entry of the list. Per default, the number
            of output feature channels is set to 32 for the patch embedding stage and doubled for each subsequent
            encoder layer.
        encoder_attn_heads: Number of attention heads used in each of the encoder layers. The list includes the
            initial patch embedding stage, which is represented by the first entry of the list. Per default, the number
            of attention heads is set to :math:`max(1, \text{C_i} // 16)` where :math:`C_i` is the number of output
            channels of the respective encoder layer.
        encoder_patch_sizes: The number of neighboring voxels considered together for the attention mechanism for
            each encoder layer. The list includes the initial patch embedding stage, which is represented by the
            first entry of the list. Per default, the patch size is set to 1024 for all encoder layers.
        decoder_layers: Number of serialized attention blocks to use in each decoder stage. Defaults to
            :code:`(2, 2, 2, 6, 2)`.
        decoder_channels: Number of output feature channels of the decoder layers. Per default, the same number of
            output channels as in the corresponding encoder layer is used.
        decoder_attn_heads: Number of attention heads used in each of the decoder layers. Per default, the number
            of attention heads is set to :math:`max(1, \text{C_i} // 16)` where :math:`C_i` is the number of output
            output channels of the respective decoder layer.
        decoder_patch_sizes: The number of neighboring points considered together for the attention mechanism for
            each decoder layer. Per default, the patch size is set to 1024 for all decoder layers.
        voxel_size: Voxel size to be used to divide the point clouds into voxels. The voxel sizes of downstream model
            layers are computed from the specified voxel size based on the :code:`strides`. Defaults to 0.01 m.
        mlp_ratio: Expansion ratio that determines the hidden dimension of the MLP in the serialized blocks:
            The hidden dimension of the MLP is :code:`mlp_ratio * feature_dim`. Defaults to 4.0.
        qkv_bias: Whether to use biases in the linear layers of the serialized attention that compute the attention
            query, key, and value. Defaults to :code:`True`.
        qk_scale: Factor to scale the query and key tensor by during the self attention mechanism. See `Ashish \
            Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia \
            Polosukhin. "Attention Is All You Need." 31st Conference on Neural Information Processing Systems\
            (NIPS 2017).\
            <https://doi.org/10.48550/arXiv.1706.03762>`__ for an explanation of scaled dot-product attention.\
            If set to :code:`None`, the default scaling factor for scaled dot-product attention is used. Defaults to
            :code:`None`.
        p_dropout_attention: Dropout probability for the attention layers. Defaults to 0.
        p_dropout_projection: Dropout probability for the feature projection layers in the serialized attention.
            Defaults to 0.
        p_drop_path: Probability of randomly dropping a residual connection in the model's grouped vector attention
            modules. Defaults to 0.3.
        pre_norm: Whether to apply the first normalization layer before the serialized attention module in the
            serialized blocks instead of after it. Defaults to :code:`True`.
        shuffle_orders: Whether to randomly shuffle the serialization orders to prevent limiting the receptive field
            of each attention layer to a single pattern. This helps the model to generalize. Defaults to :code:`True`.
        enable_rpe: Whether to use relative positional encoding (RPE). When flash attention is used, RPE is not used
            and the xCPE in the serialized blocks is the only form of positional encoding used. Therefore, \
            this parameter has to be set to :code:`False` when flash attention is used. Defaults to :code:`False`.
        enable_flash_attention: Whether to use flash attention. It is recommended to use flash attention when using
            serialized attention, but in case the
            `flash attention package <https://github.com/Dao-AILab/flash-attention>`__ is not installed, this option
            allows disabling it. Defaults to :code:`True`.
        upcast_attention: Whether to upcast the query and key tensors to 32-bit float precision before computing the
            attention. Since flash attention only works with 16-bit float precision, this has to be set to :code:`False`
            when flash attention is used. Defaults to :code:`False`.
        upcast_softmax: Whether to upcast the attention tensor to 32-bit float precision before applying the
            softmax function to it. Since flash attention only works with 16-bit float precision, this has to be set to
            :code:`False` when flash attention is used. Defaults to :code:`False`.
        pdnorm_batch_norm: Whether to use prompt-driven normalization instead of batch normalization. Defaults to
            :code:`False`.
        pdnorm_layer_norm: Whether to use prompt-driven normalization instead of layer normalization. Defaults to
            :code:`False`.
        pdnorm_decouple: Whether to use decoupled prompt-driven normalization whenever prompt-driven normalization is
            used. Defaults to :code:`True`.
        pdnorm_adaptive: Whether to use adaptive prompt-driven normalization whenever prompt-driven normalization is
            used. Defaults to :code:`False`.
        pdnorm_affine: Whether the prompt-driven normalization layers have affine parameters. Defaults to :code:`True`.
        enable_checkpointing: Whether to enable checkpointing for the grouped vector attention module. Defaults to
            :code:`False`.

    Raises:
        ValueError: If number of encoder and decoder layers are not equal.
        ValueError: If number of specified encoder channels is not equal to the number of encoder layers.
        ValueError: If number of specified decoder channels is not equal to the number of decoder layers.
        ValueError: If number of specified encoder head numbers is not equal to the number of encoder layers.
        ValueError: If number of specified decoder head numbers is not equal to the number of decoder layers.
        ValueError: If number of specified encoder patch sizes is not equal to the number of encoder layers.
        ValueError: If number of specified decoder patch sizes is not equal to the number of decoder layers.
        ValueError: If number of specified strides is not equal to the number of encoder layers.
        ValueError: If promt-driven normalization is activated but no conditions for promt-driven normalization are
            provided.
    """

    def __init__(  # pylint: disable=too-many-arguments, disable=too-many-locals, disable=too-many-positional-arguments, disable=too-many-branches, disable=too-many-statements
        self,
        input_columns: Union[int, List[str]],
        pdnorm_conditions: Tuple[str, ...] = (),
        orders: Optional[Tuple[Literal["z", "z-trans", "hilbert", "hilbert-trans"], ...]] = None,
        strides: Optional[Tuple[int, ...]] = None,
        encoder_layers: Optional[Tuple[int, ...]] = None,
        encoder_channels: Optional[Tuple[int, ...]] = None,
        encoder_attn_heads: Optional[Tuple[int, ...]] = None,
        encoder_patch_sizes: Optional[Union[int, Tuple[int, ...]]] = None,
        decoder_layers: Optional[Tuple[int, ...]] = None,
        decoder_channels: Optional[Tuple[int, ...]] = None,
        decoder_attn_heads: Optional[Tuple[int, ...]] = None,
        decoder_patch_sizes: Optional[Union[int, Tuple[int, ...]]] = None,
        voxel_size: float = 0.01,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        p_dropout_attention: float = 0.0,
        p_dropout_projection: float = 0.0,
        p_drop_path: float = 0.3,
        pre_norm: bool = True,
        shuffle_orders: bool = True,
        enable_rpe: bool = False,
        enable_flash_attention: bool = True,
        upcast_attention: bool = False,
        upcast_softmax: bool = False,
        pdnorm_batch_norm: bool = False,
        pdnorm_layer_norm: bool = False,
        pdnorm_decouple: bool = True,
        pdnorm_adaptive: bool = False,
        pdnorm_affine: bool = True,
        enable_checkpointing: bool = False,
        **kwargs,
    ) -> None:

        super().__init__()
        self.config: Dict[str, Any] = {}

        self.enable_rpe = enable_rpe
        self.orders = orders if orders is not None else ("z", "z-trans", "hilbert", "hilbert-trans")
        self.shuffle_orders = shuffle_orders
        self.input_dim = input_columns if isinstance(input_columns, int) else len(input_columns)
        self.config["encoder_layers"] = (2, 2, 2, 6, 2) if encoder_layers is None else encoder_layers
        self.num_stages = len(self.config["encoder_layers"]) - 1

        self.config["strides"] = [2] * self.num_stages if strides is None else strides
        self.config["encoder_channels"] = (
            [32 * 2**i for i in range(self.num_stages + 1)] if encoder_channels is None else encoder_channels
        )
        self.config["encoder_attn_heads"] = (
            [max(c // 16, 1) for c in self.config["encoder_channels"]]
            if encoder_attn_heads is None
            else encoder_attn_heads
        )

        if encoder_patch_sizes is None:
            self.config["encoder_patch_sizes"] = [1024] * (self.num_stages + 1)
        else:
            self.config["encoder_patch_sizes"] = (
                [encoder_patch_sizes] if isinstance(encoder_patch_sizes, int) else encoder_patch_sizes
            )

        if len(self.config["encoder_patch_sizes"]) == 1:
            self.config["encoder_patch_sizes"] *= self.num_stages + 1

        self.config["decoder_layers"] = [1] * self.num_stages if decoder_layers is None else decoder_layers
        self.config["decoder_channels"] = (
            (list(reversed(self.config["encoder_channels"][1:-1])) + [self.config["encoder_channels"][1]])
            if decoder_channels is None
            else decoder_channels
        )
        self.config["decoder_attn_heads"] = (
            [max(c // 16, 1) for c in self.config["decoder_channels"]]
            if decoder_attn_heads is None
            else decoder_attn_heads
        )

        if decoder_patch_sizes is None:
            self.config["decoder_patch_sizes"] = [1024] * (self.num_stages)
        else:
            self.config["decoder_patch_sizes"] = (
                [decoder_patch_sizes] if isinstance(decoder_patch_sizes, int) else decoder_patch_sizes
            )

        if len(self.config["decoder_patch_sizes"]) == 1:
            self.config["decoder_patch_sizes"] *= self.num_stages

        self.config["p_drop_path"] = p_drop_path
        self.config["voxel_size"] = voxel_size

        if self.num_stages != len(self.config["strides"]):
            raise ValueError("The number of specified strides is not equal to the number of encoder layers.")
        if self.num_stages + 1 != len(self.config["encoder_channels"]):
            raise ValueError("The number of specified encoder channels is not equal to the number of encoder layers.")
        if self.num_stages + 1 != len(self.config["encoder_attn_heads"]):
            raise ValueError(
                "The number of specified encoder head numbers is not equal to the number of encoder layers."
            )
        if self.num_stages + 1 != len(self.config["encoder_patch_sizes"]):
            raise ValueError(
                "The number of specified encoder patch sizes is not equal to the number of encoder layers."
            )

        if self.num_stages != len(self.config["decoder_layers"]):
            raise ValueError("The number of encoder and decoder layers must be the same.")
        if self.num_stages != len(self.config["decoder_channels"]):
            raise ValueError("The number of specified decoder channels is not equal to the number of decoder layers.")
        if self.num_stages != len(self.config["decoder_attn_heads"]):
            raise ValueError(
                "The number of specified decoder head numbers is not equal to the number of decoder layers."
            )
        if self.num_stages != len(self.config["decoder_patch_sizes"]):
            raise ValueError(
                "The number of specified decoder patch sizes is not equal to the number of decoder layers."
            )
        if (pdnorm_batch_norm or pdnorm_layer_norm) and (pdnorm_conditions is None or len(pdnorm_conditions) == 0):
            raise ValueError("PDNorm conditions have to be provided in order to use prompt-driven normalization.")

        # norm layers
        bn_layer: Callable[[int], nn.Module]
        if pdnorm_batch_norm:
            bn_layer = partial(
                PDNorm,
                norm_layer=cast(
                    Type[nn.Module],
                    partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01, affine=pdnorm_affine),
                ),
                conditions=pdnorm_conditions,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        ln_layer: Callable[[int], nn.Module]
        if pdnorm_layer_norm:
            ln_layer = partial(
                PDNorm,
                norm_layer=cast(
                    Type[nn.Module],
                    partial(nn.LayerNorm, elementwise_affine=pdnorm_affine),
                ),
                conditions=pdnorm_conditions,
                decouple=pdnorm_decouple,
                adaptive=pdnorm_adaptive,
            )
        else:
            ln_layer = nn.LayerNorm
        # activation layers
        activation_layer = nn.GELU
        encoder_p_drop_paths = [
            x.item() for x in torch.linspace(0, self.config["p_drop_path"], sum(self.config["encoder_layers"]))
        ]
        self.embedding = SerializedEmbedding(
            input_dim=self.input_dim,
            output_dim=self.config["encoder_channels"][0],
            num_layers=self.config["encoder_layers"][0],
            num_heads=self.config["encoder_attn_heads"][0],
            norm_layer=bn_layer,
            activation_layer=activation_layer,
            patch_size=self.config["encoder_patch_sizes"][0],
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            p_dropout_attention=p_dropout_attention,
            p_dropout_projection=p_dropout_projection,
            p_drop_paths=encoder_p_drop_paths[: self.config["encoder_layers"][0]],
            block_norm_layer=ln_layer,
            block_activation_layer=activation_layer,
            pre_norm=pre_norm,
            order_count=len(self.orders),
            cpe_indice_key="stage0",
            enable_rpe=enable_rpe,
            enable_flash=enable_flash_attention,
            enable_checkpointing=enable_checkpointing,
            upcast_attention=upcast_attention,
            upcast_softmax=upcast_softmax,
        )
        # encoder
        enc_layers = []
        for stage in range(1, self.num_stages + 1):
            enc = TransformerV3Encoder(
                input_dim=self.config["encoder_channels"][stage - 1],
                output_dim=self.config["encoder_channels"][stage],
                num_layers=self.config["encoder_layers"][stage],
                num_heads=self.config["encoder_attn_heads"][stage],
                stride=self.config["strides"][stage - 1],
                patch_size=self.config["encoder_patch_sizes"][stage],
                norm_layer=bn_layer,
                block_norm_layer=ln_layer,
                activation_layer=activation_layer,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                p_dropout_attention=p_dropout_attention,
                p_dropout_projection=p_dropout_projection,
                p_drop_paths=encoder_p_drop_paths[
                    sum(self.config["encoder_layers"][:stage]) : sum(self.config["encoder_layers"][: stage + 1])
                ],
                pre_norm=pre_norm,
                order_count=len(self.orders),
                cpe_indice_key=f"stage{stage}",
                enable_rpe=enable_rpe,
                enable_flash=enable_flash_attention,
                enable_checkpointing=enable_checkpointing,
                upcast_attention=upcast_attention,
                upcast_softmax=upcast_softmax,
            )
            enc_layers.append((f"layer_{stage}", enc))

        # decoder
        dec_layers = []
        decoder_p_drop_paths = [
            x.item() for x in torch.linspace(0, self.config["p_drop_path"], sum(self.config["decoder_layers"]))
        ]
        dec_channels = [self.config["encoder_channels"][-1]] + list(self.config["decoder_channels"])
        for stage in range(self.num_stages):
            dec = TransformerV3Decoder(
                input_dim=dec_channels[stage],
                skip_dim=self.config["encoder_channels"][-stage - 2],
                output_dim=dec_channels[stage + 1],
                num_layers=self.config["decoder_layers"][stage],
                num_heads=self.config["decoder_attn_heads"][stage],
                patch_size=self.config["decoder_patch_sizes"][stage],
                norm_layer=bn_layer,
                block_norm_layer=ln_layer,
                activation_layer=activation_layer,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                p_dropout_attention=p_dropout_attention,
                p_dropout_projection=p_dropout_projection,
                p_drop_paths=decoder_p_drop_paths[
                    sum(self.config["decoder_layers"][:stage]) : sum(self.config["decoder_layers"][: stage + 1])
                ],
                pre_norm=pre_norm,
                order_count=len(self.orders),
                cpe_indice_key=f"stage{self.num_stages - 1 - stage}",
                enable_rpe=enable_rpe,
                enable_flash=enable_flash_attention,
                enable_checkpointing=enable_checkpointing,
                upcast_attention=upcast_attention,
                upcast_softmax=upcast_softmax,
            )
            dec_layers.append((f"layer_{stage + 1}", dec))

        self.encoder = torch.nn.Sequential(OrderedDict(enc_layers))
        self.decoder = torch.nn.Sequential(OrderedDict(dec_layers))

    def output_channels(self) -> int:
        """Returns: The number of feature channels output by the model."""

        return self.config["decoder_channels"][-1]

    def forward(  # pylint: disable=too-many-locals
        self, x: torch.Tensor, batch_indices: torch.Tensor, point_cloud_sizes: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""
        Forward pass of the PointTransformerV3.

        Args:
            x: Input tensor.
            batch_indices: Indices indicating to which input point cloud each point in the batch belongs.
            point_cloud_sizes: Number of points contained in each input point cloud. If set to :code:`None`, it is
                computed from `batch_indices`.

        Returns:
            Output features of the last decoder layer.

        Shape:
            - :code:`x`: :math:`(N_1 + ... + N_B, D_{int})`
            - :code:`batch_indices`: :math:`(N_1 + ... + N_B)`
            - :code:`point_cloud_sizes`: :math:`(B)`
            - Output: :math:`(N_1 + ... + N_B, D_{out})`

            | where
            |
            | :math:`B = \text{ batch size}`
            | :math:`N_i = \text{ number of points in the i-th input point cloud}`
            | :math:`D_{in} = \text{ number of input feature channels}`
            | :math:`D_{out} = \text{ number of output feature channels}`
        """
        # Calculate point cloud sizes using batch indices if not provided
        if point_cloud_sizes is None:
            _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)

        # Unpack the input
        coords = x[..., :3]  # (N, 3)
        features = x  # (N, D)

        min_points = torch.segment_reduce(coords, "min", lengths=point_cloud_sizes)
        grid_coords = torch.div(
            coords - min_points[batch_indices], self.config["voxel_size"], rounding_mode="trunc"
        ).int()

        (
            serialization_depth,
            serialization_code,
            serialization_order,
            serialization_inverse,
        ) = utils.serialize_point_cloud(
            batch_indices=batch_indices,
            point_cloud_sizes=point_cloud_sizes,
            grid_coords=grid_coords,
            orders=self.orders,
            shuffle_orders=self.shuffle_orders,
        )

        _, sparse_conv_points = utils.sparsify_point_cloud(
            features=features, batch_indices=batch_indices, grid_coords=grid_coords
        )

        embedding_patch_size = self.config["encoder_patch_sizes"][0]
        # While flash attention can handle point clouds that are smaller than a single patch,
        # the relative positional encoding (RPE) can only handle point clouds with a size that is a multiple of the
        # patch size. Therefore, small point clouds have to be padded when using RPE.
        padding_indices, unpadding_indices, patch_offsets = utils.get_padding_and_inverse(
            embedding_patch_size,
            point_cloud_sizes,
            pad_small_point_clouds=self.enable_rpe,
        )
        relative_positions = (
            [
                utils.get_relative_positions(
                    embedding_patch_size,
                    grid_coords,
                    serialization_order[i][padding_indices],
                )
                for i in range(len(self.orders))
            ]
            if self.enable_rpe
            else None
        )
        features = self.embedding(
            features,
            sparse_conv_points,
            serialization_order,
            serialization_inverse,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        )
        skips = [
            [
                features,
                sparse_conv_points,
                serialization_order,
                serialization_inverse,
                padding_indices,
                unpadding_indices,
                patch_offsets,
                relative_positions,
            ]
        ]

        # Encoder
        for stage in range(self.num_stages):
            (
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
            ) = self.encoder[stage](
                features,
                batch_indices,
                grid_coords,
                serialization_depth,
                serialization_code,
            )
            # Record indices of voxels in the downsampled point cloud each voxel has been clustered to during pooling
            skips[-1].append(voxel_indices)
            # Record points info of current stage
            skips.append(
                [
                    features,
                    sparse_conv_points,
                    serialization_order,
                    serialization_inverse,
                    padding_indices,
                    unpadding_indices,
                    patch_offsets,
                    relative_positions,
                ]
            )

        # Decoder
        (
            features,
            sparse_conv_points,
            serialization_order,
            serialization_inverse,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        ) = skips.pop(-1)
        for stage in range(self.num_stages):
            (
                skip_features,
                skip_sparse_conv_points,
                skip_serialization_order,
                skip_serialization_inverse,
                skip_padding_indices,
                skip_unpadding_indices,
                skip_patch_offsets,
                skip_relative_positions,
                voxel_indices,
            ) = skips.pop(-1)

            features = self.decoder[stage](
                features,
                voxel_indices,
                skip_features,
                skip_sparse_conv_points,
                skip_serialization_order,
                skip_serialization_inverse,
                skip_padding_indices,
                skip_unpadding_indices,
                skip_patch_offsets,
                skip_relative_positions,
            )

        return features
