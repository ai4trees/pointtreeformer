"""Backbone model configuration objects."""

__all__ = [
    "BackboneModelConfig",
    "UNetConfig",
    "PointTransformerV3Config",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass
from typing import List, Optional

from omegaconf import MISSING


@dataclass
class BackboneModelConfig:
    """
    Backbone model configuration.
    """

    input_columns: List[str] = MISSING
    voxel_size: float = MISSING
    architecture: str = MISSING
    encoder_layers: Optional[List[int]] = None
    encoder_channels: Optional[List[int]] = None
    decoder_layers: Optional[List[int]] = None
    decoder_channels: Optional[List[int]] = None


@dataclass
class UNetConfig(BackboneModelConfig):
    """
    U-Net configuration.
    """

    architecture: str = "u_net"
    blocks: Optional[int] = None
    kernel_size: Optional[int] = None
    maximum_number_of_points_per_voxel: Optional[int] = None
    min_spatial_shape: Optional[int] = None


@dataclass
class PointTransformerV3Config(BackboneModelConfig):
    """
    PointTransformerV3 configuration.
    """

    architecture: str = "point_transformer_v3"
    enable_checkpointing: bool = False
    orders: Optional[List[str]] = None
    strides: Optional[List[int]] = None
    encoder_attn_heads: Optional[List[int]] = None
    encoder_patch_sizes: Optional[List[int]] = None
    decoder_attn_heads: Optional[List[int]] = None
    decoder_patch_sizes: Optional[List[int]] = None
    p_dropout_attention: float = 0.0
    p_dropout_projection: float = 0.0
    p_drop_path: float = 0.3
    pre_norm: bool = True
    shuffle_orders: bool = True
    enable_rpe: bool = False
    enable_flash_attention: bool = True
    upcast_attention: bool = False
    upcast_softmax: bool = False
    pdnorm_batch_norm: bool = False
    pdnorm_layer_norm: bool = False
    pdnorm_decouple: bool = True
    pdnorm_adaptive: bool = False
    pdnorm_affine: bool = True
