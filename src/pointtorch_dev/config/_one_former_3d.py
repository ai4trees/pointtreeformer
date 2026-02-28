"""OneFormer3D head configuration objects."""

__all__ = [
    "OneFormer3DQueryDecoderConfig",
    "OneFormer3DHeadConfig",
    "OneFormer3DQueryInitializerConfig",
    "OneFormer3DLearnedQueryInitializerConfig",
    "OneFormer3DVoxelSamplingQueryInitializerConfig",
    "ForestFormer3DQueryInitializerConfig",
    "OneFormer3DMatcherConfig",
    "HungarianMatcherConfig",
    "SparseMatcherConfig",
    "One2ManyMatcherConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING

from ._simple_heads import CoarseSemanticSegmentationHeadConfig, InstanceEmbeddingHeadConfig


@dataclass
class OneFormer3DQueryDecoderConfig:
    """
    Configuration for the OneFormer3D query decoder.
    """

    embedding_dim: int = 256
    mlp_hidden_dim: int = 1024
    num_layers: int = 3
    num_heads: int = 8
    p_dropout: float = 0.0
    activation_fn: str = "gelu"
    use_masked_cross_attention: bool = True
    use_iterative_prediction: bool = True
    use_normalization: bool = True


@dataclass
class OneFormer3DHeadConfig:
    """
    Configuration for the OneFormer3D head.
    """

    voxel_size: float = MISSING
    query_initializer_config: Any = MISSING
    matcher_config: Any = MISSING
    max_instances: int = MISSING
    min_points_per_instance: int = MISSING
    decoder_config: OneFormer3DQueryDecoderConfig = field(default_factory=OneFormer3DQueryDecoderConfig)
    min_instance_score: float = 0.75
    instance_mask_score_normalization_threshold: Optional[float] = 0.01
    point_score_threshold: float = 0.15
    non_maximum_supression: bool = True
    matrix_nms_kernel: str = "linear"
    semantic_loss_weight: float = 1.0
    instance_bce_loss_weight: float = 1.0
    instance_dice_loss_weight: float = 1.0
    instance_score_loss_weight: float = 0.5
    rematch_auxiliary_layers: bool = False
    semantic_loss_class_weight: str = "linear"
    score_loss_iou_threshold: float = 0.5


@dataclass
class OneFormer3DQueryInitializerConfig:
    """
    Configuration for instance query initialization in OneFormer3D head.
    """

    type: str = MISSING


@dataclass
class OneFormer3DLearnedQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for initialization of learned instance queries in OneFormer3D head.
    """

    type: str = "learned_queries"
    num_instance_queries: int = MISSING


@dataclass
class OneFormer3DVoxelSamplingQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for initialization of sampled instance queries in OneFormer3D head.
    """

    type: str = "voxel_sampling"
    method: str = "stratified"
    query_threshold: float = 0.5  # Required when method="random"
    voxel_stride: int = 10  # Required when method="stratified"


@dataclass
class ForestFormer3DQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for initialization of instance queries in OneFormer3D head as implemented in the ForestFormer3D.
    """

    type: str = "forest_former_3d"
    num_instance_queries: int = MISSING
    discriminative_loss_weight: float = 1.0
    bisemantic_loss_weight: float = 1.0
    semantic_masking_head: CoarseSemanticSegmentationHeadConfig = MISSING
    instance_embedding_head: InstanceEmbeddingHeadConfig = field(default_factory=InstanceEmbeddingHeadConfig)


@dataclass
class OneFormer3DMatcherConfig:
    """
    Configuration for instance matchers in OneFormer3D head.
    """

    type: str = MISSING


@dataclass
class HungarianMatcherConfig(OneFormer3DMatcherConfig):
    """
    Configuration for Hungarian matcher in OneFormer3D head.
    """

    type: str = "hungarian"
    bce_cost_weight: float = 1.0
    dice_cost_weight: float = 1.0


@dataclass
class SparseMatcherConfig(OneFormer3DMatcherConfig):
    """
    Configuration for sparse matcher in OneFormer3D head.
    """

    type: str = "sparse"
    bce_cost_weight: float = 1.0
    dice_cost_weight: float = 1.0
    topk: int = 1


@dataclass
class One2ManyMatcherConfig(OneFormer3DMatcherConfig):
    """
    Configuration for One2Many matcher.
    """

    type: str = "one2many"
