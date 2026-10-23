"""Model configuration objects."""

__all__ = [
    "ModelConfig",
    "InferenceModelConfig",
    "OneFormer3DModelConfig",
    "OneFormer3DInferenceModelConfig",
    "PointGroupModelConfig",
    "PointGroupInferenceModelConfig",
    "SemanticSegmentationModelConfig",
    "SemanticSegmentationInferenceModelConfig",
]

from dataclasses import dataclass
from typing import List, Optional

from omegaconf import MISSING

from .backbone_models import BackboneModelConfig
from ._simple_heads import (
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    ScoreNetConfig,
)
from ._one_former_3d import OneFormer3DHeadConfig, OneFormer3DHeadInferenceConfig
from .tile_mergers import TileMergerConfig


@dataclass
class ModelConfig:
    """
    Model configuration.
    """

    backbone_model: BackboneModelConfig = MISSING
    compute_train_metrics: bool = True
    learning_rate: float = MISSING
    weight_decay: float = 0.0
    learning_rate_scheduler: Optional[str] = None
    learning_rate_scheduler_min_lr: float = 0.0
    learning_rate_scheduler_power: float = 0.9
    learning_rate_scheduler_warmup: int = 0
    log_metrics_per_file: bool = False
    metrics_device: str = "cpu"
    metrics_voxel_size: Optional[float] = None
    optimizer: str = "adam_w"
    save_input_dir: Optional[str] = None
    save_intermediate_results_dir: Optional[str] = None


@dataclass
class InferenceModelConfig:
    """
    Model configuration that can be used to override certain model settings during inference.
    """

    log_metrics_per_file: bool = False
    metrics_device: Optional[str] = None
    metrics_voxel_size: Optional[float] = None
    save_input_dir: Optional[str] = None
    save_intermediate_results_dir: Optional[str] = None


@dataclass
class OneFormer3DModelConfig(ModelConfig):
    """
    Oneformer3D model configuration.
    """

    oneformer_3d_head: OneFormer3DHeadConfig = MISSING
    coarse_semantic_segmentation_heads: Optional[List[CoarseSemanticSegmentationHeadConfig]] = None
    instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None
    discard_instance_fragment_threshold: Optional[float] = None
    mask_write_resolution: str = "prefer_higher_score"
    tile_merger: Optional[TileMergerConfig] = None
    coarse_instance_masking_head: Optional[str] = None
    instance_ignore_classes: Optional[List[str]] = None


@dataclass
class OneFormer3DInferenceModelConfig(InferenceModelConfig):
    """
    Oneformer3D model configuration that can be used to override certain model settings during inference.
    """

    oneformer_3d_head: Optional[OneFormer3DHeadInferenceConfig] = None
    discard_instance_fragment_threshold: Optional[float] = None
    mask_write_resolution: str = "prefer_higher_score"
    tile_merger: Optional[TileMergerConfig] = None
    coarse_instance_masking_head: Optional[str] = None
    instance_ignore_classes: Optional[List[str]] = None


@dataclass
class PointGroupModelConfig(ModelConfig):
    """
    PointGroup model configuration.
    """

    semantic_segmentation_head: Optional[SemanticSegmentationHeadConfig] = None
    coarse_semantic_segmentation_heads: Optional[List[CoarseSemanticSegmentationHeadConfig]] = None
    instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None
    instance_offset_head: Optional[InstanceOffsetHeadConfig] = None
    score_net: Optional[ScoreNetConfig] = None
    tile_merger: Optional[TileMergerConfig] = None
    include_buffer_in_loss: bool = True
    coarse_instance_masking_head: Optional[str] = None


@dataclass
class PointGroupInferenceModelConfig(InferenceModelConfig):
    """
    Oneformer3D model configuration that can be used to override certain model settings during inference.
    """

    tile_merger: Optional[TileMergerConfig] = None


@dataclass
class SemanticSegmentationModelConfig(ModelConfig):
    """
    Semantic segmentation model configuration.
    """

    semantic_segmentation_head: Optional[SemanticSegmentationHeadConfig] = None
    coarse_semantic_segmentation_heads: Optional[List[CoarseSemanticSegmentationHeadConfig]] = None
    include_buffer_in_loss: bool = True


@dataclass
class SemanticSegmentationInferenceModelConfig(InferenceModelConfig):
    """
    Semantic segmentation model configuration that can be used to override certain model settings during inference.
    """
