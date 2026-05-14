"""Model head configuration objects."""

__all__ = [
    "SemanticSegmentationHeadConfig",
    "CoarseSemanticSegmentationHeadConfig",
    "InstanceEmbeddingHeadConfig",
    "InstanceOffsetHeadConfig",
    "ScoreNetConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass
from typing import Dict, List, Optional

from omegaconf import MISSING


@dataclass
class SemanticSegmentationHeadConfig:
    """
    Configuration for a semantic segmentation head.
    """

    hidden_layers: int = 1
    label_smoothing: float = 0.0
    loss: str = "cross_entropy"
    loss_exponent: float = 1.0
    loss_weight: float = 1.0
    loss_class_weight: str = "linear"


@dataclass
class CoarseSemanticSegmentationHeadConfig:
    """
    Configuration for a coarse semantic segmentation head.
    """

    name: str = MISSING
    classes_to_aggregate: Dict[str, List[str]] = MISSING
    hidden_layers: int = 1
    label_smoothing: float = 0.0
    loss: str = "cross_entropy"
    loss_exponent: float = 1.0
    loss_weight: float = 1.0
    loss_class_weight: str = "linear"


@dataclass
class InstanceEmbeddingHeadConfig:
    """
    Configuration for an instance embedding head.
    """

    cluster_bandwidth: float = 0.6
    embedding_dim: int = 5
    hidden_layers: int = 1
    ignore_classes: Optional[List[str]] = None
    loss_weight: float = 1.0
    loss_delta_var: float = 0.5
    loss_delta_dist: float = 1.5
    loss_regularization_weight: float = 0.001
    min_cluster_size: int = 50


@dataclass
class InstanceOffsetHeadConfig:
    """
    Configuration for an instance offset head.
    """

    cluster_k: int = 200
    cluster_radius: float = 0.3
    min_cluster_size: int = 50
    hidden_layers: int = 1
    ignore_classes: Optional[List[str]] = None
    offset_dim: int = 3
    loss_norm: int = 1
    loss_weight: float = 1.0
    direction_loss_weight: float = 1.0


@dataclass
class ScoreNetConfig:
    """
    Configuration of the ScoreNet module.
    """

    blocks: Optional[int] = None
    encoder_channels: Optional[List[int]] = None
    lower_threshold: float = 0.25
    upper_threshold: float = 0.75
    loss_weight: float = 1.0
    kernel_size: Optional[int] = None
