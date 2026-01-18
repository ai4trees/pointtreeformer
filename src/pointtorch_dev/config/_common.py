"""Common configuration objects."""

__all__ = [
    "DataloaderConfig",
    "TreeMixingConfig",
    "InstanceSegmentationConfig",
    "ModelConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "PredictConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Union

from omegaconf import MISSING

from ._simple_heads import (
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    ScoreNetConfig,
)
from ._one_former_3d import OneFormer3DHeadConfig
from ._data_module import DataModuleConfig


@dataclass
class DataloaderConfig:
    """
    Dataloader configuration.
    """

    batch_size: int = MISSING
    input_tile_width: float = MISSING
    input_buffer_width: float = MISSING
    apply_random_shift: bool = True
    in_memory: bool = False
    max_points_per_tile: Optional[int] = None
    max_shift: Optional[float] = None
    min_instance_proportion_per_tile: Optional[float] = None
    num_workers: int = 1
    sampling_class_weight: str = "square_root"
    sampling_mode: str = "regular"
    sampling_radius: Optional[float] = None
    sampling_tile_width: Optional[float] = None


@dataclass
class TreeMixingConfig:
    """
    Tree mixing configuration.
    """

    max_num_replacements_per_input: Optional[int] = None
    max_shape_deviation_to_replaced_instance: Optional[float] = None
    randomly_rotate_replacements: bool = True
    replace_probability_per_instance: float = 0.1
    rescale_to_replaced_instance: bool = False


@dataclass
class InstanceSegmentationConfig:
    """
    Instance segmentation configuration.
    """

    invalid_instance_id: int = -1
    threshold_non_max_suppression: float = 0.3
    use_coarse_segmentation_for_instance_masking: bool = False
    merging_criterion: str = "overlap_smaller"
    merging_threshold: float = 0.1
    detection_metric_matching_method: str = "panoptic_segmentation"
    segmentation_metric_matching_method: str = "for_ai_net_coverage"


@dataclass
class ModelConfig:
    """
    Model configuration.
    """

    backbone_model: Any = MISSING
    learning_rate: float = MISSING
    learning_rate_scheduler: Optional[str] = None
    learning_rate_scheduler_min_lr: float = 0.0
    learning_rate_scheduler_warmup: int = 0
    semantic_segmentation_head: Optional[SemanticSegmentationHeadConfig] = None
    coarse_semantic_segmentation_head: Optional[CoarseSemanticSegmentationHeadConfig] = None
    instance_embedding_head: Optional[InstanceEmbeddingHeadConfig] = None
    instance_offset_head: Optional[InstanceOffsetHeadConfig] = None
    score_net: Optional[ScoreNetConfig] = None
    oneformer_3d_head: Optional[OneFormer3DHeadConfig] = None
    save_input_dir: Optional[str] = None
    metrics_device: str = "cpu"


@dataclass
class TrainingConfig:
    """
    Training configuration.
    """

    project_name: str = MISSING
    run_name: str = MISSING
    task: str = MISSING
    dataset: Any = MISSING
    dataloading: DataloaderConfig = MISSING
    model: ModelConfig = MISSING
    checkpoint_dir: str = MISSING
    epochs: int = MISSING
    log_dir: str = MISSING
    cache_dir: str = MISSING
    precision: str = "16-mixed"
    seed: Optional[int] = 42
    instance_segmentation: Optional[InstanceSegmentationConfig] = None
    tree_mixing: Optional[TreeMixingConfig] = None
    fast_dev_run: Union[int, bool] = False
    num_sanity_val_steps: Optional[int] = 2
    accumulate_grad_batches: int = 1
    gradient_clip_val: Union[int, float, None] = None
    gradient_clip_algorithm: Optional[str] = None
    deterministic: str = "none"
    ckpt_path: Union[str, Path, None] = None
    check_val_every_n_epoch: Optional[int] = 1


@dataclass
class EvaluationConfig:
    """
    Evaluation configuration.
    """

    project_name: str = MISSING
    run_name: str = MISSING
    dataset: DataModuleConfig = MISSING
    dataloading: DataloaderConfig = MISSING
    ckpt_path: Union[str, Path] = MISSING
    log_dir: str = MISSING
    cache_dir: str = MISSING
    subset: str = "test"
    precision: str = "16-mixed"
    seed: Optional[int] = 42
    deterministic: str = "none"


@dataclass
class PredictConfig:
    """
    Prediction configuration.
    """

    dataset: Any = MISSING
    dataloading: DataloaderConfig = MISSING
    task: str = MISSING
    ckpt_path: Union[str, Path] = MISSING
    output_dir: Union[str, Path] = MISSING
    log_dir: str = MISSING
    cache_dir: str = MISSING
    num_sanity_val_steps: Optional[int] = 2
    output_format: Optional[str] = None
    subsets: Optional[List[str]] = None
    precision: str = "16-mixed"
    seed: Optional[int] = 42
    deterministic: str = "none"
