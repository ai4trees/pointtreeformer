"""Common configuration objects."""

__all__ = [
    "DataloaderConfig",
    "TreeMixingConfig",
    "InstanceSegmentationConfig",
    "ProfilerConfig",
    "SimpleProfilerConfig",
    "AdvancedProfilerConfig",
    "PyTorchProfilerConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "PredictConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Literal, Optional, Union

from omegaconf import MISSING

from .datasets import DataModuleConfig
from .models import ModelConfig, InferenceModelConfig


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
    input_tile_stride: Optional[float] = None
    max_points_per_tile: Optional[int] = None
    max_shift: Optional[float] = None
    min_instance_proportion_per_tile: Optional[float] = None
    num_workers: int = 1
    sampling_class_weight: str = "unweighted"
    sampling_mode: str = "random"
    sampling_radius: Optional[float] = None
    sampling_tile_width: Optional[float] = None
    transforms: Optional[List[Any]] = None
    use_variable_batching: bool = True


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

    threshold_non_max_suppression: float = 0.3
    detection_metric_matching_method: str = "panoptic_segmentation"
    detection_metric_count_fp_if_matched_with_fn: bool = True
    segmentation_metric_matching_method: str = "for_ai_net_coverage"
    detection_metric_average: Literal["global", "per_point_cloud"] = "global"
    segmentation_metric_average: Literal["global", "per_point_cloud"] = "global"


@dataclass
class ProfilerConfig:
    """
    Base class for PyTorch Lightning profiler configurations.
    """

    dirpath: Optional[Union[str, Path]] = None
    filename: Optional[str] = None


@dataclass
class SimpleProfilerConfig(ProfilerConfig):
    """
    Configuration for PyTorch Lightning's simple profiler.
    """

    extended: bool = True


@dataclass
class AdvancedProfilerConfig(ProfilerConfig):
    """
    Configuration for PyTorch Lightning's advanced profiler.
    """

    line_count_restriction: float = 1.0
    dump_stats: bool = False


@dataclass
class PyTorchProfilerConfig(ProfilerConfig):
    """
    Configuration for PyTorch Lightning's PyTorch profiler.
    """

    export_to_chrome: bool = True
    row_limit: int = 20
    sort_by_key: Optional[str] = None


@dataclass
class TrainingConfig:
    """
    Training configuration.
    """

    project_name: str = MISSING
    run_name: str = MISSING
    wandb_run_id: Optional[str] = None
    wandb_log_model: bool = False
    wandb_init_timeout: Optional[float] = None
    task: str = MISSING
    dataset: DataModuleConfig = MISSING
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
    checkpoint_monitor: str = "val/total/m_iou"
    checkpoint_mode: str = "max"
    check_val_every_n_epoch: Optional[int] = 1
    save_checkpoint_every_n_epochs: Optional[int] = None
    keep_all_checkpoints: bool = False
    allow_partial_labels: bool = True
    profiler: Any = None


@dataclass
class EvaluationConfig:
    """
    Evaluation configuration.
    """

    project_name: str = MISSING
    run_name: str = MISSING
    dataset: DataModuleConfig = MISSING
    dataloading: DataloaderConfig = MISSING
    model: Optional[InferenceModelConfig] = None
    task: str = MISSING
    ckpt_path: Union[str, Path] = MISSING
    log_dir: str = MISSING
    cache_dir: str = MISSING
    num_sanity_val_steps: Optional[int] = 2
    subset: str = "test"
    precision: str = "16-mixed"
    seed: Optional[int] = 42
    instance_segmentation: Optional[InstanceSegmentationConfig] = None
    deterministic: str = "none"
    logger_type: str = "wandb"
    output_dir: Optional[Union[str, Path]] = None
    output_format: Optional[str] = None
    allow_partial_labels: bool = True
    profiler: Any = None


@dataclass
class PredictConfig:
    """
    Prediction configuration.
    """

    dataset: DataModuleConfig = MISSING
    dataloading: DataloaderConfig = MISSING
    model: Optional[InferenceModelConfig] = None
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
    instance_segmentation: Optional[InstanceSegmentationConfig] = None
    deterministic: str = "none"
    profiler: Any = None
