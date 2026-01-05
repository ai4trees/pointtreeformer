"""Configuration objects."""

__all__ = [
    "BenchmarkingDataModuleConfig",
    "Boreal3dDataModuleConfig",
    "DataModuleConfig",
    "EvoDataModuleConfig",
    "ForestSemanticDataModuleConfig",
    "ForInstanceV1DataModuleConfig",
    "LocalDataModuleConfig",
    "LautXDataModuleConfig",
    "NibioMlsDataModuleConfig",
    "TreeLearnDataModuleConfig",
    "DataloaderConfig",
    "TreeMixingConfig",
    "InstanceSegmentationConfig",
    "BackboneModelConfig",
    "PointTransformerV3Config",
    "UNetConfig",
    "SemanticSegmentationHeadConfig",
    "CoarseSemanticSegmentationHeadConfig",
    "InstanceEmbeddingHeadConfig",
    "InstanceOffsetHeadConfig",
    "ScoreNetConfig",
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
    "ModelConfig",
    "TrainingConfig",
    "EvaluationConfig",
    "PredictConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from omegaconf import MISSING


@dataclass
class DataModuleConfig:
    """
    Data module configuration.
    """

    name: str = MISSING
    directory: str = MISSING
    classes_to_drop: Optional[List[str]] = None
    semantic_segmentation_target_column: str = "classification"
    columns: Optional[List[str]] = None
    columns_to_normalize: Optional[List[str]] = None
    downsampling_voxel_size: Optional[float] = None
    features_to_add: Optional[List[str]] = None
    instance_segmentation_target_column: str = "instance_id"
    invalid_instance_id: int = -1
    num_processes: int = 4
    overwrite_cache: bool = False
    remap_classes: Optional[Dict[str, List[str]]] = None


@dataclass
class BenchmarkingDataModuleConfig(DataModuleConfig):
    """
    Benchmarking data module configuration.
    """

    name: str = "Benchmarking"
    subset: Optional[str] = None


@dataclass
class Boreal3dDataModuleConfig(DataModuleConfig):
    """
    Boreal3D data module configuration.
    """

    name: str = "Boreal3d"
    seed: Optional[int] = 42
    val_size: float = 0.2
    test_size: float = 0.2
    platforms: Optional[List[str]] = None


@dataclass
class EvoDataModuleConfig(DataModuleConfig):
    """
    Evo data module configuration.
    """

    name: str = "Evo"
    buffer_width: float = 2.5
    val_size: float = 0.25
    split: str = "plotwise"


@dataclass
class ForestSemanticDataModuleConfig(DataModuleConfig):
    """
    ForestSemantic data module configuration.
    """

    name: str = "ForestSemantic"
    split: Optional[Dict[str, List[str]]] = None


@dataclass
class ForInstanceV1DataModuleConfig(DataModuleConfig):
    """
    ForInstanceV1 data module configuration.
    """

    name: str = "ForInstanceV1"
    buffer_width: float = 2.5
    train_val_split: str = "random"
    val_size: float = 0.25


@dataclass
class TreeLearnDataModuleConfig(DataModuleConfig):
    """
    TreeLearn data module configuration.
    """

    name: str = "TreeLearn"
    buffer_width: float = 2.5
    train_val_split: str = "random"
    val_size: float = 0.25


@dataclass
class LautXDataModuleConfig(DataModuleConfig):
    """
    LAUTx data module configuration.
    """

    name: str = "LAUTx"
    split: Union[str, Dict[str, List[str]]] = "all_test"


@dataclass
class LocalDataModuleConfig(DataModuleConfig):
    """
    Local data module configuration.
    """

    name: str = "Local"
    id_to_class: Optional[Dict[int, str]] = None
    classes_with_instance_labels: Optional[Dict[str, List[str]]] = None
    unprocessed_semantic_segmentation_target_column: Optional[str] = None
    unprocessed_instance_segmentation_target_column: Optional[str] = None
    unprocessed_invalid_instance_id: Optional[int] = None


@dataclass
class NibioMlsDataModuleConfig(DataModuleConfig):
    """
    NIBIO MLS data module configuration.
    """

    name: str = "NibioMls"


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
    method: Literal["random", "stratified"] = "stratified"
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
