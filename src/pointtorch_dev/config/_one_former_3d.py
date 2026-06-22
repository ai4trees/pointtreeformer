"""OneFormer3D head configuration objects."""

__all__ = [
    "OneFormer3DQueryDecoderConfig",
    "OneFormer3DHeadConfig",
    "OneFormer3DHeadInferenceConfig",
    "OneFormer3DQueryInitializerConfig",
    "LearnedQueryInitializerConfig",
    "VoxelSamplingQueryInitializerConfig",
    "ForestFormer3DQueryInitializerConfig",
    "TreeisoNetQueryInitializerConfig",
    "TreeXQueryInitializerConfig",
    "CrownTopQueryInitializerConfig",
    "OneFormer3DMatcherConfig",
    "HungarianMatcherConfig",
    "SparseMatcherConfig",
    "One2ManyMatcherConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass, field
from typing import Any, List, Literal, Optional

from omegaconf import MISSING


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
    query_initializers: List[Any] = MISSING
    matcher_config: Any = MISSING
    max_instances: int = MISSING
    min_points_per_instance: int = MISSING
    warmup_epochs: int = 0
    decoder_config: OneFormer3DQueryDecoderConfig = field(default_factory=OneFormer3DQueryDecoderConfig)
    min_instance_score: float = 0.4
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
    use_voxel_coordinates: bool = False


@dataclass
class OneFormer3DHeadInferenceConfig:
    """
    Configuration for the OneFormer3D head.
    """

    query_initializers: Optional[List[Any]] = None
    max_instances: Optional[int] = None
    min_points_per_instance: Optional[int] = None
    min_instance_score: Optional[float] = None
    instance_mask_score_normalization_threshold: Optional[float] = None
    point_score_threshold: Optional[float] = None
    non_maximum_supression: Optional[bool] = None
    matrix_nms_kernel: Optional[str] = None


@dataclass
class OneFormer3DQueryInitializerConfig:
    """
    Configuration for instance query initialization in OneFormer3D head.
    """

    type: str = MISSING
    use_query_projection_from: Optional[str] = None


@dataclass
class LearnedQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for initialization of learned instance queries in OneFormer3D head.
    """

    type: str = "learned_queries"
    num_instance_queries: int = MISSING


@dataclass
class VoxelSamplingQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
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
    semantic_masking_head: Optional[str] = None
    target_classes: Optional[List[str]] = None
    terrain_classes: Optional[List[str]] = None
    understory_classes: Optional[List[str]] = None
    min_num_understory_queries: Optional[int] = None
    max_num_understory_queries: Optional[int] = None
    num_understory_queries: Optional[int] = None
    num_overstory_queries: Optional[int] = None
    adaptive_num_overstory_queries: bool = False
    understory_density_min_height: Optional[float] = None
    understory_density_max_height: Optional[float] = None
    understory_max_height: Optional[float] = None
    understory_density_grid_size: Optional[float] = None
    overstory_crown_top_grid_size: float = 0.2
    overstory_min_distance_crown_tops: float = 2
    overstory_min_points_crown_detection: float = 50
    overstory_min_tree_height: float = 2.5
    overstory_smooth_canopy_height_model: bool = True
    overstory_smooth_sigma: float = 1
    fps_distance_metric: str = "euclidean"
    discriminative_loss_weight: float = 1.0
    bisemantic_loss_weight: float = 1.0


@dataclass
class TreeisoNetQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for TreeisoNet-style initialization of instance queries in OneFormer3D head.
    """

    type: str = "treeiso_net"
    target_classes: List[str] = MISSING
    semantic_masking_head: str = MISSING
    grid_size: float = 0.2
    max_connection_distance: float = 0.0
    use_stem_features: bool = True
    feature_pooling_method: str = "max"


@dataclass
class TreeXQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for TreeX-based query initialization.
    """

    type: str = "tree_x"
    target_classes: Optional[List[str]] = None
    terrain_classes: Optional[List[str]] = None
    semantic_masking_head: Optional[str] = None
    tree_x_preset: Optional[str] = None
    csf_terrain_classification_threshold: Optional[float] = None
    csf_tree_classification_threshold: Optional[float] = None
    csf_correct_steep_slope: Optional[bool] = None
    csf_iterations: Optional[int] = None
    csf_resolution: Optional[float] = None
    csf_rigidness: Optional[int] = None
    dtm_k: Optional[int] = None
    dtm_power: Optional[float] = None
    dtm_resolution: Optional[float] = None
    dtm_voxel_size: Optional[float] = None
    stem_search_min_z: Optional[float] = None
    stem_search_max_z: Optional[float] = None
    stem_search_voxel_size: Optional[float] = None
    stem_search_dbscan_2d_eps: Optional[float] = None
    stem_search_dbscan_2d_min_points: Optional[int] = None
    stem_search_dbscan_3d_eps: Optional[float] = None
    stem_search_dbscan_3d_min_points: Optional[int] = None
    stem_search_min_cluster_points: Optional[int] = None
    stem_search_min_cluster_height: Optional[float] = None
    stem_search_min_cluster_intensity: Optional[float] = None
    stem_search_pc1_min_explained_variance: Optional[float] = None
    stem_search_max_inclination: Optional[float] = None
    stem_search_refined_circle_fitting: Optional[bool] = None
    stem_search_ellipse_fitting: Optional[bool] = None
    stem_search_circle_fitting_method: Optional[str] = None
    stem_search_circle_fitting_layer_start: Optional[float] = None
    stem_search_circle_fitting_num_layers: Optional[int] = None
    stem_search_circle_fitting_layer_height: Optional[float] = None
    stem_search_circle_fitting_layer_overlap: Optional[float] = None
    stem_search_circle_fitting_bandwidth: Optional[float] = None
    stem_search_circle_fitting_min_points: Optional[int] = None
    stem_search_circle_fitting_min_fitting_score: Optional[float] = None
    stem_search_circle_fitting_min_stem_diameter: Optional[float] = None
    stem_search_circle_fitting_max_stem_diameter: Optional[float] = None
    stem_search_circle_fitting_min_completeness_idx: Optional[float] = None
    stem_search_circle_fitting_small_buffer_width: Optional[float] = None
    stem_search_circle_fitting_large_buffer_width: Optional[float] = None
    stem_search_circle_fitting_switch_buffer_threshold: Optional[float] = None
    stem_search_ellipse_filter_threshold: Optional[float] = None
    stem_search_circle_fitting_max_std_diameter: Optional[float] = None
    stem_search_circle_fitting_max_std_position: Optional[float] = None
    stem_search_circle_fitting_std_num_layers: Optional[int] = None
    stem_search_gam_buffer_width: Optional[float] = None
    stem_search_gam_max_radius_diff: Optional[float] = None
    include_stem_data_in_query: bool = True


@dataclass
class CrownTopQueryInitializerConfig(OneFormer3DQueryInitializerConfig):
    """
    Configuration for initialization of instance queries based on crown tops in OneFormer3D.
    """

    type: str = "crown_top"
    target_classes: Optional[List[str]] = None
    semantic_masking_head: Optional[str] = None
    grid_size: float = 0.2
    min_distance_crown_tops: float = 2
    min_points_crown_detection: float = 50
    min_tree_height: float = 2.5
    smooth_canopy_height_model: bool = True
    smooth_sigma: float = 1
    include_crown_data_in_query: bool = True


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
