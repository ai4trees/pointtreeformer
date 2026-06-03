"""Data transform configuration objects."""

__all__ = [
    "DataTransformConfig",
    "RandomJitterConfig",
    "RandomMirrorConfig",
    "RandomRotateConfig",
    "RandomScaleConfig",
    "RandomShiftConfig",
    "TranslateToOriginConfig",
    "TreeMixingConfig",
]

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from omegaconf import MISSING


@dataclass
class DataTransformConfig:
    """
    Base configuration for data transforms.
    """

    type: str = MISSING


@dataclass
class RandomJitterConfig(DataTransformConfig):
    """
    Configuration for random point jittering.
    """

    type: str = "random_jitter"
    clip: Optional[float] = 0.05
    mean: float = 0.0
    scale: float = 0.01


@dataclass
class RandomMirrorConfig(DataTransformConfig):
    """
    Configuration for random mirroring.
    """

    type: str = "random_mirror"
    axes: Optional[List[str]] = None
    mirror_probability: float = 0.5


@dataclass
class RandomRotateConfig(DataTransformConfig):
    """
    Configuration for random point cloud rotation.
    """

    type: str = "random_rotate"
    axis: str = "z"
    angle_interval: Tuple[float, float] = (0.0, 2 * np.pi)


@dataclass
class RandomScaleConfig(DataTransformConfig):
    """
    Configuration for random point cloud scaling.
    """

    type: str = "random_scale"
    clip: Optional[float] = 2
    mean: float = 1.0
    scale: float = 0.05


@dataclass
class RandomShiftConfig(DataTransformConfig):
    """
    Configuration for random point cloud shifting.
    """

    type: str = "random_shift"
    clip: Optional[float] = 2
    scale: float = 0.05


@dataclass
class TranslateToOriginConfig(DataTransformConfig):
    """
    Configuration for translating a point cloud to the origin.
    """

    type: str = "translate_to_origin"


@dataclass
class TreeMixingConfig:  # pylint: disable=too-many-instance-attributes
    """
    Tree mixing configuration.
    """

    max_num_replacements_per_input: Optional[int] = None
    max_shape_deviation_to_replaced_instance: Optional[float] = None
    randomly_rotate_replacements: bool = True
    reduce_overlaps_with_elastic_distortion: bool = False
    max_overlap: Optional[float] = None
    max_dist_overlap: float = 0.5
    overlap_rejection_policy: str = "keep_replaced"
    inserted_tree_voxel_size: Optional[float] = None
    inserted_tree_point_aggregation: str = "random"
    elastic_distortion_voxel_size: float = 0.5
    elastic_distortion_margin: float = 1.0
    elastic_distortion_max_offset: float = 1.0
    elastic_distortion_num_smoothing_iterations: int = 2
    elastic_distortion_max_grid_cells: int = 2_000_000
    replace_probability_per_instance: float = 0.1
    rescale_to_replaced_instance: bool = False
