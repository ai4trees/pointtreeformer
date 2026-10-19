"""Tile merger configuration objects."""

__all__ = [
    "TileMergerConfig",
    "ScoreBasedTileMergerConfig",
    "OverlapBasedTileMergerConfig",
    "ForAiNetOverlapBasedTileMergerConfig",
]


from dataclasses import dataclass
from typing import Optional


@dataclass
class TileMergerConfig:
    """
    Tile merger configuration.
    """


@dataclass
class ScoreBasedTileMergerConfig(TileMergerConfig):
    """
    Configuration for the score-based tile merger.
    """

    min_instance_score: float = 0.4
    matrix_nms_kernel: str = "linear"
    resolve_instance_overlaps: bool = False
    discard_fragment_threshold: Optional[float] = 0.3


@dataclass
class OverlapBasedTileMergerConfig(TileMergerConfig):
    """
    Configuration for the extended overlap-based tile merger.
    """

    merging_criterion: str = "overlap_smaller"
    merging_threshold_iou: float = 0.5
    merging_threshold_overlap_smaller: float = 0.7
    allow_multiple_matches: bool = True
    multiple_matches_max_containment: float = 0.7
    compute_overlap_only_for_overlapping_area: bool = True
    discard_buffer_threshold: Optional[float] = 0.5
    discard_fragment_threshold: Optional[float] = 0.7
    instance_write_resolution: str = "preserve_existing"
    use_soft_overlap: bool = False
    min_points_per_instance: Optional[int] = None
    overlap_smaller_use_global_size: bool = True
    overlap_smaller_containment_attenuation: bool = False
    overlap_smaller_containment_threshold: Optional[float] = 0.2


@dataclass
class ForAiNetOverlapBasedTileMergerConfig(TileMergerConfig):
    """
    Configuration for the overlap-based tile merger from ForAINet.
    """

    merging_threshold: float = 0.3
