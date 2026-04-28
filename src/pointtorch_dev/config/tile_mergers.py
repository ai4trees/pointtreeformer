"""Tile merger configuration objects."""

__all__ = [
    "TileMergerConfig",
    "ScoreBasedTileMergerConfig",
    "OverlapBasedTileMergerConfig",
]


from dataclasses import dataclass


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


@dataclass
class OverlapBasedTileMergerConfig(TileMergerConfig):
    """
    Configuration for the overlap-based tile merger.
    """

    merging_criterion: str = "overlap_smaller"
    merging_threshold: float = 0.1
    compute_overlap_only_for_overlapping_area: bool = True
    drop_instances_in_overlap: bool = False
    discard_buffer: bool = False
    instance_write_resolution: str = "preserve_existing"
    use_soft_overlap: bool = False
