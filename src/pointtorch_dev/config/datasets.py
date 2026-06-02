"""Data module configuration objects."""

__all__ = [
    "DataModuleConfig",
    "BenchmarkingDataModuleConfig",
    "Boreal3dDataModuleConfig",
    "EvoDataModuleConfig",
    "ForestSemanticDataModuleConfig",
    "ForInstanceV1DataModuleConfig",
    "ForInstanceV2DataModuleConfig",
    "LautXDataModuleConfig",
    "LocalDataModuleConfig",
    "NibioMlsDataModuleConfig",
    "TreeLearnDataModuleConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass
from typing import Dict, List, Optional

from omegaconf import MISSING


@dataclass
class DataModuleConfig:
    """
    Data module configuration.
    """

    directory: str = MISSING
    classes_to_drop: Optional[List[str]] = None
    semantic_segmentation_target_column: str = "classification"
    columns: Optional[List[str]] = None
    columns_to_normalize: Optional[List[str]] = None
    downsampling_voxel_size: Optional[float] = None
    voxel_downsampling_point_aggregation: str = "random"
    features_to_add: Optional[List[str]] = None
    instance_segmentation_target_column: str = "instance_id"
    invalid_instance_id: int = -1
    unlabeled_instance_id: int = -2
    unlabeled_class_id: int = -1
    num_processes: int = 4
    overwrite_cache: bool = False
    remap_classes: Optional[Dict[str, List[str]]] = None


@dataclass
class BenchmarkingDataModuleConfig(DataModuleConfig):
    """
    Benchmarking data module configuration.
    """

    subset: Optional[str] = None
    filter_non_tree_points: bool = True
    terrain_model_classification_threshold: float = 0.1
    terrain_model_grid_resolution: float = 0.25
    terrain_model_k: int = 400
    terrain_model_power: float = 1.0
    terrain_model_voxel_size: Optional[float] = None


@dataclass
class Boreal3dDataModuleConfig(DataModuleConfig):
    """
    Boreal3D data module configuration.
    """

    seed: Optional[int] = 42
    val_size: float = 0.2
    test_size: float = 0.2
    platforms: Optional[List[str]] = None


@dataclass
class EvoDataModuleConfig(DataModuleConfig):
    """
    Evo data module configuration.
    """

    buffer_width: float = 2.5
    val_size: float = 0.25
    split: str = "plotwise"


@dataclass
class ForestSemanticDataModuleConfig(DataModuleConfig):
    """
    ForestSemantic data module configuration.
    """

    type: str = "ForestSemantic"
    split: Optional[Dict[str, List[str]]] = None


@dataclass
class ForInstanceV1DataModuleConfig(DataModuleConfig):
    """
    ForInstanceV1 data module configuration.
    """

    buffer_width: float = 2.5
    train_val_split: str = "random"
    val_size: float = 0.25
    drop_unlabeled_instances: bool = True


@dataclass
class ForInstanceV2DataModuleConfig(DataModuleConfig):
    """
    ForInstanceV2 data module configuration.
    """


@dataclass
class LautXDataModuleConfig(DataModuleConfig):
    """
    LAUTx data module configuration.
    """

    split_type: str = "all_test"
    split: Optional[Dict[str, List[str]]] = None


@dataclass
class LocalDataModuleConfig(DataModuleConfig):
    """
    Local data module configuration.
    """

    id_to_class: Optional[Dict[int, str]] = None
    classes_with_instance_labels: Optional[Dict[str, List[str]]] = None
    unprocessed_semantic_segmentation_target_column: Optional[str] = None
    unprocessed_instance_segmentation_target_column: Optional[str] = None
    unprocessed_unlabeled_class_ids: Optional[List[int]] = None
    unprocessed_invalid_instance_id: Optional[int] = None
    unprocessed_unlabeled_instance_id: Optional[int] = None


@dataclass
class NibioMlsDataModuleConfig(DataModuleConfig):
    """
    NIBIO MLS data module configuration.
    """


@dataclass
class TreeLearnDataModuleConfig(DataModuleConfig):
    """
    TreeLearn data module configuration.
    """

    buffer_width: float = 2.5
    train_val_split: str = "random"
    val_size: float = 0.25


@dataclass
class LearnFromAnyTreeLocalDataModuleConfig(LocalDataModuleConfig):
    """
    Configuration for local data modules to be used as part of a LearnFromAnyTree data module.
    """

    name: str = MISSING
    labeling_type: str = MISSING


@dataclass
class LearnFromAnyTreeDataModuleConfig(DataModuleConfig):
    """
    LearnFromAnyTree data module configuration.
    """

    subsets: Optional[List[str]] = None
    sampling_weight_per_labeling_type: Optional[Dict[str, float]] = None
    local_datasets: Optional[List[LearnFromAnyTreeLocalDataModuleConfig]] = None
