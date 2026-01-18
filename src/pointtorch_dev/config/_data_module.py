"""Data module configuration objects."""

__all__ = [
    "DataModuleConfig",
    "BenchmarkingDataModuleConfig",
    "Boreal3dDataModuleConfig",
    "EvoDataModuleConfig",
    "ForestSemanticDataModuleConfig",
    "ForInstanceV1DataModuleConfig",
    "TreeLearnDataModuleConfig",
    "LautXDataModuleConfig",
    "LocalDataModuleConfig",
    "NibioMlsDataModuleConfig",
]

# pylint: disable=too-many-instance-attributes

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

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
