"""Functionalites used by several pipelines."""

__all__ = ["create_data_module"]

from dataclasses import asdict
from typing import Optional

from pointtorch_dev.config import DataModuleConfig, InstanceSegmentationConfig

from pointtorch_dev.datasets import (
    PointCloudDataModule,
    BenchmarkingDataModule,
    Boreal3dDataModule,
    EvoDataModule,
    ForestSemanticDataModule,
    ForInstanceV1DataModule,
    ForInstanceV2DataModule,
    TreeLearnDataModule,
    LautXDataModule,
    LocalDataModule,
    NibioMlsDataModule,
)


def create_data_module(
    config: DataModuleConfig,
    instance_segmentation_config: Optional[InstanceSegmentationConfig] = None,
    seed: Optional[int] = None,
) -> PointCloudDataModule:
    """
    Creates data module a specified in the config object.

    Args:
        config: Configuration according to which the data module is to be created.
        instance_segmentation_config: Instance segmentation config specifying settings specific to instance
            segmentation tasks. Defaults to :code:`None`.
        seed: Random seed to be used for data shuffling. Defaults to :code:`None`, which means that random processes are
            not seeded.

    Returns:
        Data module.
    """

    data_modules = {
        "Benchmarking": BenchmarkingDataModule,
        "Boreal3d": Boreal3dDataModule,
        "Evo": EvoDataModule,
        "ForestSemantic": ForestSemanticDataModule,
        "ForInstanceV1": ForInstanceV1DataModule,
        "ForInstanceV2": ForInstanceV2DataModule,
        "TreeLearn": TreeLearnDataModule,
        "LAUTx": LautXDataModule,
        "Local": LocalDataModule,
        "NibioMls": NibioMlsDataModule,
    }

    if config.name not in data_modules:
        raise ValueError(f"Unknown dataset: {config.name}")

    data_module_kwargs = {}
    for key, val in asdict(config).items():
        if key not in ["directory", "name"]:
            data_module_kwargs[key] = val
    if instance_segmentation_config is not None:
        data_module_kwargs["invalid_instance_id"] = instance_segmentation_config.invalid_instance_id
    if config.name == "ForInstance":
        data_module_kwargs["seed"] = seed

    return data_modules[config.name](
        unprocessed_dir=f"{config.directory}/unprocessed",
        preprocessed_dir=f"{config.directory}/preprocessed",
        **data_module_kwargs,
    )
