"""Functionalites used by several pipelines."""

__all__ = ["create_data_module", "register_config_types"]

from dataclasses import asdict
import importlib
import inspect
from typing import Optional

from hydra.core.config_store import ConfigStore

from pointtorch_dev.config import InstanceSegmentationConfig
from pointtorch_dev.config.backbone_models import BackboneModelConfig
from pointtorch_dev.config.datasets import DataModuleConfig
from pointtorch_dev.config.models import ModelConfig
from pointtorch_dev.config import OneFormer3DQueryInitializerConfig, OneFormer3DMatcherConfig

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

    Raises:
        ValueError: If the data module config specifies an unknown dataset.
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
    data_module_name = config.__class__.__name__.removesuffix("DataModuleConfig")

    if data_module_name not in data_modules:
        raise ValueError(f"Unknown dataset: {data_module_name}")

    data_module_kwargs = asdict(config)
    data_module_kwargs.pop("directory")

    if instance_segmentation_config is not None:
        data_module_kwargs["invalid_instance_id"] = instance_segmentation_config.invalid_instance_id
    if data_module_name == "ForInstance":
        data_module_kwargs["seed"] = seed

    return data_modules[data_module_name](
        unprocessed_dir=f"{config.directory}/unprocessed",
        preprocessed_dir=f"{config.directory}/preprocessed",
        **data_module_kwargs,
    )


def register_config_types(config_store: ConfigStore) -> None:
    """
    Registers polymorphic config types at the given config store so that Hydra/OmegaConf can correctly resolve the
    config types.

    Args:
        config_store: Config store at which to register the config types.
    """

    data_module_configs = importlib.import_module("pointtorch_dev.config.datasets")
    model_configs = importlib.import_module("pointtorch_dev.config.models")
    backbone_model_configs = importlib.import_module("pointtorch_dev.config.backbone_models")
    one_former_3d_configs = importlib.import_module("pointtorch_dev.config._one_former_3d")

    for config_super_type, config_sub_types, group_name in [
        (DataModuleConfig, data_module_configs, "dataset"),
        (ModelConfig, model_configs, "model"),
        (BackboneModelConfig, backbone_model_configs, "model.backbone_model"),
        (OneFormer3DQueryInitializerConfig, one_former_3d_configs, "model.oneformer_3d_head.query_initializer_config"),
        (OneFormer3DMatcherConfig, one_former_3d_configs, "model.oneformer_3d_head.matcher_config"),
    ]:
        for _name, obj in inspect.getmembers(config_sub_types, inspect.isclass):
            if issubclass(obj, config_super_type) and obj is not config_super_type:
                config_name = obj.__name__.removesuffix(config_super_type.__name__).removesuffix("Config")
                config_store.store(group=group_name, name=config_name, node=obj)
