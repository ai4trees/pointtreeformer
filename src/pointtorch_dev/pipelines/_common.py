"""Functionalites used by several pipelines."""

__all__ = [
    "create_lightning_profiler",
    "create_data_module",
    "create_prediction_data_loader",
    "get_heterogeneous_label_kwargs",
    "load_model_from_checkpoint",
    "register_checkpoint_safe_globals",
    "register_config_types",
    "set_data_transform_types",
    "set_oneformer_3d_query_initializer_types",
]

from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass
import functools
import importlib
import inspect
from pathlib import Path
from typing import Any, Dict, Optional, List, Literal, Tuple, Type, Union, cast

from hydra.core.config_store import ConfigStore
from lightning.pytorch.profilers import AdvancedProfiler, PassThroughProfiler, Profiler, PyTorchProfiler, SimpleProfiler
import numpy as np
import torch

from pointtorch_dev.applications.tree_segmentation import get_tree_center
from pointtorch_dev.config import (
    AdvancedProfilerConfig,
    EvaluationConfig,
    PredictConfig,
    ProfilerConfig,
    PyTorchProfilerConfig,
    SimpleProfilerConfig,
    TrainingConfig,
)
from pointtorch_dev.config.backbone_models import BackboneModelConfig
from pointtorch_dev.config.datasets import DataModuleConfig, LearnFromAnyTreeLocalDataModuleConfig
from pointtorch_dev.config.tile_mergers import TileMergerConfig
from pointtorch_dev.config.models import ModelConfig, InferenceModelConfig
from pointtorch_dev.config.transforms import (
    DataTransformConfig,
    RandomJitterConfig,
    RandomMirrorConfig,
    RandomRotateConfig,
    RandomScaleConfig,
    RandomShiftConfig,
    TranslateToOriginConfig,
)
from pointtorch_dev.config import (
    CrownTopQueryInitializerConfig,
    ForestFormer3DQueryInitializerConfig,
    LearnedQueryInitializerConfig,
    OneFormer3DMatcherConfig,
    TreeisoNetQueryInitializerConfig,
    TreeXQueryInitializerConfig,
    VoxelSamplingQueryInitializerConfig,
)
from pointtorch_dev.dataloading import PanopticSegmentationLoader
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
    LearnFromAnyTreeDataModule,
    LocalDataModule,
    NibioMlsDataModule,
)
from pointtorch_dev.models import (
    BaseModel,
    Oneformer3D,
    Oneformer3DTileUpsampling,
    PointGroup,
    PointGroupTileUpsampling,
    SemanticSegmentationModel,
    SemanticSegmentationModelTileUpsampling,
    TileUpsamplingBaseModel,
)


def create_lightning_profiler(profiler_config: Optional[ProfilerConfig]) -> Profiler:
    """
    Creates a PyTorch Lightning profiler from a profiler configuration.

    Args:
        profiler_config: Profiler configuration. If :code:`None`, profiling is disabled.

    Returns:
        Configured PyTorch Lightning profiler, or :code:`PassThroughProfiler` if profiling is disabled.

    Raises:
        ValueError: If the profiler type is unknown.
    """

    if profiler_config is None:
        return PassThroughProfiler()

    if isinstance(profiler_config, SimpleProfilerConfig):
        return SimpleProfiler(
            dirpath=profiler_config.dirpath,
            filename=profiler_config.filename,
            extended=profiler_config.extended,
        )

    if isinstance(profiler_config, AdvancedProfilerConfig):
        return AdvancedProfiler(
            dirpath=profiler_config.dirpath,
            filename=profiler_config.filename,
            line_count_restriction=profiler_config.line_count_restriction,
            dump_stats=profiler_config.dump_stats,
        )

    if isinstance(profiler_config, PyTorchProfilerConfig):
        return PyTorchProfiler(
            dirpath=profiler_config.dirpath,
            filename=profiler_config.filename,
            export_to_chrome=profiler_config.export_to_chrome,
            row_limit=profiler_config.row_limit,
            sort_by_key=profiler_config.sort_by_key,
        )

    raise ValueError(f"Unknown profiler config type: {profiler_config.__class__.__name__}")


def create_data_module(
    config: DataModuleConfig,
    seed: Optional[int] = None,
) -> PointCloudDataModule:
    """
    Creates data module a specified in the config object.

    Args:
        config: Configuration according to which the data module is to be created.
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
        "LearnFromAnyTree": LearnFromAnyTreeDataModule,
        "Local": LocalDataModule,
        "NibioMls": NibioMlsDataModule,
    }
    data_module_name = config.__class__.__name__.removesuffix("DataModuleConfig")

    if data_module_name not in data_modules:
        raise ValueError(f"Unknown dataset: {data_module_name}")

    data_module_kwargs = asdict(config)
    data_module_kwargs.pop("directory")
    if data_module_name == "LearnFromAnyTree":
        # remove arguments that are passed to the dataloader
        data_module_kwargs.pop("sampling_weight_per_labeling_type")
        if data_module_kwargs.get("local_datasets") is not None:
            data_module_kwargs["local_datasets"] = [
                LearnFromAnyTreeLocalDataModuleConfig(**config) for config in data_module_kwargs["local_datasets"]
            ]

    if data_module_name == "ForInstance":
        data_module_kwargs["seed"] = seed

    return data_modules[data_module_name](
        unprocessed_dir=f"{config.directory}/unprocessed",
        preprocessed_dir=f"{config.directory}/preprocessed",
        **data_module_kwargs,
    )


def create_prediction_data_loader(
    config: Union[EvaluationConfig, PredictConfig],
    model: BaseModel,
    data_module: PointCloudDataModule,
    stage: Literal["predict", "test"],
    **kwargs,
) -> Tuple[PanopticSegmentationLoader, List[Path]]:
    """
    Creates a dataloader for prediction or testing.

    Args:
        config: Prediction or testing pipeline configuration.
        model: Model to process the data to load.
        data_module: Data module representing the data to load.
        stage: Pipeline stage: :code:`"predict"` | :code:`"test"`.

    Returns:
        Dataloader.
    """

    dataloader_kwargs: Dict[str, Any] = {
        "task": config.task,
        "cache_dir": config.cache_dir,
        "columns": model.input_columns,
        "instance_segmentation_target_column": data_module.instance_segmentation_target_column(),
        "invalid_instance_id": data_module.invalid_instance_id(),
        "unlabeled_instance_id": data_module.unlabeled_instance_id(),
        "seed": config.seed,
        "semantic_segmentation_target_column": data_module.semantic_segmentation_target_column(),
        "get_instance_center": functools.partial(
            get_tree_center,
            class_to_id=dict((v, k) for k, v in data_module.class_map().items()),
            dataset=data_module.__class__.__name__.removesuffix("DataModule"),  # type: ignore[arg-type]
        ),
        **{field.name: getattr(config.dataloading, field.name) for field in fields(config.dataloading)},
        **kwargs,
    }

    file_paths: List[Path]
    loader_file_paths: List[Path]
    file_ids: List[str]
    # models with tile-wise upsampling require full-resolution tiles
    use_downsampled_loader_files = stage == "predict" and not isinstance(model, TileUpsamplingBaseModel)
    mask_column = None if use_downsampled_loader_files else "is_in_downsampled"

    if hasattr(config, "subset"):
        subset = cast(Literal["train", "val", "test"], config.subset)
        file_paths = data_module.file_paths(subset=subset, downsampled=False)
        loader_file_paths = data_module.file_paths(subset=subset, downsampled=use_downsampled_loader_files)
        file_ids = data_module.file_ids(subset=subset)
    elif config.subsets is None:
        file_paths = data_module.file_paths(downsampled=False)
        loader_file_paths = data_module.file_paths(downsampled=use_downsampled_loader_files)
        file_ids = data_module.file_ids()
    else:
        file_paths = []
        loader_file_paths = []
        file_ids = []
        for subset in cast(List[Literal["train", "val", "test"]], config.subsets):
            file_paths.extend(data_module.file_paths(subset=subset, downsampled=False))
            loader_file_paths.extend(data_module.file_paths(subset=subset, downsampled=use_downsampled_loader_files))
            file_ids.extend(data_module.file_ids(subset=subset))

    dataloader = PanopticSegmentationLoader(
        input_paths=loader_file_paths,
        file_ids=file_ids,
        stage=stage,
        mask_column=mask_column,
        id_to_class=data_module.class_map(),
        **dataloader_kwargs,
    )

    return dataloader, file_paths


def get_heterogeneous_label_kwargs(
    data_module: PointCloudDataModule, allow_partial_labels: bool, subset: Literal["train", "val", "test"] = "train"
) -> Dict[str, Any]:
    """
    Collects optional heterogenous-label configuration kwargs if the data module is an instance of
    :code:`LearnFromAnyTreeDataModule`.

    Args:
        data_module: Data module that may provide heterogeneous semantic labeling metadata.
        allow_partial_labels: Whether data whose labels are only partially compatible with a target label space should
            be included in the loss computation and evaluation.
        subset: Dataset subset to use when computing class distributions per labeling type.

    Returns:
        Keyword arguments that can be forwarded to model constructors.
    """

    kwargs: Dict[str, Any] = {
        "labeling_types": None,
        "class_aggregation_per_labeling_type": None,
        "class_to_id_per_labeling_type": None,
        "class_distribution_per_labeling_type": None,
    }

    if isinstance(data_module, LearnFromAnyTreeDataModule):
        kwargs["labeling_types"] = data_module.semantic_labeling_types()
        kwargs["class_aggregation_per_labeling_type"] = data_module.class_aggregations()
        kwargs["class_to_id_per_labeling_type"] = data_module.class_to_id_maps()
        kwargs["class_distribution_per_labeling_type"] = data_module.class_distributions(
            subset=subset,
            processing="preprocessed_downsampled",
            include_compatible_labeling_types=False,
            allow_partial_labels=allow_partial_labels,
        )
        kwargs["unlabeled_class_id"] = data_module.unlabeled_class_id()
        kwargs["allow_partial_labels"] = allow_partial_labels

    return kwargs


def _checkpoint_safe_globals() -> List[Any]:
    """
    Collects config classes that may appear in checkpoints and need to be allowlisted for safe loading.

    Returns:
        List of globals to allowlist for :code:`torch.serialization.safe_globals`.
    """

    safe_globals: List[Any] = []
    modules = [
        importlib.import_module("pointtorch_dev.config"),
        importlib.import_module("pointtorch_dev.config.backbone_models"),
        importlib.import_module("pointtorch_dev.config.datasets"),
        importlib.import_module("pointtorch_dev.config.models"),
        importlib.import_module("pointtorch_dev.config.tile_mergers"),
        importlib.import_module("pointtorch_dev.config.transforms"),
    ]

    for module in modules:
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__.startswith("pointtorch_dev.config") and obj not in safe_globals:
                safe_globals.append(obj)

    numpy_safe_globals: List[Any] = [np.ndarray, np.dtype]

    if hasattr(np, "_core"):
        numpy_safe_globals.append(np._core.multiarray._reconstruct)  # pylint: disable=protected-access

    if hasattr(np, "dtypes"):
        for _, obj in inspect.getmembers(np.dtypes, inspect.isclass):
            if obj not in numpy_safe_globals:
                numpy_safe_globals.append(obj)

    safe_globals.extend(numpy_safe_globals)

    return safe_globals


def register_checkpoint_safe_globals() -> None:
    """
    Registers checkpoint-related config classes as process-wide safe globals for checkpoint loading.

    This is needed for checkpoint loads that happen inside Lightning internals, e.g. when resuming training via
    :code:`Trainer.fit(..., ckpt_path=...)`.
    """

    torch.serialization.add_safe_globals(_checkpoint_safe_globals())


def _merge_configs(base_config: Any, override_config: Any) -> Any:  # pylint: disable=too-many-branches
    """
    Merges a base configuration with an override configuration. Values from the override configurations that are not
    :code:`None` overwrite values in the base configuration.

    Args:
        base_config: Base configuration. Must be a dataclass instance or a dictionary.
        override_config: Configuration for overwriting the base configuration. Must be a dataclass instance whose fields
            are a subset of the fields or keys of :code:`base_config`. Fields that are set to :code:`None` are ignored.

    Returns:
        Merged configuration, depending on the type of :code:`base_config` as a dictionary or dataclass instance.

    Raises:
        TypeError: If :code:`base_config` is not a dataclass instance or a dictionary.
    """

    merged_config = deepcopy(base_config)

    if not is_dataclass(base_config) and not isinstance(base_config, dict):
        raise TypeError("Base config must be either a dataclass or a dictionary.")

    for field in fields(override_config):
        value = getattr(override_config, field.name)
        if value is None:
            continue
        if is_dataclass(value):
            if isinstance(base_config, dict):
                base_value = base_config[field.name]
            else:
                base_value = getattr(merged_config, field.name)
            if base_value is not None:
                if (
                    type(base_value) is type(value)
                    or is_dataclass(base_value)
                    and base_value.__class__.__name__.removesuffix("Config")
                    == value.__class__.__name__.removesuffix("InferenceConfig")
                ):
                    value = _merge_configs(base_value, value)

        if isinstance(base_config, dict):
            merged_config[field.name] = value
        else:
            setattr(merged_config, field.name, deepcopy(value))

    return merged_config


def load_model_from_checkpoint(
    ckpt_path: Union[str, Path],
    *,
    model_inference_config: Optional[InferenceModelConfig] = None,
    upsample_on_tile_level: bool = False,
    **kwargs,
) -> BaseModel:
    """
    Loads model from checkpoint file.

    Args:
        ckpt_path: Path of the checkpoint file to load.
        model_inference_config: Inference model configuration that should override the settings stored in the
            checkpoint.
        upsample_on_tile_level: Whether the checkpoint should be loaded into the variant of the model type stored in
            the checkpoint that upsamples predictions tile-wise before tile merging (see
            :code:`TileUpsamplingBaseModel`). Defaults to :code:`False`.
        kwargs: Additional keyword arguments that override both checkpoint hyperparameters and
            :code:`model_inference_config`.
    """

    model_types: Dict[str, Type[BaseModel]] = {
        "SemanticSegmentationModel": SemanticSegmentationModel,
        "Oneformer3D": Oneformer3D,
        "PointGroup": PointGroup,
        "SemanticSegmentationModelTileUpsampling": SemanticSegmentationModelTileUpsampling,
        "Oneformer3DTileUpsampling": Oneformer3DTileUpsampling,
        "PointGroupTileUpsampling": PointGroupTileUpsampling,
    }

    with torch.serialization.safe_globals(_checkpoint_safe_globals()):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        constructor_kwargs = ckpt["hyper_parameters"]

        if model_inference_config is not None:
            constructor_kwargs = _merge_configs(constructor_kwargs, model_inference_config)

        constructor_kwargs.update(kwargs)

        model_type = ckpt["model_type"]
        if upsample_on_tile_level and not model_type.endswith("TileUpsampling"):
            model_type = f"{model_type}TileUpsampling"

        model = model_types[model_type](**constructor_kwargs)  # pylint: disable=no-value-for-parameter
        # should be overridden by inference config
        ckpt["state_dict"].pop("oneformer_3d_head.query_initializers.0.target_class_ids")
        model.load_state_dict(ckpt["state_dict"], strict=False)

    return model


def register_config_types(config_store: ConfigStore, inference: bool) -> None:
    """
    Registers polymorphic config types at the given config store so that Hydra/OmegaConf can correctly resolve the
    config types.

    Args:
        config_store: Config store at which to register the config types.
        inference: Whether the inference model config types should be registered instead of the training model configs.
    """

    data_module_configs = importlib.import_module("pointtorch_dev.config.datasets")
    model_configs = importlib.import_module("pointtorch_dev.config.models")
    backbone_model_configs = importlib.import_module("pointtorch_dev.config.backbone_models")
    one_former_3d_configs = importlib.import_module("pointtorch_dev.config._one_former_3d")
    tile_merger_configs = importlib.import_module("pointtorch_dev.config.tile_mergers")
    common_configs = importlib.import_module("pointtorch_dev.config._common")

    for config_super_type, config_sub_types, group_name in [
        (DataModuleConfig, data_module_configs, "dataset"),
        (InferenceModelConfig if inference else ModelConfig, model_configs, "model"),
        (BackboneModelConfig, backbone_model_configs, "model.backbone_model"),
        (OneFormer3DMatcherConfig, one_former_3d_configs, "model.oneformer_3d_head.matcher_config"),
        (TileMergerConfig, tile_merger_configs, "model.tile_merger"),
        (ProfilerConfig, common_configs, "profiler"),
    ]:
        for _name, obj in inspect.getmembers(config_sub_types, inspect.isclass):
            if issubclass(obj, config_super_type) and obj is not config_super_type:
                config_name = obj.__name__.removesuffix(config_super_type.__name__).removesuffix("Config")
                config_store.store(group=group_name, name=config_name, node=obj)


def set_oneformer_3d_query_initializer_types(
    config: Union[TrainingConfig, PredictConfig, EvaluationConfig],
) -> Union[TrainingConfig, PredictConfig, EvaluationConfig]:
    """
    Converts duck-typed OneFormer3D query initializer configs into their true dataclass types based on their 'type'
    attribute.

    Args:
        config: Training, prediction, or evaluation configuration that may contain OneFormer3D query initializer
            configs.

    Returns:
        Updated configuration.

    Raises:
        ValueError: If invalid query initializer types are used in :code:`config`.
    """
    config = deepcopy(config)

    if (
        hasattr(config, "model")
        and hasattr(config.model, "oneformer_3d_head")
        and config.model.oneformer_3d_head is not None  # type: ignore[union-attr]
    ):
        query_initializer_configs = config.model.oneformer_3d_head.query_initializers  # type: ignore[union-attr]
        query_initializer_types = {
            "crown_top": CrownTopQueryInitializerConfig,
            "learned_queries": LearnedQueryInitializerConfig,
            "voxel_sampling": VoxelSamplingQueryInitializerConfig,
            "forest_former_3d": ForestFormer3DQueryInitializerConfig,
            "treeiso_net": TreeisoNetQueryInitializerConfig,
            "tree_x": TreeXQueryInitializerConfig,
        }
        typed_query_initializer_configs = []

        for query_initializer_config in query_initializer_configs:
            if isinstance(query_initializer_config, dict):
                class_name = query_initializer_config["type"]
                if class_name in query_initializer_types:
                    typed_query_initializer_configs.append(
                        query_initializer_types[class_name](**query_initializer_config)
                    )
                else:
                    raise ValueError(f"Invalid query initializer type: {class_name}.")
            else:
                typed_query_initializer_configs.append(query_initializer_config)

        config.model.oneformer_3d_head.query_initializers = typed_query_initializer_configs  # type: ignore[union-attr]

    return config


def set_data_transform_types(
    config: Union[TrainingConfig, EvaluationConfig, PredictConfig],
) -> Union[TrainingConfig, EvaluationConfig, PredictConfig]:
    """
    Converts duck-typed dataloader transform configs (:code:`transforms` and :code:`train_transforms`) into their true
    dataclass types based on their 'type' attribute.

    Args:
        config: Pipeline configuration that may contain dataloader transform configs.

    Returns:
        Updated configuration.

    Raises:
        ValueError: If invalid transform types are used in :code:`config`.
    """
    config = deepcopy(config)

    if not hasattr(config, "dataloading"):
        return config

    transform_types = {
        "random_jitter": RandomJitterConfig,
        "random_mirror": RandomMirrorConfig,
        "random_rotate": RandomRotateConfig,
        "random_scale": RandomScaleConfig,
        "random_shift": RandomShiftConfig,
        "translate_to_origin": TranslateToOriginConfig,
    }

    for field_name in ["transforms", "train_transforms"]:
        transform_configs = getattr(config.dataloading, field_name)
        if transform_configs is None:
            continue

        typed_transform_configs: List[DataTransformConfig] = []

        for transform_config in transform_configs:
            if isinstance(transform_config, dict):
                class_name = transform_config["type"]
                if class_name in transform_types:
                    typed_transform_configs.append(transform_types[class_name](**transform_config))
                else:
                    raise ValueError(f"Invalid dataloader transform type: {class_name}.")
            else:
                typed_transform_configs.append(transform_config)

        setattr(config.dataloading, field_name, typed_transform_configs)

    return config
