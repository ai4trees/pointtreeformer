"""Prediction pipeline."""

__all__ = ["predict"]

import functools
from pathlib import Path
from typing import Any, Dict, Sequence, Union, cast

from lightning.pytorch import Trainer
import torch

from pointtorch_dev.config import (
    PredictConfig,
    BenchmarkingDataModuleConfig,
    Boreal3dDataModuleConfig,
    DataModuleConfig,
    EvoDataModuleConfig,
    ForestSemanticDataModuleConfig,
    ForInstanceV1DataModuleConfig,
    LautXDataModuleConfig,
    LocalDataModuleConfig,
    NibioMlsDataModuleConfig,
    TreeLearnDataModuleConfig,
)
from pointtorch_dev.dataloading import PanopticSegmentationLoader
from pointtorch_dev.models import PanopticSegmentationModel, PredictionWriter

from pointtorch_dev.applications.tree_segmentation import get_tree_center
from ._common import create_data_module


def predict(config: PredictConfig):
    """
    Generates predictions using a trained model.

    Args:
        config: Prediction configuration.
    """

    data_module_config_types = {
        "Benchmarking": BenchmarkingDataModuleConfig,
        "Boreal3d": Boreal3dDataModuleConfig,
        "Evo": EvoDataModuleConfig,
        "ForestSemantic": ForestSemanticDataModuleConfig,
        "ForInstanceV1": ForInstanceV1DataModuleConfig,
        "LAUTx": LautXDataModuleConfig,
        "Local": LocalDataModuleConfig,
        "NibioMls": NibioMlsDataModuleConfig,
        "TreeLearn": TreeLearnDataModuleConfig,
    }

    if isinstance(config.dataset, DataModuleConfig):
        data_module_config = config.dataset
    else:
        data_module_config = data_module_config_types[config.dataset.name](**config.dataset)

    data_module = create_data_module(data_module_config)

    model = PanopticSegmentationModel.load_from_checkpoint(config.ckpt_path)  # pylint: disable=no-value-for-parameter
    model.eval()

    dataloader_kwargs: Dict[str, Any] = {
        "task": config.task,
        "cache_dir": config.cache_dir,
        "columns": model.input_columns,
        "instance_segmentation_target_column": data_module.instance_segmentation_target_column(),
        "invalid_instance_id": data_module.invalid_instance_id(),
        "seed": config.seed,
        "semantic_segmentation_target_column": data_module.semantic_segmentation_target_column(),
        "get_instance_center": functools.partial(
            get_tree_center,
            class_to_id=dict((v, k) for k, v in data_module.class_map().items()),
            dataset=data_module.__class__.__name__.removesuffix("DataModule"),  # type: ignore[arg-type]
        ),
        **cast(Dict[str, Any], config.dataloading),
    }

    file_paths: Sequence[Union[str, Path]]
    if config.subsets is None:
        file_paths = data_module.file_paths(downsampled=False)
    else:
        file_paths = []
        for subset in config.subsets:
            file_paths.extend(data_module.file_paths(subset=subset, downsampled=False))  # type: ignore[arg-type]

    data_loader = PanopticSegmentationLoader(
        file_paths=file_paths,
        train=False,
        mask_column="is_in_downsampled",
        id_to_class=data_module.class_map(),
        **dataloader_kwargs,
    )

    prediction_writer = PredictionWriter(
        input_files=file_paths, output_dir=config.output_dir, output_format=config.output_format
    )

    torch.set_float32_matmul_precision("medium")

    trainer = Trainer(
        precision=config.precision,  # type: ignore[arg-type]
        num_sanity_val_steps=config.num_sanity_val_steps,
        deterministic=config.deterministic == "full",
        benchmark=config.deterministic == "none",
        inference_mode=True,
        callbacks=[prediction_writer],
    )

    trainer.predict(model=model, dataloaders=data_loader, return_predictions=False)
