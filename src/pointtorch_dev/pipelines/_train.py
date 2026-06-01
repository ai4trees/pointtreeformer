"""Training pipeline."""

from dataclasses import fields
import functools
import os
from typing import Any, Dict, List

import torch
import wandb
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from pointtorch_dev.applications.tree_segmentation import get_tree_center
from pointtorch_dev.config import TrainingConfig
from pointtorch_dev.config.models import OneFormer3DModelConfig, PointGroupModelConfig
from pointtorch_dev.dataloading import PanopticSegmentationLoader
from pointtorch_dev.models import BaseModel, Oneformer3D, PointGroup, SemanticSegmentationModel

from ._common import (
    create_data_module,
    create_lightning_profiler,
    get_heterogeneous_label_kwargs,
    register_checkpoint_safe_globals,
)


def _create_wandb_logger(config: TrainingConfig) -> WandbLogger:
    """
    Creates a Weights&Biases logger.

    If a Weights&Biases run ID is provided, the logger uses Weights&Biases's built-in resume handling: the existing run
    is resumed when the ID already exists, otherwise a new run is created with that ID.

    Args:
        config: Training configuration.

    Returns:
        Configured Weights&Biases logger.
    """

    wandb_kwargs: Dict[str, Any] = {
        "project": config.project_name,
        "name": config.run_name,
        "log_model": config.wandb_log_model,
        "save_dir": os.path.join(config.log_dir, "wandb"),
    }

    if config.wandb_run_id is not None:
        wandb_kwargs["id"] = config.wandb_run_id
        wandb_kwargs["resume"] = "allow"

    if config.wandb_init_timeout is not None:
        wandb_kwargs["settings"] = wandb.Settings(init_timeout=config.wandb_init_timeout)

    return WandbLogger(**wandb_kwargs)


def train_model(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    config: TrainingConfig,
) -> None:
    """
    Trains a model.

    Args:
        config: Training configuration.
    """

    if config.seed is not None:
        seed_everything(config.seed)

    register_checkpoint_safe_globals()

    data_module = create_data_module(
        config.dataset,
        seed=config.seed,
    )
    extra_columns = []
    if config.tree_mixing is not None and config.model.save_intermediate_results_dir is not None:
        extra_columns = ["instance_is_swapped"]

    dataloader_kwargs = {
        "task": config.task,
        "cache_dir": config.cache_dir,
        "columns": config.model.backbone_model.input_columns,
        "instance_segmentation_target_column": data_module.instance_segmentation_target_column(),
        "invalid_instance_id": data_module.invalid_instance_id(),
        "unlabeled_instance_id": data_module.unlabeled_instance_id(),
        "seed": config.seed,
        "semantic_segmentation_target_column": data_module.semantic_segmentation_target_column(),
        "tree_mixing_config": config.tree_mixing,
        "get_instance_center": functools.partial(
            get_tree_center,
            class_to_id=dict((v, k) for k, v in data_module.class_map().items()),
            dataset=data_module.__class__.__name__.removesuffix("DataModule"),  # type: ignore[arg-type]
        ),
        "return_instance_offsets": getattr(config.model, "instance_offset_head", None) is not None,
        "return_instance_size_ratios": getattr(config.model, "oneformer_3d_head", None) is not None,
        **{field.name: getattr(config.dataloading, field.name) for field in fields(config.dataloading)},
    }

    heterogeneous_label_kwargs = get_heterogeneous_label_kwargs(
        data_module, config.allow_partial_labels, subset="train"
    )

    train_data_loader = PanopticSegmentationLoader(
        input_paths=data_module.file_paths(subset="train", downsampled=True),
        file_ids=data_module.file_ids(subset="train"),
        stage="train",
        id_to_class=data_module.class_map(),
        class_distribution=data_module.class_distribution(subset="train", processing="preprocessed_downsampled"),
        sampling_weight_per_labeling_type=getattr(config.dataset, "sampling_weight_per_labeling_type", None),
        extra_columns=extra_columns,
        **heterogeneous_label_kwargs,
        **dataloader_kwargs,
    )

    evaluation_data_loaders = []

    if config.model.compute_train_metrics:
        train_data_loader_eval = PanopticSegmentationLoader(
            input_paths=data_module.file_paths(subset="train", downsampled=False),
            file_ids=data_module.file_ids(subset="train"),
            stage="val",
            mask_column="is_in_downsampled",
            id_to_class=data_module.class_map(),
            **heterogeneous_label_kwargs,
            **dataloader_kwargs,
        )
        evaluation_data_loaders.append(train_data_loader_eval)

    val_data_loader = PanopticSegmentationLoader(
        input_paths=data_module.file_paths(subset="val", downsampled=False),
        file_ids=data_module.file_ids(subset="val"),
        stage="val",
        mask_column="is_in_downsampled",
        id_to_class=data_module.class_map(),
        **heterogeneous_label_kwargs,
        **dataloader_kwargs,
    )
    evaluation_data_loaders.append(val_data_loader)

    model_config_dict = {field.name: getattr(config.model, field.name) for field in fields(config.model)}
    model_config_dict.pop("backbone_model")
    model_config_dict.pop("tile_merger", None)
    heterogeneous_label_kwargs.pop("class_distribution_per_labeling_type", None)
    model_config_dict.update(heterogeneous_label_kwargs)
    model_config_dict["epochs"] = config.epochs
    model_config_dict["id_to_class"] = data_module.class_map()
    model_config_dict["invalid_instance_id"] = data_module.invalid_instance_id()
    model_config_dict["unlabeled_class_id"] = data_module.unlabeled_class_id()
    model_config_dict["unlabeled_instance_id"] = data_module.unlabeled_instance_id()
    model_config_dict["input_files"] = [
        *data_module.file_paths(subset="train", downsampled=False),
        *data_module.file_paths(subset="val", downsampled=False),
    ]

    class_distribution_per_labeling_type = train_data_loader.semantic_class_distribution()
    if class_distribution_per_labeling_type is not None:
        class_distribution = class_distribution_per_labeling_type.get("full")
    else:
        class_distribution = None

    model: BaseModel
    if isinstance(config.model, OneFormer3DModelConfig):
        model = Oneformer3D(
            backbone_model=config.model.backbone_model,
            tile_merger=config.model.tile_merger,
            class_distribution=class_distribution,  # type: ignore[arg-type]
            instance_segmentation_config=config.instance_segmentation,
            task=config.task,  # type: ignore[arg-type]
            seed=config.seed,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            **model_config_dict,
        )
    elif isinstance(config.model, PointGroupModelConfig):
        model = PointGroup(
            backbone_model=config.model.backbone_model,
            tile_merger=config.model.tile_merger,
            task=config.task,  # type: ignore[arg-type]
            class_distribution=class_distribution,
            instance_segmentation_config=config.instance_segmentation,
            seed=config.seed,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            **model_config_dict,
        )
    else:
        model_config_dict.pop("invalid_instance_id")
        model_config_dict.pop("unlabeled_instance_id")
        model = SemanticSegmentationModel(
            backbone_model=config.model.backbone_model,
            class_distribution=class_distribution,  # type: ignore[arg-type]
            task=config.task,  # type: ignore[arg-type]
            seed=config.seed,
            class_distribution_per_labeling_type=class_distribution_per_labeling_type,
            **model_config_dict,
        )

    torch.set_float32_matmul_precision("high")

    best_checkpoint_callback = ModelCheckpoint(
        dirpath=config.checkpoint_dir,
        auto_insert_metric_name=False,
        filename=config.run_name + "-{epoch}-{" + config.checkpoint_monitor + ":.2f}",
        monitor=config.checkpoint_monitor,
        mode=config.checkpoint_mode,
        save_last=False,
        save_top_k=1,
        save_on_train_epoch_end=False,
    )

    checkpoint_callbacks: List[Callback] = [best_checkpoint_callback]

    if config.save_checkpoint_every_n_epochs is not None:
        last_checkpoint_callback = ModelCheckpoint(
            dirpath=config.checkpoint_dir,
            auto_insert_metric_name=False,
            filename=config.run_name + "-{epoch}",
            save_last=True,
            save_top_k=-1 if config.keep_all_checkpoints is True else 1,
            monitor=None,
            every_n_epochs=config.save_checkpoint_every_n_epochs,
            save_on_train_epoch_end=True,
        )
        checkpoint_callbacks.append(last_checkpoint_callback)

    wandb_logger = _create_wandb_logger(config)

    trainer = Trainer(
        precision=config.precision,  # type: ignore[arg-type]
        fast_dev_run=config.fast_dev_run,
        max_epochs=config.epochs,
        num_sanity_val_steps=config.num_sanity_val_steps,
        accumulate_grad_batches=config.accumulate_grad_batches,
        gradient_clip_val=config.gradient_clip_val,
        gradient_clip_algorithm=config.gradient_clip_algorithm,
        deterministic=config.deterministic == "full",
        benchmark=config.deterministic == "none",
        inference_mode=True,
        default_root_dir=config.checkpoint_dir,
        callbacks=checkpoint_callbacks,
        logger=wandb_logger,
        log_every_n_steps=1,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        profiler=create_lightning_profiler(config.profiler),
    )

    trainer.fit(
        model=model,
        train_dataloaders=train_data_loader,
        val_dataloaders=evaluation_data_loaders,
        ckpt_path=config.ckpt_path,  # path to pretrained checkpoint
    )
