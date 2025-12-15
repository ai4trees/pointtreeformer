"""Training pipeline."""

import functools
import os
from typing import Any, Dict, cast

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from pointtorch_dev.applications.tree_segmentation import get_tree_center
from pointtorch_dev.config import (
    BenchmarkingDataModuleConfig,
    Boreal3dDataModuleConfig,
    CoarseSemanticSegmentationHeadConfig,
    DataModuleConfig,
    EvoDataModuleConfig,
    ForestFormer3DQueryInitializerConfig,
    ForestSemanticDataModuleConfig,
    ForInstanceV1DataModuleConfig,
    HungarianMatcherConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    LautXDataModuleConfig,
    OneFormer3DLearnedQueryInitializerConfig,
    LocalDataModuleConfig,
    ModelConfig,
    NibioMlsDataModuleConfig,
    One2ManyMatcherConfig,
    OneFormer3DHeadConfig,
    PointTransformerV3Config,
    ScoreNetConfig,
    SemanticSegmentationHeadConfig,
    SparseMatcherConfig,
    TrainingConfig,
    TreeLearnDataModuleConfig,
    UNetConfig,
    OneFormer3DVoxelSamplingQueryInitializerConfig,
)
from pointtorch_dev.dataloading import PanopticSegmentationLoader
from pointtorch_dev.models import PanopticSegmentationModel

from ._common import create_data_module


def train_model(config: TrainingConfig) -> None:  # pylint: disable=too-many-locals, too-many-branches
    """
    Trains a model.

    Args:
        config: Training configuration.
    """

    if config.seed is not None:
        seed_everything(config.seed)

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

    if config.dataset.name in data_module_config_types:
        data_module_config = data_module_config_types[config.dataset.name](**config.dataset)
    else:
        data_module_config = DataModuleConfig(**config.dataset)

    data_module = create_data_module(
        data_module_config,
        instance_segmentation_config=config.instance_segmentation,
        seed=config.seed,
    )

    dataloader_kwargs = {
        "task": config.task,
        "cache_dir": config.cache_dir,
        "columns": config.model.backbone_model.input_columns,
        "instance_segmentation_target_column": data_module.instance_segmentation_target_column(),
        "invalid_instance_id": data_module.invalid_instance_id(),
        "seed": config.seed,
        "semantic_segmentation_target_column": data_module.semantic_segmentation_target_column(),
        "tree_mixing_config": config.tree_mixing,
        "get_instance_center": functools.partial(
            get_tree_center,
            class_to_id=dict((v, k) for k, v in data_module.class_map().items()),
            dataset=data_module.__class__.__name__.removesuffix("DataModule"),  # type: ignore[arg-type]
        ),
        **cast(Dict[str, Any], config.dataloading),
    }

    train_data_loader = PanopticSegmentationLoader(
        input_paths=data_module.file_paths(subset="train"),
        stage="train",
        id_to_class=data_module.class_map(),
        **dataloader_kwargs,
    )

    train_data_loader_eval = PanopticSegmentationLoader(
        input_paths=data_module.file_paths(subset="train", downsampled=False),
        stage="val",
        mask_column="is_in_downsampled",
        id_to_class=data_module.class_map(),
        **dataloader_kwargs,
    )

    val_data_loader = PanopticSegmentationLoader(
        input_paths=data_module.file_paths(subset="val", downsampled=False),
        stage="val",
        mask_column="is_in_downsampled",
        id_to_class=data_module.class_map(),
        **dataloader_kwargs,
    )

    # this is needed to handle the config objects passed by hydra because they are only duck-typed
    if isinstance(config.model, ModelConfig):
        model_config = config.model
    else:
        model_config = ModelConfig(**config.model)

    backbone_config_types = {
        "u_net": UNetConfig,
        "point_transformer_v3": PointTransformerV3Config,
    }

    query_initializer_config_types = {
        "learned_queries": OneFormer3DLearnedQueryInitializerConfig,
        "voxel_sampling": OneFormer3DVoxelSamplingQueryInitializerConfig,
        "forest_former_3d": ForestFormer3DQueryInitializerConfig,
    }

    matcher_config_types = {
        "hungarian": HungarianMatcherConfig,
        "sparse": SparseMatcherConfig,
        "one2many": One2ManyMatcherConfig,
    }

    for key, config_type in [
        (
            "backbone_model",
            backbone_config_types[model_config.backbone_model.architecture],
        ),
        ("semantic_segmentation_head", SemanticSegmentationHeadConfig),
        ("coarse_semantic_segmentation_head", CoarseSemanticSegmentationHeadConfig),
        ("instance_embedding_head", InstanceEmbeddingHeadConfig),
        ("instance_offset_head", InstanceOffsetHeadConfig),
        ("score_net", ScoreNetConfig),
        ("oneformer_3d_head", OneFormer3DHeadConfig),
    ]:
        if getattr(model_config, key, None) is not None:
            module_config = getattr(model_config, key)
            if not isinstance(module_config, config_type):
                module_config = config_type(**module_config)
            setattr(model_config, key, module_config)

    sampling_class_weight = (
        config.dataloading.sampling_class_weight
        if config.dataloading.sampling_mode in ["random_class_weighted", "regular_class_weighted"]
        else "unweighted"
    )

    if (
        model_config.oneformer_3d_head is not None
        and hasattr(model_config.oneformer_3d_head, "query_initializer_config")
        and model_config.oneformer_3d_head.query_initializer_config is not None
    ):

        query_config = model_config.oneformer_3d_head.query_initializer_config
        config_type = query_initializer_config_types[query_config.type]

        if not isinstance(query_config, config_type):
            model_config.oneformer_3d_head.query_initializer_config = config_type(**query_config)

    if (
        model_config.oneformer_3d_head is not None
        and hasattr(model_config.oneformer_3d_head, "matcher_config")
        and model_config.oneformer_3d_head.matcher_config is not None
    ):
        matcher_config = model_config.oneformer_3d_head.matcher_config
        if hasattr(matcher_config, "matcher_type") or "matcher_type" in matcher_config:
            matcher_type = (
                matcher_config.matcher_type
                if hasattr(matcher_config, "matcher_type")
                else matcher_config["matcher_type"]
            )
            config_type = matcher_config_types[matcher_type]

            if not isinstance(matcher_config, config_type):
                model_config.oneformer_3d_head.matcher_config = config_type(**matcher_config)

    model = PanopticSegmentationModel(
        epochs=config.epochs,
        task=config.task,  # type: ignore[arg-type]
        instance_segmentation_config=config.instance_segmentation,
        id_to_class=data_module.class_map(),
        class_distribution=train_data_loader.semantic_class_distribution(),
        sampling_class_weight=sampling_class_weight,  # type: ignore[arg-type]
        backbone_model=model_config.backbone_model,
        semantic_segmentation_head=model_config.semantic_segmentation_head,
        coarse_semantic_segmentation_head=model_config.coarse_semantic_segmentation_head,
        instance_embedding_head=model_config.instance_embedding_head,
        instance_offset_head=model_config.instance_offset_head,
        score_net=model_config.score_net,
        oneformer_3d_head=model_config.oneformer_3d_head,
        learning_rate=model_config.learning_rate,
        learning_rate_scheduler=model_config.learning_rate_scheduler,  # type: ignore[arg-type]
        learning_rate_scheduler_min_lr=model_config.learning_rate_scheduler_min_lr,
        learning_rate_scheduler_warmup=model_config.learning_rate_scheduler_warmup,
        save_input_dir=model_config.save_input_dir,
        metrics_device=model_config.metrics_device,
        seed=config.seed,
    )

    torch.set_float32_matmul_precision("medium")

    checkpoint_callback = ModelCheckpoint(
        dirpath=config.checkpoint_dir,
        auto_insert_metric_name=False,
        filename=config.run_name + "-{epoch}",
        monitor="val/total/m_iou",
        mode="max",
        save_last=True,
        save_on_train_epoch_end=False,
    )

    wandb_logger = WandbLogger(
        project=config.project_name,
        name=config.run_name,
        log_model=True,
        save_dir=os.path.join(config.log_dir, "wandb"),
    )

    trainer = Trainer(
        precision=config.precision,  # type: ignore[arg-type]
        fast_dev_run=config.fast_dev_run,
        max_epochs=config.epochs,
        num_sanity_val_steps=config.num_sanity_val_steps,
        accumulate_grad_batches=config.accumulate_grad_batches,
        deterministic=config.deterministic == "full",
        benchmark=config.deterministic == "none",
        inference_mode=True,
        default_root_dir=config.checkpoint_dir,
        callbacks=[checkpoint_callback],
        logger=wandb_logger,
        log_every_n_steps=1,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
    )

    trainer.fit(
        model=model,
        train_dataloaders=train_data_loader,
        val_dataloaders=[train_data_loader_eval, val_data_loader],
        ckpt_path=config.ckpt_path,  # path to pretrained checkpoint
    )
