"""Testing pipeline."""

import os
from typing import List, Union

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger, WandbLogger
import numpy as np
import torch

from pointtorch_dev.config import EvaluationConfig
from pointtorch_dev.models import Oneformer3D, PredictionWriter

from ._common import (
    create_lightning_profiler,
    create_data_module,
    create_prediction_data_loader,
    get_heterogeneous_label_kwargs,
    load_model_from_checkpoint,
)


def test_model(config: EvaluationConfig) -> None:  # pylint: disable=too-many-locals
    """
    Tests a model.

    Args:
        config: Testing configuration.
    """

    if config.seed is not None:
        seed_everything(config.seed)

    data_module = create_data_module(
        config.dataset,
        seed=config.seed,
    )

    heterogeneous_label_kwargs = get_heterogeneous_label_kwargs(
        data_module, config.allow_partial_labels, subset=config.subset  # type: ignore[arg-type]
    )

    # add dummy class distribution to avoid errors in model constructor
    class_distribution = np.ones(len(data_module.class_map()))

    model_kwargs = {
        **heterogeneous_label_kwargs,
        "invalid_instance_id": data_module.invalid_instance_id(),
        "unlabeled_class_id": data_module.unlabeled_class_id(),
        "unlabeled_instance_id": data_module.unlabeled_instance_id(),
    }

    model = load_model_from_checkpoint(
        config.ckpt_path,
        model_inference_config=config.model,
        upsample_on_tile_level=config.upsample_on_tile_level,
        input_files=data_module.file_paths(downsampled=False),
        instance_segmentation_config=config.instance_segmentation,
        class_distribution=class_distribution,
        **model_kwargs,
    )
    model.eval()

    data_loader_kwargs = {"return_instance_size_ratios": isinstance(model, Oneformer3D)}
    data_loader_kwargs.update(heterogeneous_label_kwargs)
    data_loader, _ = create_prediction_data_loader(config, model, data_module, "test", **data_loader_kwargs)

    logger: Union[WandbLogger, CSVLogger]
    if config.logger_type == "wandb":
        logger = WandbLogger(
            project=config.project_name,
            name=config.run_name,
            log_model=True,
            save_dir=os.path.join(config.log_dir, "wandb"),
        )
    else:
        logger = CSVLogger(
            save_dir=config.log_dir,
            name=config.run_name,
        )

    torch.set_float32_matmul_precision("high")

    callbacks: List[Callback] = []
    if config.output_dir is not None:
        prediction_writer = PredictionWriter(output_dir=config.output_dir, output_format=config.output_format)
        callbacks.append(prediction_writer)

    trainer = Trainer(
        precision=config.precision,  # type: ignore[arg-type]
        num_sanity_val_steps=config.num_sanity_val_steps,
        deterministic=config.deterministic == "full",
        benchmark=config.deterministic == "none",
        inference_mode=True,
        logger=logger,
        callbacks=callbacks,
        profiler=create_lightning_profiler(config.profiler),
    )

    trainer.test(model=model, dataloaders=data_loader)
