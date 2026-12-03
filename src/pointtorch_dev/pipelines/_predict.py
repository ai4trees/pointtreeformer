"""Prediction pipeline."""

__all__ = ["predict"]

from lightning.pytorch import Trainer, seed_everything
import numpy as np
import torch

from pointtorch_dev.config import PredictConfig
from pointtorch_dev.models import PredictionWriter

from ._common import (
    create_data_module,
    create_lightning_profiler,
    create_prediction_data_loader,
    load_model_from_checkpoint,
)


def predict(config: PredictConfig):
    """
    Generates predictions using a trained model.

    Args:
        config: Prediction configuration.
    """

    profiler = create_lightning_profiler(config.profiler)

    if config.seed is not None:
        seed_everything(config.seed)

    with profiler.profile("data_module_preprocessing"):
        data_module = create_data_module(
            config.dataset,
            seed=config.seed,
        )

        # add dummy class distribution to avoid errors in model constructor when model used class weighting during
        # training
        class_distribution = np.ones(len(data_module.class_map()))

    with profiler.profile("model_loading"):
        model = load_model_from_checkpoint(
            config.ckpt_path,
            model_inference_config=config.model,
            upsample_on_tile_level=config.upsample_on_tile_level,
            input_files=data_module.file_paths(downsampled=False),
            instance_segmentation_config=config.instance_segmentation,
            invalid_instance_id=data_module.invalid_instance_id(),
            unlabeled_class_id=None,
            unlabeled_instance_id=None,
            class_distribution_per_labeling_type=None,
            class_to_id_per_labeling_type=None,
            class_aggregation_per_labeling_type=None,
            class_distribution=class_distribution,
            profiler=profiler,
        )
        model.eval()

        prediction_writer = PredictionWriter(output_dir=config.output_dir, output_format=config.output_format)

        torch.set_float32_matmul_precision("high")

    with profiler.profile("data_loader_preprocessing"):
        data_loader, _ = create_prediction_data_loader(
            config, model, data_module, "predict", cache_dir=config.cache_dir
        )

    trainer = Trainer(
        precision=config.precision,  # type: ignore[arg-type]
        num_sanity_val_steps=config.num_sanity_val_steps,
        deterministic=config.deterministic == "full",
        benchmark=config.deterministic == "none",
        inference_mode=True,
        callbacks=[prediction_writer],
        profiler=profiler,
    )

    trainer.predict(model=model, dataloaders=data_loader, return_predictions=False)
