"""Templates implementing common patterns in model tests."""

__all__ = ["template_test_perfect_model", "template_test_reproducibility"]

import os
from pathlib import Path
from typing import Callable, List

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pandas as pd
from pointtorch import read
import torch

from pointtorch_dev.models import BaseModel

from .mock_dataloader import DummyTreesDataloader
from .mock_models import MockBackboneModel


def template_test_perfect_model(  # pylint: disable=too-many-locals,too-many-statements
    mocked_model: BaseModel,
    cache_dir: Path,
    dataloader: DummyTreesDataloader,
    target_metric: str,
    metrics_to_check: List[str],
) -> None:
    """
    Takes a mocked model that returns perferctly correct predictions and checks that the evaluation metrics of that
    model are close to 1. This provides a sanity check that the metric computation in the model works correctly.

    Args:
        mocked_model: Mocked model that is expected to output perfectly correct predictions.
        cache_dir: Path of the caching directory.
        dataloader: Dataloader to which to apply the model.
        target_metric: Target metric.
        metrics_to_check: Names of the metrics for which to check that they are close to 1.
    """

    log_dir = cache_dir / "logs"
    checkpoint_dir = cache_dir / "checkpoints"

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        auto_insert_metric_name=False,
        filename="test" + "{epoch}",
        monitor=target_metric,
        mode="max",
        save_last=True,
        save_on_train_epoch_end=False,
    )

    torch.set_float32_matmul_precision("medium")

    logger = CSVLogger(log_dir, name="test")

    trainer = Trainer(
        fast_dev_run=0,
        max_epochs=1,
        num_sanity_val_steps=0,
        deterministic=True,
        benchmark=False,
        inference_mode=True,
        default_root_dir=checkpoint_dir,
        callbacks=[checkpoint_callback],
        log_every_n_steps=1,
        logger=logger,
    )

    trainer.fit(
        model=mocked_model,
        train_dataloaders=dataloader,
        val_dataloaders=[dataloader, dataloader],
    )

    metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

    for metric in metrics_to_check:
        for dataset_partition in ["train", "val"]:
            metric_value = metrics[f"{dataset_partition}/{metric}"].dropna().to_numpy()

            assert len(metric_value) == 1
            assert metric_value[0] >= 0.98


def template_test_reproducibility(  # pylint: disable=too-many-locals
    model_constructor: Callable[[], BaseModel],
    cache_dir: Path,
    dataloader: DummyTreesDataloader,
    device: str,
    epochs: int,
    metrics_to_check: List[str],
) -> None:
    """
    Trains two identical models for a given number of epochs with a random seed set and checks that their metrics are
    identical.

    model_constructor: Model constructor to create the model to be tested.
    cache_dir: Path of the caching directory.
    dataloader: Dataloader to which to apply the model.
    device: Pytorch device on which to run the test.
    epochs: Number of training epochs.
    metrics_to_check: Names of the metrics for which to check that they are identical between both runs.
    """
    inputs_folder_1 = cache_dir / "inputs_1"
    inputs_folder_2 = cache_dir / "inputs_2"

    log_dir = cache_dir / "logs"
    version_0_log_dir = log_dir / "test_reproducibility/version_0"
    checkpoint_dir = cache_dir / "checkpoints"

    if version_0_log_dir.exists():
        version_0_log_dir.rmdir()

    seed_everything(42)

    # replace original backbone by simple linear layer since the original backbone may use packages that cannot be made
    # fully deterministic (e.g., spconv)
    model_1 = model_constructor(save_input_dir=inputs_folder_1)
    model_1.backbone_model = MockBackboneModel(3, 32, pass_through=False)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        auto_insert_metric_name=False,
        filename="test" + "{epoch}",
        monitor="val/total/m_iou",
        mode="max",
        save_last=True,
        save_on_train_epoch_end=False,
    )

    torch.set_float32_matmul_precision("medium")

    logger = CSVLogger(log_dir, name="test_reproducibility")

    trainer = Trainer(
        precision="16-mixed" if device == "cuda" else None,
        fast_dev_run=0,
        max_epochs=epochs,
        num_sanity_val_steps=0,
        deterministic=True,
        benchmark=False,
        inference_mode=True,
        default_root_dir=checkpoint_dir,
        callbacks=[checkpoint_callback],
        log_every_n_steps=1,
        logger=logger,
    )

    trainer.fit(
        model=model_1,
        train_dataloaders=dataloader,
        val_dataloaders=[dataloader, dataloader],
    )

    metrics_1 = pd.read_csv(version_0_log_dir / "metrics.csv")

    os.remove(version_0_log_dir / "metrics.csv")

    inputs_1 = []

    for dataset_partition in ["train", "validate"]:
        for file in sorted((inputs_folder_1 / dataset_partition).iterdir()):
            if file.suffix == ".laz":
                inputs_1.append(read(file))

    seed_everything(42)

    model_2 = model_constructor(save_input_dir=inputs_folder_2)
    model_2.backbone_model = MockBackboneModel(3, 32, pass_through=False)

    trainer = Trainer(
        precision="16-mixed" if device == "cuda" else None,
        fast_dev_run=0,
        max_epochs=epochs,
        num_sanity_val_steps=0,
        deterministic=True,
        benchmark=False,
        inference_mode=True,
        default_root_dir=checkpoint_dir,
        callbacks=[checkpoint_callback],
        log_every_n_steps=1,
        logger=logger,
    )

    trainer.fit(
        model=model_2,
        train_dataloaders=dataloader,
        val_dataloaders=[dataloader, dataloader],
    )

    metrics_2 = pd.read_csv(log_dir / "test_reproducibility/version_0/metrics.csv")

    inputs_2 = []

    for dataset_partition in ["train", "validate"]:
        for file in sorted((inputs_folder_2 / dataset_partition).iterdir()):
            if file.suffix == ".laz":
                inputs_2.append(read(file))

    assert len(inputs_1) == len(inputs_2)

    for input_1, input_2 in zip(inputs_1, inputs_2):
        np.testing.assert_array_equal(input_1.to_numpy(), input_2.to_numpy())

    for metric in metrics_to_check:
        for dataset_partition in ["train", "val"]:
            metric_value_1 = metrics_1[f"{dataset_partition}/{metric}"].dropna().to_numpy()
            metric_value_2 = metrics_2[f"{dataset_partition}/{metric}"].dropna().to_numpy()

            np.testing.assert_array_equal(metric_value_1, metric_value_2)
