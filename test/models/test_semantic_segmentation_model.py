"""Tests for pointtorch_dev.models.SemanticSegmentationModel."""

from functools import partial
import glob
from pathlib import Path
import shutil
from typing import List

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pandas as pd
import pytest
import torch

from pointtorch_dev.config import (
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
)
from pointtorch_dev.config.backbone_models import UNetConfig
from pointtorch_dev.models import SemanticSegmentationModel, PredictionWriter

from .mock_dataloader import DummyTreesDataloader, HeterogeneousLabelsDataloader
from .mock_models import MockBackboneModel
from .templates import template_test_reproducibility


class TestSemanticSegmentationModel:
    """Tests for pointtorch_dev.models.SemanticSegmentationModel."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/models/TestSemanticSegmentationModel")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("include_buffer_in_loss", [True, False])
    @pytest.mark.parametrize("use_coarse_semantic_segmentation", [True])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_and_prediction(  # pylint: disable=too-many-locals
        self,
        include_buffer_in_loss: bool,
        use_coarse_semantic_segmentation: bool,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        seed_everything(42)

        epochs = 30
        check_val_every_n_epoch = 5
        backbone_config = UNetConfig(
            input_columns=["x", "y", "z"],
            voxel_size=0.2,
        )
        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy", loss_weight=2.0)
        coarse_semantic_segmentation_heads: List[CoarseSemanticSegmentationHeadConfig] = []
        if use_coarse_semantic_segmentation:
            coarse_semantic_segmentation_heads = [
                CoarseSemanticSegmentationHeadConfig(
                    name="coarse",
                    classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]},
                    loss_weight=2.0,
                )
            ]

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        dataloader = DummyTreesDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.2)

        model = SemanticSegmentationModel(
            backbone_model=backbone_config,
            epochs=epochs,
            task="semantic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=coarse_semantic_segmentation_heads,
            class_distribution=dataloader.class_distribution(),
            input_files=dataloader.file_paths(),
            id_to_class=dataloader.id_to_class(),
            include_buffer_in_loss=include_buffer_in_loss,
            learning_rate=0.1,
            learning_rate_scheduler_min_lr=0.001,
            learning_rate_scheduler="cosine_annealing",
            compute_train_metrics=False,
        )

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

        logger = CSVLogger(log_dir, name="test")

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
            check_val_every_n_epoch=check_val_every_n_epoch,
        )

        trainer.fit(
            model=model,
            train_dataloaders=dataloader,
            val_dataloaders=[dataloader, dataloader],
        )

        checkpoint_files = glob.glob("test*.ckpt", root_dir=checkpoint_dir)

        assert len(checkpoint_files) > 0

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        sem_seg_m_iou = metrics["val/total/m_iou"].dropna().to_numpy()

        print("Semantic segmentation IoU:", sem_seg_m_iou)

        assert len(sem_seg_m_iou) == epochs / check_val_every_n_epoch
        assert sem_seg_m_iou[-1] > 0.45

        prediction_dir = cache_dir / "predictions"

        prediction_writer = PredictionWriter(output_dir=prediction_dir, output_format="laz")

        torch.set_float32_matmul_precision("medium")

        trainer = Trainer(
            precision="16-mixed" if device == "cuda" else None,
            num_sanity_val_steps=0,
            deterministic=True,
            benchmark=False,
            inference_mode=True,
            callbacks=[prediction_writer],
        )

        trainer.predict(model=model, dataloaders=dataloader, return_predictions=False)

    @pytest.mark.parametrize("use_coarse_semantic_segmentation", [True, False])  # pylint: disable=too-many-locals
    @pytest.mark.parametrize("pass_targets, input_intensities", [(True, True), (False, False)])
    @pytest.mark.parametrize("training", [True])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        use_coarse_semantic_segmentation: bool,
        pass_targets: bool,
        input_intensities: bool,
        training: bool,
        device: str,
    ):
        input_columns = ["x", "y", "z"]
        if input_intensities:
            input_columns.append("intensity")

        backbone_config = UNetConfig(input_columns=input_columns, voxel_size=0.03)

        semantic_segmentation_head_config = None
        coarse_semantic_segmentation_heads: List[CoarseSemanticSegmentationHeadConfig] = []

        if use_coarse_semantic_segmentation:
            classes_to_aggregate = {
                "terrain": ["terrain"],
                "low vegetation": ["low vegetation"],
                "tree": ["tree trunk", "tree crown"],
            }
            coarse_semantic_segmentation_heads = [
                CoarseSemanticSegmentationHeadConfig(name="coarse", classes_to_aggregate=classes_to_aggregate)
            ]
        id_to_class = {0: "terrain", 1: "low vegetation", 2: "tree trunk", 3: "tree crown"}
        class_distribution = np.array([1, 1, 1, 1], dtype=np.int64)

        model = SemanticSegmentationModel(
            backbone_model=backbone_config,
            epochs=1,
            task="semantic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=coarse_semantic_segmentation_heads,
            class_distribution=class_distribution,  # pylint: disable=used-before-assignment
            id_to_class=id_to_class,  # pylint: disable=used-before-assignment
        ).to(device)
        model.training = training

        num_points = 50
        x = torch.randn((num_points, len(input_columns)), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0] * 30 + [1] * 20, dtype=torch.long, device=device)

        point_cloud_sizes = torch.tensor([30, 20], dtype=torch.long, device=device)

        batch = {}

        if pass_targets:
            batch["semantic_segmentation_target"] = torch.randint(
                0, len(class_distribution), (num_points,), device=device
            )

        buffer_mask = torch.zeros((num_points,), dtype=torch.bool, device=device)
        buffer_mask[:10] = True
        buffer_mask[95:] = True

        output = model(  # pylint: disable=not-callable
            x, batch_indices, point_cloud_sizes=point_cloud_sizes, batch=batch, buffer_mask=buffer_mask
        )

        assert "semantic_segmentation" in output
        assert (num_points, len(id_to_class)) == output["semantic_segmentation"].shape

        if use_coarse_semantic_segmentation:
            assert "semantic_segmentation_coarse" in output
            assert (num_points, len(classes_to_aggregate)) == output["semantic_segmentation_coarse"].shape
            if pass_targets:
                assert "semantic_segmentation_coarse_target" in output
                assert (num_points,) == output["semantic_segmentation_coarse_target"].shape

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_epoch_with_heterogenous_semantic_labels(self, device: str, cache_dir: Path):
        train_dataloader = HeterogeneousLabelsDataloader(device)
        val_dataloader = HeterogeneousLabelsDataloader(device)

        input_files = []
        for point_cloud in val_dataloader.point_clouds():
            file_path = cache_dir / f"{point_cloud.identifier}.h5"
            point_cloud.to(file_path)
            input_files.append(file_path)

        model = SemanticSegmentationModel(
            backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.01),
            epochs=1,
            task="semantic_segmentation",
            semantic_segmentation_head=SemanticSegmentationHeadConfig(loss_class_weight="unweighted"),
            class_distribution=train_dataloader.class_distribution(),
            id_to_class=train_dataloader.id_to_class(),
            labeling_types=train_dataloader.labeling_types(),
            class_distribution_per_labeling_type=train_dataloader.class_distribution_per_labeling_type(),
            class_aggregation_per_labeling_type=train_dataloader.class_aggregation_per_labeling_type(),
            class_to_id_per_labeling_type=train_dataloader.class_to_id_per_labeling_type(),
            compute_train_metrics=False,
            input_files=input_files,
        ).to(device)
        model.backbone_model = MockBackboneModel(input_channels=3, output_channels=32).to(device)

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        trainer = Trainer(
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            enable_checkpointing=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            deterministic=True,
            benchmark=False,
            inference_mode=False,
            default_root_dir=checkpoint_dir,
            logger=CSVLogger(log_dir, name="test"),
            enable_progress_bar=False,
        )

        trainer.fit(model=model, train_dataloaders=train_dataloader, val_dataloaders=[val_dataloader])

        np.testing.assert_array_equal(
            model.state_array_semantic_segmentation_target["val"]["binary_dataset"],
            val_dataloader.expected_remapped_binary_target(),
        )

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        assert "val/total/m_iou" in metrics
        assert not metrics["val/total/m_iou"].dropna().empty

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_reproducibility(  # pylint: disable=too-many-locals
        self,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        epochs = 3
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.4)
        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            name="coarse", classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )

        dataloader = DummyTreesDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.4)

        model_constructor = partial(
            SemanticSegmentationModel,
            backbone_model=backbone_config,
            epochs=epochs,
            task="semantic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=[coarse_semantic_segmentation_head_config],
            input_files=dataloader.file_paths(),
            id_to_class=dataloader.id_to_class(),
            class_distribution=dataloader.class_distribution(),
            learning_rate=0.01,
        )

        template_test_reproducibility(
            model_constructor,
            cache_dir,
            dataloader,
            device,
            epochs,
            metrics_to_check=["total/m_iou", "total/m_precision", "total/m_recall"],
        )

    def test_invalid_task(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        with pytest.raises(ValueError):
            SemanticSegmentationModel(
                backbone_model=backbone_config,
                class_distribution=np.array([1, 2, 3], dtype=np.int64),
                epochs=1,
                id_to_class={0: "class_a", 1: "class_b", 2: "class_c"},
                task="panoptic_segmentation",
            )
