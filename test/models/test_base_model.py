"""Tests for pointtorch_dev.models.BaseModel."""

from pathlib import Path
import shutil
from typing import cast, List, Optional

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pandas as pd
from pointtorch import PointCloud
import pytest
import torch


from pointtorch_dev.config import (
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    ScoreNetConfig,
)
from pointtorch_dev.config.backbone_models import UNetConfig
from pointtorch_dev.models import PointGroup, SemanticSegmentationModel

from .mock_dataloader import DummyTreesDataloader, PassthroughDataloader
from .mock_models import MockBackboneModel, MockClassificationHead, MockInstanceEmbeddingHead, MockScoreNet
from .templates import template_test_perfect_model


class TestBaseModel:
    """Tests for pointtorch_dev.models.BaseModel."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/models/TestBaseModel")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_perfect_model(
        self,
        device: str,
        cache_dir: Path,
    ):
        voxel_size = 0.1
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=voxel_size)

        dataloader = DummyTreesDataloader(
            device,
            intensity=False,
            classification_as_feature=True,
            instance_target_as_feature=True,
            output_folder=cache_dir / "inputs",
            voxel_size=voxel_size,
        )

        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            name="coarse", classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )

        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        score_net_config = ScoreNetConfig()

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=1,
            task="panoptic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=[coarse_semantic_segmentation_head_config],
            instance_embedding_head=instance_embedding_head_config,
            score_net=score_net_config,
            class_distribution=dataloader.class_distribution(),
            id_to_class=dataloader.id_to_class(),
            input_files=dataloader.file_paths(),
            learning_rate=0.01,
        ).to(device)

        model.backbone_model = MockBackboneModel(5, 5, pass_through=True).to(device)
        model.semantic_seg_head = MockClassificationHead(
            model.semantic_seg_head, num_classes=len(dataloader.id_to_class()), classification_channel=3
        ).to(device)
        model.coarse_semantic_seg_heads["coarse"] = MockClassificationHead(
            model.coarse_semantic_seg_heads["coarse"],
            classification_channel=3,
            num_classes=len(dataloader.id_to_class()),
            classes_to_aggregate={0: [0], 1: [1, 2]},
        ).to(device)
        model.instance_embedding_head = MockInstanceEmbeddingHead(instance_label_channel=4, semantic_classes=[1, 2]).to(
            device
        )
        model.score_net = MockScoreNet(instance_label_channel=5)

        target_metric = "val/total/m_iou"

        metrics_to_check = [
            "total/m_iou",
            "total/m_recall",
            "total/m_precision",
            "total/coarse_m_iou",
            "total/coarse_m_recall",
            "total/coarse_m_precision",
            "total/instance_detection_f1_score",
            "total/instance_detection_recall",
            "total/instance_detection_precision",
            "total/instance_segmentation_m_iou",
            "total/instance_segmentation_m_recall",
            "total/instance_segmentation_m_precision",
            "total/iou_trunk",
            "total/precision_trunk",
            "total/recall_trunk",
            "total/coarse_iou_tree",
            "total/coarse_precision_tree",
            "total/coarse_recall_tree",
        ]

        template_test_perfect_model(model, cache_dir, dataloader, target_metric, metrics_to_check)

    @pytest.mark.parametrize("metrics_voxel_size", [None, 0.1])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_metrics_voxel_downsampling(  # pylint: disable=too-many-locals
        self, metrics_voxel_size: float, device: str, cache_dir: Path
    ):
        epochs = 1
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        instance_embedding_head_config = InstanceEmbeddingHeadConfig()

        seed_everything(42)

        point_cloud = PointCloud(
            [
                [0.10, 0.90, 0.20, True, 0],
                [0.85, 0.15, 0.80, True, 1],
                [0.25, 0.75, 0.10, True, 2],
                [0.51, 0.5, 0.5, True, 3],
                [0.57, 0.5, 0.5, True, 4],
                [0.11, 0.9, 0.2, False, 0],
                [0.51, 0.5, 0.5, False, 3],
            ],
            columns=["x", "y", "z", "is_in_downsampled", "voxel_index"],
        )
        point_cloud["is_in_downsampled"] = point_cloud["is_in_downsampled"].astype(bool)
        point_cloud["voxel_index"] = point_cloud["voxel_index"].astype(np.int64)
        point_cloud.id = "point_cloud_1"
        point_cloud_path = cache_dir / "point_cloud_1.ply"
        point_cloud.to(point_cloud_path)

        selected_mask = point_cloud["is_in_downsampled"].to_numpy(dtype=bool)
        not_selected_mask = ~selected_mask

        data = [
            {
                "dataset_id": [point_cloud.id],
                "points": torch.tensor(
                    point_cloud.xyz()[selected_mask],
                    dtype=torch.float,
                    device=device,
                ),
                "points_not_selected": torch.tensor(
                    point_cloud.xyz()[not_selected_mask], dtype=torch.float, device=device
                ),
                "tile_center": point_cloud.xyz().mean(axis=0),
                "semantic_segmentation_target": torch.tensor([0, 1, 2, 1, 1], dtype=torch.long, device=device),
                "semantic_segmentation_target_not_selected": torch.tensor([0, 1], dtype=torch.long, device=device),
                "instance_segmentation_target": torch.tensor([11, 11, 12, 12, 12], dtype=torch.long, device=device),
                "instance_segmentation_target_not_selected": torch.tensor([11, 12], dtype=torch.long, device=device),
                "indices": torch.arange(5, dtype=torch.long, device=device),
                "indices_not_selected": torch.arange(5, 7, dtype=torch.long, device=device),
                "downsampled_indices": torch.tensor(
                    point_cloud["voxel_index"].to_numpy()[selected_mask], dtype=torch.long, device=device
                ),
                "batch_indices": torch.zeros(5, dtype=torch.long, device=device),
                "batch_indices_not_selected": torch.zeros(2, dtype=torch.long, device=device),
                "point_cloud_sizes": torch.tensor([5], dtype=torch.long, device=device),
                "point_cloud_sizes_not_selected": torch.tensor([2], dtype=torch.long, device=device),
                "is_in_center": torch.ones(5, dtype=torch.bool, device=device),
                "is_in_center_not_selected": torch.ones(2, dtype=torch.bool, device=device),
                "is_in_overlap": torch.zeros(5, dtype=torch.bool, device=device),
                "is_in_overlap_not_selected": torch.zeros(2, dtype=torch.bool, device=device),
                "is_in_buffer": torch.zeros(5, dtype=torch.bool, device=device),
                "is_in_buffer_not_selected": torch.zeros(2, dtype=torch.bool, device=device),
                "is_last_tile_of_dataset": torch.tensor([True], device=device),
            }
        ]
        dataloader = PassthroughDataloader(data, {0: "terrain", 1: "trunk", 2: "crown"}, device)

        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            name="coarse", classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=1,
            task="panoptic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=[coarse_semantic_segmentation_head_config],
            input_files=[point_cloud_path],
            instance_embedding_head=instance_embedding_head_config,
            class_distribution=dataloader.class_distribution(),
            id_to_class=dataloader.id_to_class(),
            metrics_voxel_size=metrics_voxel_size,
        )

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        trainer = Trainer(
            precision="16-mixed" if device == "cuda" else None,
            fast_dev_run=0,
            max_epochs=epochs,
            num_sanity_val_steps=0,
            deterministic=True,
            benchmark=False,
            inference_mode=True,
            default_root_dir=checkpoint_dir,
            callbacks=[],
            log_every_n_steps=1,
            logger=CSVLogger(log_dir, name="test"),
        )

        model.postprocess_predictions = lambda batch, batch_idx, dataloader_idx=0: {  # pylint: disable=unused-argument
            **batch,
            "semantic_segmentation": torch.tensor([0, 1, 2, 0, 0], dtype=torch.long, device=device),
            "semantic_segmentation_coarse": torch.tensor([0, 1, 1, 0, 0], dtype=torch.long, device=device),
            "semantic_segmentation_coarse_target_not_selected": torch.tensor([0, 1], dtype=torch.long, device=device),
            "instance_segmentation": torch.tensor([11, 11, 12, 11, 11], dtype=torch.long, device=device),
        }

        trainer.test(
            model=model,
            dataloaders=dataloader,
        )

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        if metrics_voxel_size is None:
            expected_semantic_segmentation_ious = np.array([2 / 5, 1 / 4, 1])
            expected_coarse_semantic_segmentation_ious = np.array([2 / 5, 2 / 5])
            expected_instance_detection_recall = 0
            expected_instance_segmentation_m_ious = np.array([1 / 2, 3 / 7])
        else:
            expected_semantic_segmentation_ious = np.array([1 / 2, 1 / 2, 1])
            expected_coarse_semantic_segmentation_ious = np.array([1 / 2, 2 / 3])
            expected_instance_detection_recall = 0.5
            expected_instance_segmentation_m_ious = np.array([2 / 3, 1 / 2])

        expected_metrics = {
            "test/total/m_iou": expected_semantic_segmentation_ious.mean(),
            "test/total/iou_terrain": expected_semantic_segmentation_ious[0],
            "test/total/iou_trunk": expected_semantic_segmentation_ious[1],
            "test/total/iou_crown": expected_semantic_segmentation_ious[2],
            "test/total/coarse_m_iou": expected_coarse_semantic_segmentation_ious.mean(),
            "test/total/coarse_iou_terrain": expected_coarse_semantic_segmentation_ious[0],
            "test/total/coarse_iou_tree": expected_coarse_semantic_segmentation_ious[1],
            "test/total/instance_detection_recall": expected_instance_detection_recall,
            "test/total/instance_segmentation_m_iou": expected_instance_segmentation_m_ious.mean(),
        }

        for metric_name, expected_metric_value in expected_metrics.items():
            metric_value = metrics[metric_name].dropna().to_numpy()
            assert len(metric_value) == 1
            assert expected_metric_value == pytest.approx(metric_value[0])

    def test_weight_decay(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        learning_rate = 0.01
        weight_decay = 0.2
        model_weight = 2.0

        model = SemanticSegmentationModel(
            backbone_model=backbone_config,
            epochs=1,
            task="semantic_segmentation",
            semantic_segmentation_head=SemanticSegmentationHeadConfig(loss="cross_entropy"),
            class_distribution=np.ones(3, dtype=np.int64),
            id_to_class={0: "terrain", 1: "trunk", 2: "crown"},
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

        optimizer_config = model.configure_optimizers()
        optimizer = optimizer_config["optimizer"]

        assert isinstance(optimizer, torch.optim.AdamW)

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            cast(List[torch.nn.Linear], model.semantic_seg_head.layers)[0].weight[0, 0] = model_weight

        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)

        optimizer.step()

        expected_gradient = 0
        expected_weight = model_weight - learning_rate * (expected_gradient + model_weight * weight_decay)
        weight_after_update = cast(List[torch.nn.Linear], model.semantic_seg_head.layers)[0].weight[0, 0]
        assert weight_after_update.item() == pytest.approx(expected_weight)

    def test_prediction_upsampling_uses_voxels_and_knn_fallback(self, cache_dir: Path):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        point_cloud = PointCloud(
            [
                [0.0, 0.0, 0.0, True, 0],
                [1.0, 0.0, 0.0, True, 1],
                [4.0, 0.0, 0.0, True, 2],
                [0.1, 0.0, 0.0, False, 0],
                [1.1, 0.0, 0.0, False, 1],
                [4.1, 0.0, 0.0, False, 2],
            ],
            columns=["x", "y", "z", "is_in_downsampled", "voxel_index"],
        )
        point_cloud.identifier = "point_cloud_upsampling"
        point_cloud_path = cache_dir / "point_cloud_upsampling.ply"
        point_cloud.to(point_cloud_path)

        model = SemanticSegmentationModel(
            backbone_model=backbone_config,
            class_distribution=np.array([1, 1], dtype=np.int64),
            epochs=1,
            id_to_class={0: "terrain", 1: "tree"},
            task="semantic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            input_files=[point_cloud_path],
        )

        model._reset_state()  # pylint: disable=protected-access
        model._initialize_state("test", point_cloud.identifier, len(point_cloud))  # pylint: disable=protected-access

        model.state_array_semantic_segmentation["test"][point_cloud.identifier][0] = 7
        model.state_array_semantic_segmentation["test"][point_cloud.identifier][2] = 9
        model._has_prediction["test"][point_cloud.identifier][[0, 2]] = True  # pylint: disable=protected-access

        model._upsample_predictions_to_full_resolution(  # pylint: disable=protected-access
            "test", point_cloud.identifier
        )

        np.testing.assert_array_equal(
            model.state_array_semantic_segmentation["test"][point_cloud.identifier],
            np.array([7, 7, 9, 7, 7, 9], dtype=np.int64),
        )

    @pytest.mark.parametrize("num_sanity_val_steps, limit_val_batches", [(1, None), (0, 1)])
    def test_validation_with_limited_number_of_batches(
        self, num_sanity_val_steps: int, limit_val_batches: Optional[int], cache_dir: Path
    ):
        dataloader = DummyTreesDataloader("cpu", intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.2)

        model = SemanticSegmentationModel(
            backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.2),
            epochs=1,
            task="semantic_segmentation",
            semantic_segmentation_head=SemanticSegmentationHeadConfig(loss="cross_entropy"),
            class_distribution=dataloader.class_distribution(),
            id_to_class=dataloader.id_to_class(),
            input_files=dataloader.file_paths(),
        )
        model.backbone_model = MockBackboneModel(3, 32)

        log_dir = cache_dir / "logs"

        trainer = Trainer(
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=limit_val_batches,
            num_sanity_val_steps=num_sanity_val_steps,
            enable_checkpointing=False,
            enable_model_summary=False,
            enable_progress_bar=False,
            logger=CSVLogger(log_dir, name="test"),
            deterministic=True,
            benchmark=False,
            accelerator="cpu",
        )

        # the first batch only contains the first of two tiles of the second point cloud, so that its prediction is
        # incomplete when the sanity check or the limited validation switches from the training to the validation set
        trainer.fit(model=model, train_dataloaders=dataloader, val_dataloaders=[dataloader, dataloader])

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")
        for dataset_partition in ["train", "val"]:
            assert not metrics[f"{dataset_partition}/total/m_iou"].dropna().empty

    @pytest.mark.parametrize("learning_rate_scheduler", ["cosine_annealing", "polynomial"])
    @pytest.mark.parametrize("trained_epochs, total_epochs", [(0, 5), (2, 5), (5, 5)])
    def test_learning_rate_scheduler_step(self, learning_rate_scheduler: str, trained_epochs: int, total_epochs: int):
        learning_rate = 0.01
        min_lr = 0.001
        power = 0.7

        model = SemanticSegmentationModel(
            backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1),
            class_distribution=np.array([1, 1], dtype=np.int64),
            id_to_class={0: "terrain", 1: "tree"},
            task="semantic_segmentation",
            semantic_segmentation_head=SemanticSegmentationHeadConfig(loss="cross_entropy"),
            learning_rate=learning_rate,
            learning_rate_scheduler=learning_rate_scheduler,
            learning_rate_scheduler_min_lr=min_lr,
            learning_rate_scheduler_power=power,
            epochs=total_epochs,
        )

        model.backbone_model = MockBackboneModel(3, 3, pass_through=True)
        model.semantic_seg_head = MockClassificationHead(
            model.semantic_seg_head, num_classes=2, classification_channel=0
        )

        batch = {
            "dataset_id": ["point_cloud_1"],
            "points": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float),
            "points_not_selected": torch.empty((0, 3), dtype=torch.float),
            "semantic_segmentation_target": torch.tensor([0, 1], dtype=torch.long),
            "semantic_segmentation_target_not_selected": torch.empty((0,), dtype=torch.long),
            "batch_indices": torch.zeros(2, dtype=torch.long),
            "batch_indices_not_selected": torch.empty((0,), dtype=torch.long),
            "point_cloud_sizes": torch.tensor([2], dtype=torch.long),
            "point_cloud_sizes_not_selected": torch.tensor([0], dtype=torch.long),
            "is_in_center": torch.ones(2, dtype=torch.bool),
            "is_in_center_not_selected": torch.empty((0,), dtype=torch.bool),
            "is_in_overlap": torch.zeros(2, dtype=torch.bool),
            "is_in_overlap_not_selected": torch.empty((0,), dtype=torch.bool),
            "is_in_buffer": torch.zeros(2, dtype=torch.bool),
            "is_in_buffer_not_selected": torch.empty((0,), dtype=torch.bool),
        }
        dataloader = PassthroughDataloader([batch], {0: "terrain", 1: "tree"}, "cpu")

        trainer = Trainer(
            max_epochs=trained_epochs,
            limit_train_batches=1,
            enable_checkpointing=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            deterministic=True,
            benchmark=False,
        )

        trainer.fit(model=model, train_dataloaders=dataloader)

        actual_learning_rate = trainer.optimizers[0].param_groups[0]["lr"]

        if trained_epochs == 0:
            expected_learning_rate = learning_rate
        elif trained_epochs == total_epochs:
            expected_learning_rate = min_lr
        else:
            if learning_rate_scheduler == "cosine_annealing":
                expected_learning_rate = min_lr + 0.5 * (learning_rate - min_lr) * (
                    1 + np.cos(np.pi * trained_epochs / total_epochs)
                )
            else:
                expected_learning_rate = (
                    min_lr + (learning_rate - min_lr) * (1 - trained_epochs / total_epochs) ** power
                )

        assert actual_learning_rate == pytest.approx(expected_learning_rate)

    def test_missing_input_file_paths(self):
        with pytest.raises(ValueError):
            SemanticSegmentationModel(
                backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1),
                class_distribution=np.array([1, 1], dtype=np.int64),
                epochs=10,
                id_to_class={0: "terrain", 1: "tree"},
                task="semantic_segmentation",
                metrics_voxel_size=0.01,
                input_files=None,
            )
