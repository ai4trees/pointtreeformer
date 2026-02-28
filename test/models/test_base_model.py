"""Tests for pointtorch_dev.models.BaseModel."""

from pathlib import Path
import shutil

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pandas as pd
import pytest
import torch


from pointtorch_dev.config import (
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    ScoreNetConfig,
)
from pointtorch_dev.config.backbone_models import UNetConfig
from pointtorch_dev.models import PointGroup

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
            classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )

        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        score_net_config = ScoreNetConfig()

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=1,
            task="panoptic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            score_net=score_net_config,
            class_distribution=dataloader.class_distribution(),
            id_to_class=dataloader.id_to_class(),
            learning_rate=0.01,
        ).to(device)

        model.backbone_model = MockBackboneModel(5, 5, pass_through=True).to(device)
        model.semantic_seg_head = MockClassificationHead(
            num_classes=len(dataloader.id_to_class()), classification_channel=3
        ).to(device)
        model.coarse_semantic_seg_head = MockClassificationHead(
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
        score_net_config = ScoreNetConfig()

        seed_everything(42)

        data = [
            {
                "dataset_id": ["point_cloud_1"],
                "points": torch.tensor(
                    [[0.10, 0.90, 0.20], [0.85, 0.15, 0.80], [0.25, 0.75, 0.10], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]],
                    dtype=torch.float,
                    device=device,
                ),
                "points_not_selected": torch.tensor(
                    [[0.11, 0.9, 0.2], [0.5, 0.5, 0.5]], dtype=torch.float, device=device
                ),
                "semantic_segmentation_target": torch.tensor([0, 1, 2, 1, 1], dtype=torch.long, device=device),
                "semantic_segmentation_target_not_selected": torch.tensor([0, 1], dtype=torch.long, device=device),
                "instance_segmentation_target": torch.tensor([11, 11, 12, 12, 12], dtype=torch.long, device=device),
                "instance_segmentation_target_not_selected": torch.tensor([11, 12], dtype=torch.long, device=device),
                "indices": torch.arange(5, dtype=torch.long, device=device),
                "indices_not_selected": torch.arange(5, 7, dtype=torch.long, device=device),
                "batch_indices": torch.zeros(5, dtype=torch.long, device=device),
                "batch_indices_not_selected": torch.zeros(2, dtype=torch.long, device=device),
                "point_cloud_sizes": torch.tensor([5], dtype=torch.long, device=device),
                "point_cloud_sizes_not_selected": torch.tensor([2], dtype=torch.long, device=device),
                "is_in_buffer": torch.zeros(5, dtype=torch.bool, device=device),
                "is_in_buffer_not_selected": torch.zeros(2, dtype=torch.bool, device=device),
            }
        ]
        dataloader = PassthroughDataloader(data, {0: "terrain", 1: "trunk", 2: "crown"}, device)

        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=1,
            task="panoptic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            score_net=score_net_config,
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

        model.postprocess_predictions = lambda batch: {
            **batch,
            "semantic_segmentation": torch.tensor([0, 1, 2, 0, 0], dtype=torch.long, device=device),
            "coarse_semantic_segmentation": torch.tensor([0, 1, 1, 0, 0], dtype=torch.long, device=device),
            "coarse_semantic_segmentation_target_not_selected": torch.tensor([0, 1], dtype=torch.long, device=device),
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
            expected_instance_segmentation_m_ious = np.array([2 / 3, 1 / 4])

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
