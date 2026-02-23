"""Tests for pointtorch_dev.models.BaseModel."""

from pathlib import Path
import shutil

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

from .mock_dataloader import MockDataloader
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

        dataloader = MockDataloader(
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
