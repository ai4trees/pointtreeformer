"""Tests for pointtorch_dev.models.PanopticSegmentationModel."""

import glob
import os
from pathlib import Path
import shutil

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pandas as pd
import pytest
import torch

from pointtorch_dev.config import (
    UNetConfig,
    OneFormer3DHeadConfig,
    OneFormer3DVoxelSamplingQueryInitializerConfig,
    OneFormer3DLearnedQueryInitializerConfig,
    ForestFormer3DQueryInitializerConfig,
    One2ManyMatcherConfig,
    SparseMatcherConfig,
    HungarianMatcherConfig,
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    InstanceSegmentationConfig,
    ScoreNetConfig,
)
from pointtorch_dev.models import PanopticSegmentationModel

from .mock_models import MockBackboneModel, MockClassificationHead, MockInstanceEmbeddingHead, MockScoreNet
from .mock_dataloader import MockDataloader


class TestPanopticSegmentationModel:
    """Tests for pointtorch_dev.models.PanopticSegmentationModel."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/models/TestPanopticSegmentationModel")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("task", ["panoptic_segmentation"])  # pylint: disable=too-many-locals
    @pytest.mark.parametrize("use_coarse_semantic_segmentation", [True])
    @pytest.mark.parametrize("use_instance_embedding_head", [True])
    @pytest.mark.parametrize("use_score_net", [True])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training(  # pylint: disable=too-many-locals
        self,
        task: str,
        use_coarse_semantic_segmentation: bool,
        use_instance_embedding_head: bool,
        use_score_net: bool,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        seed_everything(42)

        epochs = 40
        backbone_config = UNetConfig(
            input_columns=["x", "y", "z"],
            voxel_size=0.2,
        )
        semantic_segmentation_head_config = None
        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy", loss_weight=2.0)
        if task in ["semantic_segmentation", "panoptic_segmentation"] and use_coarse_semantic_segmentation:
            coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
                classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}, loss_weight=2.0
            )
        else:
            coarse_semantic_segmentation_head_config = None

        instance_embedding_head_config = None
        score_net_config = None
        instance_seg_config = None
        if task in ["instance_segmentation", "panoptic_segmentation"]:
            instance_embedding_head_config = (
                InstanceEmbeddingHeadConfig(ignore_classes=["terrain"]) if use_instance_embedding_head else None
            )
            score_net_config = ScoreNetConfig() if use_score_net else None
            instance_seg_config = InstanceSegmentationConfig(use_coarse_segmentation_for_instance_masking=True)

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        dataloader = MockDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.2)

        model = PanopticSegmentationModel(
            task=task,
            epochs=epochs,
            backbone_model=backbone_config,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            instance_segmentation_config=instance_seg_config,
            # oneformer_3d_head=oneformer_3d_head,
            score_net=score_net_config,
            id_to_class=dataloader.id_to_class(),
            class_distribution=dataloader.class_distribution(),
            learning_rate=0.1,
            learning_rate_scheduler_min_lr=0.001,
            learning_rate_scheduler="cosine_annealing",
        )

        target_metric = "val/total/m_iou"
        if task == "instance_segmentation":
            target_metric = "val/total/instance_segmentation_m_iou"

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
            model=model,
            train_dataloaders=dataloader,
            val_dataloaders=[dataloader, dataloader],
        )

        checkpoint_files = glob.glob("test*.ckpt", root_dir=checkpoint_dir)

        assert len(checkpoint_files) > 0

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            sem_seg_m_iou = metrics["train/total/m_iou"].dropna().to_numpy()

            print("Semantic segmentation IoU:", sem_seg_m_iou)

            assert len(sem_seg_m_iou) == epochs
            assert sem_seg_m_iou[-1] > 0.45

        if task in ["instance_segmentation", "panoptic_segmentation"]:
            instance_detection_f1_score = metrics["train/total/instance_detection_f1_score"].dropna().to_numpy()
            best_instance_detection_f1_score = instance_detection_f1_score.max()

            instance_seg_m_iou = metrics["train/total/instance_segmentation_m_iou"].dropna().to_numpy()
            best_instance_seg_m_iou = instance_seg_m_iou.max()

            assert len(instance_detection_f1_score) == epochs

            assert (best_instance_seg_m_iou - instance_seg_m_iou[0]) > 0.15
            assert best_instance_seg_m_iou > 0.85

            assert (best_instance_detection_f1_score - instance_detection_f1_score[0]) > 0.2
            assert best_instance_detection_f1_score > 0.9

    @pytest.mark.parametrize(
        "query_initializer_type, matcher_type", (("voxel_sampling", "sparse"), ("forest_former_3d", "one2many"))
    )
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_one_former_3d(  # pylint: disable=too-many-locals
        self,
        query_initializer_type: str,
        matcher_type: str,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        seed_everything(42)

        epochs = 40
        backbone_config = UNetConfig(
            input_columns=["x", "y", "z"],
            voxel_size=0.2,
        )

        instance_seg_config = InstanceSegmentationConfig()

        if query_initializer_type == "learned_queries":
            query_initializer = OneFormer3DLearnedQueryInitializerConfig(num_instance_queries=15)
        elif query_initializer_type == "voxel_sampling":
            query_initializer = OneFormer3DVoxelSamplingQueryInitializerConfig(method="stratified", voxel_stride=5)
        else:
            query_initializer = ForestFormer3DQueryInitializerConfig(
                num_instance_queries=15,
                semantic_masking_head=CoarseSemanticSegmentationHeadConfig(
                    classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
                ),
            )

        if matcher_type == "hungarian":
            matcher_config = HungarianMatcherConfig()
        elif matcher_type == "sparse":
            matcher_config = One2ManyMatcherConfig()
        else:
            matcher_config = SparseMatcherConfig()

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.1,
            query_initializer_config=query_initializer,
            matcher_config=matcher_config,
            max_instances=50,
            min_points_per_instance=50,
        )

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        dataloader = MockDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.2)

        model = PanopticSegmentationModel(
            task="panoptic_segmentation",
            epochs=epochs,
            backbone_model=backbone_config,
            instance_segmentation_config=instance_seg_config,
            oneformer_3d_head=oneformer_3d_head,
            id_to_class=dataloader.id_to_class(),
            class_distribution=dataloader.class_distribution(),
            learning_rate=0.01,
            learning_rate_scheduler_min_lr=0.001,
            learning_rate_scheduler="cosine_annealing",
        )

        target_metric = "val/total/m_iou"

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
            model=model,
            train_dataloaders=dataloader,
            val_dataloaders=[dataloader, dataloader],
        )

        checkpoint_files = glob.glob("test*.ckpt", root_dir=checkpoint_dir)

        assert len(checkpoint_files) > 0

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        sem_seg_m_iou = metrics["train/total/m_iou"].dropna().to_numpy()

        print("Semantic segmentation IoU:", sem_seg_m_iou)

        assert len(sem_seg_m_iou) == epochs
        assert sem_seg_m_iou[-1] > 0.45

        instance_detection_f1_score = metrics["train/total/instance_detection_f1_score"].dropna().to_numpy()
        best_instance_detection_f1_score = instance_detection_f1_score.max()

        instance_seg_m_iou = metrics["train/total/instance_segmentation_m_iou"].dropna().to_numpy()
        best_instance_seg_m_iou = instance_seg_m_iou.max()

        assert len(instance_detection_f1_score) == epochs

        assert (best_instance_seg_m_iou - instance_seg_m_iou[0]) > 0.05
        assert best_instance_seg_m_iou > 0.65

        assert (best_instance_detection_f1_score - instance_detection_f1_score[0]) > 0.1
        assert best_instance_detection_f1_score > 0.65

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_perfect_model(  # pylint: disable=too-many-locals,too-many-statements
        self,
        device: str,
        cache_dir: Path,
    ):
        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"
        voxel_size = 0.1

        dataloader = MockDataloader(
            device,
            intensity=False,
            classification_as_feature=True,
            instance_target_as_feature=True,
            output_folder=cache_dir / "inputs",
            voxel_size=voxel_size,
        )

        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=voxel_size)

        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )

        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        score_net_config = ScoreNetConfig()

        model = PanopticSegmentationModel(
            task="panoptic_segmentation",
            epochs=1,
            backbone_model=backbone_config,
            id_to_class=dataloader.id_to_class(),
            class_distribution=dataloader.class_distribution(),
            instance_embedding_head=instance_embedding_head_config,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            score_net=score_net_config,
            learning_rate=0.01,
        ).to(device)

        target_metric = "val/total/m_iou"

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

        model.backbone_model = MockBackboneModel().to(device)
        model.semantic_seg_head = MockClassificationHead(
            num_classes=len(dataloader.id_to_class()), classification_channel=3
        ).to(device)
        model.coarse_semantic_seg_head = MockClassificationHead(
            classification_channel=3,
            num_classes=len(dataloader.id_to_class()),
            classes_to_aggregate={0: [0], 1: [1], 2: [2]},
        ).to(device)
        model.instance_embedding_head = MockInstanceEmbeddingHead(instance_label_channel=4, semantic_classes=[1, 2]).to(
            device
        )
        model.score_net = MockScoreNet(instance_label_channel=5)

        trainer.fit(
            model=model,
            train_dataloaders=dataloader,
            val_dataloaders=[dataloader, dataloader],
        )

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        train_m_iou = metrics["train/total/m_iou"].dropna().to_numpy()
        train_m_recall = metrics["train/total/m_recall"].dropna().to_numpy()
        train_m_precision = metrics["train/total/m_precision"].dropna().to_numpy()

        coarse_train_m_iou = metrics["train/total/coarse_iou"].dropna().to_numpy()
        coarse_train_m_recall = metrics["train/total/coarse_recall"].dropna().to_numpy()
        coarse_train_m_precision = metrics["train/total/coarse_precision"].dropna().to_numpy()

        assert len(train_m_iou) == 1
        assert len(train_m_recall) == 1
        assert len(train_m_precision) == 1
        assert len(coarse_train_m_iou) == 1
        assert len(coarse_train_m_recall) == 1
        assert len(coarse_train_m_precision) == 1

        assert train_m_iou[0] >= 0.98
        assert train_m_recall[0] >= 0.98
        assert train_m_precision[0] >= 0.98
        assert coarse_train_m_iou[0] >= 0.98
        assert coarse_train_m_recall[0] >= 0.98
        assert coarse_train_m_precision[0] >= 0.98

        val_m_iou = metrics["val/total/m_iou"].dropna().to_numpy()
        val_m_recall = metrics["val/total/m_recall"].dropna().to_numpy()
        val_m_precision = metrics["val/total/m_precision"].dropna().to_numpy()

        coarse_val_m_iou = metrics["val/total/coarse_iou"].dropna().to_numpy()
        coarse_val_m_recall = metrics["val/total/coarse_recall"].dropna().to_numpy()
        coarse_val_m_precision = metrics["val/total/coarse_precision"].dropna().to_numpy()

        assert len(val_m_iou) == 1
        assert len(val_m_recall) == 1
        assert len(val_m_precision) == 1
        assert len(coarse_val_m_iou) == 1
        assert len(coarse_val_m_recall) == 1
        assert len(coarse_val_m_precision) == 1

        assert val_m_iou[0] >= 0.98
        assert val_m_recall[0] >= 0.98
        assert val_m_precision[0] >= 0.98
        assert coarse_val_m_iou[0] >= 0.98
        assert coarse_val_m_recall[0] >= 0.98
        assert coarse_val_m_precision[0] >= 0.98

        train_detection_f1_score = metrics["train/total/instance_detection_f1_score"].dropna().to_numpy()
        train_detection_recall = metrics["train/total/instance_detection_recall"].dropna().to_numpy()
        train_detection_precision = metrics["train/total/instance_detection_precision"].dropna().to_numpy()
        train_segmentation_m_iou = metrics["train/total/instance_segmentation_m_iou"].dropna().to_numpy()
        train_segmentation_recall = metrics["train/total/instance_segmentation_m_recall"].dropna().to_numpy()
        train_segmentation_precision = metrics["train/total/instance_segmentation_m_precision"].dropna().to_numpy()

        assert len(train_detection_f1_score) == 1
        assert len(train_detection_recall) == 1
        assert len(train_detection_precision) == 1
        assert len(train_segmentation_m_iou) == 1
        assert len(train_segmentation_recall) == 1
        assert len(train_segmentation_precision) == 1

        assert train_detection_f1_score[0] >= 0.98
        assert train_detection_recall[0] >= 0.98
        assert train_detection_precision[0] >= 0.98
        assert train_segmentation_m_iou[0] >= 0.98
        assert train_segmentation_recall[0] >= 0.98
        assert train_segmentation_precision[0] >= 0.98

        val_detection_f1_score = metrics["val/total/instance_detection_f1_score"].dropna().to_numpy()
        val_detection_recall = metrics["val/total/instance_detection_recall"].dropna().to_numpy()
        val_detection_precision = metrics["val/total/instance_detection_precision"].dropna().to_numpy()
        val_segmentation_m_iou = metrics["val/total/instance_segmentation_m_iou"].dropna().to_numpy()
        val_segmentation_recall = metrics["val/total/instance_segmentation_m_recall"].dropna().to_numpy()
        val_segmentation_precision = metrics["val/total/instance_segmentation_m_precision"].dropna().to_numpy()

        assert len(val_detection_f1_score) == 1
        assert len(val_detection_recall) == 1
        assert len(val_detection_precision) == 1
        assert len(val_segmentation_m_iou) == 1
        assert len(val_segmentation_recall) == 1
        assert len(val_segmentation_precision) == 1

        assert val_detection_f1_score[0] >= 0.98
        assert val_detection_recall[0] >= 0.98
        assert val_detection_precision[0] >= 0.98
        assert val_segmentation_m_iou[0] >= 0.98
        assert val_segmentation_recall[0] >= 0.98
        assert val_segmentation_precision[0] >= 0.98

    @pytest.mark.parametrize(  # pylint: disable=too-many-locals
        "task",
        ["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
    )
    @pytest.mark.parametrize("use_coarse_semantic_segmentation", [True, False])
    @pytest.mark.parametrize("use_instance_embedding_head", [True, False])
    @pytest.mark.parametrize("use_offset_head", [True, False])
    @pytest.mark.parametrize("use_score_net", [True, False])
    @pytest.mark.parametrize("use_coarse_segmentation_for_instance_masking", [True, False])
    @pytest.mark.parametrize("pass_center_mask", [True, False])
    @pytest.mark.parametrize("input_intensities", [True, False])
    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        task: str,
        use_coarse_semantic_segmentation: bool,
        use_instance_embedding_head: bool,
        use_offset_head: bool,
        use_score_net: bool,
        use_coarse_segmentation_for_instance_masking: bool,
        pass_center_mask: bool,
        input_intensities: bool,
        training: bool,
        device: str,
    ):

        if task == "instance_segmentation" and use_coarse_semantic_segmentation:
            return
        if task == "semantic_segmentation" and (use_instance_embedding_head or use_offset_head or use_score_net):
            return
        if (
            task in ["instance_segmentation", "panoptic_segmentation"]
            and not use_instance_embedding_head
            and not use_offset_head
        ):
            return
        if (
            task != "panoptic_segmentation"
            and use_coarse_segmentation_for_instance_masking
            or use_coarse_segmentation_for_instance_masking
            and not use_coarse_semantic_segmentation
        ):
            return

        input_columns = ["x", "y", "z"]
        if input_intensities:
            input_columns.append("intensity")

        backbone_config = UNetConfig(input_columns=input_columns, voxel_size=0.03)

        semantic_segmentation_head_config = None
        coarse_semantic_segmentation_head_config = None
        instance_embedding_head_config = None
        instance_offset_head_config = None
        score_net_config = None
        instance_segmentation_config = None

        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            semantic_segmentation_head_config = SemanticSegmentationHeadConfig()
            if use_coarse_semantic_segmentation:
                classes_to_aggregate = {
                    "terrain": ["terrain"],
                    "low vegetation": ["low vegetation"],
                    "tree": ["tree trunk", "tree crown"],
                }
                coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
                    classes_to_aggregate=classes_to_aggregate
                )
            id_to_class = {0: "terrain", 1: "low vegetation", 2: "tree trunk", 3: "tree crown"}
            class_distribution = np.array([1, 1, 1, 1], dtype=np.int64)
        if task in ["instance_segmentation", "panoptic_segmentation"]:
            if use_instance_embedding_head:
                instance_embedding_head_config = InstanceEmbeddingHeadConfig()
            if use_offset_head:
                instance_offset_head_config = InstanceOffsetHeadConfig()
            if use_score_net:
                score_net_config = ScoreNetConfig()
            if task == "instance_segmentation":
                id_to_class = None
                class_distribution = None
            else:
                instance_segmentation_config = InstanceSegmentationConfig(
                    use_coarse_segmentation_for_instance_masking=use_coarse_segmentation_for_instance_masking
                )

        model = PanopticSegmentationModel(
            task=task,
            epochs=1,
            backbone_model=backbone_config,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            instance_segmentation_config=instance_segmentation_config,
            score_net=score_net_config,
            id_to_class=id_to_class,  # pylint: disable=used-before-assignment
            class_distribution=class_distribution,  # pylint: disable=used-before-assignment
        ).to(device)
        model.training = training

        num_points = 100
        x = torch.randn((num_points, len(input_columns)), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0] * 60 + [1] * 40, dtype=torch.long, device=device)

        point_cloud_sizes = torch.tensor([60, 40], dtype=torch.long, device=device)

        if pass_center_mask:
            center_mask = torch.ones((num_points,), dtype=torch.bool, device=device)
            center_mask[:10] = False
            center_mask[95:] = False
        else:
            center_mask = None

        output = model(  # pylint: disable=not-callable
            x, batch_indices, point_cloud_sizes=point_cloud_sizes, center_mask=center_mask
        )

        if task in ["semantic_segmentation", "panoptic_segmentation"]:
            assert "semantic_segmentation" in output
            assert (num_points, len(id_to_class)) == output["semantic_segmentation"].shape

            if use_coarse_semantic_segmentation:
                assert "coarse_semantic_segmentation" in output
                assert (num_points, len(classes_to_aggregate)) == output["coarse_semantic_segmentation"].shape
        if task in ["instance_segmentation", "panoptic_segmentation"]:
            if use_instance_embedding_head:
                assert "instance_embeddings" in output
                assert (num_points, instance_embedding_head_config.embedding_dim) == output["instance_embeddings"].shape
            if use_offset_head:
                assert "instance_offsets" in output
                assert (num_points, instance_offset_head_config.offset_dim) == output["instance_offsets"].shape

            if use_score_net and not training:
                assert "instance_score_logits" in output
                assert len(output["instance_score_logits"]) < num_points

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_reproducibility(  # pylint: disable=too-many-locals
        self,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        epochs = 1
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.4)
        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )
        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        instance_offset_head_config = InstanceOffsetHeadConfig()
        score_net_config = ScoreNetConfig()

        log_dir = cache_dir / "logs"
        version_0_log_dir = log_dir / "test_reproducibility/version_0"
        checkpoint_dir = cache_dir / "checkpoints"

        if version_0_log_dir.exists():
            version_0_log_dir.rmdir()

        dataloader = MockDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.4)

        seed_everything(42)

        model_1 = PanopticSegmentationModel(
            task="panoptic_segmentation",
            epochs=epochs,
            backbone_model=backbone_config,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            score_net=score_net_config,
            id_to_class=dataloader.id_to_class(),
            class_distribution=dataloader.class_distribution(),
            learning_rate=0.01,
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

        metrics = pd.read_csv(version_0_log_dir / "metrics.csv")

        sem_seg_m_iou_1 = metrics["train/total/m_iou"].dropna().to_numpy()
        instance_detection_f1_score_1 = metrics["train/total/instance_detection_f1_score"].dropna().to_numpy()

        os.remove(version_0_log_dir / "metrics.csv")

        seed_everything(42)

        model_2 = PanopticSegmentationModel(
            task="panoptic_segmentation",
            epochs=epochs,
            backbone_model=backbone_config,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            score_net=score_net_config,
            id_to_class=dataloader.id_to_class(),
            class_distribution=dataloader.class_distribution(),
            learning_rate=0.01,
        )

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

        metrics = pd.read_csv(log_dir / "test_reproducibility/version_0/metrics.csv")

        sem_seg_m_iou_2 = metrics["train/total/m_iou"].dropna().to_numpy()
        instance_detection_f1_score_2 = metrics["train/total/instance_detection_f1_score"].dropna().to_numpy()

        np.testing.assert_array_equal(sem_seg_m_iou_1, sem_seg_m_iou_2)
        np.testing.assert_array_equal(instance_detection_f1_score_1, instance_detection_f1_score_2)

    @pytest.mark.parametrize("task", ["semantic_segmentation", "panoptic_segmentation"])
    def test_invalid_semantic_segmentation_config(self, task: str):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        with pytest.raises(ValueError):
            PanopticSegmentationModel(
                task=task,
                epochs=1,
                backbone_model=backbone_config,
                class_distribution=np.array([1, 2, 3], dtype=np.int64),
            )

    @pytest.mark.parametrize("task", ["instance_segmentation", "panoptic_segmentation"])
    def test_invalid_instance_segmentation_config(self, task: str):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        with pytest.raises(ValueError):
            PanopticSegmentationModel(
                task=task,
                epochs=1,
                backbone_model=backbone_config,
            )

    @pytest.mark.parametrize("task", ["panoptic_segmentation"])
    def test_invalid_config_coarse_masking(self, task: str):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        instance_segmentation_config = InstanceSegmentationConfig(use_coarse_segmentation_for_instance_masking=True)

        with pytest.raises(ValueError):
            PanopticSegmentationModel(
                task=task,
                epochs=1,
                backbone_model=backbone_config,
                instance_embedding_head=instance_embedding_head_config,
                instance_segmentation_config=instance_segmentation_config,
                class_distribution=np.array([1, 2, 3], dtype=np.int64),
            )
