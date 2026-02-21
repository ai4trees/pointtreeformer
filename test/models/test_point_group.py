"""Tests for pointtorch_dev.models.PointGroup."""

from functools import partial
import glob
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
    SemanticSegmentationHeadConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceOffsetHeadConfig,
    InstanceSegmentationConfig,
    ScoreNetConfig,
)
from pointtorch_dev.config.backbone_models import UNetConfig
from pointtorch_dev.models import PointGroup, PredictionWriter

from .mock_models import MockBackboneModel, MockClassificationHead, MockInstanceEmbeddingHead, MockScoreNet
from .mock_dataloader import MockDataloader
from .templates import template_test_perfect_model, template_test_reproducibility


class TestPointGroup:
    """Tests for pointtorch_dev.models.PointGroup."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/models/TestPointGroup")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("task", ["panoptic_segmentation"])  # pylint: disable=too-many-locals
    @pytest.mark.parametrize("use_coarse_semantic_segmentation", [True])
    @pytest.mark.parametrize("use_instance_embedding_head", [True])
    @pytest.mark.parametrize("include_buffer_in_loss", [True])
    @pytest.mark.parametrize("use_score_net", [True])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_and_prediction(  # pylint: disable=too-many-locals, too-many-statements
        self,
        task: str,
        use_coarse_semantic_segmentation: bool,
        use_instance_embedding_head: bool,
        include_buffer_in_loss: bool,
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
        if task == "panoptic_segmentation":
            semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy", loss_weight=2.0)
        if task == "panoptic_segmentation" and use_coarse_semantic_segmentation:
            coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
                classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}, loss_weight=2.0
            )
        else:
            coarse_semantic_segmentation_head_config = None

        instance_embedding_head_config = (
            InstanceEmbeddingHeadConfig(ignore_classes=["terrain"]) if use_instance_embedding_head else None
        )
        score_net_config = ScoreNetConfig() if use_score_net else None
        instance_seg_config = InstanceSegmentationConfig(use_coarse_segmentation_for_instance_masking=True)

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        dataloader = MockDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.2)

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=epochs,
            task=task,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            score_net=score_net_config,
            class_distribution=dataloader.class_distribution(),
            id_to_class=dataloader.id_to_class(),
            include_buffer_in_loss=include_buffer_in_loss,
            instance_segmentation_config=instance_seg_config,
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

        if task == "panoptic_segmentation":
            sem_seg_m_iou = metrics["train/total/m_iou"].dropna().to_numpy()

            print("Semantic segmentation IoU:", sem_seg_m_iou)

            assert len(sem_seg_m_iou) == epochs
            assert sem_seg_m_iou[-1] > 0.45

        if task == "instance_segmentation":
            instance_detection_f1_score = metrics["train/total/instance_detection_f1_score"].dropna().to_numpy()
            best_instance_detection_f1_score = instance_detection_f1_score.max()

            instance_seg_m_iou = metrics["train/total/instance_segmentation_m_iou"].dropna().to_numpy()
            best_instance_seg_m_iou = instance_seg_m_iou.max()

            assert len(instance_detection_f1_score) == epochs

            assert (best_instance_seg_m_iou - instance_seg_m_iou[0]) > 0.15
            assert best_instance_seg_m_iou > 0.85

            assert (best_instance_detection_f1_score - instance_detection_f1_score[0]) > 0.2
            assert best_instance_detection_f1_score > 0.9

        prediction_dir = cache_dir / "predictions"

        prediction_writer = PredictionWriter(
            input_files=dataloader.file_paths(), output_dir=prediction_dir, output_format="laz"
        )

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
        ]

        template_test_perfect_model(model, cache_dir, dataloader, target_metric, metrics_to_check)

    @pytest.mark.parametrize(  # pylint: disable=too-many-locals
        "task",
        ["instance_segmentation", "panoptic_segmentation"],
    )
    @pytest.mark.parametrize("use_coarse_semantic_segmentation", [True, False])
    @pytest.mark.parametrize("use_instance_embedding_head", [True, False])
    @pytest.mark.parametrize("use_offset_head", [True, False])
    @pytest.mark.parametrize("use_score_net", [True, False])
    @pytest.mark.parametrize("use_coarse_segmentation_for_instance_masking", [True, False])
    @pytest.mark.parametrize("pass_targets", [True, False])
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
        pass_targets: bool,
        input_intensities: bool,
        training: bool,
        device: str,
    ):

        if task == "instance_segmentation" and use_coarse_semantic_segmentation:
            return
        if not use_instance_embedding_head and not use_offset_head:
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

        if task == "panoptic_segmentation":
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

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=1,
            task=task,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            score_net=score_net_config,
            class_distribution=class_distribution,  # pylint: disable=possibly-used-before-assignment
            id_to_class=id_to_class,  # pylint: disable=possibly-used-before-assignment
            instance_segmentation_config=instance_segmentation_config,
        ).to(device)
        model.training = training

        num_points = 100
        points = torch.randn((num_points, len(input_columns)), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0] * 60 + [1] * 40, dtype=torch.long, device=device)

        point_cloud_sizes = torch.tensor([60, 40], dtype=torch.long, device=device)

        center_mask = torch.ones((num_points,), dtype=torch.bool, device=device)
        center_mask[:10] = False
        center_mask[95:] = False

        batch = {}

        if pass_targets:
            if task == "panoptic_segmentation":
                batch["semantic_segmentation_target"] = torch.randint(
                    0, len(class_distribution), (num_points,), device=device
                )
            batch["instance_segmentation_target"] = torch.randint(0, 10, (num_points,), device=device)

        output = model(  # pylint: disable=not-callable
            points, batch_indices, point_cloud_sizes=point_cloud_sizes, batch={}, center_mask=center_mask
        )

        if task == "panoptic_segmentation":
            assert "semantic_segmentation" in output
            assert (num_points, len(id_to_class)) == output["semantic_segmentation"].shape

            if use_coarse_semantic_segmentation:
                assert "coarse_semantic_segmentation" in output
                assert (num_points, len(classes_to_aggregate)) == output["coarse_semantic_segmentation"].shape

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
    def test_reproducibility(
        self,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        epochs = 4
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.4)
        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy")
        coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
            classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
        )
        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        instance_offset_head_config = InstanceOffsetHeadConfig()
        score_net_config = ScoreNetConfig()

        dataloader = MockDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.4)

        model_constructor = partial(
            PointGroup,
            backbone_model=backbone_config,
            epochs=epochs,
            task="panoptic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_head=coarse_semantic_segmentation_head_config,
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            score_net=score_net_config,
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
            metrics_to_check=["total/m_iou", "total/instance_detection_f1_score", "total/instance_segmentation_m_iou"],
        )

    def test_invalid_semantic_segmentation_config(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task="panoptic_segmentation",
                class_distribution=np.array([1, 2, 3], dtype=np.int64),
                id_to_class=None,
            )

        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task="panoptic_segmentation",
                class_distribution=None,
                id_to_class={0: "class_a", 1: "class_b"},
            )

    @pytest.mark.parametrize("task", ["instance_segmentation", "panoptic_segmentation"])
    def test_no_instance_heads(self, task: str):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task=task,
            )

    def test_invalid_config_coarse_masking(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        instance_segmentation_config = InstanceSegmentationConfig(use_coarse_segmentation_for_instance_masking=True)

        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task="panoptic_segmentation",
                instance_embedding_head=instance_embedding_head_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                id_to_class={0: "class_a", 1: "class_b"},
                instance_segmentation_config=instance_segmentation_config,
            )

    def test_invalid_task(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        instance_segmentation_config = InstanceSegmentationConfig()

        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task="semantic_segmentation",
                instance_embedding_head=instance_embedding_head_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                id_to_class={0: "class_a", 1: "class_b"},
                instance_segmentation_config=instance_segmentation_config,
            )
