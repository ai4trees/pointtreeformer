"""Tests for pointtorch_dev.models.PointGroup."""

from functools import partial
import glob
from pathlib import Path
import shutil
from typing import Literal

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
from pointtorch_dev.config.tile_mergers import (
    OverlapBasedTileMergerConfig,
    ScoreBasedTileMergerConfig,
    TileMergerConfig,
)
from pointtorch_dev.models import PointGroup, PredictionWriter

from .mock_dataloader import DummyTreesDataloader, HeterogeneousLabelsDataloader
from .mock_models import MockBackboneModel
from .templates import template_test_reproducibility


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
    @pytest.mark.parametrize("use_score_net", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_and_prediction(  # pylint: disable=too-many-locals, too-many-statements
        self,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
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

        epochs = 30
        check_val_every_n_epoch = 5
        backbone_config = UNetConfig(
            input_columns=["x", "y", "z"],
            voxel_size=0.2,
        )
        semantic_segmentation_head_config = None
        if task == "panoptic_segmentation":
            semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy", loss_weight=2.0)
        if task == "panoptic_segmentation" and use_coarse_semantic_segmentation:
            coarse_semantic_segmentation_head_config = CoarseSemanticSegmentationHeadConfig(
                name="coarse",
                classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]},
                loss_weight=2.0,
            )
        else:
            coarse_semantic_segmentation_head_config = None

        instance_embedding_head_config = (
            InstanceEmbeddingHeadConfig(ignore_classes=["terrain"]) if use_instance_embedding_head else None
        )
        score_net_config = ScoreNetConfig() if use_score_net else None
        instance_seg_config = InstanceSegmentationConfig()

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        dataloader = DummyTreesDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.2)

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=epochs,
            task=task,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=(
                [coarse_semantic_segmentation_head_config]
                if coarse_semantic_segmentation_head_config is not None
                else None
            ),
            instance_embedding_head=instance_embedding_head_config,
            score_net=score_net_config,
            class_distribution=dataloader.class_distribution(),
            coarse_instance_masking_head="coarse",
            input_files=dataloader.file_paths(),
            id_to_class=dataloader.id_to_class(),
            include_buffer_in_loss=include_buffer_in_loss,
            instance_segmentation_config=instance_seg_config,
            learning_rate=0.1,
            learning_rate_scheduler_min_lr=0.001,
            learning_rate_scheduler="cosine_annealing",
            compute_train_metrics=False,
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
            check_val_every_n_epoch=check_val_every_n_epoch,
        )

        trainer.fit(
            model=model,
            train_dataloaders=dataloader,
            val_dataloaders=[dataloader],
        )

        checkpoint_files = glob.glob("test*.ckpt", root_dir=checkpoint_dir)

        assert len(checkpoint_files) > 0

        metrics = pd.read_csv(log_dir / "test/version_0/metrics.csv")

        if task == "panoptic_segmentation":
            sem_seg_m_iou = metrics["val/total/m_iou"].dropna().to_numpy()

            print("Semantic segmentation IoU:", sem_seg_m_iou)

            assert len(sem_seg_m_iou) == epochs / check_val_every_n_epoch
            assert sem_seg_m_iou[-1] > 0.45

        if task == "instance_segmentation":
            instance_detection_f1_score = metrics["val/total/instance_detection_f1_score"].dropna().to_numpy()
            best_instance_detection_f1_score = instance_detection_f1_score.max()

            instance_seg_m_iou = metrics["val/total/instance_segmentation_m_iou"].dropna().to_numpy()
            best_instance_seg_m_iou = instance_seg_m_iou.max()

            assert len(instance_detection_f1_score) == epochs / check_val_every_n_epoch

            assert (best_instance_seg_m_iou - instance_seg_m_iou[0]) > 0.15
            assert best_instance_seg_m_iou > 0.85

            assert (best_instance_detection_f1_score - instance_detection_f1_score[0]) > 0.2
            assert best_instance_detection_f1_score > 0.9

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

    @pytest.mark.parametrize(  # pylint: disable=too-many-locals
        "task",
        ["instance_segmentation", "panoptic_segmentation"],
    )
    @pytest.mark.parametrize(
        "use_coarse_semantic_segmentation, use_coarse_segmentation_for_instance_masking", [(True, True), (False, False)]
    )
    @pytest.mark.parametrize(
        "use_instance_embedding_head, use_offset_head", [(True, True), (True, False), (False, True)]
    )
    @pytest.mark.parametrize("use_score_net", [True])
    @pytest.mark.parametrize("pass_targets, input_intensities", [(True, True), (False, False)])
    @pytest.mark.parametrize("training", [True, False])
    @pytest.mark.parametrize("tile_merger", ["overlap_based", "score_based"])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        task: Literal["semantic_segmentation", "instance_segmentation", "panoptic_segmentation"],
        use_coarse_semantic_segmentation: bool,
        use_coarse_segmentation_for_instance_masking: bool,
        use_instance_embedding_head: bool,
        use_offset_head: bool,
        use_score_net: bool,
        pass_targets: bool,
        input_intensities: bool,
        training: bool,
        tile_merger: str,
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

        if tile_merger == "score_based":
            merger_config = ScoreBasedTileMergerConfig()
        else:
            merger_config = OverlapBasedTileMergerConfig()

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
                    name="coarse", classes_to_aggregate=classes_to_aggregate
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
            instance_segmentation_config = InstanceSegmentationConfig()

        model = PointGroup(
            backbone_model=backbone_config,
            epochs=1,
            task=task,
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=(
                [coarse_semantic_segmentation_head_config]
                if coarse_semantic_segmentation_head_config is not None
                else None
            ),
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            score_net=score_net_config,
            class_distribution=class_distribution,  # pylint: disable=possibly-used-before-assignment
            coarse_instance_masking_head="coarse" if use_coarse_segmentation_for_instance_masking else None,
            id_to_class=id_to_class,  # pylint: disable=possibly-used-before-assignment
            instance_segmentation_config=instance_segmentation_config,
            tile_merger=merger_config,
        ).to(device)
        model.training = training

        num_points = 50
        points = torch.randn((num_points, len(input_columns)), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0] * 30 + [1] * 20, dtype=torch.long, device=device)

        point_cloud_sizes = torch.tensor([30, 20], dtype=torch.long, device=device)

        buffer_mask = torch.zeros((num_points,), dtype=torch.bool, device=device)
        buffer_mask[:10] = True
        buffer_mask[95:] = True

        batch = {}

        if pass_targets:
            if task == "panoptic_segmentation":
                batch["semantic_segmentation_target"] = torch.randint(
                    0, len(class_distribution), (num_points,), device=device
                )
            batch["instance_segmentation_target"] = torch.randint(0, 10, (num_points,), device=device)

        output = model(  # pylint: disable=not-callable
            points, batch_indices, point_cloud_sizes=point_cloud_sizes, batch={}, buffer_mask=buffer_mask
        )

        if task == "panoptic_segmentation":
            assert "semantic_segmentation" in output
            assert (num_points, len(id_to_class)) == output["semantic_segmentation"].shape

            if use_coarse_semantic_segmentation:
                assert "semantic_segmentation_coarse" in output
                assert (num_points, len(classes_to_aggregate)) == output["semantic_segmentation_coarse"].shape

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
    def test_training_epoch_with_heterogenous_semantic_labels(self, device: str, cache_dir: Path):
        instance_segmentation_target = torch.tensor([-1, 0, 0, 1, -1, 2, -1], dtype=torch.long, device=device)
        instance_size_ratios = [{0: 1.0, 1: 1.0}, {2: 1.0}]
        train_dataloader = HeterogeneousLabelsDataloader(
            device,
            instance_segmentation_target=instance_segmentation_target,
            instance_size_ratios=instance_size_ratios,
        )
        val_dataloader = HeterogeneousLabelsDataloader(
            device,
            instance_segmentation_target=instance_segmentation_target,
            instance_size_ratios=instance_size_ratios,
        )

        input_files = []
        for point_cloud in val_dataloader.point_clouds():
            file_path = cache_dir / f"{point_cloud.identifier}.h5"
            point_cloud.to(file_path)
            input_files.append(file_path)

        model = PointGroup(
            backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.01),
            epochs=1,
            task="panoptic_segmentation",
            semantic_segmentation_head=SemanticSegmentationHeadConfig(loss_class_weight="unweighted"),
            instance_embedding_head=InstanceEmbeddingHeadConfig(min_cluster_size=1),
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
    def test_reproducibility(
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
        instance_embedding_head_config = InstanceEmbeddingHeadConfig()
        instance_offset_head_config = InstanceOffsetHeadConfig()
        score_net_config = ScoreNetConfig()

        dataloader = DummyTreesDataloader(device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=0.4)

        model_constructor = partial(
            PointGroup,
            backbone_model=backbone_config,
            epochs=epochs,
            task="panoptic_segmentation",
            semantic_segmentation_head=semantic_segmentation_head_config,
            coarse_semantic_segmentation_heads=[coarse_semantic_segmentation_head_config],
            instance_embedding_head=instance_embedding_head_config,
            instance_offset_head=instance_offset_head_config,
            score_net=score_net_config,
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
    def test_no_instance_heads(self, task: Literal["instance_segmentation", "panoptic_segmentation"]):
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

        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task="panoptic_segmentation",
                instance_embedding_head=instance_embedding_head_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                id_to_class={0: "class_a", 1: "class_b"},
                coarse_instance_masking_head="invalid_head_name",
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

    def test_invalid_instance_id_none(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        instance_embedding_head_config = InstanceEmbeddingHeadConfig()

        with pytest.raises(ValueError, match="Invalid instance ID must be specified for PointGroup."):
            PointGroup(
                backbone_model=backbone_config,
                epochs=1,
                task="instance_segmentation",
                instance_embedding_head=instance_embedding_head_config,
                invalid_instance_id=None,
            )

    @pytest.mark.parametrize("use_score_based_merging", [True, False])
    @pytest.mark.parametrize("task", ["instance_segmentation", "panoptic_segmentation"])
    def test_invalid_merger_config(
        self, use_score_based_merging: bool, task: Literal["instance_segmentation", "panoptic_segmentation"]
    ):
        voxel_size = 0.2
        backbone_config = UNetConfig(
            input_columns=["x", "y", "z"],
            voxel_size=voxel_size,
        )

        semantic_segmentation_head_config = SemanticSegmentationHeadConfig(loss="cross_entropy", loss_weight=2.0)

        instance_embedding_head_config = InstanceEmbeddingHeadConfig(ignore_classes=["terrain"])
        instance_seg_config = InstanceSegmentationConfig()

        if use_score_based_merging:
            merger_config = ScoreBasedTileMergerConfig()
        else:
            merger_config = TileMergerConfig()

        with pytest.raises(ValueError):
            PointGroup(
                backbone_model=backbone_config,
                tile_merger=merger_config,
                epochs=1,
                task=task,
                semantic_segmentation_head=semantic_segmentation_head_config,
                instance_embedding_head=instance_embedding_head_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                id_to_class={0: "class_a", 1: "class_b"},
                instance_segmentation_config=instance_seg_config,
            )
