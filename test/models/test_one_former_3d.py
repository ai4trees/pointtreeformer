"""Tests for pointtorch_dev.models.Oneformer3D."""

from functools import partial
import glob
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import List, Optional

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pandas as pd
import pytest
import torch

from pointtorch_dev.config import (
    OneFormer3DHeadConfig,
    OneFormer3DQueryDecoderConfig,
    OneFormer3DQueryInitializerConfig,
    VoxelSamplingQueryInitializerConfig,
    LearnedQueryInitializerConfig,
    ForestFormer3DQueryInitializerConfig,
    CrownTopQueryInitializerConfig,
    TreeisoNetQueryInitializerConfig,
    TreeXQueryInitializerConfig,
    One2ManyMatcherConfig,
    SparseMatcherConfig,
    HungarianMatcherConfig,
    CoarseSemanticSegmentationHeadConfig,
    InstanceEmbeddingHeadConfig,
    InstanceSegmentationConfig,
)
from pointtorch_dev.config.backbone_models import UNetConfig, PointTransformerV3Config
from pointtorch_dev.config.tile_mergers import (
    OverlapBasedTileMergerConfig,
    ScoreBasedTileMergerConfig,
    TileMergerConfig,
)

from pointtorch_dev.models import Oneformer3D, PredictionWriter

from .mock_dataloader import DummyTreesDataloader, HeterogeneousLabelsDataloader
from .mock_models import MockBackboneModel
from .templates import template_test_reproducibility

# Set CUBLAS workspace configuration for reproducibility before any CUDA operations
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


class TestOneformer3d:
    """Tests for pointtorch_dev.models.Oneformer3D."""

    @pytest.fixture
    def cache_dir(self):
        cache_dir = Path("./tmp/test/models/TestOneformer3D")
        cache_dir.mkdir(parents=True, exist_ok=True)
        yield cache_dir
        shutil.rmtree(cache_dir)

    @pytest.mark.parametrize("query_initializer_type, matcher_type", (("forest_former_3d", "one2many"),))
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_and_prediction(  # pylint: disable=too-many-locals, too-many-statements
        self,
        query_initializer_type: str,
        matcher_type: str,
        device: str,
        cache_dir: Path,
    ):
        if device == "cpu":
            pytest.skip()  # backward of spconv is currently only implemented for CUDA devices

        seed_everything(42)

        epochs = 55
        check_val_every_n_epoch = 5

        voxel_size = 0.2
        backbone_config = PointTransformerV3Config(
            input_columns=["x", "y", "z"],
            voxel_size=voxel_size,
        )

        coarse_semantic_segmentation_heads = None
        instance_embedding_head = None
        instance_seg_config = InstanceSegmentationConfig()

        if query_initializer_type == "learned_queries":
            query_initializer = LearnedQueryInitializerConfig(num_instance_queries=15)
        elif query_initializer_type == "voxel_sampling":
            query_initializer = VoxelSamplingQueryInitializerConfig(method="stratified", voxel_stride=5)
        else:
            query_initializer = ForestFormer3DQueryInitializerConfig(
                num_instance_queries=15,
            )
            coarse_semantic_segmentation_heads = [
                CoarseSemanticSegmentationHeadConfig(
                    name="coarse", classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
                )
            ]
            instance_embedding_head = InstanceEmbeddingHeadConfig()

        if matcher_type == "hungarian":
            matcher_config = HungarianMatcherConfig()
        elif matcher_type == "sparse":
            matcher_config = One2ManyMatcherConfig()
        else:
            matcher_config = SparseMatcherConfig()

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=voxel_size,
            query_initializers=[query_initializer],
            matcher_config=matcher_config,
            max_instances=50,
            min_points_per_instance=50,
        )

        log_dir = cache_dir / "logs"
        checkpoint_dir = cache_dir / "checkpoints"

        dataloader = DummyTreesDataloader(
            device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=voxel_size
        )

        model = Oneformer3D(
            backbone_model=backbone_config,
            class_distribution=dataloader.class_distribution(),
            epochs=epochs,
            input_files=dataloader.file_paths(),
            id_to_class=dataloader.id_to_class(),
            oneformer_3d_head=oneformer_3d_head,
            task="panoptic_segmentation",
            coarse_semantic_segmentation_heads=coarse_semantic_segmentation_heads,
            instance_embedding_head=instance_embedding_head,
            instance_segmentation_config=instance_seg_config,
            learning_rate=0.001,
            learning_rate_scheduler_min_lr=0.0001,
            learning_rate_scheduler="cosine_annealing",
            compute_train_metrics=False,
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

        instance_detection_f1_score = metrics["val/total/instance_detection_f1_score"].dropna().to_numpy()
        best_instance_detection_f1_score = instance_detection_f1_score.max()

        instance_seg_m_iou = metrics["val/total/instance_segmentation_m_iou"].dropna().to_numpy()
        best_instance_seg_m_iou = instance_seg_m_iou.max()

        assert len(instance_detection_f1_score) == epochs / check_val_every_n_epoch

        assert (best_instance_seg_m_iou - instance_seg_m_iou[0]) > 0.05
        assert best_instance_seg_m_iou > 0.45

        assert (best_instance_detection_f1_score - instance_detection_f1_score[0]) > 0.1
        assert best_instance_detection_f1_score > 0.65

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

    @pytest.mark.parametrize(
        "query_initializers, instance_matcher",
        [
            (["crown_top"], "one2many"),
            (["forest_former_3d"], "one2many"),
            (["tree_x"], "one2many"),
            (["treeiso_net"], "one2many"),
            (["voxel"], "sparse"),
            (["learned"], "hungarian"),
            (["learned", "treeiso_net"], "hungarian"),
        ],
    )
    @pytest.mark.parametrize("pass_targets, input_intensities", [(True, True), (False, False)])
    @pytest.mark.parametrize("training", [True])
    @pytest.mark.parametrize("tile_merger", ["score_based", "overlap_based"])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
        self,
        query_initializers: List[str],
        instance_matcher: str,
        pass_targets: bool,
        input_intensities: bool,
        training: bool,
        tile_merger: str,
        device: str,
    ):
        voxel_size = 0.1

        input_columns = ["x", "y", "z"]
        if input_intensities:
            input_columns.append("intensity")

        backbone_config = UNetConfig(input_columns=input_columns, voxel_size=voxel_size)

        if tile_merger == "score_based":
            merger_config = ScoreBasedTileMergerConfig()
        else:
            merger_config = OverlapBasedTileMergerConfig()

        id_to_class = {0: "terrain", 1: "low vegetation", 2: "tree trunk", 3: "tree crown"}
        class_distribution = np.array([1, 1, 1, 1], dtype=np.int64)

        query_initializer_configs = []
        coarse_semantic_segmentation_heads = None
        instance_embedding_head_config = None

        for query_initializer in query_initializers:
            if query_initializer == "crown_top":
                query_initializer_configs.append(
                    CrownTopQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse")
                )
            elif query_initializer == "forest_former_3d":
                instance_embedding_head_config = InstanceEmbeddingHeadConfig()

                query_initializer_configs.append(
                    ForestFormer3DQueryInitializerConfig(
                        num_instance_queries=10, target_classes=["tree"], semantic_masking_head="coarse"
                    )
                )
            elif query_initializer == "treeiso_net":
                query_initializer_configs.append(
                    TreeisoNetQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse")
                )
            elif query_initializer == "tree_x":
                query_initializer_configs.append(TreeXQueryInitializerConfig())
            elif query_initializer == "voxel":
                query_initializer_configs.append(VoxelSamplingQueryInitializerConfig())
            else:
                query_initializer_configs.append(LearnedQueryInitializerConfig(num_instance_queries=10))

        if instance_matcher == "sparse":
            matcher_config = SparseMatcherConfig()
        elif instance_matcher == "one2many":
            matcher_config = One2ManyMatcherConfig()
        else:
            matcher_config = HungarianMatcherConfig()

        if any(initializer in query_initializers for initializer in ["crown_top", "forest_former_3d", "treeiso_net"]):
            classes_to_aggregate = {
                "non-tree": ["terrain", "low vegetation"],
                "tree": ["tree trunk", "tree crown"],
            }

            coarse_semantic_segmentation_heads = [
                CoarseSemanticSegmentationHeadConfig(name="coarse", classes_to_aggregate=classes_to_aggregate)
            ]

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=voxel_size,
            query_initializers=query_initializer_configs,
            matcher_config=matcher_config,
            max_instances=50,
            min_points_per_instance=10,
        )

        model = Oneformer3D(
            backbone_model=backbone_config,
            tile_merger=merger_config,
            class_distribution=class_distribution,
            epochs=1,
            id_to_class=id_to_class,
            oneformer_3d_head=oneformer_3d_head,
            task="panoptic_segmentation",
            coarse_semantic_segmentation_heads=coarse_semantic_segmentation_heads,
            instance_embedding_head=instance_embedding_head_config,
        ).to(device)

        model.training = training

        num_points = 50
        x = torch.randn((num_points, len(input_columns)), dtype=torch.float, device=device)
        batch_indices = torch.tensor([0] * 30 + [1] * 20, dtype=torch.long, device=device)

        point_cloud_sizes = torch.tensor([30, 20], dtype=torch.long, device=device)

        buffer_mask = torch.zeros((num_points,), dtype=torch.bool, device=device)

        batch = {}

        if pass_targets:
            batch["semantic_segmentation_target"] = torch.randint(
                0, len(class_distribution), (num_points,), device=device
            )
            batch["instance_segmentation_target"] = torch.randint(0, 10, (num_points,), device=device)

        output = model(  # pylint: disable=not-callable
            x, batch_indices, point_cloud_sizes=point_cloud_sizes, buffer_mask=buffer_mask, batch=batch
        )

        assert "semantic_segmentation" in output
        assert (num_points, len(id_to_class)) == output["semantic_segmentation"].shape

        assert "oneformer_3d" in output

        if "forest_former_3d" in query_initializers:
            assert "semantic_segmentation_coarse" in output
            assert (num_points, len(classes_to_aggregate)) == output["semantic_segmentation_coarse"].shape

            assert "instance_embeddings" in output
            assert (num_points, instance_embedding_head_config.embedding_dim) == output["instance_embeddings"].shape

    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_training_with_heterogenous_semantic_labels(self, device: str, cache_dir: Path):
        train_dataloader = HeterogeneousLabelsDataloader(device)
        val_dataloader = HeterogeneousLabelsDataloader(device)

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.01,
            query_initializers=[LearnedQueryInitializerConfig(num_instance_queries=2)],
            matcher_config=HungarianMatcherConfig(),
            max_instances=5,
            min_points_per_instance=0,
            decoder_config=OneFormer3DQueryDecoderConfig(
                embedding_dim=32,
                mlp_hidden_dim=64,
                num_layers=1,
                num_heads=4,
            ),
        )

        input_files = []
        for point_cloud in val_dataloader.point_clouds():
            file_path = cache_dir / f"{point_cloud.identifier}.h5"
            point_cloud.to(file_path)
            input_files.append(file_path)

        model = Oneformer3D(
            backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.01),
            class_distribution=train_dataloader.class_distribution(),
            epochs=1,
            id_to_class=train_dataloader.id_to_class(),
            oneformer_3d_head=oneformer_3d_head,
            task="panoptic_segmentation",
            labeling_types=train_dataloader.labeling_types(),
            class_distribution_per_labeling_type=train_dataloader.class_distribution_per_labeling_type(),
            class_aggregation_per_labeling_type=train_dataloader.class_aggregation_per_labeling_type(),
            class_to_id_per_labeling_type=train_dataloader.class_to_id_per_labeling_type(),
            compute_train_metrics=False,
            input_files=input_files,
        ).to(device)
        model.backbone_model = MockBackboneModel(3, 32).to(device)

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
        voxel_size = 0.4
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=voxel_size)

        dataloader = DummyTreesDataloader(
            device, intensity=False, output_folder=cache_dir / "inputs", voxel_size=voxel_size
        )

        seed_everything(42)

        coarse_semantic_segmentation_heads = [
            CoarseSemanticSegmentationHeadConfig(
                name="coarse", classes_to_aggregate={"terrain": ["terrain"], "tree": ["trunk", "crown"]}
            )
        ]

        instance_embedding_head = InstanceEmbeddingHeadConfig()

        query_initializer = ForestFormer3DQueryInitializerConfig(
            num_instance_queries=10,
        )
        instance_matcher = One2ManyMatcherConfig()
        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size,
            query_initializers=[query_initializer],
            matcher_config=instance_matcher,
            max_instances=10,
            min_points_per_instance=10,
        )

        model_constructor = partial(
            Oneformer3D,
            backbone_model=backbone_config,
            class_distribution=dataloader.class_distribution(),
            epochs=epochs,
            input_files=dataloader.file_paths(),
            id_to_class=dataloader.id_to_class(),
            oneformer_3d_head=oneformer_3d_head,
            task="panoptic_segmentation",
            coarse_semantic_segmentation_heads=coarse_semantic_segmentation_heads,
            instance_embedding_head=instance_embedding_head,
            instance_segmentation_config=InstanceSegmentationConfig(),
            learning_rate=0.01,
        )

        metrics_to_check = [
            "total/m_iou",
            "total/coarse_m_iou",
            "total/instance_detection_f1_score",
            "total/instance_segmentation_m_iou",
        ]

        template_test_reproducibility(model_constructor, cache_dir, dataloader, device, epochs, metrics_to_check)

    def test_invalid_task(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[VoxelSamplingQueryInitializerConfig()],
            matcher_config=SparseMatcherConfig(),
            max_instances=50,
            min_points_per_instance=10,
        )

        with pytest.raises(ValueError):
            Oneformer3D(
                backbone_model=backbone_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                epochs=1,
                id_to_class={0: "class_a", 1: "class_b"},
                oneformer_3d_head=oneformer_3d_head,
                task="semantic_segmentation",
            )

    def test_invalid_instance_id_none(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[VoxelSamplingQueryInitializerConfig()],
            matcher_config=SparseMatcherConfig(),
            max_instances=50,
            min_points_per_instance=10,
        )

        with pytest.raises(ValueError):
            Oneformer3D(
                backbone_model=backbone_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                epochs=1,
                id_to_class={0: "class_a", 1: "class_b"},
                oneformer_3d_head=oneformer_3d_head,
                task="panoptic_segmentation",
                invalid_instance_id=None,
            )

    def test_discard_instance_fragment_threshold(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[VoxelSamplingQueryInitializerConfig()],
            matcher_config=SparseMatcherConfig(),
            max_instances=50,
            min_points_per_instance=10,
        )

        model = Oneformer3D(
            backbone_model=backbone_config,
            class_distribution=np.array([1, 2], dtype=np.int64),
            epochs=1,
            id_to_class={0: "class_a", 1: "class_b"},
            oneformer_3d_head=oneformer_3d_head,
            task="panoptic_segmentation",
            discard_instance_fragment_threshold=0.3,
        )
        model.training = False
        model._trainer = SimpleNamespace(  # pylint: disable=protected-access
            state=SimpleNamespace(stage=SimpleNamespace(value="predict"))
        )
        model.save_instance_mask_intermediate_results = lambda *args, **kwargs: None

        def get_instance_proposals(*args, **kwargs):
            del args, kwargs
            instance_masks = [torch.tensor([[True, True, False], [False, True, True]], dtype=torch.bool)]
            instance_scores = [torch.tensor([0.9, 0.8], dtype=torch.float32)]
            selected_query_indices = [torch.tensor([0, 1], dtype=torch.long)]
            return instance_masks, instance_scores, selected_query_indices, None, None

        model.oneformer_3d_head.get_instance_proposals = get_instance_proposals  # type: ignore[method-assign]

        batch = {
            "points": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float32),
            "batch_indices": torch.zeros(3, dtype=torch.long),
            "point_cloud_sizes": torch.tensor([3], dtype=torch.long),
            "semantic_segmentation": torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float32),
            "oneformer_3d": {},
        }

        batch = model.postprocess_predictions(batch, batch_idx=0)

        torch.testing.assert_close(batch["instance_segmentation"], torch.tensor([0, 0, -1], dtype=torch.long))
        assert len(batch["instance_scores"][0]) == 1
        assert 0 in batch["instance_scores"][0]
        assert batch["instance_scores"][0][0] == pytest.approx(0.9)

    @pytest.mark.parametrize("use_coarse_instance_masking_head", (True, False))
    def test_instance_ignore_classes(self, use_coarse_instance_masking_head: bool):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[VoxelSamplingQueryInitializerConfig()],
            matcher_config=SparseMatcherConfig(),
            max_instances=50,
            min_points_per_instance=1,
        )

        # with a coarse masking head, the ignore classes refer to the aggregated classes of that head
        instance_ignore_classes = ["non-tree"] if use_coarse_instance_masking_head else ["terrain"]

        model = Oneformer3D(
            backbone_model=backbone_config,
            class_distribution=np.array([1, 1, 1], dtype=np.int64),
            epochs=1,
            id_to_class={0: "terrain", 1: "trunk", 2: "crown"},
            oneformer_3d_head=oneformer_3d_head,
            task="panoptic_segmentation",
            coarse_semantic_segmentation_heads=[
                CoarseSemanticSegmentationHeadConfig(
                    name="coarse", classes_to_aggregate={"non-tree": ["terrain"], "tree": ["trunk", "crown"]}
                )
            ],
            coarse_instance_masking_head="coarse" if use_coarse_instance_masking_head else None,
            instance_ignore_classes=instance_ignore_classes,
        )
        model.training = False
        model._trainer = SimpleNamespace(  # pylint: disable=protected-access
            state=SimpleNamespace(stage=SimpleNamespace(value="predict"))
        )
        model.save_instance_mask_intermediate_results = lambda *args, **kwargs: None

        def get_instance_proposals(*args, **kwargs):
            del args, kwargs
            instance_masks = [torch.tensor([[True, True, False, False], [False, False, True, True]], dtype=torch.bool)]
            instance_scores = [torch.tensor([0.9, 0.8], dtype=torch.float32)]
            selected_query_indices = [torch.tensor([0, 1], dtype=torch.long)]
            return instance_masks, instance_scores, selected_query_indices, None, None

        model.oneformer_3d_head.get_instance_proposals = get_instance_proposals  # type: ignore[method-assign]

        # the first two points are predicted as terrain / non-tree, the last two points as tree
        coarse_class_to_id = model.coarse_semantic_seg_heads["coarse"].class_to_id()  # type: ignore[operator]
        coarse_labels = torch.tensor([coarse_class_to_id[c] for c in ["non-tree", "non-tree", "tree", "tree"]])
        coarse_logits = torch.nn.functional.one_hot(  # pylint: disable=not-callable
            coarse_labels, num_classes=2
        ).float()
        semantic_logits = torch.nn.functional.one_hot(  # pylint: disable=not-callable
            torch.tensor([0, 0, 1, 2]), num_classes=3
        ).float()

        batch = {
            "points": torch.zeros((4, 3), dtype=torch.float32),
            "batch_indices": torch.zeros(4, dtype=torch.long),
            "point_cloud_sizes": torch.tensor([4], dtype=torch.long),
            "semantic_segmentation": semantic_logits,
            "semantic_segmentation_coarse": coarse_logits,
            "oneformer_3d": {},
        }

        batch = model.postprocess_predictions(batch, batch_idx=0)

        torch.testing.assert_close(batch["instance_segmentation"], torch.tensor([-1, -1, 1, 1], dtype=torch.long))
        assert batch["instance_scores"][0] == {1: pytest.approx(0.8)}

    @pytest.mark.parametrize(
        ("coarse_instance_masking_head", "instance_ignore_classes"),
        [("invalid_head_name", ["non-tree"]), ("coarse", ["invalid_class_name"]), (None, ["invalid_class_name"])],
    )
    def test_invalid_instance_ignore_configuration(
        self, coarse_instance_masking_head: Optional[str], instance_ignore_classes: List[str]
    ):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[VoxelSamplingQueryInitializerConfig()],
            matcher_config=SparseMatcherConfig(),
            max_instances=50,
            min_points_per_instance=1,
        )

        with pytest.raises(ValueError):
            Oneformer3D(
                backbone_model=backbone_config,
                class_distribution=np.array([1, 1, 1], dtype=np.int64),
                epochs=1,
                id_to_class={0: "terrain", 1: "trunk", 2: "crown"},
                oneformer_3d_head=oneformer_3d_head,
                task="panoptic_segmentation",
                coarse_semantic_segmentation_heads=[
                    CoarseSemanticSegmentationHeadConfig(
                        name="coarse", classes_to_aggregate={"non-tree": ["terrain"], "tree": ["trunk", "crown"]}
                    )
                ],
                coarse_instance_masking_head=coarse_instance_masking_head,
                instance_ignore_classes=instance_ignore_classes,
            )

    @pytest.mark.parametrize(
        "query_initializer",
        (
            ForestFormer3DQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
            CrownTopQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
            TreeXQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
            TreeisoNetQueryInitializerConfig(target_classes=["tree"], semantic_masking_head="coarse"),
        ),
    )
    def test_missing_coarse_head(self, query_initializer: OneFormer3DQueryInitializerConfig):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)
        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[query_initializer],
            matcher_config=HungarianMatcherConfig(),
            max_instances=50,
            min_points_per_instance=10,
        )

        with pytest.raises(ValueError):
            Oneformer3D(
                backbone_model=backbone_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                epochs=1,
                id_to_class={0: "tree", 1: "non-tree"},
                oneformer_3d_head=oneformer_3d_head,
                task="instance_segmentation",
                coarse_semantic_segmentation_heads=None,
            )

    def test_invalid_merger_config(self):

        voxel_size = 0.2
        backbone_config = PointTransformerV3Config(
            input_columns=["x", "y", "z"],
            voxel_size=voxel_size,
        )

        instance_seg_config = InstanceSegmentationConfig()

        query_initializer = LearnedQueryInitializerConfig(num_instance_queries=15)
        matcher_config = HungarianMatcherConfig()

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=voxel_size,
            query_initializers=[query_initializer],
            matcher_config=matcher_config,
            max_instances=50,
            min_points_per_instance=50,
        )

        merger_config = TileMergerConfig()

        with pytest.raises(ValueError):
            Oneformer3D(
                backbone_model=backbone_config,
                tile_merger=merger_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                epochs=1,
                id_to_class={0: "tree", 1: "non-tree"},
                oneformer_3d_head=oneformer_3d_head,
                task="panoptic_segmentation",
                instance_segmentation_config=instance_seg_config,
            )

    def test_invalid_discard_instance_fragment_threshold(self):
        backbone_config = UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.1)

        oneformer_3d_head = OneFormer3DHeadConfig(
            voxel_size=0.2,
            query_initializers=[VoxelSamplingQueryInitializerConfig()],
            matcher_config=SparseMatcherConfig(),
            max_instances=50,
            min_points_per_instance=10,
        )

        with pytest.raises(ValueError):
            Oneformer3D(
                backbone_model=backbone_config,
                class_distribution=np.array([1, 2], dtype=np.int64),
                epochs=1,
                id_to_class={0: "class_a", 1: "class_b"},
                oneformer_3d_head=oneformer_3d_head,
                task="panoptic_segmentation",
                discard_instance_fragment_threshold=1.5,
            )
