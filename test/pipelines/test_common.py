"""Tests for pipeline utilities in pointtorch_dev.pipelines."""

from typing import Any, Dict, List

import pytest

from pointtorch_dev.config import (
    DataloaderConfig,
    ForestFormer3DQueryInitializerConfig,
    LearnedQueryInitializerConfig,
    OneFormer3DHeadConfig,
    PredictConfig,
    AdvancedProfilerConfig,
    ProfilerConfig,
    PyTorchProfilerConfig,
    SimpleProfilerConfig,
    TrainingConfig,
)
from lightning.pytorch.profilers import AdvancedProfiler, PassThroughProfiler, PyTorchProfiler, SimpleProfiler
from pointtorch_dev.config.backbone_models import UNetConfig
from pointtorch_dev.config.datasets import ForInstanceV1DataModuleConfig
from pointtorch_dev.config.models import OneFormer3DModelConfig
from pointtorch_dev.config.transforms import RandomScaleConfig, TranslateToOriginConfig
from pointtorch_dev.pipelines import (
    create_lightning_profiler,
    set_data_transform_types,
    set_oneformer_3d_query_initializer_types,
)


class TestPipelineCommon:
    """Tests for pipeline utilities in pointtorch_dev.pipelines."""

    @staticmethod
    def _create_training_config(*, query_initializers: List[Dict[str, Any]]) -> TrainingConfig:
        return TrainingConfig(
            project_name="project",
            run_name="run",
            task="panoptic_segmentation",
            dataset=ForInstanceV1DataModuleConfig(directory="./data"),
            dataloading=DataloaderConfig(batch_size=1, input_tile_width=10.0, input_buffer_width=1.0),
            model=OneFormer3DModelConfig(
                backbone_model=UNetConfig(input_columns=["x", "y", "z"], voxel_size=0.2),
                learning_rate=0.001,
                oneformer_3d_head=OneFormer3DHeadConfig(
                    voxel_size=0.2,
                    query_initializers=query_initializers,
                    matcher_config={"type": "hungarian"},
                    max_instances=100,
                    min_points_per_instance=10,
                ),
            ),
            checkpoint_dir="./checkpoints",
            epochs=1,
            log_dir="./logs",
            cache_dir="./cache",
        )

    @staticmethod
    def _create_predict_config(*, transforms: List[Dict[str, Any]]) -> PredictConfig:
        return PredictConfig(
            dataset=ForInstanceV1DataModuleConfig(directory="./data"),
            dataloading=DataloaderConfig(
                batch_size=1,
                input_tile_width=10.0,
                input_buffer_width=1.0,
                transforms=transforms,
            ),
            task="panoptic_segmentation",
            ckpt_path="./checkpoint.ckpt",
            output_dir="./outputs",
            log_dir="./logs",
            cache_dir="./cache",
        )

    def test_set_data_transform_types(self):
        config = self._create_predict_config(
            transforms=[
                {"type": "translate_to_origin"},
                {"type": "random_scale", "mean": 1.5, "scale": 1.0, "clip": 2.0},
            ]
        )

        typed_config = set_data_transform_types(config)

        assert isinstance(typed_config.dataloading.transforms, list)
        assert isinstance(typed_config.dataloading.transforms[0], TranslateToOriginConfig)
        assert isinstance(typed_config.dataloading.transforms[1], RandomScaleConfig)
        assert typed_config.dataloading.transforms[1].mean == 1.5

    def test_invalid_data_transform_type(self):
        config = self._create_predict_config(transforms=[{"type": "invalid"}])
        with pytest.raises(ValueError):
            set_data_transform_types(config)

    def test_set_oneformer_3d_query_initializer_types(self):
        config = self._create_training_config(
            query_initializers=[
                {"type": "learned_queries", "num_instance_queries": 32},
                {
                    "type": "forest_former_3d",
                    "num_instance_queries": 16,
                    "target_classes": ["tree"],
                },
            ]
        )

        typed_config = set_oneformer_3d_query_initializer_types(config)

        assert isinstance(typed_config.model, OneFormer3DModelConfig)
        assert isinstance(typed_config.model.oneformer_3d_head.query_initializers[0], LearnedQueryInitializerConfig)
        assert isinstance(
            typed_config.model.oneformer_3d_head.query_initializers[1], ForestFormer3DQueryInitializerConfig
        )
        assert typed_config.model.oneformer_3d_head.query_initializers[0].num_instance_queries == 32

    def test_invalid_oneformer_3d_query_initializer_type(self):
        config = self._create_training_config(query_initializers=[{"type": "invalid"}])

        with pytest.raises(ValueError):
            set_oneformer_3d_query_initializer_types(config)

    @pytest.mark.parametrize(
        "profiler_config, expected_type",
        [
            (None, PassThroughProfiler),
            (SimpleProfilerConfig(), SimpleProfiler),
            (AdvancedProfilerConfig(), AdvancedProfiler),
            (PyTorchProfilerConfig(), PyTorchProfiler),
        ],
    )
    def test_create_lightning_profiler(self, profiler_config, expected_type):
        profiler = create_lightning_profiler(profiler_config)

        assert isinstance(profiler, expected_type)

    def test_create_lightning_profiler_invalid_type(self):
        profiler_config = ProfilerConfig()

        with pytest.raises(ValueError):
            create_lightning_profiler(profiler_config)
