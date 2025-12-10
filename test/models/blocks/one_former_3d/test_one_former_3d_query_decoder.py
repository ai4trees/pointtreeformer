"""Tests for pointtorch_dev.models.blocks.oneformer_3d.OneFormer3DQueryDecoder"""

from typing import Any, Dict

import pytest
import torch

from pointtorch_dev.models.blocks.one_former_3d import OneFormer3DQueryDecoder


class TestOneFormer3DQueryDecoder:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.OneFormer3DQueryDecoder"""

    @pytest.fixture
    def model_settings(self) -> Dict[str, Any]:
        return {
            "input_channels": 32,
            "embedding_dim": 64,
            "mlp_hidden_dim": 32,
            "num_layers": 3,
            "num_heads": 2,
            "p_dropout": 0.3,
            "activation_fn": "relu",
        }

    @pytest.mark.parametrize(
        "use_iterative_prediction, use_masked_cross_attention", ((True, True), (True, False), (False, False))
    )
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_forward(
        self, use_iterative_prediction: bool, use_masked_cross_attention: bool, device: str, model_settings
    ):

        query_decoder = OneFormer3DQueryDecoder(
            use_iterative_prediction=use_iterative_prediction,
            use_masked_cross_attention=use_masked_cross_attention,
            **model_settings,
        ).to(device)

        batch_size = 4

        num_voxels_per_batch_item = [128, 256, 200, 65]
        num_queries_per_batch_item = [3, 5, 2, 12]

        voxel_features = [
            torch.randn(num_voxels_per_batch_item[idx], model_settings["input_channels"]).to(device)
            for idx in range(batch_size)
        ]
        queries = [
            torch.randn(num_queries_per_batch_item[idx], model_settings["embedding_dim"]).to(device)
            for idx in range(batch_size)
        ]

        outputs = query_decoder.forward(voxel_features, queries)

        assert len(outputs["mask_logits"]) == batch_size
        assert len(outputs["scores"]) == batch_size

        for batch_idx in range(batch_size):
            assert outputs["mask_logits"][batch_idx].shape == (
                num_queries_per_batch_item[batch_idx],
                num_voxels_per_batch_item[batch_idx],
            )
            assert outputs["scores"][batch_idx].shape == (num_queries_per_batch_item[batch_idx], 1)

        if use_iterative_prediction:
            assert len(outputs["auxiliary_outputs"]) == model_settings["num_layers"]
            for entry in outputs["auxiliary_outputs"]:
                for batch_idx in range(batch_size):
                    assert entry["mask_logits"][batch_idx].shape == (
                        num_queries_per_batch_item[batch_idx],
                        num_voxels_per_batch_item[batch_idx],
                    )
                    assert entry["scores"][batch_idx].shape == (num_queries_per_batch_item[batch_idx], 1)
