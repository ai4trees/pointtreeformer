"""Tests for pointtorch_dev.models.blocks.point_transformers.TransformerV3Encoder."""

import gc

import numpy as np
from pointtorch.config import flash_attention_is_available
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import TransformerV3Encoder
from pointtorch_dev.models.blocks.point_transformers.utils import (
    serialize_point_cloud,
)


class TestTransformerV3Encoder:
    """Tests for pointtorch_dev.models.blocks.point_transformers.TransformerV3Encoder."""

    @pytest.fixture()
    def model_settings(self):
        return {
            "batch_size": 2,
            "neighborhood_size": 128,
            "grid_size": 1.2,
            "num_layers": 4,
            "input_dim": 8,
            "output_dim": 32,
            "num_heads": 2,
            "patch_size": 48,
            "stride": 2,
            "p_drop_paths": [0.1] * 4,
            "orders": ("z", "z-trans", "hilbert", "hilbert-trans"),
        }

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_flash_attention: bool, device: str, model_settings):
        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if cuda is not available
            pytest.skip()

        gc.collect()
        torch.cuda.empty_cache()

        point_count = model_settings["batch_size"] * model_settings["neighborhood_size"]
        coords = torch.randn((point_count, 3), device=device)
        features = torch.randn((point_count, model_settings["input_dim"]), device=device)

        batch_indices = torch.arange(model_settings["batch_size"], device=coords.device, dtype=torch.long)
        batch_indices = (
            batch_indices.unsqueeze(-1)
            .expand(model_settings["batch_size"], model_settings["neighborhood_size"])
            .flatten()
        )
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = torch.div(
            coords - coords.min(0)[0],
            model_settings["grid_size"],
            rounding_mode="trunc",
        ).int()
        serialization_depth, serialization_code, _, _ = serialize_point_cloud(
            batch_indices, point_cloud_sizes, grid_coords, model_settings["orders"]
        )

        encoder = TransformerV3Encoder(
            model_settings["num_layers"],
            model_settings["input_dim"],
            model_settings["output_dim"],
            model_settings["num_heads"],
            stride=model_settings["stride"],
            patch_size=model_settings["patch_size"],
            p_drop_paths=model_settings["p_drop_paths"],
            order_count=len(model_settings["orders"]),
            enable_flash=use_flash_attention,
            enable_rpe=not use_flash_attention,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
        ).to(device)

        result = encoder(
            features,
            batch_indices,
            grid_coords,
            serialization_depth,
            serialization_code,
        )
        (
            downsampled_features,
            downsampled_batch_indices,
            downsampled_grid_coords,
            sparse_conv_points,
            serialization_depth,
            serialization_code,
            serialization_order,
            serialization_inverse,
            voxel_indices,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        ) = result

        # Check that the number of points has decreased
        assert len(downsampled_batch_indices) < len(batch_indices)
        _, downsampled_point_cloud_sizes = torch.unique(downsampled_batch_indices, return_counts=True)
        assert len(downsampled_features) == downsampled_point_cloud_sizes.sum()
        assert len(downsampled_grid_coords) == downsampled_point_cloud_sizes.sum()
        assert downsampled_features.shape[1] == model_settings["output_dim"]
        assert sparse_conv_points.features.shape == downsampled_features.shape
        assert torch.Size((len(model_settings["orders"]), len(downsampled_features))) == serialization_code.shape
        assert torch.Size((len(model_settings["orders"]), len(downsampled_features))) == serialization_order.shape
        assert torch.Size((len(model_settings["orders"]), len(downsampled_features))) == serialization_inverse.shape
        assert len(voxel_indices) == len(features)
        assert len(padding_indices) >= len(unpadding_indices)
        assert len(unpadding_indices) == len(downsampled_features)
        assert (
            len(patch_offsets)
            == torch.ceil(downsampled_point_cloud_sizes / model_settings["patch_size"]).int().sum().item() + 1
        )
        if not use_flash_attention:
            assert relative_positions is not None
            assert len(relative_positions) == len(model_settings["orders"])
            assert (
                torch.Size((len(patch_offsets) - 1, model_settings["patch_size"], model_settings["patch_size"], 3))
                == relative_positions[0].shape
            )

        gc.collect()
        torch.cuda.empty_cache()
