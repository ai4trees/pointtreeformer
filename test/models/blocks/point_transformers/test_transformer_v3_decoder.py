"""Tests for pointtorch_dev.models.blocks.point_transformers.TransformerV3Decoder."""

import gc

from pointtorch.config import flash_attention_is_available
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import TransformerV3Decoder
from pointtorch_dev.models.blocks.point_transformers.utils import (
    get_relative_positions,
    get_padding_and_inverse,
    serialize_point_cloud,
    sparsify_point_cloud,
)


class TestTransformerV3Decoder:
    """Tests for pointtorch_dev.models.blocks.point_transformers.TransformerV3Decoder."""

    @pytest.fixture()
    def model_settings(self):
        return {
            "batch_size": 2,
            "neighborhood_size": 128,
            "grid_size": 0.01,
            "num_layers": 2,
            "input_dim": 32,
            "skip_dim": 8,
            "output_dim": 8,
            "num_heads": 2,
            "patch_size": 48,
            "stride": 2,
            "p_drop_paths": [0.1, 0.1],
            "orders": ("z", "z-trans"),
        }

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_flash_attention: bool, device: torch.device, model_settings):
        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if flash attention is not installed
            pytest.skip()

        gc.collect()
        torch.cuda.empty_cache()

        features = torch.randn(
            (
                model_settings["batch_size"] * model_settings["neighborhood_size"] // 2,
                model_settings["input_dim"],
            ),
            device=device,
        )

        skip_coords = torch.randn(
            (model_settings["batch_size"] * model_settings["neighborhood_size"], 3),
            device=device,
        )
        skip_features = torch.randn(
            (
                model_settings["batch_size"] * model_settings["neighborhood_size"],
                model_settings["skip_dim"],
            ),
            device=device,
        )
        skip_batch_indices = torch.arange(model_settings["batch_size"], device=skip_coords.device, dtype=torch.long)
        skip_batch_indices = (
            skip_batch_indices.unsqueeze(-1)
            .expand(model_settings["batch_size"], model_settings["neighborhood_size"])
            .flatten()
        )
        _, skip_point_cloud_sizes = torch.unique(skip_batch_indices, return_counts=True)

        skip_grid_coords = torch.div(
            skip_coords - skip_coords.min(0)[0],
            model_settings["grid_size"],
            rounding_mode="trunc",
        ).int()
        (
            _,
            _,
            skip_serialization_order,
            skip_serialization_inverse,
        ) = serialize_point_cloud(
            batch_indices=skip_batch_indices,
            point_cloud_sizes=skip_point_cloud_sizes,
            grid_coords=skip_grid_coords,
            orders=model_settings["orders"],
        )

        _, skip_sparse_conv_points = sparsify_point_cloud(
            features=skip_features,
            batch_indices=skip_batch_indices,
            grid_coords=skip_grid_coords,
        )

        voxel_indices = torch.randint(
            low=0,
            high=model_settings["batch_size"] * model_settings["neighborhood_size"] // 2,
            size=(model_settings["batch_size"] * model_settings["neighborhood_size"],),
        )

        skip_padding_indices, skip_unpadding_indices, skip_patch_offsets = get_padding_and_inverse(
            model_settings["patch_size"],
            skip_point_cloud_sizes,
            pad_small_point_clouds=use_flash_attention,
        )

        skip_relative_positions = [
            get_relative_positions(
                model_settings["patch_size"],
                skip_grid_coords,
                skip_serialization_order[i][skip_padding_indices],
            )
            for i in range(len(model_settings["orders"]))
        ]

        decoder = TransformerV3Decoder(
            model_settings["num_layers"],
            model_settings["input_dim"],
            model_settings["skip_dim"],
            model_settings["output_dim"],
            model_settings["num_heads"],
            patch_size=model_settings["patch_size"],
            order_count=len(model_settings["orders"]),
            p_drop_paths=model_settings["p_drop_paths"],
            enable_flash=use_flash_attention,
            enable_rpe=not use_flash_attention,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
        ).to(device)

        out_features = decoder(
            features,
            voxel_indices,
            skip_features,
            skip_sparse_conv_points,
            skip_serialization_order,
            skip_serialization_inverse,
            skip_padding_indices,
            skip_unpadding_indices,
            skip_patch_offsets,
            skip_relative_positions,
        )

        assert skip_features.shape[0] == out_features.shape[0]
        assert out_features.shape == torch.Size(
            [
                model_settings["batch_size"] * model_settings["neighborhood_size"],
                model_settings["output_dim"],
            ]
        )

        gc.collect()
        torch.cuda.empty_cache()
