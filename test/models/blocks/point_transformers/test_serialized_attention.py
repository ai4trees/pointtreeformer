"""Tests for RelativePositionalEncoding and SerializedAttention from pointtorch_dev.models.blocks.point_transformers."""

import gc

from pointtorch.config import flash_attention_is_available
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers._serialized_attention import (
    RelativePositionalEncoding,
    SerializedAttention,
)
from pointtorch_dev.models.blocks.point_transformers.utils import (
    get_relative_positions,
    get_padding_and_inverse,
    serialize_point_cloud,
)


class TestRelativePositionalEncoding:
    """Tests for pointtorch_dev.models.blocks.point_transformers.RelativePositionalEncoding"""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, device: str):
        patch_size = 2
        patch_count = 3
        num_heads = 2
        relative_positions = torch.tensor(
            [
                [[[0, 0, 0], [-1, -1, -1]], [[1, 1, 1], [0, 0, 0]]],
                [[[0, 0, 0], [2, 2, 2]], [[-2, -2, -2], [0, 0, 0]]],
                [[[0, 0, 0], [-3, -3, -3]], [[3, 3, 3], [0, 0, 0]]],
            ],
            device=device,
            dtype=torch.long,
        )  # shape (patch_count, patch_size, patch_size, 3)

        rpe = RelativePositionalEncoding(patch_size, num_heads).to(device)

        output = rpe(relative_positions)

        expected_output_size = torch.Size((patch_count, num_heads, patch_size, patch_size))
        assert expected_output_size == output.shape


class TestSerializedAttention:
    """Tests for pointtorch_dev.models.blocks.point_transformers.SerializedAttention"""

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            SerializedAttention(feature_dim=32, num_heads=31, patch_size=16)

        with pytest.raises(ValueError):
            SerializedAttention(feature_dim=32, num_heads=2, patch_size=16, enable_flash=True, enable_rpe=True)

        with pytest.raises(ValueError):
            SerializedAttention(feature_dim=32, num_heads=2, patch_size=16, enable_flash=True, upcast_attention=True)

        with pytest.raises(ValueError):
            SerializedAttention(feature_dim=32, num_heads=2, patch_size=16, enable_flash=True, upcast_softmax=True)

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_flash_attention: bool, device: str):
        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if flash attention is not installed
            pytest.skip()

        batch_size = 2
        neighborhood_size = 256
        grid_size = 0.01
        feature_dim = 16
        num_heads = 2
        patch_size = 8
        orders = ("z", "z-trans")

        gc.collect()
        torch.cuda.empty_cache()

        point_count = batch_size * neighborhood_size
        coords = torch.randn((point_count, 3), device=device)
        features = torch.randn((point_count, feature_dim), device=device)

        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = torch.div(coords - coords.min(0)[0], grid_size, rounding_mode="trunc").int()

        (
            _,
            _,
            serialization_order,
            serialization_inverse,
        ) = serialize_point_cloud(batch_indices, point_cloud_sizes, grid_coords, orders)

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size,
            point_cloud_sizes,
            pad_small_point_clouds=not use_flash_attention,
        )

        if use_flash_attention:
            relative_positions = None
        else:
            relative_positions = [
                get_relative_positions(patch_size, grid_coords, serialization_order[i][padding_indices])
                for i in range(len(orders))
            ]

        attention = SerializedAttention(
            feature_dim,
            num_heads,
            patch_size,
            enable_flash=use_flash_attention,
            enable_rpe=not use_flash_attention,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
        ).to(device)

        out_features = attention(
            features,
            serialization_order,
            serialization_inverse,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        )

        assert features.shape == out_features.shape

        gc.collect()
        torch.cuda.empty_cache()

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_missing_relative_positions(self, device: str):
        num_voxels = 128
        num_patches = 8
        feature_dim = 16
        features = torch.randn((num_voxels, feature_dim), dtype=torch.float, device=device)
        serialization_order = torch.arange(len(features), dtype=torch.long, device=device)
        serialization_inverse = torch.arange(len(features), dtype=torch.long, device=device)
        padding_indices = torch.arange(len(features), dtype=torch.long, device=device)
        unpadding_indices = torch.arange(len(features), dtype=torch.long, device=device)
        patch_offsets = torch.concatenate(
            (
                torch.zeros(1, device=device, dtype=torch.long),
                torch.cumsum(
                    torch.full(
                        (num_patches,), fill_value=int(num_voxels / num_patches), device=device, dtype=torch.long
                    ),
                    dim=-1,
                )[:-1],
            )
        )

        attention = SerializedAttention(
            32, 2, 16, enable_rpe=True, upcast_attention=True, enable_flash=False, upcast_softmax=True
        ).to(device)

        with pytest.raises(ValueError):
            attention(
                features,
                serialization_order,
                serialization_inverse,
                padding_indices,
                unpadding_indices,
                patch_offsets,
            )
