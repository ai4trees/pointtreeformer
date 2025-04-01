"""Tests for pointtorch_dev.models.blocks.point_transformers.SerializedEmbedding."""

from pointtorch.config import flash_attention_is_available
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import SerializedEmbedding
from pointtorch_dev.models.blocks.point_transformers.utils import (
    get_relative_positions,
    get_padding_and_inverse,
    serialize_point_cloud,
    sparsify_point_cloud,
)


class TestSerializedEmbedding:
    """Tests for pointtorch_dev.models.blocks.point_transformers.SerializedEmbedding."""

    @pytest.mark.parametrize("use_flash_attention", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_flash_attention: bool, device: str):
        if use_flash_attention and (not flash_attention_is_available() or device == "cpu"):
            # Skip tests for flash attention if flash attention is not installed
            pytest.skip()

        batch_size = 2
        neighborhood_size = 128
        grid_size = 0.01
        input_feature_dim = 16
        output_feature_dim = 32
        num_heads = 2
        num_layers = 2
        patch_size = 8
        orders = ("z", "z-trans")

        point_count = batch_size * neighborhood_size
        coords = torch.randn((point_count, 3), device=device)
        features = torch.randn((point_count, input_feature_dim), device=device)

        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = torch.div(coords - coords.min(0)[0], grid_size, rounding_mode="trunc").int()
        _, sparse_conv_points = sparsify_point_cloud(features, batch_indices, grid_coords)

        (
            _,
            _,
            serialization_order,
            serialization_inverse,
        ) = serialize_point_cloud(batch_indices, point_cloud_sizes, grid_coords, orders)

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size,
            point_cloud_sizes,
            pad_small_point_clouds=use_flash_attention,
        )

        if use_flash_attention:
            relative_positions = None
        else:
            relative_positions = [
                get_relative_positions(patch_size, grid_coords, serialization_order[i][padding_indices])
                for i in range(len(orders))
            ]

        embedding = SerializedEmbedding(
            input_feature_dim,
            output_feature_dim,
            num_layers,
            num_heads,
            order_count=len(orders),
            patch_size=patch_size,
            enable_flash=use_flash_attention,
            enable_rpe=not use_flash_attention,
            upcast_attention=not use_flash_attention,
            upcast_softmax=not use_flash_attention,
        ).to(device)

        out_features = embedding(
            features,
            sparse_conv_points,
            serialization_order,
            serialization_inverse,
            padding_indices,
            unpadding_indices,
            patch_offsets,
            relative_positions,
        )

        expected_output_size = torch.Size((batch_size * neighborhood_size, output_feature_dim))
        assert expected_output_size == out_features.shape
