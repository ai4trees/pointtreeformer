"""Tests for pointtorch.models.blocks.point_transformers.GVAPatchEmbedding."""

import gc

import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import GVAPatchEmbedding


class TestGVAPatchEmbedding:
    """Tests for pointtorch.models.blocks.point_transformers.GVAPatchEmbedding."""

    @pytest.mark.parametrize("use_attention_v2", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, use_attention_v2: bool, device: str):
        num_layers = 2
        batch_size = 2
        neighborhood_size = 128
        input_feature_dim = 16
        output_feature_dim = 32
        num_neighbors = 8
        groups = 4

        gva_patch_embed = GVAPatchEmbedding(
            num_layers,
            input_feature_dim,
            output_feature_dim,
            groups,
            use_attention_v2=use_attention_v2,
            num_neighbors=num_neighbors,
            value_bias=True,
            pos_encoding_multiplier=True,
            pos_encoding_bias=True,
            enable_checkpointing=True,
            use_grouped_linear=True,
        ).to(device)

        coords = torch.randn((batch_size * neighborhood_size, 3), device=device)
        features = torch.randn((coords.shape[0], input_feature_dim), device=device)
        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)

        out_features = gva_patch_embed(coords, features, batch_indices, point_cloud_sizes)
        expected_output_size = torch.Size((batch_size * neighborhood_size, output_feature_dim))

        assert expected_output_size == out_features.size()
