"""Tests for Grouped Vector Attention blocks of the Point Transformer architectures."""

import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import (
    GroupedLinear,
    GroupedVectorAttentionV1,
    GroupedVectorAttentionV2,
)


class TestGroupedLinear:
    """Tests for pointtorch.models.blocks.point_transformers.GroupedLinear."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, device: str):
        num_points = 128
        num_neighbors = 8
        feature_dim = 16
        groups = 4

        grouped_linear = GroupedLinear(feature_dim, groups).to(device)
        assert isinstance(str(grouped_linear), str)

        input_tensor = torch.randn((num_points, num_neighbors, feature_dim), device=device)
        output_tensor = grouped_linear(input_tensor)

        expected_output_shape = torch.Size([num_points, num_neighbors, groups])

        assert expected_output_shape == output_tensor.size()

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            GroupedLinear(in_features=2, groups=3)


class TestGroupedVectorAttentionV1:
    """Tests for pointtorch.models.blocks.point_transformers.GroupedVectorAttentionV1."""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, device: str):
        num_points = 128
        num_neighbors = 8
        feature_dim = 16
        groups = 4

        grouped_vector_attention = GroupedVectorAttentionV1(feature_dim, groups).to(device)
        assert isinstance(str(grouped_vector_attention), str)

        # create random tensors as input for the GVA layer
        coords = torch.randn((num_points, 3), device=device)
        features = torch.randn((coords.shape[0], feature_dim), device=device)
        neighbor_indices = torch.randint(
            0,
            len(coords) - 1,
            (len(coords), num_neighbors),
            device=device,
            dtype=torch.long,
        )

        output = grouped_vector_attention(coords, features, neighbor_indices)
        assert features.shape == output.shape

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            GroupedVectorAttentionV1(feature_dim=2, groups=3)


class TestGroupedVectorAttentionV2:
    """Tests for pointtorch.models.blocks.point_transformers.GroupedVectorAttentionV2."""

    @pytest.mark.parametrize("value_bias", [True, False])
    @pytest.mark.parametrize("pos_encoding_multiplier", [True, False])
    @pytest.mark.parametrize("pos_encoding_bias", [True, False])
    @pytest.mark.parametrize("use_grouped_linear", [True, False])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(
        self,
        value_bias: bool,
        pos_encoding_multiplier: bool,
        pos_encoding_bias: bool,
        use_grouped_linear: bool,
        device: str,
    ):
        num_points = 128
        num_neighbors = 8
        feature_dim = 16
        groups = 4

        grouped_vector_attention = GroupedVectorAttentionV2(
            feature_dim,
            groups,
            value_bias=value_bias,
            pos_encoding_multiplier=pos_encoding_multiplier,
            pos_encoding_bias=pos_encoding_bias,
            use_grouped_linear=use_grouped_linear,
        ).to(device)
        assert isinstance(str(grouped_vector_attention), str)

        # create random tensors as input for the GVA layer
        coords = torch.randn((num_points, 3), device=device)
        features = torch.randn((coords.shape[0], feature_dim), device=device)
        neighbor_indices = torch.randint(
            0,
            len(coords) - 1,
            (len(coords), num_neighbors),
            device=device,
            dtype=torch.long,
        )

        output = grouped_vector_attention(coords, features, neighbor_indices)
        assert features.shape == output.shape

    def test_invalid_configuration(self):
        with pytest.raises(ValueError):
            GroupedVectorAttentionV2(feature_dim=2, groups=3)
