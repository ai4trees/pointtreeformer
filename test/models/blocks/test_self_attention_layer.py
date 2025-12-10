"""Tests for pointtorch_dev.models.blocks.SelfAttentionLayer"""

import pytest

import torch

from pointtorch_dev.models.blocks import SelfAttentionLayer


class TestCrossAttentionLayer:
    """Tests for pointtorch_dev.models.blocks.SelfAttentionLayer"""

    @pytest.mark.parametrize("p_dropout", (0.0, 0.1))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_forward(self, p_dropout: float, device: str):
        feature_dim = 32
        num_heads = 4

        cross_attention_module = SelfAttentionLayer(feature_dim, num_heads, p_dropout=p_dropout).to(device)

        batch_size = 4
        num_inputs = 128
        feature_dim = 32

        input_features = [torch.randn((num_inputs, feature_dim), device=device) for _ in range(batch_size)]

        output_features = cross_attention_module(input_features)

        assert len(output_features) == batch_size
        assert output_features[0].shape == (num_inputs, feature_dim)
