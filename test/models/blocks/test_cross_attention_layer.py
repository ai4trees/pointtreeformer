"""Tests for pointtorch_dev.models.blocks.CrossAttentionLayer"""

import pytest

import torch

from pointtorch_dev.models.blocks import CrossAttentionLayer


class TestCrossAttentionLayer:
    """Tests for pointtorch_dev.models.blocks.CrossAttentionLayer"""

    @pytest.mark.parametrize("p_dropout", (0.0, 0.1))
    @pytest.mark.parametrize("use_normalization", (True, False))
    @pytest.mark.parametrize("use_masking", (True, False))
    @pytest.mark.parametrize("norm_fn", (torch.nn.LayerNorm, torch.nn.BatchNorm1d))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_forward(  # pylint: disable=too-many-locals
        self, p_dropout: float, use_normalization: bool, use_masking: bool, norm_fn: torch.nn.Module, device: str
    ):
        feature_dim = 32
        num_heads = 4

        cross_attention_module = CrossAttentionLayer(
            feature_dim, num_heads, p_dropout=p_dropout, use_normalization=use_normalization, norm_fn=norm_fn
        ).to(device)

        batch_size = 4
        num_values = 128
        num_queries = 8

        input_features = [torch.randn((num_values, feature_dim), device=device) for _ in range(batch_size)]
        input_queries = [torch.randn((num_queries, feature_dim), device=device) for _ in range(batch_size)]

        masks = None
        if use_masking:
            masks = [
                torch.randint(0, 2, (num_queries, num_values), device=device).to(torch.bool) for _ in range(batch_size)
            ]

        output_features = cross_attention_module(input_features, input_queries, attn_masks=masks)

        assert len(output_features) == batch_size
        assert output_features[0].shape == (num_queries, feature_dim)
