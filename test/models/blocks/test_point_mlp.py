"""Tests for pointtorch.models.PointMLP."""

from typing import Type

import pytest
import torch

from pointtorch_dev.models.blocks import PointMLP


class TestPointMLP:
    """Tests for pointtorch.models.PointMLP."""

    @pytest.mark.parametrize("activation_fn", [None, torch.nn.ReLU, torch.nn.Identity])
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("last_layer_with_activation", [True, False])
    @pytest.mark.parametrize("last_layer_bias", [True, False])
    @pytest.mark.parametrize("norm_fn", [None, torch.nn.LayerNorm])
    @pytest.mark.parametrize("p_dropout", [0.0, 0.5])
    @pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(
        self,
        activation_fn: Type[torch.nn.Module],
        bias: bool,
        last_layer_with_activation: bool,
        last_layer_bias: bool,
        norm_fn: Type[torch.nn.Module],
        p_dropout: float,
        device: str,
    ):
        num_points = 10
        output_channels = 7
        channels = [3, 5, output_channels]
        mlp = PointMLP(
            channels,
            activation_fn=activation_fn,
            bias=bias,
            last_layer_with_activation=last_layer_with_activation,
            last_layer_bias=last_layer_bias,
            norm_fn=norm_fn,
            p_dropout=p_dropout,
        ).to(device)
        x = torch.randn(num_points, 3, device=device)

        output = mlp(x)

        assert output.shape == (num_points, output_channels)
