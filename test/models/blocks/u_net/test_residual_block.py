"""Tests for pointtorch_dev.models.blocks.u_net.ResidualBlock."""

import functools

import pytest
import torch
from torch import nn
import spconv.pytorch as spconv

from pointtorch_dev.models.blocks.u_net import ResidualBlock

from ..._generate_data import generate_random_sparse_conv_tensor


class TestResidualBlock:
    """Tests for pointtorch_dev.models.blocks.u_net.ResidualBlock."""

    # the CPU and CUDA version of spconv cannot be installed together, therefore only the CUDA variant is tested
    # if CUDA is available
    @pytest.mark.parametrize("normalize_before_conv", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_shape(self, normalize_before_conv: bool, device: str):
        """Tests that the tensor returned by the forward method has the correct shape."""

        batch_size = 2
        num_input_points = 100
        in_channels = 3
        out_channels = 3
        spatial_shape = [20, 20, 20]
        residual_block_module = ResidualBlock(
            in_channels,
            out_channels,
            kernel_size=3,
            norm_fn=functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1),
            normalize_before_conv=normalize_before_conv,
            indice_key="subm1",
        ).to(device)

        input_tensor = generate_random_sparse_conv_tensor(
            in_channels, batch_size, num_input_points, spatial_shape, device
        )

        output: spconv.SparseConvTensor = residual_block_module(input_tensor)

        assert (num_input_points * batch_size, out_channels) == output.features.size()
