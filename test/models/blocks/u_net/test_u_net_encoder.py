"""Tests for pointtorch.models.blocks.u_net.UNetEncoder."""

import functools

import pytest
import torch

from pointtorch_dev.models.blocks.u_net import ResidualBlock, UNetEncoder

from ..._generate_data import generate_random_sparse_conv_tensor


class TestUNetEncoder:
    """Tests for pointtorch.models.blocks.u_net.UNetEncoder."""

    # the CPU and CUDA version of spconv cannot be installed together, therefore only the CUDA variant is tested
    # if CUDA is available
    @pytest.mark.parametrize("downsample", [True, False])
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_shape(self, downsample: bool, device: str):
        """Tests that the tensor returned by the forward method has the correct shape."""

        batch_size = 2
        points_per_batch = 100
        in_channels = 8
        out_channels = 2
        spatial_shape = [5, 5, 5]

        u_net_encoder = UNetEncoder(
            in_channels,
            out_channels,
            norm_fn=functools.partial(torch.nn.BatchNorm1d, eps=1e-4, momentum=0.1),
            num_blocks=2,
            block=ResidualBlock,
            kernel_size=3,
            downsample=downsample,
        ).to(device)

        print("u_net_encoder", u_net_encoder)

        input_tensor = generate_random_sparse_conv_tensor(
            in_channels, batch_size, points_per_batch, spatial_shape, device
        )

        if downsample:
            downsampled_output, output = u_net_encoder(input_tensor)

            assert points_per_batch * batch_size > downsampled_output.features.shape[0]
            assert out_channels == downsampled_output.features.shape[1]

            assert (points_per_batch * batch_size, in_channels) == output.features.size()

        else:
            output = u_net_encoder(input_tensor)

            assert (points_per_batch * batch_size, out_channels) == output.features.size()
