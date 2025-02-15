"""Tests for pointtorch.models.blocks.u_net.UNetDecoder."""

import functools

import pytest
import torch

from pointtorch_dev.models.blocks.u_net import ResidualBlock, UNetDecoder, UNetEncoder

from ..._generate_data import generate_random_sparse_conv_tensor


class TestUNetDecoder:
    """Tests for pointtorch.models.blocks.u_net.UNetDecoder."""

    # the CPU and CUDA version of spconv cannot be installed together, therefore only the CUDA variant is tested
    # if CUDA is available
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_shape(self, device: str):
        """Tests that the tensor returned by the forward method has the correct shape."""

        batch_size = 2
        points_per_batch = 100
        in_channels = 8
        out_channels = 2
        spatial_shape = [20, 20, 20]

        u_net_encoder = UNetEncoder(
            in_channels,
            out_channels,
            norm_fn=functools.partial(torch.nn.BatchNorm1d, eps=1e-4, momentum=0.1),
            num_blocks=2,
            block=ResidualBlock,
            kernel_size=3,
            downsample=True,
            indice_key_id=2,
        ).to(device)

        u_net_decoder = UNetDecoder(
            out_channels,
            in_channels,
            norm_fn=functools.partial(torch.nn.BatchNorm1d, eps=1e-4, momentum=0.1),
            num_blocks=2,
            block=ResidualBlock,
            kernel_size=3,
            indice_key_id=2,
        ).to(device)

        input_tensor = generate_random_sparse_conv_tensor(
            in_channels, batch_size, points_per_batch, spatial_shape, device
        )

        encoder_output, _ = u_net_encoder(input_tensor)

        assert encoder_output.features.shape[1] == out_channels

        output = u_net_decoder(encoder_output, input_tensor)

        assert (points_per_batch * batch_size, in_channels) == output.features.size()
