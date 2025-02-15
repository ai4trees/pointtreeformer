"""Tests for pointtorch.models.blocks.u_net.SparseVoxelMLP."""

import pytest
import spconv.pytorch as spconv
import torch

from pointtorch_dev.models.blocks.u_net import SparseVoxelMLP

from ..._generate_data import generate_random_sparse_conv_tensor


class TestSparseVoxelMLP:
    """Tests for pointtorch.models.blocks.u_net.SparseVoxelMLP."""

    # the CPU and CUDA version of spconv cannot be installed together, therefore only the CUDA variant is tested
    # if CUDA is available
    @pytest.mark.parametrize("device", ["cuda"] if torch.cuda.is_available() else ["cpu"])
    def test_forward_shape(self, device: str):
        """Tests that the tensor returned by the forward method has the correct shape."""

        batch_size = 2
        points_per_batch = 100
        in_channels = 10
        out_channels = 2
        spatial_shape = [20, 20, 20]

        sparse_mlp_module = SparseVoxelMLP(in_channels, out_channels, kernel_size=1).to(device)

        input_tensor = generate_random_sparse_conv_tensor(
            in_channels, batch_size, points_per_batch, spatial_shape, device
        )

        output: spconv.SparseConvTensor = sparse_mlp_module(input_tensor)

        assert (points_per_batch * batch_size, out_channels) == output.features.size()
