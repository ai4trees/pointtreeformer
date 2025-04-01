"""Tests for pointtorch_dev.models.blocks.point_transformers.SerializedPooling"""

from typing import Callable, Optional, Union, Type

import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers._serialized_pooling import SerializedPooling
from pointtorch_dev.models.blocks.point_transformers.utils import serialize_point_cloud


class TestPartSerializedPooling:
    """Tests for pointtorch_dev.models.blocks.point_transformers.SerializedPooling"""

    @pytest.mark.parametrize("norm_layer", [None, torch.nn.BatchNorm1d])
    @pytest.mark.parametrize("activation_layer", [None, torch.nn.ReLU])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(
        self,
        norm_layer: Optional[Callable[[int], torch.nn.Module]],
        activation_layer: Optional[Union[Type[torch.nn.GELU], Type[torch.nn.ReLU]]],
        device: str,
    ):

        input_dim = 8
        output_dim = 32
        stride = 2
        orders = ("z", "z-trans", "hilbert", "hilbert-trans")

        point_count = 8 + 16
        batch_indices = torch.cat([torch.zeros(8), torch.ones(16)]).to(device)
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)
        grid_coords = torch.tensor(
            [
                [0, 1, 0],
                [1, 1, 0],
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 1],
                [1, 1, 1],
                [0, 0, 1],
                [1, 0, 1],
                [0, 3, 0],
                [1, 3, 0],
                [2, 3, 0],
                [3, 3, 0],
                [0, 2, 0],
                [1, 2, 0],
                [2, 2, 0],
                [3, 2, 0],
                [0, 1, 0],
                [1, 1, 0],
                [2, 1, 0],
                [3, 1, 0],
                [0, 0, 0],
                [1, 0, 0],
                [2, 0, 0],
                [3, 0, 0],
            ],
            device=device,
        )
        serialization_depth, serialization_code, _, _ = serialize_point_cloud(
            batch_indices, point_cloud_sizes, grid_coords, orders
        )
        features = torch.randn((point_count, input_dim), device=device)

        serialized_pooling = SerializedPooling(
            input_dim, output_dim, stride=stride, norm_layer=norm_layer, activation_layer=activation_layer
        ).to(device)

        (
            out_features,
            out_batch_indices,
            out_point_cloud_sizes,
            out_grid_coords,
            _,
            _,
            out_serialization_code,
            out_serialization_order,
            out_serialization_inverse,
            voxel_indices,
        ) = serialized_pooling(
            features,
            batch_indices,
            grid_coords,
            serialization_depth,
            serialization_code,
        )

        assert out_features.shape[-1] == output_dim

        out_point_count = out_features.shape[0]
        assert out_point_count < point_count
        assert torch.Size((out_point_count,)) == out_batch_indices.shape
        assert torch.Size((out_point_count, 3)) == out_grid_coords.shape
        assert torch.Size((len(orders), out_point_count)) == out_serialization_code.shape
        assert torch.Size((len(orders), out_point_count)) == out_serialization_order.shape
        assert torch.Size((len(orders), out_point_count)) == out_serialization_inverse.shape

        assert torch.Size((point_count,)) == voxel_indices.shape
        assert out_point_count == voxel_indices.unique().shape[0]

        assert len(out_point_cloud_sizes) == len(point_cloud_sizes)

    def test_invalid_stride(self):
        with pytest.raises(ValueError):
            SerializedPooling(input_dim=8, output_dim=32, stride=3)

    def test_invalid_reduction(self):
        with pytest.raises(ValueError):
            SerializedPooling(input_dim=8, output_dim=32, stride=2, reduce="false")
