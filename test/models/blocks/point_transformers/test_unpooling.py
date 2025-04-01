"""Tests for pointtorch_dev.models.blocks.point_transformers.UnpoolWithSkip."""

import numpy as np
import pytest
import torch
from torch import nn

from pointtorch_dev.models.blocks.point_transformers import UnpoolWithSkip


class TestUnpoolWithSkip:
    """Tests for pointtorch_dev.models.blocks.point_transformers.UnpoolWithSkip."""

    @pytest.mark.parametrize("use_skip", [True, False])
    @pytest.mark.parametrize("strategy", ["interpolate", "map"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_forward(self, strategy: str, use_skip: bool, device: str):

        batch_size = 2
        feature_dim = 32
        skip_dim = 16
        output_dim = 8
        neighborhood_size = 128
        num_neighbors = 2

        coords = torch.randn((batch_size * neighborhood_size // 2, 3), device=device)
        features = torch.randn(
            (batch_size * neighborhood_size // 2, feature_dim),
            device=device,
        )
        batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        batch_indices = batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size // 2).flatten()
        _, point_cloud_sizes = torch.unique(batch_indices, return_counts=True)

        skip_coords = torch.randn((batch_size * neighborhood_size, 3), device=device)
        skip_features = torch.randn(
            (batch_size * neighborhood_size, skip_dim),
            device=device,
        )
        skip_batch_indices = torch.arange(batch_size, device=coords.device, dtype=torch.long)
        skip_batch_indices = skip_batch_indices.unsqueeze(-1).expand(batch_size, neighborhood_size).flatten()
        _, skip_point_cloud_sizes = torch.unique(skip_batch_indices, return_counts=True)

        voxel_indices = torch.randint(
            low=0,
            high=batch_size * neighborhood_size // 2,
            size=(batch_size * neighborhood_size,),
        )

        unpool = UnpoolWithSkip(
            input_dim=feature_dim,
            skip_dim=skip_dim,
            output_dim=output_dim,
            num_neighbors=num_neighbors,
            use_skip=use_skip,
            strategy=strategy,
        ).to(device)

        # tests error when important data is missing
        if strategy == "interpolate":
            with pytest.raises(ValueError):
                unpool(
                    features=features,
                    skip_features=skip_features,
                    batch_indices=batch_indices,
                    voxel_indices=voxel_indices,
                )

        out_features = unpool(
            coords=coords,
            features=features,
            batch_indices=batch_indices,
            point_cloud_sizes=point_cloud_sizes,
            skip_coords=skip_coords,
            skip_features=skip_features,
            skip_batch_indices=skip_batch_indices,
            skip_point_cloud_sizes=skip_point_cloud_sizes,
            voxel_indices=voxel_indices,
        )

        # Check that the number of points has increased
        assert features.shape[0] < out_features.shape[0]
        assert out_features.shape[1] == output_dim

    @pytest.mark.parametrize("use_skip", [True, False])
    @pytest.mark.parametrize("strategy", ["interpolate", "map"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_unpool(self, strategy: str, use_skip: bool, device: str):
        output_dim = 8
        num_neighbors = 2

        coords = torch.tensor(
            [
                [0, 0, 0],
                [2, 0, 0],
                [4, 0, 0],
                [6, 0, 0],
                [8, 0, 0],
                [10, 0, 0],
                [12, 0, 0],
            ],
            dtype=torch.float,
            device=device,
        )

        features = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13]],
            dtype=torch.float,
            device=device,
        )

        batch_indices = torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([4, 3], dtype=torch.long, device=device)

        skip_coords = torch.tensor(
            [
                [1, 0, 0],
                [2, 0, 0],
                [3, 0, 0],
                [4, 0, 0],
                [5, 0, 0],
                [6, 0, 0],
                [9, 0, 0],
                [10, 0, 0],
                [11, 0, 0],
                [12, 0, 0],
            ],
            dtype=torch.float,
            device=device,
        )

        skip_features = torch.tensor(
            [
                [1, 2],
                [2, 3],
                [3, 4],
                [4, 5],
                [5, 6],
                [6, 7],
                [9, 10],
                [10, 11],
                [11, 12],
                [12, 13],
            ],
            dtype=torch.float,
            device=device,
        )

        skip_batch_indices = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long, device=device)
        skip_point_cloud_sizes = torch.tensor([6, 4], dtype=torch.long, device=device)

        voxel_indices = torch.tensor([0, 1, 1, 2, 2, 3, 4, 5, 5, 6], dtype=torch.long, device=device)

        unpool = UnpoolWithSkip(
            input_dim=features.size(-1),
            skip_dim=skip_features.size(-1),
            output_dim=output_dim,
            num_neighbors=num_neighbors,
            strategy=strategy,
            use_skip=use_skip,
        ).to(device)

        # Replace feature projections by identify function so we can check that unpooling works correctly
        unpool.feature_projection = nn.Identity()
        unpool.skip_connection_projection = nn.Identity()

        unpooled_features = unpool(
            coords=coords,
            features=features,
            batch_indices=batch_indices,
            point_cloud_sizes=point_cloud_sizes,
            skip_coords=skip_coords,
            skip_features=skip_features,
            skip_batch_indices=skip_batch_indices,
            skip_point_cloud_sizes=skip_point_cloud_sizes,
            voxel_indices=voxel_indices,
        )

        if strategy == "interpolate":
            expected_unpooled_features = torch.tensor(
                [
                    [1, 2],
                    [2, 3],
                    [3, 4],
                    [4, 5],
                    [5, 6],
                    [6, 7],
                    [9, 10],
                    [10, 11],
                    [11, 12],
                    [12, 13],
                ],
                dtype=torch.float,
            )
        else:
            expected_unpooled_features = torch.tensor(
                [
                    [0, 1],
                    [2, 3],
                    [2, 3],
                    [4, 5],
                    [4, 5],
                    [6, 7],
                    [8, 9],
                    [10, 11],
                    [10, 11],
                    [12, 13],
                ],
                dtype=torch.float,
            )

        if use_skip:
            expected_unpooled_features = expected_unpooled_features + skip_features.cpu().numpy()

        np.testing.assert_array_equal(expected_unpooled_features.numpy(), unpooled_features.cpu().numpy())

    def test_invalid_strategy(self):
        with pytest.raises(ValueError):
            UnpoolWithSkip(input_dim=32, skip_dim=16, output_dim=8, strategy="nothing")
