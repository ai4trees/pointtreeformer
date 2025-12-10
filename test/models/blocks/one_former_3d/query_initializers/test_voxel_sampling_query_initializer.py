"""Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.VoxelSamplingQueryInitializer"""

import pytest
import numpy as np
import torch

from pointtorch_dev.models.blocks.one_former_3d.query_initializers import VoxelSamplingQueryInitializer


class TestVoxelSamplingQueryInitializer:
    """Tests for pointtorch_dev.models.blocks.oneformer_3d.query_initializers.VoxelSamplingQueryInitializer"""

    @pytest.mark.parametrize("method, query_threshold", (("random", 0.75), ("random", 1.0), ("stratified", 0.75)))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_query_initializer(  # pylint: disable=too-many-locals
        self, method: str, query_threshold: float, device: str
    ):
        input_dim = 16
        embedding_dim = 32
        num_classes = 3
        batch_size = 2
        voxel_stride = 2

        query_initializer = VoxelSamplingQueryInitializer(
            input_channels=input_dim,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            method=method,
            query_threshold=query_threshold,
            voxel_stride=voxel_stride,
        ).to(device=device)

        backbone_features = torch.randn((12, input_dim), device=device)
        backbone_voxel_indices = torch.tensor(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 2, 0],
                [0, 3, 0],
                [0, 0, 4],
                [0, 0, 4],
                [0, 0, 5],
                [0, 0, 5],
                [0, 0, 0],
                [1, 0, 0],
                [0, 2, 0],
                [0, 3, 0],
            ],
            dtype=torch.long,
            device=device,
        )
        batch_indices = torch.tensor([0] * 8 + [1] * 4, dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([8, 4], dtype=torch.long, device=device)
        queries, selected_indices = query_initializer(
            backbone_features, backbone_voxel_indices, batch_indices, point_cloud_sizes
        )

        assert len(queries) == batch_size

        if method == "random":
            for batch_idx in range(batch_size):
                assert len(queries[batch_idx]) >= point_cloud_sizes[batch_idx] * query_threshold + num_classes
                assert len(queries[batch_idx]) <= point_cloud_sizes[batch_idx] + num_classes
                assert queries[batch_idx].shape[1] == embedding_dim
                assert len(selected_indices[batch_idx]) + num_classes == len(queries[batch_idx])
        else:
            assert len(queries[0]) == 3 + num_classes
            assert len(queries[1]) == 2 + num_classes

            assert np.isin([0, 1], selected_indices[0].cpu().numpy()).sum() == 1
            assert np.isin([2, 3], selected_indices[0].cpu().numpy()).sum() == 1
            assert np.isin([4, 5, 6, 7], selected_indices[0].cpu().numpy()).sum() == 1

            assert np.isin([0, 1], selected_indices[1].cpu().numpy()).sum() == 1
            assert np.isin([2, 3], selected_indices[1].cpu().numpy()).sum() == 1

            for batch_idx in range(batch_size):
                assert queries[batch_idx].shape[1] == embedding_dim

    @pytest.mark.parametrize("method", ("random", "stratified"))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_empty_batch(self, method: str, device: str):
        input_channels = 16
        num_classes = 3
        query_initializer = VoxelSamplingQueryInitializer(
            input_channels=input_channels, embedding_dim=32, num_classes=num_classes, method=method
        ).to(device)

        queries, selected_indices = query_initializer(
            torch.tensor([], dtype=torch.float, device=device),
            torch.tensor([], dtype=torch.long, device=device),
            torch.tensor([], dtype=torch.long, device=device),
            torch.tensor([], dtype=torch.long, device=device),
        )

        assert len(queries) == 0
        assert len(selected_indices) == 0

    @pytest.mark.parametrize("method", ("random", "stratified"))
    @pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
    def test_empty_input(self, method: str, device: str):
        input_channels = 16
        num_classes = 3
        query_initializer = VoxelSamplingQueryInitializer(
            input_channels=input_channels, embedding_dim=32, num_classes=num_classes, method=method
        ).to(device)

        backbone_features = torch.randn((2, input_channels), dtype=torch.float, device=device)
        voxel_indices = torch.zeros((2, 3), dtype=torch.long, device=device)
        batch_indices = torch.tensor([1, 1], dtype=torch.long, device=device)
        point_cloud_sizes = torch.tensor([0, 2], dtype=torch.long, device=device)

        queries, selected_indices = query_initializer(
            backbone_features, voxel_indices, batch_indices, point_cloud_sizes
        )

        assert len(queries) == 2
        assert len(selected_indices) == 2
        assert len(queries[0]) == num_classes
        assert len(selected_indices[0]) == 0
        assert len(queries[1]) > num_classes

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            VoxelSamplingQueryInitializer(input_channels=16, embedding_dim=32, num_classes=3, method="invalid_method")
