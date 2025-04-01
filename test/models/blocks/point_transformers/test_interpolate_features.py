"""Tests for pointtorch_dev.models.blocks.point_transformers.interpolate_features"""

import numpy as np
import pytest
import torch

from pointtorch_dev.models.blocks.point_transformers import interpolate_features


class TestInterpolation:
    """Tests for pointtorch_dev.models.blocks.point_transformers.interpolate_features"""

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_interpolate_features(self, device: str):

        low_res_coords = torch.tensor(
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

        low_res_features = torch.tensor(
            [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13]],
            dtype=torch.float,
            device=device,
        )

        low_res_batch_indices = torch.zeros(7, dtype=torch.int64, device=device)
        low_res_point_cloud_sizes = torch.tensor([7], dtype=torch.int64, device=device)

        target_coords = torch.tensor(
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

        target_batch_indices = torch.zeros(10, dtype=torch.int64, device=device)
        target_point_cloud_sizes = torch.tensor([10]).to(device)

        expected_interpolated_features = torch.tensor(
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
        ).to(device)

        interpolated_features = interpolate_features(
            low_res_coords,
            target_coords,
            low_res_batch_indices,
            target_batch_indices,
            low_res_point_cloud_sizes,
            target_point_cloud_sizes,
            low_res_features,
            k=2,
        ).to(device)

        assert expected_interpolated_features.shape == interpolated_features.shape

        np.testing.assert_array_equal(
            expected_interpolated_features.cpu().numpy(),
            interpolated_features.cpu().numpy(),
        )
