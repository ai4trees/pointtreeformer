"""Tests for pointtorch_dev.models.blocks.point_transformers.utils."""

import math
import re

import pytest
import numpy as np
import torch

from pointtorch_dev.models.blocks.point_transformers.utils import (
    get_padding_and_inverse,
    get_relative_positions,
    serialize_point_cloud,
    gather_neighbor_coords,
    gather_neighbor_features,
)


class TestPartUtils:
    """Tests for pointtorch_dev.models.blocks.point_transformers.utils."""

    def test_get_relative_positions(self):
        patch_size = 2
        grid_coords = torch.tensor(
            [
                [4, 4, 4],
                [2, 2, 2],
                [0, 0, 0],
                [1, 1, 1],
            ]
        )

        order = torch.tensor([2, 3, 0, 1])
        relative_positions = get_relative_positions(patch_size, grid_coords, order)

        expected_relative_positions = torch.tensor(
            [
                [[[0, 0, 0], [-1, -1, -1]], [[1, 1, 1], [0, 0, 0]]],
                [[[0, 0, 0], [2, 2, 2]], [[-2, -2, -2], [0, 0, 0]]],
            ]
        )

        np.testing.assert_array_equal(relative_positions.cpu().numpy(), expected_relative_positions.cpu().numpy())

        with pytest.raises(ValueError):
            error_grid_coords = torch.tensor(
                [
                    [4, 4, 4],
                    [2, 2, 2],
                    [0, 0, 0],
                ]
            )
            error_order = torch.tensor([2, 0, 1])
            get_relative_positions(2, error_grid_coords, error_order)

    def test_get_padding_and_inverse(self):
        patch_size = 3
        first_point_cloud_size = 4
        second_point_cloud_size = 8
        number_of_points = first_point_cloud_size + second_point_cloud_size
        point_cloud_sizes = torch.tensor([first_point_cloud_size, second_point_cloud_size])

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size, point_cloud_sizes, pad_small_point_clouds=True
        )
        # In each point cloud, the last values of the second to last patch are used to pad the last patch
        expected_padding_indices = torch.tensor([0, 1, 2, 3, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 9])
        expected_patch_offsets = torch.tensor([0, 3, 6, 9, 12, 15])

        np.testing.assert_array_equal(padding_indices.cpu().numpy(), expected_padding_indices.cpu().numpy())
        np.testing.assert_array_equal(patch_offsets.cpu().numpy(), expected_patch_offsets.cpu().numpy())
        np.testing.assert_array_equal(
            padding_indices[unpadding_indices].cpu().numpy(),
            torch.arange(number_of_points).cpu().numpy(),
        )

    @pytest.mark.parametrize("patch_size", [5, 6, 7, 8, 9])
    @pytest.mark.parametrize("first_point_cloud_size", [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    @pytest.mark.parametrize("second_point_cloud_size", [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30])
    def test_get_padding_and_inverse_parameterized(
        self, patch_size: int, first_point_cloud_size: int, second_point_cloud_size: int
    ):
        padded_first_point_cloud_size = math.ceil(first_point_cloud_size / patch_size) * patch_size
        padded_second_point_cloud_size = math.ceil(second_point_cloud_size / patch_size) * patch_size

        number_of_points = first_point_cloud_size + second_point_cloud_size
        padding_size = padded_first_point_cloud_size + padded_second_point_cloud_size
        point_cloud_sizes = torch.tensor([first_point_cloud_size, second_point_cloud_size])

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size, point_cloud_sizes, pad_small_point_clouds=True
        )

        expected_patch_offsets = torch.arange(0, padding_size + patch_size, step=patch_size)

        first_point_cloud_indices = padding_indices[0:first_point_cloud_size]
        second_point_cloud_indices = padding_indices[
            padded_first_point_cloud_size : padded_first_point_cloud_size + second_point_cloud_size
        ]

        expected_first_point_cloud_indices = torch.arange(first_point_cloud_size)
        expected_second_point_cloud_indices = torch.arange(first_point_cloud_size, number_of_points)

        np.testing.assert_array_equal(patch_offsets.cpu().numpy(), expected_patch_offsets.cpu().numpy())
        np.testing.assert_array_equal(
            padding_indices[unpadding_indices].cpu().numpy(),
            torch.arange(number_of_points).cpu().numpy(),
        )
        np.testing.assert_array_equal(
            first_point_cloud_indices.cpu().numpy(),
            expected_first_point_cloud_indices.cpu().numpy(),
        )
        np.testing.assert_array_equal(
            second_point_cloud_indices.cpu().numpy(),
            expected_second_point_cloud_indices.cpu().numpy(),
        )

    def test_get_padding_and_inverse_small_point_cloud(self):
        patch_size = 5
        first_point_cloud_size = 2
        second_point_cloud_size = 3
        number_of_points = first_point_cloud_size + second_point_cloud_size
        point_cloud_sizes = torch.tensor([first_point_cloud_size, second_point_cloud_size])

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size, point_cloud_sizes, pad_small_point_clouds=True
        )
        expected_padding_indices = torch.tensor([0, 1, 0, 1, 0, 2, 3, 4, 2, 3])
        expected_patch_offsets = torch.tensor([0, 5, 10])

        np.testing.assert_array_equal(padding_indices.cpu().numpy(), expected_padding_indices.cpu().numpy())
        np.testing.assert_array_equal(patch_offsets.cpu().numpy(), expected_patch_offsets.cpu().numpy())
        np.testing.assert_array_equal(
            padding_indices[unpadding_indices].cpu().numpy(),
            torch.arange(number_of_points).cpu().numpy(),
        )

        padding_indices, unpadding_indices, patch_offsets = get_padding_and_inverse(
            patch_size, point_cloud_sizes, pad_small_point_clouds=False
        )
        expected_padding_indices = torch.tensor([0, 1, 2, 3, 4])
        expected_patch_offsets = torch.tensor([0, 2, 5])
        np.testing.assert_array_equal(padding_indices.cpu().numpy(), expected_padding_indices.cpu().numpy())
        np.testing.assert_array_equal(patch_offsets.cpu().numpy(), expected_patch_offsets.cpu().numpy())
        np.testing.assert_array_equal(
            padding_indices[unpadding_indices].cpu().numpy(),
            torch.arange(number_of_points).cpu().numpy(),
        )

    @pytest.mark.parametrize("shuffle_orders", [True, False])
    def test_serialize_point_cloud(self, shuffle_orders: bool):
        batch_indices = torch.cat([torch.zeros(8), torch.ones(16)])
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
            ]
        )
        orders = ("z", "z-trans", "hilbert", "hilbert-trans")
        (
            _,
            _,
            serialization_order,
            serialization_inverse,
        ) = serialize_point_cloud(batch_indices, point_cloud_sizes, grid_coords, orders, shuffle_orders=shuffle_orders)

        expected_order_2x2x2 = {
            "z": np.array([2, 6, 0, 4, 3, 7, 1, 5]),
            "z-trans": np.array([2, 6, 3, 7, 0, 4, 1, 5]),
            "hilbert": np.array([2, 0, 1, 3, 7, 5, 4, 6]),
            "hilbert-trans": np.array([2, 3, 1, 0, 4, 5, 7, 6]),
        }

        expected_order_4x4 = {
            "z": np.array([12, 8, 13, 9, 4, 0, 5, 1, 14, 10, 15, 11, 6, 2, 7, 3]),
            "z-trans": np.array([12, 13, 8, 9, 14, 15, 10, 11, 4, 5, 0, 1, 6, 7, 2, 3]),
            "hilbert": np.array([12, 8, 9, 13, 1, 0, 4, 5, 6, 7, 3, 2, 14, 10, 11, 15]),
            "hilbert-trans": np.array([12, 13, 9, 8, 11, 15, 14, 10, 6, 2, 3, 7, 4, 5, 1, 0]),
        }

        for i in range(len(orders)):
            order = orders[i]
            order_ = serialization_order[i]
            order_2x2x2 = order_[:8]
            order_4x4 = order_[8:].sub(8)

            inverse_ = serialization_inverse[i]

            if not shuffle_orders:
                np.testing.assert_array_equal(order_2x2x2.cpu().numpy(), expected_order_2x2x2[order])
                np.testing.assert_array_equal(order_4x4.cpu().numpy(), expected_order_4x4[order])
                np.testing.assert_array_equal(order_[inverse_].cpu().numpy(), np.arange(8 + 16))
            else:
                for shuffled_order in orders:
                    if (order_2x2x2.cpu().numpy() == expected_order_2x2x2[shuffled_order]).all():
                        break

                np.testing.assert_array_equal(order_2x2x2.cpu().numpy(), expected_order_2x2x2[shuffled_order])
                np.testing.assert_array_equal(order_4x4.cpu().numpy(), expected_order_4x4[shuffled_order])

        with pytest.raises(ValueError, match="Bit length for serialization code is limited to 16."):
            serialize_point_cloud(batch_indices, point_cloud_sizes, grid_coords, orders, 17)

        with pytest.raises(ValueError, match=re.escape("Maximum bit length for serialization code is 63 (int64).")):
            error_point_cloud_sizes = torch.tensor([2] * (2**17))
            serialize_point_cloud(batch_indices, error_point_cloud_sizes, grid_coords, orders, 16)

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_gather_neighbor_coords(self, device: str):
        neighbor_indices = torch.tensor([[0, 1, 5], [2, 1, 5]], dtype=torch.long, device=device)  # Coordinates
        coords_support_points = torch.tensor(
            [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]],
            dtype=torch.float,
            device=device,
        )
        coords_query_points = torch.tensor([[0, 0, 0], [2, 2, 2]], dtype=torch.float, device=device)

        expected_neighbor_coords = torch.tensor(
            [[[0, 0, 0], [1, 1, 1], [0, 0, 0]], [[0, 0, 0], [-1, -1, -1], [0, 0, 0]]],
            dtype=torch.float,
            device=device,
        )

        neighbor_coords = gather_neighbor_coords(coords_support_points, neighbor_indices, coords_query_points)

        assert expected_neighbor_coords.size() == neighbor_coords.size()
        np.testing.assert_array_equal(expected_neighbor_coords.cpu().numpy(), neighbor_coords.cpu().numpy())

        neighbor_indices = torch.tensor(
            [[0, 1, 5], [1, 0, 5], [2, 1, 5], [3, 2, 5], [4, 3, 5]],
            dtype=torch.long,
            device=device,
        )

        # Test without query coordinates
        expected_neighbor_coords = torch.tensor(
            [
                [[0, 0, 0], [1, 1, 1], [0, 0, 0]],
                [[0, 0, 0], [-1, -1, -1], [0, 0, 0]],
                [[0, 0, 0], [-1, -1, -1], [0, 0, 0]],
                [[0, 0, 0], [-1, -1, -1], [0, 0, 0]],
                [[0, 0, 0], [-1, -1, -1], [0, 0, 0]],
            ],
            dtype=torch.float,
            device=device,
        )

        neighbor_coords = gather_neighbor_coords(coords_support_points, neighbor_indices)

        assert expected_neighbor_coords.size() == neighbor_coords.size()
        np.testing.assert_array_equal(expected_neighbor_coords.cpu().numpy(), neighbor_coords.cpu().numpy())

    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_gather_neighbor_features(self, device: str):
        neighbor_indices = torch.tensor([[0, 1, 5], [2, 1, 4]], dtype=torch.long, device=device)
        features = torch.tensor(
            [[0, 0, 0, 1], [1, 1, 1, 2], [2, 2, 2, 3], [3, 3, 3, 4], [4, 4, 4, 5]],
            dtype=torch.float,
            device=device,
        )

        expected_neighbor_features = torch.tensor(
            [
                [[0, 0, 0, 1], [1, 1, 1, 2], [0, 0, 0, 0]],
                [[2, 2, 2, 3], [1, 1, 1, 2], [4, 4, 4, 5]],
            ],
            dtype=torch.float,
            device=device,
        )

        neighbor_features = gather_neighbor_features(features, neighbor_indices)
        assert expected_neighbor_features.size() == neighbor_features.size()
        np.testing.assert_array_equal(expected_neighbor_features.cpu().numpy(), neighbor_features.cpu().numpy())
