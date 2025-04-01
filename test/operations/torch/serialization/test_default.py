"""Tests for pointtorch_dev.operations.torch.serialization."""

import pytest
from typing import Literal

import numpy as np
import torch

from pointtorch_dev.operations.torch.serialization import encode


class TestSerializationDefault:
    """Tests for pointtorch_dev.operations.torch.serialization."""

    @pytest.mark.parametrize("depth", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    @pytest.mark.parametrize("order", ["z", "z-trans", "hilbert", "hilbert-trans"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_encode_2x2x2(
        self,
        order: Literal["z", "z-trans", "hilbert", "hilbert-trans"],
        device: str,
        depth: int,
    ):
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
            ],
            device=device,
        )
        batch_indices = torch.zeros(8, device=device)

        # Using the 'trans'-variant of an order on transposed grid coords should have the same result as using the
        # normal order on the original grid-coords
        if order == "z-trans" or order == "hilbert-trans":
            grid_coords = grid_coords[:, [1, 0, 2]]

        code = encode(grid_coords, batch_indices, depth, order)

        if order == "z-trans" or order == "hilbert-trans":
            order = order.removesuffix("-trans")
        expected_code = {
            "z": torch.tensor([2, 6, 0, 4, 3, 7, 1, 5], device=device),
            "hilbert": {
                0: torch.tensor([7, 6, 0, 1, 4, 5, 3, 2]),
                1: torch.tensor([3, 4, 0, 7, 2, 5, 1, 6]),
                2: torch.tensor([1, 2, 0, 3, 6, 5, 7, 4]),
            }[depth % 3],
        }[order]
        np.testing.assert_array_equal(code.cpu().numpy(), expected_code.cpu().numpy())

    @pytest.mark.parametrize("depth", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    @pytest.mark.parametrize("order", ["z", "z-trans", "hilbert", "hilbert-trans"])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_encode_4x4(
        self,
        order: Literal["z", "z-trans", "hilbert", "hilbert-trans"],
        device: str,
        depth: int,
    ):
        grid_coords = torch.tensor(
            [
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
        batch_indices = torch.zeros(16, device=device)

        # Using the 'trans'-variant of an order on transposed grid coords should have the same result as using the
        # normal order on the original grid-coords
        if order == "z-trans" or order == "hilbert-trans":
            grid_coords = grid_coords[:, [1, 0, 2]]

        code = encode(grid_coords, batch_indices, depth, order)

        if order == "z-trans" or order == "hilbert-trans":
            order = order.removesuffix("-trans")
        expected_code = {
            "z": torch.tensor([18, 22, 50, 54, 16, 20, 48, 52, 2, 6, 34, 38, 0, 4, 32, 36]),
            "hilbert": {
                0: torch.tensor([9, 14, 17, 18, 8, 15, 16, 19, 7, 6, 25, 26, 0, 1, 30, 29]),
                1: torch.tensor([63, 56, 55, 54, 60, 59, 52, 53, 3, 4, 11, 10, 0, 7, 8, 9]),
                2: torch.tensor([29, 28, 35, 34, 30, 31, 32, 33, 1, 2, 61, 62, 0, 3, 60, 63]),
            }[depth % 3],
        }[order]
        np.testing.assert_array_equal(code.cpu().numpy(), expected_code.cpu().numpy())

    def test_invalid_depth(self):
        with pytest.raises(ValueError):
            encode(torch.rand(1, 3), depth=17)

    def test_invalid_order(self):
        with pytest.raises(NotImplementedError):
            encode(torch.rand(1, 3), order="invalid")
