"""Tests for serialization using Hilbert curves from pointtorch_dev.operations.torch.serialization."""

import numpy as np
import pytest
import torch

from pointtorch_dev.operations.torch.serialization import encode


class TestHilbertSerialization:
    """Tests for serialization using Hilbert curves from pointtorch_dev.operations.torch.serialization."""

    @pytest.mark.parametrize("depth", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_encode_2x2x2(self, depth: int, device: str):
        self.grid_coords2x2x2 = torch.tensor(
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

        self.grid_coords4x4 = torch.tensor(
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

        self.code2x2x2_by_mod_three = {
            0: torch.tensor([7, 6, 0, 1, 4, 5, 3, 2]),
            1: torch.tensor([3, 4, 0, 7, 2, 5, 1, 6]),
            2: torch.tensor([1, 2, 0, 3, 6, 5, 7, 4]),
        }

        self.code4x4_by_mod_three = {
            0: torch.tensor([9, 14, 17, 18, 8, 15, 16, 19, 7, 6, 25, 26, 0, 1, 30, 29]),
            1: torch.tensor([63, 56, 55, 54, 60, 59, 52, 53, 3, 4, 11, 10, 0, 7, 8, 9]),
            2: torch.tensor([29, 28, 35, 34, 30, 31, 32, 33, 1, 2, 61, 62, 0, 3, 60, 63]),
        }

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

        code = encode(grid_coords, depth=depth, order="hilbert")
        expected_code = {
            0: torch.tensor([7, 6, 0, 1, 4, 5, 3, 2]),
            1: torch.tensor([3, 4, 0, 7, 2, 5, 1, 6]),
            2: torch.tensor([1, 2, 0, 3, 6, 5, 7, 4]),
        }[depth % 3]
        np.testing.assert_array_equal(code.cpu().numpy(), expected_code.cpu().numpy())

    @pytest.mark.parametrize("depth", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_encode_4x4(self, depth: int, device: str):
        self.grid_coords2x2x2 = torch.tensor(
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

        self.grid_coords4x4 = torch.tensor(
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

        self.code2x2x2_by_mod_three = {
            0: torch.tensor([7, 6, 0, 1, 4, 5, 3, 2]),
            1: torch.tensor([3, 4, 0, 7, 2, 5, 1, 6]),
            2: torch.tensor([1, 2, 0, 3, 6, 5, 7, 4]),
        }

        self.code4x4_by_mod_three = {
            0: torch.tensor([9, 14, 17, 18, 8, 15, 16, 19, 7, 6, 25, 26, 0, 1, 30, 29]),
            1: torch.tensor([63, 56, 55, 54, 60, 59, 52, 53, 3, 4, 11, 10, 0, 7, 8, 9]),
            2: torch.tensor([29, 28, 35, 34, 30, 31, 32, 33, 1, 2, 61, 62, 0, 3, 60, 63]),
        }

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

        code = encode(grid_coords, depth=depth, order="hilbert")
        expected_code = {
            0: torch.tensor([9, 14, 17, 18, 8, 15, 16, 19, 7, 6, 25, 26, 0, 1, 30, 29]),
            1: torch.tensor([63, 56, 55, 54, 60, 59, 52, 53, 3, 4, 11, 10, 0, 7, 8, 9]),
            2: torch.tensor([29, 28, 35, 34, 30, 31, 32, 33, 1, 2, 61, 62, 0, 3, 60, 63]),
        }[depth % 3]
        np.testing.assert_array_equal(code.cpu().numpy(), expected_code.cpu().numpy())

    def test_invalid_depth(self):
        with pytest.raises(ValueError):
            encode(torch.tensor([[1, 2, 3]]), depth=64, order="hilbert")

        with pytest.raises(ValueError):
            encode(torch.tensor([[1, 2, 3, 4]]), depth=16, order="hilbert")
