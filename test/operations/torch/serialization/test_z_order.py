"""Tests for serialization using Z-order curves from pointtorch_dev.operations.torch.serialization."""

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest
import torch

from pointtorch_dev.operations.torch.serialization import encode


class TestZOrderSerialization:

    @settings(deadline=None)
    @given(depth=st.integers(min_value=3, max_value=16))
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_encode_2x2x2(self, depth: int, device: str):
        """Tests for serialization using Z-order curves from pointtorch_dev.operations.torch.serialization."""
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

        code = encode(grid_coords, depth=depth)
        code_expected = torch.tensor([2, 6, 0, 4, 3, 7, 1, 5])
        np.testing.assert_array_equal(code.cpu().numpy(), code_expected.cpu().numpy())

    @settings(deadline=None)
    @given(depth=st.integers(min_value=3, max_value=16))
    @pytest.mark.parametrize("device", ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    def test_encode_4x4(self, depth: int, device: str):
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

        code = encode(grid_coords, depth=depth)
        code_expected = torch.tensor([18, 22, 50, 54, 16, 20, 48, 52, 2, 6, 34, 38, 0, 4, 32, 36])
        np.testing.assert_array_equal(code.cpu().numpy(), code_expected.cpu().numpy())

    def test_invalid_depth(self):
        with pytest.raises(ValueError):
            encode(torch.tensor([[0, 0, 0]]), depth=17)
