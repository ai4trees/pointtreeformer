"""Tests for pointtorch_dev.operations.torch._farthest_point_sampling.farthest_point_sampling."""

import numpy as np
import pytest
import torch

from pointtorch_dev.operations.torch import farthest_point_sampling


@pytest.mark.parametrize("device", ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",))
class TestFarthestPointSampling:
    """Tests for pointtorch_dev.operations.torch._farthest_point_sampling.farthest_point_sampling."""

    def test_farthest_point_sampling_without_initialization(self, device: str):
        points = torch.tensor([[0.0], [1.0], [2.0], [10.0]], device=device, dtype=torch.float)

        selected_indices = farthest_point_sampling(points, k=2)

        assert len(selected_indices) == 2
        assert 3 in selected_indices
        assert 0 in selected_indices or 1 in selected_indices or 2 in selected_indices

    @pytest.mark.parametrize("include_initialization_in_output", (True, False))
    def test_farthest_point_sampling_with_initialization(self, include_initialization_in_output: bool, device: str):
        points = torch.tensor([[0.0], [2.0], [3.0], [10.0]], device=device, dtype=torch.float)
        initialization = torch.tensor([1], device=device, dtype=torch.long)

        selected_indices = farthest_point_sampling(
            points,
            k=2,
            initialization=initialization,
            include_initialization_in_output=include_initialization_in_output,
        )

        if include_initialization_in_output:
            expected_indices = np.array([0, 1, 3], dtype=np.int64)
        else:
            expected_indices = np.array([0, 3], dtype=np.int64)

        np.testing.assert_array_equal(selected_indices.cpu().numpy(), expected_indices)

    def test_invalid_initialization_length(self, device: str):
        points = torch.tensor([[0.0], [1.0]], device=device, dtype=torch.float)
        invalid_initialization = torch.tensor([0, 1, 2], device=device, dtype=torch.long)

        with pytest.raises(ValueError):
            farthest_point_sampling(points, k=1, initialization=invalid_initialization)
