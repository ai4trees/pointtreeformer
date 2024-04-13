""" Tests for the index raveling operations in pointtorch.operations.torch """

from hypothesis import given, strategies as st, settings, HealthCheck
import numpy
import pytest
import torch

from pointtorch.operations.torch import ravel_index, ravel_multi_index


class TestRavelIndex:
    """Tests for the index raveling operations in pointtorch.operations.torch"""

    @given(
        device=st.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")]
            if torch.cuda.is_available() and torch.cuda.device_count() > 0
            else [torch.device("cpu")]
        )
    )
    @settings(deadline=None, suppress_health_check=[HealthCheck(9)])
    def test_ravel_index_invalid_dim(self, device: torch.device):
        with pytest.raises(ValueError):
            ravel_index(torch.zeros((5, 3), dtype=torch.long, device=device), torch.zeros((10, 2), device=device), 2)

    @pytest.mark.parametrize("dim", [0, 1, 2, -1, -2, -3])
    @given(
        device=st.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")]
            if torch.cuda.is_available() and torch.cuda.device_count() > 0
            else [torch.device("cpu")]
        )
    )
    @settings(deadline=None, suppress_health_check=[HealthCheck(9)])
    def test_ravel_index_valid(self, dim: int, device: torch.device):
        input_tensor = torch.randn((10, 5, 8), device=device)

        index_shape = list(input_tensor.shape)
        index_shape[dim] = 2
        index = torch.randint(0, input_tensor.size(dim), index_shape, device=device)

        raveled_index = ravel_index(index, input_tensor, dim)

        expected_indexing_result = torch.gather(input_tensor, dim, index).flatten()
        indexing_result = input_tensor.flatten()[raveled_index]

        numpy.testing.assert_array_equal(expected_indexing_result.cpu().numpy(), indexing_result.cpu().numpy())

    @given(
        device=st.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")]
            if torch.cuda.is_available() and torch.cuda.device_count() > 0
            else [torch.device("cpu")]
        )
    )
    @settings(deadline=None, suppress_health_check=[HealthCheck(9)])
    def test_ravel_multi_index(self, device: torch.device):
        index_shape = torch.Size((10, 20, 30))
        index_size = 15
        indices = [torch.randint(0, shape, (index_size,), device=device) for shape in index_shape]
        multi_index = list(torch.meshgrid(indices, indexing="ij"))
        multi_index = [item.flatten().to(device) for item in multi_index]

        raveled_index = ravel_multi_index(torch.row_stack(multi_index), index_shape)
        raveled_index_np = numpy.ravel_multi_index([index.cpu().numpy() for index in multi_index], index_shape)

        numpy.testing.assert_array_equal(raveled_index_np, raveled_index.cpu().numpy())
