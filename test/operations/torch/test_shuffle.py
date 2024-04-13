""" Tests for `pointtorch.operations.torch.shuffle`. """

from hypothesis import given, settings, strategies as st
import numpy as np
import torch

from pointtorch.operations.torch import shuffle


class TestShuffle:
    """Tests for `pointtorch.operations.torch.shuffle`."""

    @settings(deadline=None)
    @given(
        device=st.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")]
            if torch.cuda.is_available() and torch.cuda.device_count() > 0
            else [torch.device("cpu")]
        )
    )
    def test_shuffle_in_batch_items(self, device: torch.device):
        points = torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2]], device=device)
        point_cloud_sizes = torch.tensor([4, 2], dtype=torch.long, device=device)
        shuffled_points, _ = shuffle(points, point_cloud_sizes)

        np.testing.assert_array_equal(points.cpu().numpy(), shuffled_points.cpu().numpy())

    @settings(deadline=None)
    @given(
        device=st.sampled_from(
            [torch.device("cpu"), torch.device("cuda:0")]
            if torch.cuda.is_available() and torch.cuda.device_count() > 0
            else [torch.device("cpu")]
        )
    )
    def test_shuffle_index_mapping(self, device: torch.device):
        points = torch.tensor([[1, 2, 3], [1, 1, 1], [1, 3, 1], [3, 1, 2], [2, 2, 2], [1, 2, 3]], device=device)
        point_cloud_sizes = torch.tensor([4, 2], dtype=torch.long, device=device)
        shuffled_points, index_mapping = shuffle(points, point_cloud_sizes)

        np.testing.assert_array_equal(points.cpu().numpy(), shuffled_points[index_mapping].cpu().numpy())
        assert (points.cpu().numpy() != shuffled_points.cpu().numpy()).any()
